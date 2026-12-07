"""Convert LRGB Peptides-func / Peptides-struct (SMILES CSV) into graph files read by src.datasets.

Inputs (tu_datasets/Peptides_raw/, downloaded once with the user's approval; md5 as in the
GraphGPS loaders): peptide_multi_class_dataset.csv.gz (701eb743e899f4d793f0e13c8fa5a1b4),
peptide_structure_normalized_dataset.csv.gz (c240c1c15466b5c907c63e180fa8aa89) and the LRGB
splits as JSON (lrgb_splits_peptides_*.json, the scikit-fingerprints mirror; the original pickles
are not used, a downloaded pickle can run code).

Graphs follow ogb.utils.smiles2graph (RDKit, no hydrogens added). Two label sets per dataset:
  <name>       vertex label = atomic number, edge label = bond type        ("atom + bond")
  <name>-full  vertex label = the 9 OGB atom features, edge label = the 3 OGB bond features
               (atomic number, chirality, total degree, formal charge, total H, radical
               electrons, hybridization, aromatic, in ring; bond type, stereo, conjugated),
               as categorical tuples (OGB's index lists only rename them, except its 'misc' bins).
Targets: func = 10 binary tasks (y: graphs x 10, task "multilabel"); struct = 11 standardized
regression targets (y: graphs x 11, task "multiregression"). The LRGB split is stored as split
(0 train, 1 valid, 2 test). Output: tu_datasets/<name>/<name>.npz.

    python -I scripts/convert_peptides.py            # needs rdkit; run where the raw files are
"""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

MD5 = {"peptide_multi_class_dataset.csv.gz": "701eb743e899f4d793f0e13c8fa5a1b4",
       "peptide_structure_normalized_dataset.csv.gz": "c240c1c15466b5c907c63e180fa8aa89"}
STRUCT_TARGETS = ["Inertia_mass_a", "Inertia_mass_b", "Inertia_mass_c", "Inertia_valence_a", "Inertia_valence_b",
                  "Inertia_valence_c", "length_a", "length_b", "length_c", "Spherocity", "Plane_best_fit"]
FUNC_TASKS = ["antifungal", "cell_cell_communication", "anticancer", "drug_delivery_vehicle", "antimicrobial",
              "antiviral", "antihypertensive", "antibacterial", "antiparasitic", "toxic"]


def graph(smiles, Chem):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit cannot parse {smiles[:60]}")
    atoms = [(a.GetAtomicNum(), str(a.GetChiralTag()), a.GetTotalDegree(), a.GetFormalCharge(), a.GetTotalNumHs(),
              a.GetNumRadicalElectrons(), str(a.GetHybridization()), int(a.GetIsAromatic()), int(a.IsInRing()))
             for a in mol.GetAtoms()]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), str(b.GetBondType()), str(b.GetStereo()), int(b.GetIsConjugated()))
             for b in mol.GetBonds()]
    return atoms, bonds


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", default="tu_datasets/Peptides_raw")
    p.add_argument("--root", default="tu_datasets")
    a = p.parse_args(argv)
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    raw = Path(a.raw)
    for f, md5 in MD5.items():
        got = hashlib.md5((raw / f).read_bytes()).hexdigest()
        if got != md5:
            sys.exit(f"{f}: md5 {got} != {md5}")
    csv.field_size_limit(1 << 30)
    jobs = [("Peptides-func", "peptide_multi_class_dataset.csv.gz", "lrgb_splits_peptides_func.json"),
            ("Peptides-struct", "peptide_structure_normalized_dataset.csv.gz", "lrgb_splits_peptides_struct.json")]
    for name, f, split_file in jobs:
        with gzip.open(raw / f, "rt", newline="") as fh:
            table = list(csv.DictReader(fh))
        smiles = [r["smiles"] for r in table]
        if name == "Peptides-func":
            y, task = np.array([json.loads(r["labels"]) for r in table], dtype=np.int64), "multilabel"
            targets = FUNC_TASKS
        else:
            y, task = np.array([[float(r[t]) for t in STRUCT_TARGETS] for r in table]), "multiregression"
            targets = STRUCT_TARGETS
        splits = json.loads((raw / split_file).read_text())
        split = np.full(len(table), -1, dtype=np.int64)
        for k, part in enumerate(("train", "valid", "test")):
            split[np.asarray(splits[part], dtype=np.int64)] = k
        if (split < 0).any():
            sys.exit(f"{name}: {int((split < 0).sum())} graphs outside the LRGB split")
        codes = {"atom": {}, "bond": {}, "atom_full": {}, "bond_full": {}}
        n, m, edges, va, vf, ea, ef = [], [], [], [], [], [], []
        for i, s in enumerate(smiles):
            atoms, bonds = graph(s, Chem)
            n.append(len(atoms))
            m.append(len(bonds))
            va += [codes["atom"].setdefault(str(t[0]), len(codes["atom"])) for t in atoms]
            vf += [codes["atom_full"].setdefault(json.dumps(t), len(codes["atom_full"])) for t in atoms]
            edges += [(b[0], b[1]) for b in bonds]
            ea += [codes["bond"].setdefault(b[2], len(codes["bond"])) for b in bonds]
            ef += [codes["bond_full"].setdefault(json.dumps(b[2:]), len(codes["bond_full"])) for b in bonds]
            if (i + 1) % 3000 == 0:
                print(f"  {name}: {i + 1}/{len(smiles)} graphs", flush=True)
        common = dict(n=np.asarray(n), m=np.asarray(m), edges=np.asarray(edges, dtype=np.int64).reshape(-1, 2),
                      y=y, split=split, task=task, targets=np.array(targets))
        for suffix, vl, el, cv, ce in (("", va, ea, "atom", "bond"), ("-full", vf, ef, "atom_full", "bond_full")):
            out = Path(a.root) / (name + suffix)
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / f"{name + suffix}.npz", vlab=np.asarray(vl), elab=np.asarray(el),
                                vcodes=np.array(list(codes[cv])), ecodes=np.array(list(codes[ce])), **common)
            print(f"{name + suffix}: {len(n)} graphs, mean {np.mean(n):.1f} nodes / {np.mean(m):.1f} edges, "
                  f"{len(codes[cv])} vertex labels, {len(codes[ce])} edge labels -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
