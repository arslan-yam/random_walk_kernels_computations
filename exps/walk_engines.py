"""Walk engines R0-R5 of src.sampling: preparation time and time per walk step.

All engines walk the same label sequences (i.i.d. label-frequency q, lengths 1 + Geom(beta));
the mean walk value is reported as a check that they sample the same distribution.
Inputs: a TU dataset (--dataset, --labels, W = A) or labeled BA graphs (--ba-sizes, m = 2,
--ba-labels labels with equal probability, as exps/scaling.py), one graph per size.

    python exps/walk_engines.py --dataset NCI1 --labels vertex
    python exps/walk_engines.py --ba-sizes 512 2048 8192
"""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import networkx as nx
import numpy as np
import scipy.sparse as sp

from exps import predict
from src import sampling, utils
from src.benchmark import runtime_metadata

RESULTS = Path("results/tmlr/engines")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset")
    p.add_argument("--root", default="tu_datasets")
    p.add_argument("--labels", default="edge")
    p.add_argument("--ba-sizes", type=int, nargs="*", default=[])
    p.add_argument("--ba-labels", type=int, default=3)
    p.add_argument("--engines", nargs="+", default=list(sampling.ENGINES), choices=sampling.ENGINES)
    p.add_argument("--walks", type=int, default=2000, help="walks per graph")
    p.add_argument("--walk-graphs", type=int, default=50, help="graphs walked by the per-step loops R0-R4")
    p.add_argument("--beta", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output")
    return p.parse_args(argv)


def ba_inputs(n, n_labels, seed):
    g = nx.barabasi_albert_graph(n, 2, seed=seed)
    rng = np.random.default_rng(seed)
    e = np.array(g.edges())
    lab = rng.integers(n_labels, size=len(e))
    mats = {}
    for l in range(n_labels):
        s = lab == l
        M = sp.csr_matrix((np.ones(s.sum()), (e[s, 0], e[s, 1])), shape=(n, n))
        mats[l] = (M + M.T).tocsr()
    return [mats], [np.full(n, 1.0 / n)]


def bench(name, mats, vs, a, save=lambda row: None):
    rho = utils.rho_max(mats)
    labeled = isinstance(mats[0], dict)
    L = (max(max(W) for W in mats if W) + 1) if labeled else 1
    rng = np.random.default_rng(a.seed)
    q = sampling.label_frequencies(mats, L) + 1e-12 if labeled else np.ones(1)
    lengths = 1 + rng.geometric(1 - a.beta, size=a.walks) - 1
    seq, _ = sampling.IID(q).sample(lengths, rng)
    ws = [np.ones(len(v)) for v in vs]
    n_arcs = sum(sp.csr_matrix(M).nnz for W in mats for M in (W.values() if labeled else [W]))
    row = {"name": name, "graphs": len(mats), "nodes": int(sum(len(v) for v in vs)), "arcs": int(n_arcs),
           "labels": int(L), "rho_max": rho, "walks": a.walks, "mean_length": float(lengths.mean()), "engines": {}}
    print(f"== {name}: {len(mats)} graphs, {row['nodes']} nodes, {n_arcs} arcs, {L} labels", flush=True)
    for eng in a.engines:
        t0 = time.perf_counter()
        states = [sampling.prepare_engine(eng, W, len(v), L, 1.0 / rho) if eng != "R5" else
                  sampling.Prep(W, len(v), L, 1.0 / rho) for W, v in zip(mats, vs)]
        prep = time.perf_counter() - t0
        walked = list(range(len(mats))) if eng == "R5" else list(range(min(len(mats), a.walk_graphs)))
        t0 = time.perf_counter()
        means = []
        for g in walked:
            r = np.random.default_rng([a.seed, g])
            if eng == "R5":
                vals = sampling.walk_shared(states[g], vs[g], ws[g], seq, lengths, r)[np.arange(a.walks), lengths]
            else:
                vals = sampling.walk_loop(eng, states[g], vs[g], ws[g], seq, lengths, r)
            means.append(vals.mean())
        walk = time.perf_counter() - t0
        steps = float(lengths.sum()) * len(walked)
        row["engines"][eng] = {"prep_sec": prep, "walk_sec": walk, "walked_graphs": len(walked),
                               "ns_per_step": 1e9 * walk / max(steps, 1), "mean_value": float(np.mean(means))}
        print(f"  {eng}: prep {prep:8.3f}s  walk {walk:8.2f}s on {len(walked)} graphs  "
              f"{1e9 * walk / max(steps, 1):9.0f} ns/step  mean {np.mean(means):.4g}", flush=True)
        save(row)
    return row


def main(argv=None):
    a = parse_args(argv)
    tag = a.dataset + f"_{a.labels}" if a.dataset else "BA"
    path = Path(a.output) if a.output else RESULTS / f"{tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    def save(row=None):                               # rewritten after every engine (partial rows kept)
        out = rows + ([row] if row is not None and row not in rows else [])
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps({"args": vars(a), "runtime": runtime_metadata(), "rows": out}, indent=1) + "\n")
        tmp.replace(path)
    if a.dataset:
        pa = predict.parse_args(["--dataset", a.dataset, "--root", a.root, "--labels", a.labels, "--family", "exact"])
        _, mats, vs, _, _, _, _ = predict.load_inputs(pa)
        rows.append(bench(f"{a.dataset}_{a.labels}", mats, vs, a, save))
    for n in a.ba_sizes:
        mats, vs = ba_inputs(n, a.ba_labels, a.seed)
        rows.append(bench(f"BA{n}_L{a.ba_labels}", mats, vs, a, save))
    save()
    print(f"saved {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
