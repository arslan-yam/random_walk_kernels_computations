"""Is RWK's weakness on AIDS a scaling artifact of the length-0 term?

The length-0 term (v^T w)(v'^T w') carries no structure and dominates the kernel at small lambda. After the
unit-diagonal normalization the informative part is then tiny, and an SVM with C <= 100 cannot use it.
Checks on the exact labeled Grams of norm_check.py (uniform v, w), protocol of Table 4:
  K          : as in the paper (C in 1e-3..1e2)
  K, wide C  : C in 1e-3..1e6
  K - K0     : walks of length >= 1 only (C in 1e-3..1e2)
usage: python k0_check.py DATASET[,DATASET...]
"""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import norm_check as nc
from src.benchmark import build_inputs

PAPER_C = list(nc.C_VALUES)
WIDE_C = PAPER_C + [1e3, 1e4, 1e5, 1e6]
rows = []
for name in sys.argv[1].split(","):
    graphs, y, task, idx = nc.load(name, None)
    _, vs, ws = build_inputs(graphs, "uniform", True, 42)
    a = np.array([float(v @ w) for v, w in zip(vs, ws)]); K0 = np.outer(a, a)
    print(f"== {name}: {len(graphs)} graphs, majority {max(np.mean(y == c) for c in np.unique(y)):.3f}", flush=True)
    for var in ("P", "A"):
        z = np.load(REPO / f"rebuttal/norm_check/{name}_{len(graphs)}_labeled_{var}.npz")
        Ks = {c: z[f"uniform|{c}"].astype(float) for c in nc.C_GRID}
        off = ~np.eye(len(y), dtype=bool)
        share = np.median((K0 / Ks[0.7])[off])
        for label, mats, cgrid in (("K, C<=1e2 (paper)", Ks, PAPER_C), ("K, C<=1e6", Ks, WIDE_C),
                                   ("K - K0 (lengths >= 1)", {c: K - K0 for c, K in Ks.items()}, PAPER_C)):
            nc.C_VALUES = cgrid
            fixed = [nc.nested([mats[0.7]], y, task, s)[0] for s in nc.SEEDS]
            cv = [nc.nested([mats[c] for c in nc.C_GRID], y, task, s)[0] for s in nc.SEEDS]
            nc.C_VALUES = PAPER_C
            rows.append(dict(dataset=name, variant=var, model=label, c07=fixed, c_cv=cv))
            print(f"  {var} {label:24s} c=0.7: {np.mean(fixed):.3f}   c in CV: {np.mean(cv):.3f}   "
                  f"(length-0 share at c=0.7: {share:.2f})", flush=True)
            json.dump(rows, open(REPO / "rebuttal/norm_check/k0_check.json", "w"), indent=1)
