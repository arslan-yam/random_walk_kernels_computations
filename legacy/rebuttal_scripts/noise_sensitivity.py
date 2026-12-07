"""How much kernel noise does the SVM on MUTAG tolerate? Exact labeled RWK (uniform v, w), P vs A,
plus symmetric i.i.d. relative noise K_ij (1 + r e_ij); Table 4 protocol, seeds 41-43 (noise seed = CV seed).
Also: the share of the length-0 term (v^T w)(v'^T w') = 1 / (n n') in the off-diagonal kernel values.
Compare with the per-pair relative std of MCRWK at m = 1e4 (resampling_error_MUTAG.log): 0.5-2.5 %.
"""
import sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import norm_check as nc

graphs, y, task, idx = nc.load("MUTAG", None)
n = np.array([len(g) for g in graphs]); K0 = 1.0 / np.outer(n, n); off = ~np.eye(len(n), dtype=bool)
for var in ("P", "A"):
    z = np.load(REPO / f"rebuttal/norm_check/MUTAG_188_labeled_{var}.npz")
    for c in (0.5, 0.7):
        K = z[f"uniform|{c}"].astype(float)
        line = []
        for rel in (0.0, 0.001, 0.003, 0.01, 0.03):
            accs = []
            for s in nc.SEEDS:
                E = np.random.default_rng(s).standard_normal(K.shape); E = (E + E.T) / np.sqrt(2)
                accs.append(nc.nested([K * (1 + rel * E)], y, task, s)[0])
            line.append(f"{rel:.3f}: {np.mean(accs):.3f}")
        print(f"exact {var} c={c}, length-0 share {np.median((K0 / K)[off]):.2f}; relative noise -> "
              + " | ".join(line), flush=True)
