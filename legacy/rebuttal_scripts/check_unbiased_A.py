"""Unbiasedness of MCRWK with geometric length sampling, P and unnormalized A (MUTAG subset).

10 independent runs of m samples; z = (mean - exact) / SE per off-diagonal pair.
Exact Grams come from norm_check.py (MUTAG_188_labeled_{P,A}.npz, uniform v, w).
"""
import sys, time
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import norm_check as nc
from src import mcrwk, utils
from src.benchmark import build_inputs

graphs, y, task, idx = nc.load("MUTAG", None)
sub = list(range(0, 188, 12)); gs = [graphs[i] for i in sub]
Ps, vs, ws = build_inputs(gs, "uniform", True, 42)
As_full = [nc.adjacency(g, True) for g in graphs]
rho = max(np.max(np.abs(np.linalg.eigvalsh(sum(A.values()).toarray()))) for A in As_full)
cnt = {}
for A in As_full:
    for l, M in A.items():
        cnt[l] = cnt.get(l, 0) + M.nnz
q = {l: v / sum(cnt.values()) for l, v in cnt.items()}
As = [As_full[i] for i in sub]
m, runs, c = int(sys.argv[1]) if len(sys.argv) > 1 else 10000, 10, 0.7
off = ~np.eye(len(sub), dtype=bool)
for name, mats, lam, beta, rn in (("P, lengths mu/C (paper)", Ps, c, None, True),
                                  ("P, geometric beta=0.9", Ps, c, 0.9, True),
                                  ("A, geometric beta=0.8", As, c / rho**2, 0.8, False)):
    exact = np.load(REPO / f"rebuttal/norm_check/MUTAG_188_labeled_{name[0]}.npz")[f"uniform|{c}"][np.ix_(sub, sub)]
    mu = utils.mu_func_gen("geom", lam)
    t = time.perf_counter()
    est = np.array([mcrwk.random_walk_kernel_mc_labeled_dataset(mats, vs, ws, mu, "geom", n_length_samples=m,
                    n_label_samples_per_length=1, q_sampling_kind=q, seed=1000 + r, diagonal="unbiased",
                    length_beta=beta, row_normalized=rn) for r in range(runs)])
    sec = (time.perf_counter() - t) / runs
    mean, se = est.mean(0), est.std(0, ddof=1) / np.sqrt(runs)
    z = ((mean - exact) / se)[off]
    rel = (np.abs(est - exact) / exact)[:, off]
    print(f"{name:26s} m={m}: {sec:5.1f}s/run | median rel. error of one run {np.median(rel):.3f} (90th pct "
          f"{np.percentile(rel, 90):.3f}) | |z|: median {np.median(np.abs(z)):.2f} (N(0,1): 0.67), "
          f"share |z|>2.5: {np.mean(np.abs(z) > 2.5):.3f} (N(0,1): 0.012)", flush=True)
