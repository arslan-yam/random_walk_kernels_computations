"""MCRWK on MUTAG at large m: does the SVM accuracy approach the exact kernel? One Gram per setting
(MC seed 41), evaluated with the Table 4 protocol for CV seeds 41-43; unbiased and biased diagonal.
Settings as in mcrwk_A_svm.py (beta from the same rule). usage: python mcrwk_large_m.py m
"""
import json, sys, time
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import norm_check as nc
from src import mcrwk, utils
from src.benchmark import build_inputs

m = int(sys.argv[1])
graphs, y, task, idx = nc.load("MUTAG", None)
Ps, vs, ws = build_inputs(graphs, "uniform", True, 42)
As = [nc.adjacency(g, True) for g in graphs]
rho_max = max(np.max(np.abs(np.linalg.eigvalsh(sum(A.values()).toarray()))) for A in As if A)
cnt = {}
for A in As:
    for l, M in A.items():
        cnt[l] = cnt.get(l, 0) + M.nnz
q = {l: v / sum(cnt.values()) for l, v in cnt.items()}
settings = json.load(open(REPO / "rebuttal/norm_check/mcrwk_A_svm_MUTAG.json"))["settings"]
rows = []
for label, cfg in [("paper: P, lam=0.7, mu/C, q uniform", None)] + \
                  [(f"A, c={c}, beta={b:.2f}, q~p", (c, lam, b)) for c, lam, b, _ in settings if c in (0.5, 0.7)]:
    t = time.perf_counter()
    if cfg is None:
        Ku, Kb = mcrwk.random_walk_kernel_mc_labeled_dataset(Ps, vs, ws, utils.mu_func_gen("geom", 0.7), "geom",
                 n_length_samples=m, n_label_samples_per_length=1, q_sampling_kind="uniform", seed=41, diagonal="both")
    else:
        c, lam, b = cfg
        Ku, Kb = mcrwk.random_walk_kernel_mc_labeled_dataset(As, vs, ws, utils.mu_func_gen("geom", lam), "geom",
                 n_length_samples=m, n_label_samples_per_length=1, q_sampling_kind=q, seed=41, diagonal="both",
                 length_beta=b, row_normalized=False)
    sec = time.perf_counter() - t
    exact = np.load(REPO / f"rebuttal/norm_check/MUTAG_188_labeled_{'P' if cfg is None else 'A'}.npz")[
        f"uniform|{0.7 if cfg is None else cfg[0]}"].astype(float)
    off = ~np.eye(len(y), dtype=bool)
    err = float(np.median(np.abs(Ku - exact)[off] / exact[off]))
    acc = {k: [nc.nested([K], y, task, s)[0] for s in nc.SEEDS] for k, K in (("unbiased", Ku), ("biased", Kb))}
    rows.append(dict(m=m, model=label, gram_sec=sec, median_rel_err=err, **acc))
    print(f"m={m:<7d} {label:38s} median rel. error {err:.4f}; acc unbiased diag {np.mean(acc['unbiased']):.3f}, "
          f"biased diag {np.mean(acc['biased']):.3f}  (Gram {sec:.0f}s)", flush=True)
    json.dump(rows, open(REPO / f"rebuttal/norm_check/mcrwk_large_m_MUTAG_{m}.json", "w"), indent=1)
