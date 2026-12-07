"""SVM accuracy of MCRWK on MUTAG: the paper's setting vs unnormalized A with geometric lengths.

paper : P = D^-1 A^(l), lambda = 0.7, lengths ~ mu/C, uniform q (KernelConfig defaults)
A     : A^(l), lambda = c / rho_max^2, lengths ~ (1-beta) beta^k, q ~ label frequency,
        beta = clip(1.15 * max over 150 pairs of lam^2 rho(M_q), 0.3, 0.95)
Uniform v, w; Table 4 protocol (unit diagonal, nested CV 5x3, seeds 41-43; MC seed = CV seed).
usage: python mcrwk_A_svm.py [DATASET] [m,m,...]
"""
import json, sys, time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import norm_check as nc
from src import mcrwk, utils
from src.benchmark import build_inputs

name = sys.argv[1] if len(sys.argv) > 1 else "MUTAG"
ms = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [100, 1000, 10000]
graphs, y, task, idx = nc.load(name, None)
Ps, vs, ws = build_inputs(graphs, "uniform", True, 42)
As = [nc.adjacency(g, True) for g in graphs]
rho_max = max(np.max(np.abs(np.linalg.eigvalsh(sum(A.values()).toarray()))) for A in As if A)
cnt = {}
for A in As:
    for l, M in A.items():
        cnt[l] = cnt.get(l, 0) + M.nnz
q = {l: v / sum(cnt.values()) for l, v in cnt.items()}

rng = np.random.default_rng(0)
pairs = [tuple(rng.choice(len(graphs), 2, replace=False)) for _ in range(150)]
def rho_M(X, Y):
    M = 0
    for l in set(X) & set(Y):
        Zx = np.asarray(X[l].sum(1)).ravel(); Zy = np.asarray(Y[l].sum(1)).ravel()
        M = M + sp.kron(sp.diags(Zx) @ X[l], sp.diags(Zy) @ Y[l]) / q[l]
    return 0.0 if np.isscalar(M) else float(np.max(np.abs(np.linalg.eigvals(M.toarray()))))
rhoM = np.array([rho_M(As[i], As[j]) for i, j in pairs])
settings = []
for c in (0.5, 0.7, 0.9):
    lam = c / rho_max**2
    beta = float(np.clip(1.15 * np.max(lam**2 * rhoM), 0.3, 0.95))
    settings.append((c, lam, beta, float(np.mean(lam**2 * rhoM < beta))))
    print(f"A c={c}: lambda={lam:.4f}, beta={beta:.2f}, finite variance for {settings[-1][3]:.0%} of sampled pairs", flush=True)

def acc(K, seed):
    return nc.nested([K], y, task, seed)[0]

rows = []
for m in ms:
    for label, kernels in [("paper: P, lam=0.7, mu/C, q uniform", None)] + \
                          [(f"A, c={c}, beta={b:.2f}, q~p", (c, lam, b)) for c, lam, b, _ in settings]:
        res = {"unbiased": [], "biased": []}; secs = []
        for s in nc.SEEDS:
            t = time.perf_counter()
            if kernels is None:
                Ku, Kb = mcrwk.random_walk_kernel_mc_labeled_dataset(Ps, vs, ws, utils.mu_func_gen("geom", 0.7), "geom",
                         n_length_samples=m, n_label_samples_per_length=1, q_sampling_kind="uniform", seed=s, diagonal="both")
            else:
                c, lam, b = kernels
                Ku, Kb = mcrwk.random_walk_kernel_mc_labeled_dataset(As, vs, ws, utils.mu_func_gen("geom", lam), "geom",
                         n_length_samples=m, n_label_samples_per_length=1, q_sampling_kind=q, seed=s, diagonal="both",
                         length_beta=b, row_normalized=False)
            secs.append(time.perf_counter() - t)
            for key, K in (("unbiased", Ku), ("biased", Kb)):
                try:
                    res[key].append(acc(K, s))
                except ValueError:
                    res[key].append(np.nan)
        rows.append(dict(m=m, model=label, unbiased=res["unbiased"], biased=res["biased"], gram_sec=float(np.mean(secs))))
        print(f"m={m:<6d} {label:38s} acc unbiased diag {np.nanmean(res['unbiased']):.3f}, biased diag "
              f"{np.nanmean(res['biased']):.3f}  (Gram {np.mean(secs):.1f}s)", flush=True)
        json.dump(dict(settings=settings, rows=rows), open(REPO / f"rebuttal/norm_check/mcrwk_A_svm_{name}.json", "w"), indent=1)
