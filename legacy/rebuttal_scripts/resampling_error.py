"""Exact relative standard error of one MCRWK sample, with lengths from mu/C (paper) or from
pi_k = (1-b) b^k with weight mu_K / pi_K (b chosen on a grid to minimize the second moment).

E[k^2] = sum_k (mu_k^2 / pi_k) m_k, m_k = (v1 x v2)^T M_q^k (w1^2 x w2^2); k = sum_k mu_k s_k,
s_k = (v1 x v2)^T W_x^k (w1 x w2). Relative std for m samples: sqrt(E[k^2]/k^2 - 1) / sqrt(m).
usage: python resampling_error.py DATASET c [n_pairs]
"""
import sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import norm_check as nc
from src.benchmark import build_inputs

name, c = sys.argv[1], float(sys.argv[2]); n_pairs = int(sys.argv[3]) if len(sys.argv) > 3 else 100
graphs, _, _, _ = nc.load(name, None)
Ps, vs, ws = build_inputs(graphs, "uniform", True, 42)
As = [nc.adjacency(g, True) for g in graphs]
rho_max = max(np.max(np.abs(np.linalg.eigvalsh(sum(A.values()).toarray()))) for A in As if A)
cnt = {}
for A in As:
    for l, M in A.items():
        cnt[l] = cnt.get(l, 0) + M.nnz
q = {l: v / sum(cnt.values()) for l, v in cnt.items()}
rng = np.random.default_rng(1)
pairs = [tuple(rng.choice(len(graphs), 2, replace=False)) for _ in range(n_pairs)]
K_MAX = 400
BETAS = np.linspace(0.02, 0.98, 49)

def moments(X, Y, i, j, lam):
    """u_k = v^T (lam W)^k w, a_k = v^T (lam M)^k w^2, t_k = v^T (lam^2 M)^k w^2 (scaled: no overflow)."""
    W = 0; M = 0
    for l in set(X) & set(Y):
        W = W + sp.kron(X[l], Y[l])
        Zx = np.asarray(X[l].sum(1)).ravel(); Zy = np.asarray(Y[l].sum(1)).ravel()
        M = M + sp.kron(sp.diags(Zx) @ X[l], sp.diags(Zy) @ Y[l]) / q[l]
    v = np.kron(vs[i], vs[j]); w = np.kron(ws[i], ws[j]); a = w**2; t = w**2
    u_, a_, t_ = [], [], []
    for k in range(K_MAX):
        u_.append(v @ w); a_.append(v @ a); t_.append(v @ t)
        if np.isscalar(W):
            w, a, t = 0 * w, 0 * a, 0 * t
        else:
            w = lam * (W @ w); a = np.minimum(lam * (M @ a), 1e300); t = lam**2 * (M @ t)
    return np.array(u_), np.array(a_), np.array(t_)


for variant, mats, lam in (("P", Ps, c), ("A", As, c / rho_max**2)):
    rel_paper, rel_resamp, best_b = [], [], []
    FIXED = (0.5, 0.6, 0.7, 0.8, 0.9); rel_fixed = {b: [] for b in FIXED}
    for i, j in pairs:
        u, am, tm = moments(mats[i], mats[j], i, j, lam)
        k = u.sum()
        e2_paper = am.sum() / (1 - lam)                           # diverges if lam*rho(M) >= 1
        tail_ok = am[-1] < 1e-8 * am.sum()
        rel_paper.append(np.sqrt(max(e2_paper / k**2 - 1, 0)) if tail_ok else np.inf)
        best = np.inf; bb = None
        ks = np.arange(K_MAX)
        for b in BETAS:
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                terms = np.where(tm > 0, np.exp(np.log(np.where(tm > 0, tm, 1)) - ks * np.log(b)), 0) / (1 - b)
            if not np.isfinite(terms).all() or terms[-1] > 1e-8 * terms.sum():
                continue
            if terms.sum() < best:
                best, bb = terms.sum(), b
        for b in FIXED:
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                terms = np.where(tm > 0, np.exp(np.log(np.where(tm > 0, tm, 1)) - ks * np.log(b)), 0) / (1 - b)
            ok = np.isfinite(terms).all() and terms[-1] <= 1e-8 * terms.sum()
            rel_fixed[b].append(np.sqrt(max(terms.sum() / k**2 - 1, 0)) if ok else np.inf)
        rel_resamp.append(np.sqrt(max(best / k**2 - 1, 0)) if np.isfinite(best) else np.inf); best_b.append(bb)
    for label, r in (("lengths ~ mu/C (paper)", rel_paper), ("lengths ~ geometric(b*)", rel_resamp)):
        r = np.array(r); fin = np.isfinite(r)
        med = np.median(r[fin]) / 100 if fin.any() else np.nan
        print(f"{name} {variant} c={c} q~p, {label:24s}: finite {fin.mean():4.0%}; median rel. std at m=1e4: "
              f"{med:.3f}; 90th pct {np.percentile(r[fin], 90) / 100 if fin.any() else np.nan:.3f}")
    for b in FIXED:
        r = np.array(rel_fixed[b]); fin = np.isfinite(r)
        print(f"    one b={b} for all pairs: finite {fin.mean():4.0%}; median rel. std at m=1e4 "
              f"{(np.median(r[fin]) / 100 if fin.any() else np.nan):.3f}; 90th pct {(np.percentile(r[fin], 90) / 100 if fin.any() else np.nan):.3f}")
    bb = [b for b in best_b if b is not None]
    if bb:
        print(f"    best b: median {np.median(bb):.2f}")
