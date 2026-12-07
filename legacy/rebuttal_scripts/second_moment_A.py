"""lambda*rho(M_q) for MCRWK on MUTAG with the walk matrix P = D^-1 A^(l) (paper) or A^(l) (unnormalized).

The second moment of the labeled estimator is C sum_k mu_k (v1 x v2)^T M_q^k (w1^2 x w2^2) with
M_q = sum_l (Z1^l M1^l) x (Z2^l M2^l) / q_l, Z^l = diag(row sums of M^l). Finite for the geometric
kernel iff lam*rho(M_q) < 1. With lengths drawn from pi_k = (1-b) b^k instead of mu/C it is
finite iff lam^2 rho(M_q) < b < 1, i.e. lam^2 rho(M_q) < 1.
usage: python second_moment_A.py DATASET [n_pairs]
"""
import sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import norm_check as nc
from src.benchmark import build_inputs

name = sys.argv[1]; n_pairs = int(sys.argv[2]) if len(sys.argv) > 2 else 200
graphs, y, task, _ = nc.load(name, None)
Ps, _, _ = build_inputs(graphs, "uniform", True, 42)
As = [nc.adjacency(g, True) for g in graphs]
rho_max = max(np.max(np.abs(np.linalg.eigvalsh(sum(A.values()).toarray()))) for A in As if A)
cnt = {}
for A in As:
    for l, M in A.items():
        cnt[l] = cnt.get(l, 0) + M.nnz
tot = sum(cnt.values()); qs = {"uniform": {l: 1 / len(cnt) for l in cnt}, "q~p": {l: c / tot for l, c in cnt.items()},
                               "q~sqrt(p)": {l: np.sqrt(c) for l, c in cnt.items()}}
s = sum(qs["q~sqrt(p)"].values()); qs["q~sqrt(p)"] = {l: v / s for l, v in qs["q~sqrt(p)"].items()}
rng = np.random.default_rng(0)
pairs = [tuple(rng.choice(len(graphs), 2, replace=False)) for _ in range(n_pairs)]

def rho_M(X, Y, q):
    M = 0
    for l in set(X) & set(Y):
        Zx = np.asarray(X[l].sum(1)).ravel(); Zy = np.asarray(Y[l].sum(1)).ravel()
        M = M + np.kron((sp.diags(Zx) @ X[l]).toarray(), (sp.diags(Zy) @ Y[l]).toarray()) / q[l]
    return float(np.max(np.abs(np.linalg.eigvals(M)))) if not np.isscalar(M) else 0.0

print(f"{name}: rho_max(A) = {rho_max:.3f}, lambda_A = c / {rho_max**2:.2f}")
for qname, q in qs.items():
    rP = np.array([rho_M(Ps[i], Ps[j], q) for i, j in pairs])
    rA = np.array([rho_M(As[i], As[j], q) for i, j in pairs]) / rho_max**2   # in units of c
    for c in (0.1, 0.3, 0.7, 0.9):
        print(f"  {qname:9s} c={c}: P: inf-var {np.mean(c*rP >= 1):4.0%} (median lam*rho {np.median(c*rP):.2f}) | "
              f"A: inf-var {np.mean(c*rA >= 1):4.0%} (median {np.median(c*rA):.2f}); "
              f"with geometric length resampling: P {np.mean(c**2*rP >= 1):4.0%}, A {np.mean(c**2*rA/rho_max**2 >= 1):4.0%}")
