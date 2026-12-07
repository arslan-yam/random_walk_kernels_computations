"""Monte Carlo check of the closed-form second moment on one MUTAG pair."""
import sys, math
import numpy as np
import scipy.sparse as sp
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from exps.common import load_tu
from src.utils import normalized_adj_matrix_labeled
from src.mcrwk import _rows

lam = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
S = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
graphs, *_ = load_tu("MUTAG", root_dir=str(REPO / "tu_datasets"), edge_labels=True)
i, j = 3, 17
Pa, Pb = normalized_adj_matrix_labeled(graphs[i]), normalized_adj_matrix_labeled(graphs[j])
labels = [0, 1, 2, 3]; q = np.ones(4) / 4; C = 1 / (1 - lam)
na, nb = len(graphs[i]), len(graphs[j])
va = np.full(na, 1 / na); vb = np.full(nb, 1 / nb)

n = na * nb
W = sp.csr_matrix((n, n)); M = sp.csr_matrix((n, n))
for li, l in enumerate(labels):
    if l in Pa and l in Pb:
        A, B = Pa[l], Pb[l]
        Za, Zb = np.asarray(A.sum(1)).ravel(), np.asarray(B.sum(1)).ravel()
        W = W + sp.kron(A, B); M = M + sp.kron(sp.diags(Za) @ A, sp.diags(Zb) @ B) / q[li]
v = np.kron(va, vb); w = v.copy()
k = v @ np.linalg.solve(np.eye(n) - lam * W.toarray(), w)
m2 = C * (v @ np.linalg.solve(np.eye(n) - lam * M.toarray(), w ** 2))
print(f"lam={lam} rho(M)*lam={lam*max(abs(np.linalg.eigvals(M.toarray()))):.3f}  exact k={k:.6e}  formula E[khat^2]={m2:.6e}")

rng = np.random.default_rng(1)
ra = {l: _rows(Pa[l]) for l in Pa}; rb = {l: _rows(Pb[l]) for l in Pb}
def walk(rows, nv, wv, seq):
    x = rng.integers(nv); wt = 1.0
    for l in seq:
        if l not in rows: return 0.0
        nbr, cdf, mass = rows[l][x]
        if mass == 0: return 0.0
        wt *= mass
        x = nbr[np.searchsorted(cdf, rng.random(), side="right")]
    return wt * wv
vals = np.empty(S)
for s in range(S):
    K = rng.geometric(1 - lam) - 1
    seq = rng.integers(4, size=K)
    vals[s] = C * walk(ra, na, 1 / na, seq) * walk(rb, nb, 1 / nb, seq) * 4.0 ** K
print(f"MC ({S} samples): mean={vals.mean():.6e} (k={k:.6e}), E[khat^2]={np.mean(vals**2):.6e} (formula {m2:.6e})")
