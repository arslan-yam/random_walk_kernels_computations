"""Exact second moment of the labeled MCRWK single-sample estimator.

E[khat^2] = C * sum_k mu_k (v1 x v2)^T M_q^k (w1^2 x w2^2),
M_q = sum_l (diag(Z1_l) P1_l) x (diag(Z2_l) P2_l) / q_l.
For the geometric kernel this is finite iff lambda * rho(M_q) < 1.
"""
import sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from exps.common import load_tu
from src.utils import normalized_adj_matrix_labeled

name = sys.argv[1] if len(sys.argv) > 1 else "MUTAG"
lam = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
n_pairs = int(sys.argv[3]) if len(sys.argv) > 3 else 400
root = str(REPO / "tu_datasets")

graphs, y, task, labeled = load_tu(name, root_dir=root, edge_labels=True)
Ps = [normalized_adj_matrix_labeled(g) for g in graphs]
labels = sorted({l for P in Ps for l in P})
counts = {l: 0 for l in labels}
for g in graphs:
    for *_, d in g.edges(data=True):
        counts[d["label"]] += 1
p = np.array([counts[l] for l in labels], float); p /= p.sum()
print(name, "labels", labels, "edge-label freq", np.round(p, 4))

proposals = {
    "uniform": np.ones(len(labels)) / len(labels),
    "q~p": p.copy(),
    "q~sqrt(p)": np.sqrt(p) / np.sqrt(p).sum(),
}
for k in proposals:  # same tiny floor as src/mcrwk._proposal
    q = proposals[k]; proposals[k] = (1 - 1e-12) * q / q.sum() + 1e-12 / len(q)

C = 1 / (1 - lam)
rng = np.random.default_rng(0)
pairs = set()
while len(pairs) < n_pairs:
    i, j = sorted(rng.choice(len(graphs), 2, replace=False))
    pairs.add((i, j))
pairs = sorted(pairs)

def W_and_M(Pa, Pb, q):
    n = Pa[next(iter(Pa))].shape[0] * Pb[next(iter(Pb))].shape[0]
    W = sp.csr_matrix((n, n)); M = sp.csr_matrix((n, n))
    for li, l in enumerate(labels):
        if l not in Pa or l not in Pb:
            continue
        A, B = Pa[l], Pb[l]
        Za = np.asarray(A.sum(1)).ravel(); Zb = np.asarray(B.sum(1)).ravel()
        W = W + sp.kron(A, B, format="csr")
        M = M + sp.kron(sp.diags(Za) @ A, sp.diags(Zb) @ B, format="csr") / q[li]
    return W, M

res = {k: {"rho": [], "relstd": [], "inf": 0} for k in proposals}
t0 = time.time()
for (i, j) in pairs:
    Pa, Pb = Ps[i], Ps[j]
    na, nb = len(graphs[i]), len(graphs[j])
    v = np.full(na * nb, 1 / (na * nb)); w = v.copy()  # uniform v = w = 1/N per graph
    for name_q, q in proposals.items():
        W, M = W_and_M(Pa, Pb, q)
        I = sp.eye(W.shape[0], format="csr")
        k = v @ spla.spsolve((I - lam * W).tocsc(), w)
        Md = M.toarray()
        rho = np.max(np.abs(np.linalg.eigvals(Md))) if Md.size else 0.0
        res[name_q]["rho"].append(rho)
        if lam * rho >= 1:
            res[name_q]["inf"] += 1
            continue
        m2 = C * (v @ np.linalg.solve(np.eye(Md.shape[0]) - lam * Md, w ** 2))
        var = m2 - k ** 2
        res[name_q]["relstd"].append(np.sqrt(max(var, 0)) / k)
print(f"{len(pairs)} pairs, {time.time()-t0:.1f}s, lambda={lam}")
for name_q, r in res.items():
    rho = np.array(r["rho"]); rs = np.array(r["relstd"])
    line = (f"{name_q:10s} q={np.round(proposals[name_q],3)}  lam*rho: median {np.median(lam*rho):.3f}, "
            f"max {np.max(lam*rho):.3f}; infinite-variance pairs {r['inf']}/{len(pairs)}")
    if rs.size:
        line += (f"; single-sample rel.std (finite pairs): median {np.median(rs):.2f}, 90% {np.quantile(rs,.9):.2f}, max {rs.max():.2f}"
                 f" -> predicted rel. RMSE at m=1e4: median {np.median(rs)/100:.4f}")
    print(line)
