"""Vertex + edge labels via composite arc labels (lab(x), bond, lab(y)).

Exact RWK (Direct) and MCRWK (q ~ p) on the same composite-labeled inputs,
SVC on the unit-diagonal Gram with nested CV. Also reports lam*rho(M_q).
"""
import sys, time
import numpy as np
import scipy.sparse as sp
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.svm import SVC
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from exps.common import load_tu
from src import gram, mcrwk, utils

root = str(REPO / "tu_datasets")
name = sys.argv[1]
lams = [float(x) for x in sys.argv[2].split(",")]
ms = [int(x) for x in sys.argv[3].split(",")]
DIAG = sys.argv[5] if len(sys.argv) > 5 else "biased"
mode = sys.argv[4] if len(sys.argv) > 4 else "composite"   # composite | bond

graphs, y, _, _ = load_tu(name, root_dir=root, edge_labels=True)
node_lab = np.loadtxt(f"{root}/{name}/{name}_node_labels.txt", dtype=int)
codes = {}
def code(key):
    return codes.setdefault(key, len(codes))

Ps, vs, ws = [], [], []
for g in graphs:
    nodes = list(g.nodes()); idx = {u: i for i, u in enumerate(nodes)}; n = len(nodes)
    deg = np.array([g.degree(u) for u in nodes], float)
    arcs = {}
    for u, v, d in g.edges(data=True):
        for a, b in ((u, v), (v, u)):
            key = (node_lab[a - 1], d["label"], node_lab[b - 1]) if mode == "composite" else d["label"]
            arcs.setdefault(code(key), []).append((idx[a], idx[b]))
    P = {}
    for l, lst in arcs.items():
        r = np.array([i for i, _ in lst]); c = np.array([j for _, j in lst])
        P[l] = sp.csr_matrix((1.0 / deg[r], (r, c)), shape=(n, n))
    Ps.append(P); vs.append(np.full(n, 1 / n)); ws.append(np.full(n, 1 / n))
cnt = np.zeros(len(codes))
for P in Ps:
    for l, A in P.items():
        cnt[l] += A.nnz
p = cnt / cnt.sum()
q_freq = {l: float(p[l]) for l in range(len(codes))}
print(f"{name} [{mode}]: {len(graphs)} graphs, {len(codes)} arc labels, majority class {max(np.mean(y), 1-np.mean(y)):.3f}")

def svc_acc(K, seeds=(0, 1, 2)):
    d = np.sqrt(np.clip(np.diag(K), 1e-300, None)); Kn = K / np.outer(d, d)
    accs = []
    for s in seeds:
        outer = StratifiedKFold(10, shuffle=True, random_state=s)
        for tr, te in outer.split(Kn, y):
            gs = GridSearchCV(SVC(kernel="precomputed"), {"C": [1e-3, 1e-2, 1e-1, 1, 10, 100]},
                              cv=StratifiedKFold(3, shuffle=True, random_state=s))
            gs.fit(Kn[np.ix_(tr, tr)], y[tr])
            accs.append(gs.score(Kn[np.ix_(te, tr)], y[te]))
    return np.mean(accs), np.std(accs) / np.sqrt(len(accs))

def rho_stats(lam, q, n_pairs=200):
    rng = np.random.default_rng(0); vals = []
    for _ in range(n_pairs):
        i, j = rng.choice(len(Ps), 2, replace=False)
        A, B = Ps[i], Ps[j]
        nn = A[next(iter(A))].shape[0] * B[next(iter(B))].shape[0] if A and B else 0
        M = np.zeros((nn, nn))
        for l in set(A) & set(B):
            Za = np.asarray(A[l].sum(1)).ravel(); Zb = np.asarray(B[l].sum(1)).ravel()
            M += np.kron((sp.diags(Za) @ A[l]).toarray(), (sp.diags(Zb) @ B[l]).toarray()) / q[l]
        vals.append(lam * (np.max(np.abs(np.linalg.eigvals(M))) if nn else 0))
    vals = np.array(vals)
    return np.median(vals), np.max(vals), np.mean(vals >= 1)

for lam in lams:
    mu = utils.mu_func_gen("geom", lam)
    t = time.perf_counter(); Kd = gram.gram_direct(Ps, vs, ws, mu, "geom", labeled=True); td = time.perf_counter() - t
    acc, se = svc_acc(Kd)
    K0 = np.outer([v@w for v,w in zip(vs,ws)],[v@w for v,w in zip(vs,ws)])
    print(f"   share of k>=1 terms in exact kernel (off-diag median): {np.median(1-K0[~np.eye(len(Ps),dtype=bool)]/Kd[~np.eye(len(Ps),dtype=bool)]):.3f}")
    med, mx, frac_inf = rho_stats(lam, q_freq)
    print(f" lam={lam}: exact  acc {acc:.3f}±{se:.3f}  Gram {td:.1f}s | q~p: lam*rho median {med:.2f}, max {mx:.2f}, inf-var pairs {frac_inf:.0%}")
    off = ~np.eye(len(Ps), dtype=bool)
    for m in ms:
        t = time.perf_counter()
        K = mcrwk.random_walk_kernel_mc_labeled_dataset(Ps, vs, ws, mu, "geom", n_length_samples=m,
                n_label_samples_per_length=1, n_walk_reps=1, q_sampling_kind=q_freq, seed=0, diagonal=DIAG)
        tm = time.perf_counter() - t
        rel = np.mean(np.abs(K[off] - Kd[off]) / Kd[off]); sig = Kd[off]-K0[off]; rel_sig = np.mean(np.abs(K[off]-Kd[off]))/np.mean(np.abs(sig))
        acc, se = svc_acc(K)
        print(f"          MCRWK m={m:<6d} acc {acc:.3f}±{se:.3f}  Gram {tm:.1f}s  mean rel err {rel:.3f}  err/|k>=1 part| {rel_sig:.2f}")
