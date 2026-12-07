"""MD datasets (BZR_MD, COX2_MD, DHFR_MD, ER_MD): complete graphs whose edges carry the interatomic
distance (attribute) and the bond type (label: aromatic, no bond, single, double, triple); vertex
labels are atom types. Does RWK use the geometry, and does WL get it back from discretized distances?

Arc labels are composite (atom(x), bond, atom(y)). Exact RWK per pair on the labeled product graph (op_grams:
Lanczos-Gauss quadrature of the resolvent for every c at once, operator Z -> Mask o sum_t A_t Z B_t^T over the
bond types t; agrees with a full eigh to 1e-14 and with norm_check.labeled_grams to its tolerance 1e-6),
uniform v, w, c in {0.01, ..., 0.9} chosen in the inner CV (and sigma, where it applies):
  RWK bonds          : molecular graph only (no-bond pairs dropped), unweighted, A and P
  RWK complete       : all pairs, unweighted, A
  RWK geometric      : all pairs, weight exp(-(d / sigma)^2), sigma in {1.5, 3}, A (lambda = c / rho_max^2)
  RWK geometric, P   : the same weights, row-normalized P = D^-1 W (the paper's normalization)
WL subtree (h in {1..5} in the inner CV):
  WL bonds           : molecular graph, vertex + bond labels (standard)
  WL complete        : all pairs, vertex + bond labels (no-bond is a label)
  WL distance bins   : all pairs, vertex + (bond, distance bin) labels, bins at 2, 3, 4, 5, 6, 8 A
Protocol of Table 4: unit diagonal, nested CV 5x3, mean over seeds 41-43; C grid of the paper (1e-3..1e2)
and, in a second column, a wide grid 1e-3..1e6 (see k0_check.py: the length-0 term makes RWK need large C).
usage: python md_check.py DATASET
"""
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from exps import common  # noqa: E402
import norm_check as nc  # noqa: E402
import wl_baseline as wl  # noqa: E402

ROOT = REPO / "tu_datasets"
NO_BOND = 1
SIGMAS = (1.5, 3.0)
BINS = np.array([2., 3., 4., 5., 6., 8.])
PAPER_C = list(nc.C_VALUES)                  # 1e-3 .. 1e2, as in the paper
WIDE_C = PAPER_C + [1e3, 1e4, 1e5, 1e6]


def load_md(name):
    graphs, y, task, _ = common.load_tu(name, str(ROOT), edge_labels=True)
    base = ROOT / name / name
    edges = np.loadtxt(f"{base}_A.txt", delimiter=",", dtype=int)
    dist = np.loadtxt(f"{base}_edge_attributes.txt", dtype=float, ndmin=1)
    indicator = np.loadtxt(f"{base}_graph_indicator.txt", dtype=int)
    for (u, v), d in zip(edges, dist):
        graphs[indicator[u - 1] - 1].edges[u, v]["dist"] = float(d)
    node_lab = np.loadtxt(f"{base}_node_labels.txt", dtype=int, ndmin=1)
    return graphs, np.asarray(y), task, node_lab


def arc_mats(graphs, node_lab, bonds_only, weight):
    codes, mats = {}, []
    for g in graphs:
        nodes = list(g.nodes()); idx = {u: i for i, u in enumerate(nodes)}; n = len(nodes)
        entries = {}
        for u, v, d in g.edges(data=True):
            if bonds_only and d["label"] == NO_BOND:
                continue
            w = weight(d["dist"])
            for a, b in ((u, v), (v, u)):
                l = codes.setdefault((node_lab[a - 1], d["label"], node_lab[b - 1]), len(codes))
                entries.setdefault(l, []).append((idx[a], idx[b], w))
        mats.append({l: sp.csr_matrix(([e[2] for e in es], ([e[0] for e in es], [e[1] for e in es])), shape=(n, n))
                     for l, es in entries.items()})
    return mats


def uniform_vecs(graphs):
    vs = [np.full(len(g), 1.0 / len(g)) for g in graphs]
    return {"uniform": (vs, [v.copy() for v in vs])}


def rwk_grams(graphs, mats, normalize):
    """Grams for every c; A: lambda = c / rho_max^2; P: rows divided by the weighted degree."""
    if normalize:
        out = []
        for m in mats:
            n = next(iter(m.values())).shape[0] if m else 0
            deg = np.asarray(sum(m.values(), sp.csr_matrix((n, n))).sum(1)).ravel()
            inv = sp.diags(np.where(deg > 0, 1.0 / np.maximum(deg, 1e-300), 0.0))
            out.append({l: (inv @ M).tocsr() for l, M in m.items()})
        scaled = out
    else:
        rho = max(np.max(np.abs(np.linalg.eigvalsh(sum(m.values()).toarray()))) for m in mats if m)
        scaled = [{l: M / rho for l, M in m.items()} for m in mats]
    grams, _ = nc.labeled_grams(scaled, uniform_vecs(graphs), tol=1e-6)
    return [grams["uniform"][c].astype(np.float64) for c in nc.C_GRID]


def graph_arrays(graphs, node_lab, bonds_only, weight):
    """Per graph: atom labels, bond-type matrix T (-1 = no arc), symmetric weight matrix W."""
    out = []
    for g in graphs:
        nodes = list(g.nodes()); idx = {u: i for i, u in enumerate(nodes)}; n = len(nodes)
        T = np.full((n, n), -1, dtype=int); W = np.zeros((n, n))
        for u, v, d in g.edges(data=True):
            if bonds_only and d["label"] == NO_BOND:
                continue
            i, j = idx[u], idx[v]
            T[i, j] = T[j, i] = d["label"]; W[i, j] = W[j, i] = weight(d["dist"])
        out.append((np.array([node_lab[u - 1] for u in nodes]), T, W))
    return out


def dense_grams(arrs, normalize):
    """Exact geometric RWK with arc labels (atom, bond, atom), uniform v = w, every c of C_GRID at once.

    Length-k walks with k >= 1 live on the product vertices with equal atom labels; there the product
    matrix is symmetric (A) or similar to a symmetric one (P = D^-1 W), so one eigh per pair gives
    s_0 + sum_i a_i b_i lam theta_i / (1 - lam theta_i) for every lam. A: lam = c / rho_max^2; P: lam = c.
    """
    G = len(arrs)
    if normalize:
        degs = [W.sum(1) for _, _, W in arrs]
        lam = np.array(nc.C_GRID)
    else:
        rho = max(np.max(np.abs(np.linalg.eigvalsh(W))) for _, _, W in arrs)
        degs = [np.ones(len(l)) for l, _, _ in arrs]
        lam = np.array(nc.C_GRID) / rho**2
    K = np.zeros((len(lam), G, G))
    for i in range(G):
        la, Ta, Wa = arrs[i]; da = degs[i]
        for j in range(i, G):
            lb, Tb, Wb = arrs[j]; db = degs[j]
            s0 = 1.0 / (len(la) * len(lb))                     # (v^T w)(v'^T w') with v = w = 1/n
            ix, jx = np.nonzero(la[:, None] == lb[None, :])
            val = np.full(len(lam), s0)
            if len(ix):
                M = (Ta[np.ix_(ix, ix)] == Tb[np.ix_(jx, jx)]) * Wa[np.ix_(ix, ix)] * Wb[np.ix_(jx, jx)]
                d = da[ix] * db[jx]
                good = d > 0
                h = np.where(good, 1.0 / np.sqrt(np.where(good, d, 1.0)), 0.0)
                S = h[:, None] * M * h[None, :]
                theta, U = np.linalg.eigh(S)
                base = np.full(len(ix), s0)                     # (v (x) v')_R = (w (x) w')_R = 1 / (n n')
                a = (base * h) @ U                              # v_R^T D^-1/2 U
                b = U.T @ (base / np.where(good, h, 1.0) * good) # U^T D^1/2 w_R
                lt = lam[:, None] * theta[None, :]
                val = val + (lt / (1.0 - lt)) @ (a * b)
            K[:, i, j] = K[:, j, i] = val
    return [K[t] for t in range(len(lam))]


def lanczos_form(S, u, lam, m=40):
    """u^T f(S) u with f(t) = lam t / (1 - lam t) for every lam, by Gauss quadrature on m Lanczos steps."""
    beta0 = float(np.sqrt(u @ u))
    if beta0 == 0.0:
        return np.zeros(len(lam))
    m = min(m, len(u))
    Q = np.empty((m, len(u))); q = u / beta0
    alphas, betas = [], []
    for k in range(m):
        Q[k] = q
        z = S @ q
        alphas.append(float(q @ z))
        z -= Q[:k + 1].T @ (Q[:k + 1] @ z)                 # full reorthogonalization (twice is enough)
        z -= Q[:k + 1].T @ (Q[:k + 1] @ z)
        b = float(np.sqrt(z @ z))
        if k == m - 1 or b <= 1e-13 * max(abs(alphas[0]), 1e-300):
            break
        betas.append(b); q = z / b
    theta, V = np.linalg.eigh(np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1))
    lt = lam[:, None] * theta[None, :]
    return (lt / (1.0 - lt)) @ (beta0**2 * V[0] ** 2)


def lanczos_grams(arrs, normalize, m=24):
    """dense_grams with Lanczos quadrature instead of a full eigh per pair; P uses polarization."""
    G = len(arrs)
    if normalize:
        degs = [W.sum(1) for _, _, W in arrs]
        lam = np.array(nc.C_GRID)
    else:
        rho = max(np.max(np.abs(np.linalg.eigvalsh(W))) for _, _, W in arrs)
        degs = [np.ones(len(l)) for l, _, _ in arrs]
        lam = np.array(nc.C_GRID) / rho**2
    K = np.zeros((len(lam), G, G))
    for i in range(G):
        la, Ta, Wa = arrs[i]; da = degs[i]
        for j in range(i, G):
            lb, Tb, Wb = arrs[j]; db = degs[j]
            s0 = 1.0 / (len(la) * len(lb))
            ix, jx = np.nonzero(la[:, None] == lb[None, :])
            val = np.full(len(lam), s0)
            if len(ix):
                M = (Ta[np.ix_(ix, ix)] == Tb[np.ix_(jx, jx)]) * Wa[np.ix_(ix, ix)] * Wb[np.ix_(jx, jx)]
                if normalize:
                    d = da[ix] * db[jx]; good = d > 0
                    h = np.where(good, 1.0 / np.sqrt(np.where(good, d, 1.0)), 0.0)
                    S = h[:, None] * M * h[None, :]
                    a, b = s0 * h, np.where(good, s0 / np.where(good, h, 1.0), 0.0)
                    val = val + 0.25 * (lanczos_form(S, a + b, lam, m) - lanczos_form(S, a - b, lam, m))
                else:
                    val = val + lanczos_form(M, np.full(len(ix), s0), lam, m)
            K[:, i, j] = K[:, j, i] = val
    return [K[t] for t in range(len(lam))]


def lanczos_op(apply, u, lam, dim, m=24):
    """u^T f(S) u for a symmetric operator S given by apply(Z) on n_a x n_b arrays (acting on a subspace of
    dimension dim, the masked entries); f as in lanczos_form."""
    beta0 = float(np.sqrt(np.sum(u * u)))
    if beta0 == 0.0:
        return np.zeros(len(lam))
    m = min(m, dim)
    Q = np.empty((m, u.size)); q = (u / beta0).ravel()
    alphas, betas = [], []
    for k in range(m):
        Q[k] = q
        z = apply(q.reshape(u.shape)).ravel()
        alphas.append(float(q @ z))
        z -= Q[:k + 1].T @ (Q[:k + 1] @ z)
        z -= Q[:k + 1].T @ (Q[:k + 1] @ z)
        b = float(np.sqrt(z @ z))
        if k == m - 1 or b <= 1e-13 * max(abs(alphas[0]), 1e-300):
            break
        betas.append(b); q = z / b
    theta, V = np.linalg.eigh(np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1))
    lt = lam[:, None] * theta[None, :]
    return (lt / (1.0 - lt)) @ (beta0**2 * V[0] ** 2)


def op_grams(arrs, normalize, m=24):
    """Same kernel as dense_grams without forming the product matrix: one Lanczos step applies
    Z -> Mask o sum_t A_t Z B_t^T over the bond types t (Mask: equal atom labels), A_t = W o [T == t]."""
    G = len(arrs)
    split = [{t: W * (T == t) for t in np.unique(T[T >= 0])} for _, T, W in arrs]
    if normalize:
        degs = [W.sum(1) for _, _, W in arrs]
        lam = np.array(nc.C_GRID)
    else:
        rho = max(np.max(np.abs(np.linalg.eigvalsh(W))) for _, _, W in arrs)
        degs = [np.ones(len(l)) for l, _, _ in arrs]
        lam = np.array(nc.C_GRID) / rho**2
    hs = [np.where(d > 0, 1.0 / np.sqrt(np.where(d > 0, d, 1.0)), 0.0) for d in degs]
    K = np.zeros((len(lam), G, G))
    for i in range(G):
        la = arrs[i][0]; Sa = split[i]
        for j in range(i, G):
            lb = arrs[j][0]; Sb = split[j]
            s0 = 1.0 / (len(la) * len(lb))
            mask = (la[:, None] == lb[None, :]).astype(float)
            common = [t for t in Sa if t in Sb]
            val = np.full(len(lam), s0)
            if mask.any() and common:
                H = mask * np.outer(hs[i], hs[j])
                pairs_t = [(Sa[t], Sb[t].T) for t in common]

                def apply(Z, H=H, pairs_t=pairs_t):
                    Y = H * Z
                    out = pairs_t[0][0] @ Y @ pairs_t[0][1]
                    for At, BtT in pairs_t[1:]:
                        out += At @ Y @ BtT
                    return H * out
                if normalize:
                    good = H > 0
                    a = s0 * H
                    b = np.where(good, s0 / np.where(good, H, 1.0), 0.0)
                    dim = int(mask.sum())
                    val = val + 0.25 * (lanczos_op(apply, a + b, lam, dim, m) - lanczos_op(apply, a - b, lam, dim, m))
                else:
                    val = val + lanczos_op(apply, s0 * mask, lam, int(mask.sum()), m)
            K[:, i, j] = K[:, j, i] = val
    return [K[t] for t in range(len(lam))]


def relabeled(graphs, bonds_only, binned):
    out = []
    for g in graphs:
        h = nx.Graph(); h.add_nodes_from(g.nodes())
        for u, v, d in g.edges(data=True):
            if bonds_only and d["label"] == NO_BOND:
                continue
            lab = (d["label"], int(np.searchsorted(BINS, d["dist"]))) if binned else d["label"]
            h.add_edge(u, v, label=hash(lab) % (2**31))
        out.append(h)
    return out


def main():
    name = sys.argv[1]
    graphs, y, task, node_lab = load_md(name)
    const = max(np.mean(y == c) for c in np.unique(y))
    print(f"== {name}: {len(graphs)} graphs, mean {np.mean([len(g) for g in graphs]):.1f} vertices, "
          f"majority class {const:.3f}", flush=True)
    rows = []

    def report(label, Ks, sec):
        vals = [nc.nested(Ks, y, task, s)[0] for s in nc.SEEDS]
        nc.C_VALUES = WIDE_C
        wide = [nc.nested(Ks, y, task, s)[0] for s in nc.SEEDS]
        nc.C_VALUES = PAPER_C
        rows.append(dict(dataset=name, model=label, mean=float(np.mean(vals)), per_seed=vals,
                         mean_wideC=float(np.mean(wide)), per_seed_wideC=wide, gram_sec=sec))
        print(f"  {label:44s} {np.mean(vals):.3f}  ({', '.join(f'{v:.3f}' for v in vals)})  "
              f"C<=1e6: {np.mean(wide):.3f}  Gram {sec:.1f}s", flush=True)
        json.dump(rows, open(REPO / f"rebuttal/norm_check/md_{name}.json", "w"), indent=1)

    for label, bonds_only, binned in (("WL bonds (vertex + bond labels)", True, False),
                                      ("WL complete (vertex + bond incl. no-bond)", False, False),
                                      ("WL complete, distance bins", False, True)):
        t = time.perf_counter()
        Ks = wl.grams(wl.wl_features(relabeled(graphs, bonds_only, binned), node_lab, True, True, 5))
        report(label, [Ks[h] for h in wl.H_VALUES], time.perf_counter() - t)

    one = lambda d: 1.0
    for label, bonds_only, weight, normalize in (("RWK bonds, A, unweighted", True, one, False),
                                                 ("RWK bonds, P, unweighted", True, one, True),
                                                 ("RWK complete, A, unweighted", False, one, False)):
        t = time.perf_counter()
        K = op_grams(graph_arrays(graphs, node_lab, bonds_only, weight), normalize)
        report(label, K, time.perf_counter() - t)
    for normalize, tag in ((False, "A"), (True, "P")):
        pooled = []
        for sigma in SIGMAS:
            t = time.perf_counter()
            K = op_grams(graph_arrays(graphs, node_lab, False, lambda d, s=sigma: float(np.exp(-(d / s) ** 2))),
                         normalize)
            report(f"RWK geometric sigma={sigma}, {tag}", K, time.perf_counter() - t)
            pooled += K
        report(f"RWK geometric, {tag}, sigma in CV", pooled, 0.0)

if __name__ == "__main__":
    main()
