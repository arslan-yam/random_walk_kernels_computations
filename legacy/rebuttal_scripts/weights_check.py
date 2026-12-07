"""RWK against WL on graphs whose structure is given (mostly) by continuous weights or coordinates.

Datasets (tu_datasets/):
  Letter-low / Letter-med / Letter-high : letter drawings, vertices = stroke end points with 2-D coordinates, no labels
  Fingerprint  : fingerprint regions, 2-D coordinates, no labels (graphs without vertices dropped, classes < 20 dropped)
  Cuneiform    : 3-D wedge points of cuneiform signs, vertex labels (point type x wedge type), edge labels
  ABIDE        : resting-state fMRI, AAL atlas (116 regions), correlation matrix per subject, autism vs. control
Kernels (one row = one family; its kernels and the SVM penalty are chosen in the inner CV):
  size         RBF on (#vertices, #edges)
  WL ...       Weisfeiler-Lehman subtree, h in 1..5 (or 1..3 x a second parameter)
  RWK ...      geometric RWK with A-type weights, lambda = c / rho_max^2, uniform start and stop, computed exactly
               (Gauss-Lanczos, 24 nodes, batched over pairs of graphs of equal sizes):
               K(G, G') = sum_k lambda^k s^T (D_r (W x W') D_r)^k s / (n n')^2,  s = r = vec(sqrt g),
               so the vertex kernel g(x, x') in [0, 1] enters once for every visited pair of vertices (k + 1 times);
               g = 1 (unlabeled; K is then a sum over k of products of walk moments), g = [same label], or
               g = exp(-|x - x'|^2 / 2 s^2) on the coordinates (the "Gaussian vertex kernel" of Borgwardt et al., 2005).
Protocol of Table 4: unit diagonal, nested CV 5 x 3, seeds 41-43, C in 1e-3..1e4.

usage: python -I weights_check.py DATASET [--families substr,substr,...]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import norm_check as nc  # noqa: E402
import wl_baseline as wl  # noqa: E402

ROOT = REPO / "tu_datasets"
OUT = REPO / "rebuttal/norm_check/weights"
nc.C_VALUES = [1e-3, 1e-2, 1e-1, 1., 10., 100., 1e3, 1e4]
C_RWK = (0.1, 0.5, 0.9)
BUDGET = 4e5          # pairs x (a b) entries per Lanczos batch; the Krylov basis takes 24 x BUDGET x 8 bytes


# ----------------------------------------------------------------------------------------------- data
class G:
    def __init__(self, n, X, lab, W):
        self.n, self.X, self.lab, self.W = n, X, lab, W        # W: (T, n, n), one 0/1 matrix per edge type


def read_tu(name, min_class=0):
    d = ROOT / name
    A = np.loadtxt(d / f"{name}_A.txt", delimiter=",", dtype=int, ndmin=2)
    gi = np.loadtxt(d / f"{name}_graph_indicator.txt", dtype=int)
    y = np.loadtxt(d / f"{name}_graph_labels.txt", dtype=int)
    X = np.loadtxt(d / f"{name}_node_attributes.txt", delimiter=",", ndmin=2)
    lab = None
    if (d / f"{name}_node_labels.txt").exists():
        L = np.loadtxt(d / f"{name}_node_labels.txt", delimiter=",", dtype=int, ndmin=2)
        lab = np.unique(L, axis=0, return_inverse=True)[1].ravel()
    if (d / f"{name}_edge_labels.txt").exists():
        E = np.loadtxt(d / f"{name}_edge_labels.txt", delimiter=",", dtype=int, ndmin=2)
        et = np.unique(E, axis=0, return_inverse=True)[1].ravel()
    else:
        et = np.zeros(len(A), int)
    T = et.max() + 1
    sizes = np.bincount(gi, minlength=len(y) + 1)[1:]
    first = np.r_[0, np.cumsum(sizes)[:-1]]
    graphs = [G(n, X[o:o + n], None if lab is None else lab[o:o + n], np.zeros((T, n, n))) for n, o in zip(sizes, first)]
    for (u, v), t in zip(A, et):
        g = gi[u - 1] - 1; o = first[g]
        graphs[g].W[t, u - 1 - o, v - 1 - o] = graphs[g].W[t, v - 1 - o, u - 1 - o] = 1.0
    keep = sizes > 0
    if min_class:
        cls, cnt = np.unique(y[keep], return_counts=True)
        keep &= np.isin(y, cls[cnt >= min_class])
    return [g for g, k in zip(graphs, keep) if k], y[keep], int((sizes == 0).sum())


def read_abide():
    import csv
    d = ROOT / "ABIDE_aal"
    pheno = {r["FILE_ID"]: r for r in csv.DictReader(open(d / "Phenotypic_V1_0b_preprocessed1.csv"))}
    ids = [s.strip() for s in open(d / "selected_file_ids.txt") if s.strip()]
    corrs, y = [], []
    for fid in ids:
        ts = np.loadtxt(d / "rois_aal" / f"{fid}_rois_aal.1D", skiprows=1)
        sd = ts.std(0)
        Z = (ts - ts.mean(0)) / np.where(sd > 0, sd, 1.0)
        Cm = (Z.T @ Z) / len(ts)
        Cm[:, sd == 0] = 0.0; Cm[sd == 0, :] = 0.0
        np.fill_diagonal(Cm, 0.0)
        corrs.append(np.clip(Cm, -1, 1)); y.append(int(pheno[fid]["DX_GROUP"]))
    return np.array(corrs), np.array(y)


# --------------------------------------------------------------------------------------- exact RWK
def lanczos_batch(apply, u, lam, m=24, nb=1):
    """u_b^T (I - lam S_b)^{-1} u_b for a batch of symmetric operators; u: (batch dims (nb of them), ...), apply maps arrays
    of u's shape to the same shape. Gauss quadrature with min(m, dim) nodes (exact when the Krylov space is exhausted)."""
    B = int(np.prod(u.shape[:nb])); U = u.reshape(B, -1); D = U.shape[1]; m = min(m, D)
    beta0 = np.sqrt((U * U).sum(1))
    q = U / np.where(beta0 > 0, beta0, 1.0)[:, None]
    Q = np.zeros((m, B, D)); al = np.zeros((B, m)); be = np.zeros((B, max(m - 1, 0))); scale = np.zeros(B)
    for k in range(m):
        Q[k] = q
        z = apply(q.reshape(u.shape)).reshape(B, D)
        al[:, k] = (q * z).sum(1)
        for _ in range(2):
            z -= np.einsum("kb,kbd->bd", np.einsum("kbd,bd->kb", Q[:k + 1], z), Q[:k + 1])
        if k == m - 1:
            break
        b = np.sqrt((z * z).sum(1))
        scale = np.maximum(scale, np.maximum(np.abs(al[:, k]), b))
        ok = b > 1e-10 * scale
        be[:, k] = np.where(ok, b, 0.0)
        q = np.where(ok[:, None], z / np.where(ok, b, 1.0)[:, None], 0.0)
    Tm = np.zeros((B, m, m)); i = np.arange(m)
    Tm[:, i, i] = al; Tm[:, i[:-1], i[1:]] = be; Tm[:, i[1:], i[:-1]] = be
    th, V = np.linalg.eigh(Tm)
    w = V[:, 0, :] ** 2 * (beta0 ** 2)[:, None]
    return (w[:, None, :] / (1.0 - lam[None, :, None] * th[:, None, :])).sum(-1)      # (B, len(lam))


def rho_max(Ws):
    return max(np.abs(np.linalg.eigvalsh(W.sum(0))).max() for W in Ws)


def rwk_exact(Ws, sqrt_g, cs=C_RWK):
    """Ws: list of (T, n, n); sqrt_g(ia, ib) -> (len(ia), len(ib), a, b) square root of the vertex kernel for index arrays
    ia (graphs of size a) and ib (graphs of size b). Returns one Gram matrix per c."""
    lam = np.asarray(cs) / rho_max(Ws) ** 2
    N = len(Ws); K = np.zeros((len(cs), N, N))
    sizes = np.array([W.shape[1] for W in Ws])
    keys = np.unique(sizes)
    for ai, a in enumerate(keys):
        Ia = np.flatnonzero(sizes == a); Wa_all = np.stack([Ws[i] for i in Ia])
        for b in keys[ai:]:
            Ib = np.flatnonzero(sizes == b); Wb = np.stack([Ws[i] for i in Ib])
            step = max(1, int(BUDGET // (len(Ib) * a * b)))
            for s in range(0, len(Ia), step):
                ia = Ia[s:s + step]; Wa = Wa_all[s:s + step]
                R = sqrt_g(ia, Ib)

                def apply(Z):
                    Y = R * Z
                    return R * sum(Wa[:, t][:, None] @ Y @ Wb[:, t][None] for t in range(Wa.shape[1]))
                v = (lanczos_batch(apply, R, lam, nb=2) / float(a * b) ** 2).reshape(len(ia), len(Ib), len(cs))
                for c in range(len(cs)):
                    K[c][np.ix_(ia, Ib)] = v[..., c]
                    K[c][np.ix_(Ib, ia)] = v[..., c].T
    return list(K)


def moments_gram(Ws, cs=C_RWK, kmax=400):
    """Unlabeled RWK (g = 1): K = sum_k lam^k m_k(G) m_k(G'), m_k = 1^T W^k 1 / n^2."""
    r = rho_max(Ws)
    M = np.zeros((len(Ws), kmax + 1))
    for i, W in enumerate(Ws):
        W = W.sum(0); n = W.shape[0]; x = np.ones(n)
        for k in range(kmax + 1):
            M[i, k] = x.sum() / n ** 2
            x = W @ x / r                          # lam^k = c^k / r^{2k}: one factor 1/r^k per graph
    return [(M * c ** (np.arange(kmax + 1) / 2)) @ (M * c ** (np.arange(kmax + 1) / 2)).T for c in cs]


def stack_by(graphs, attr):
    return lambda idx: np.stack([getattr(graphs[i], attr) for i in idx])


def label_eq(L):
    return lambda ia, ib: (L(ia)[:, None, :, None] == L(ib)[None, :, None, :]).astype(float)


def gauss_vertex(X, s):
    return lambda ia, ib: np.exp(-((X(ia)[:, None, :, None, :] - X(ib)[None, :, None, :, :]) ** 2).sum(-1) / (4 * s * s))


def complete_gauss(graphs, sigma):
    out = []
    for g in graphs:
        W = np.exp(-((g.X[:, None] - g.X[None]) ** 2).sum(-1) / (2 * sigma ** 2)); np.fill_diagonal(W, 0.0)
        out.append(W[None])
    return out


def median_dist(graphs):
    return float(np.median(np.concatenate([np.linalg.norm(g.X[:, None] - g.X[None], axis=-1)[np.triu_indices(g.n, 1)]
                                           for g in graphs if g.n > 1])))


# --------------------------------------------------------------------------------------------- WL etc.
def to_nx(adjs, labels=None, elabels=None):
    """Graphs with global vertex ids 1..N (wl_baseline convention) and the global vertex label array."""
    graphs, labs, off = [], [], 0
    for k, Aj in enumerate(adjs):
        n = Aj.shape[0]; g = nx.Graph(); g.add_nodes_from(range(off + 1, off + n + 1))
        for a, b in np.argwhere(np.triu(Aj, 1) > 0):
            g.add_edge(off + a + 1, off + b + 1, label=int(elabels[k][a, b]) if elabels is not None else 0)
        graphs.append(g); labs.append(labels[k] if labels is not None else np.zeros(n, int)); off += n
    return graphs, np.concatenate(labs)


def wl_grams(adjs, labels=None, elabels=None, hs=(1, 2, 3, 4, 5)):
    gx, lab = to_nx(adjs, labels, elabels)
    Ks = wl.grams(wl.wl_features(gx, lab, labels is not None, elabels is not None, max(hs)))
    return [Ks[h] for h in hs]


def coord_bins(graphs, b):
    allX = np.concatenate([g.X for g in graphs])
    cuts = [np.quantile(allX[:, d], np.linspace(0, 1, b + 1)[1:-1]) for d in range(allX.shape[1])]
    out = []
    for g in graphs:
        code = np.zeros(g.n, int)
        for d in range(g.X.shape[1]):
            code = code * b + np.searchsorted(cuts[d], g.X[:, d])
        out.append(code)
    return out


def dist_bins(graphs, b):
    """Complete graph with edge labels = global quantile bin of the distance."""
    D = [np.linalg.norm(g.X[:, None] - g.X[None], axis=-1) for g in graphs]
    cuts = np.quantile(np.concatenate([d[np.triu_indices(len(d), 1)] for d in D if len(d) > 1]), np.linspace(0, 1, b + 1)[1:-1])
    return [1.0 - np.eye(len(d)) for d in D], [np.searchsorted(cuts, d) for d in D]


def knn_graph(graphs, k):
    out = []
    for g in graphs:
        D = np.linalg.norm(g.X[:, None] - g.X[None], axis=-1); np.fill_diagonal(D, np.inf)
        A = np.zeros((g.n, g.n))
        if g.n > 1:
            nn = np.argsort(D, 1)[:, :min(k, g.n - 1)]
            A[np.repeat(np.arange(g.n), nn.shape[1]), nn.ravel()] = 1.0
        out.append(np.maximum(A, A.T))
    return out


def size_gram(n, m):
    F = np.c_[n, m].astype(float); F = (F - F.mean(0)) / np.where(F.std(0) > 0, F.std(0), 1)
    D2 = ((F[:, None] - F[None]) ** 2).sum(-1)
    return [np.exp(-g * D2) for g in (0.1, 1.0, 10.0)]


# ------------------------------------------------------------------------------------------ families
def families_tu(graphs, coords_only):
    med = median_dist(graphs)
    adj = [g.W.sum(0) for g in graphs]
    Ws = [g.W.sum(0)[None] for g in graphs]
    X = stack_by(graphs, "X")
    fam = {"size": lambda: size_gram([g.n for g in graphs], [a.sum() / 2 for a in adj])}
    if coords_only:
        fam["WL, given graph"] = lambda: wl_grams(adj)
        fam["WL, given graph, coordinate-bin labels (b=2,3,4)"] = lambda: sum(
            (wl_grams(adj, coord_bins(graphs, b), hs=(1, 2, 3)) for b in (2, 3, 4)), [])
        fam["WL, complete graph, distance-bin edge labels (b=2,3,4)"] = lambda: sum(
            (wl_grams(*dist_bins(graphs, b)[:1], None, dist_bins(graphs, b)[1], hs=(1, 2, 3)) for b in (2, 3, 4)), [])
        fam["RWK unlabeled, given graph"] = lambda: moments_gram(Ws)
        fam["RWK unlabeled, complete graph with Gaussian distance weights"] = lambda: sum(
            (moments_gram(complete_gauss(graphs, f * med)) for f in (0.5, 1.0, 2.0)), [])

        def rwk_bins():
            out = []
            for b in (2, 3, 4):
                L = coord_bins(graphs, b)
                out += rwk_exact(Ws, label_eq(lambda idx: np.stack([L[i] for i in idx])))
            return out
        fam["RWK given graph, coordinate-bin labels (b=2,3,4)"] = rwk_bins
        fam["RWK given graph, Gaussian vertex kernel on coordinates"] = lambda: sum(
            (rwk_exact(Ws, gauss_vertex(X, f * med)) for f in (0.25, 0.5, 1.0)), [])
        fam["RWK complete graph (Gaussian distance weights), Gaussian vertex kernel"] = lambda: sum(
            (rwk_exact(complete_gauss(graphs, med), gauss_vertex(X, f * med)) for f in (0.25, 0.5, 1.0)), [])
    else:
        el = [np.argmax(g.W, 0) for g in graphs]
        labs = [g.lab for g in graphs]
        same = label_eq(stack_by(graphs, "lab"))
        fam["WL, vertex labels"] = lambda: wl_grams(adj, labs)
        fam["WL, vertex + edge labels"] = lambda: wl_grams(adj, labs, el)
        fam["WL, complete graph, vertex labels + distance-bin edge labels (b=2,3,4)"] = lambda: sum(
            (wl_grams(dist_bins(graphs, b)[0], labs, dist_bins(graphs, b)[1], hs=(1, 2, 3)) for b in (2, 3, 4)), [])
        fam["WL, kNN graph (k=3,5,8), vertex labels"] = lambda: sum(
            (wl_grams(knn_graph(graphs, k), labs, hs=(1, 2, 3)) for k in (3, 5, 8)), [])
        def knn_bins():
            out = []
            for k in (3, 5, 8):
                A = knn_graph(graphs, k); _, E = dist_bins(graphs, 3)
                out += wl_grams(A, labs, [e * (a > 0) for e, a in zip(E, A)], hs=(1, 2, 3))
            return out
        fam["WL, kNN graph (k=3,5,8), vertex labels + distance-bin edge labels (b=3)"] = knn_bins
        fam["RWK kNN graph (k=3,5,8), unweighted, vertex labels"] = lambda: sum(
            (rwk_exact([A[None] for A in knn_graph(graphs, k)], same) for k in (3, 5, 8)), [])
        fam["RWK kNN graph (k=3,5,8), Gaussian distance weights (sigma=median), vertex labels"] = lambda: sum(
            (rwk_exact([(A * W[0])[None] for A, W in zip(knn_graph(graphs, k), complete_gauss(graphs, med))], same)
             for k in (3, 5, 8)), [])
        fam["RWK given graph, vertex + edge labels"] = lambda: rwk_exact([g.W for g in graphs], same)
        fam["RWK complete graph (Gaussian distance weights), vertex labels"] = lambda: sum(
            (rwk_exact(complete_gauss(graphs, f * med), same) for f in (0.5, 1.0, 2.0)), [])
        fam["RWK complete graph (Gaussian distance weights), vertex labels x Gaussian vertex kernel"] = lambda: sum(
            (rwk_exact(complete_gauss(graphs, med), lambda ia, ib, s=s: same(ia, ib) * gauss_vertex(X, s * med)(ia, ib))
             for s in (0.25, 0.5, 1.0)), [])
    return fam


def families_abide(C, cs=(0.01, 0.1, 0.3, 0.5, 0.7, 0.9)):
    N, n = C.shape[:2]
    iu = np.triu_indices(n, 1)
    Fz = np.arctanh(np.clip(C[:, iu[0], iu[1]], -0.999999, 0.999999))
    fam = {}
    fam["linear kernel on Fisher-z correlations (connectome baseline)"] = lambda: [Fz @ Fz.T, (Fz - Fz.mean(0)) @ (Fz - Fz.mean(0)).T]

    def thresholded(d):
        out = []
        for W in C:
            v = W[iu]; t = np.quantile(v, 1 - d)
            A = np.zeros((n, n)); A[iu] = v > max(t, 0); out.append(A + A.T)
        return out
    fam["WL, thresholded graph (density 10/20/30%)"] = lambda: sum((wl_grams(thresholded(d), hs=(1, 2, 3)) for d in (.1, .2, .3)), [])
    fam["WL, thresholded graph, region labels"] = lambda: sum(
        (wl_grams(thresholded(d), [np.arange(n)] * N, hs=(1, 2, 3)) for d in (.1, .2, .3)), [])
    Wpos = np.clip(C, 0, None)
    fam["RWK unlabeled, complete graph W = max(corr, 0)"] = lambda: moments_gram([W[None] for W in Wpos], cs)

    def aligned(Ws):
        """Region labels align the graphs: the product graph is W o W' on n vertices, K = 1^T (I - lam W o W')^{-1} 1 / n^4."""
        def f():
            lam = np.asarray(cs) / max(np.abs(np.linalg.eigvalsh(W)).max() for W in Ws) ** 2
            K = np.zeros((len(cs), N, N))
            for i in range(N):
                M = Ws[i][None] * Ws[i:]
                v = lanczos_batch(lambda Z: (M @ Z[..., None])[..., 0], np.ones((N - i, n)), lam) / n ** 4
                K[:, i, i:] = v.T; K[:, i:, i] = v.T
            return list(K)
        return f
    fam["RWK complete graph W = max(corr, 0), region labels"] = aligned(Wpos)
    fam["RWK complete graph W = |corr|, region labels"] = aligned(np.abs(C))
    return fam


# ----------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset"); p.add_argument("--families", default="")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.dataset == "ABIDE":
        C, y = read_abide(); fam = families_abide(C)
        print(f"== ABIDE (AAL, 116 regions): {len(y)} subjects, majority {max(np.mean(y == c) for c in np.unique(y)):.3f}", flush=True)
    else:
        graphs, y, empty = read_tu(a.dataset, min_class=20 if a.dataset == "Fingerprint" else 0)
        fam = families_tu(graphs, coords_only=graphs[0].lab is None)
        print(f"== {a.dataset}: {len(y)} graphs ({empty} without vertices dropped), {len(np.unique(y))} classes, "
              f"mean {np.mean([g.n for g in graphs]):.1f} vertices, majority {max(np.mean(y == c) for c in np.unique(y)):.3f}",
              flush=True)
    want = [s for s in a.families.split(",") if s]
    path = OUT / f"{a.dataset}.json"
    rows = json.load(open(path)) if path.exists() else []
    done = {r["model"] for r in rows}
    for name, build in fam.items():
        if (want and not any(w in name for w in want)) or name in done:
            continue
        t = time.perf_counter(); Ks = build(); sec = time.perf_counter() - t
        accs = [nc.nested(Ks, y, "classification", s)[0] for s in nc.SEEDS]
        rows.append(dict(model=name, mean=float(np.mean(accs)), per_seed=[float(x) for x in accs],
                         n_kernels=len(Ks), gram_sec=round(sec, 1)))
        print(f"  {name:90s} {np.mean(accs):.3f}  ({', '.join(f'{x:.3f}' for x in accs)})  {len(Ks)} kernels, "
              f"Gram {sec:.0f}s, total {time.perf_counter() - t:.0f}s", flush=True)
        json.dump(rows, open(path, "w"), indent=1)
        del Ks


if __name__ == "__main__":
    main()
