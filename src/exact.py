"""Exact RWK Gram matrices for many lambda at once (references for the experiments).

The geometric kernel is k = sum_k lambda^k s_k with walk moments
s_k(G, G') = (v x v')^T W_x^k (w x w'). The moments do not depend on lambda,
so one pass over k gives the Gram for every lambda: with lambda = c / rho^2 and
every matrix divided by rho (rho = rho_max of the dataset for A, 1 for P) the
k-th term is c^k s~_k. Times reported for this method are therefore shared by
all c values; compare them with the same set of c for the other methods.

unlabeled_grams : s_k = a_k(G) a_k(G'), a_k = v^T W^k w, O(k_max |E|) per graph.
labeled_grams   : all pairs through the block-diagonal matrices BD_l of the whole
                  dataset, Z <- sum_l BD_l Z BD_l^T on (graphs >= g0) x (chunk)
                  blocks; chunks can be dealt to cluster jobs (part, parts) and
                  merged afterwards (every pair is filled by exactly one part).
vertex_kernel_grams : continuous vertex kernels g(x, x') (Gaussian on
                  coordinates), Gauss-Lanczos quadrature on dense product graphs
                  of equal-size batches; for small graphs (Letter, Fingerprint).
"""

import time

import numpy as np
import scipy.sparse as sp


def _scaled(mats, rho):
    if isinstance(mats[0], dict):
        return [{l: M / rho for l, M in m.items()} for m in mats]
    return [{0: M / rho} for M in mats]


def unlabeled_grams(mats, vs, ws, cs, rho=1.0, tol=1e-12, max_iter=5000):
    """{c: Gram} for unlabeled inputs; lambda = c / rho^2."""
    t0 = time.perf_counter()
    feats = []
    cmax = max(cs)
    for M, v, w in zip(mats, vs, ws):
        M = sp.csr_matrix(M) / rho
        z, a = np.asarray(w, float).copy(), []
        for k in range(max_iter):
            a.append(float(v @ z))
            if cmax ** (k / 2) * np.abs(z).sum() * np.abs(v).max() <= tol * max(abs(a[0]), 1e-300) or not z.any():
                break
            z = M @ z
        feats.append(a)
    K = max(len(a) for a in feats)
    F = np.zeros((len(feats), K))
    for i, a in enumerate(feats):
        F[i, :len(a)] = a
    out = {c: (F * c ** np.arange(K)) @ F.T for c in cs}
    return out, {"iterations": K, "sec": time.perf_counter() - t0}


def chunks(sizes, chunk_nodes):
    bounds, start = [], 0
    off = np.r_[0, np.cumsum(sizes)]
    while start < len(sizes):
        end = start + 1
        while end < len(sizes) and off[end + 1] - off[start] <= chunk_nodes:
            end += 1
        bounds.append((start, end))
        start = end
    return bounds


def labeled_grams(mats, vs, ws, cs, rho=1.0, part=0, parts=1, tol=1e-8, max_iter=2000, chunk_nodes=400):
    """{c: Gram} for labeled inputs ({label: W^(l)} per graph); only this part's chunks are filled."""
    t0 = time.perf_counter()
    mats = _scaled(mats, rho)
    G = len(mats)
    sizes = np.array([len(v) for v in vs])
    off = np.r_[0, np.cumsum(sizes)]
    labels = sorted(set().union(*[m.keys() for m in mats]))
    BD = {l: sp.block_diag([m.get(l, sp.csr_matrix((n, n))) for m, n in zip(mats, sizes)], format="csr")
          for l in labels}
    gid = np.repeat(np.arange(G), sizes)
    N = off[-1]
    S = sp.csr_matrix((np.concatenate(vs), (gid, np.arange(N))), shape=(G, N))
    wcat = np.concatenate(ws)
    out = {c: np.zeros((G, G)) for c in cs}
    cmax = max(cs)
    iters = 0
    for g0, g1 in chunks(sizes, chunk_nodes)[part::parts]:
        r0, r1 = off[g0], off[g1]
        # Per label only its nonzero rows: Znew[R] += BD_l[R, :] Z BD_l(chunk)^T, no dense temporaries
        # of the full height (datasets such as D&D have ~1000 composite labels).
        terms = []
        for l in labels:
            Bt = BD[l][r0:, r0:].tocsr()
            Bc = BD[l][r0:r1, r0:r1].T.tocsr()
            if Bt.nnz == 0 or Bc.nnz == 0:
                continue
            R = np.flatnonzero(np.diff(Bt.indptr))
            terms.append((R, Bt[R], Bc))
        St, Sc = S[g0:, r0:], S[g0:g1, r0:r1]
        Z = np.outer(wcat[r0:], wcat[r0:r1])        # Z[b, a] = (W_x^k (w x w'))_{a b}
        acc = {c: np.zeros((G - g0, g1 - g0)) for c in cs}
        for k in range(max_iter):
            s_k = np.asarray((St @ Z) @ Sc.T)
            for c in cs:
                acc[c] += c ** k * s_k
            ref = np.maximum(np.abs(acc[cmax]), 1e-300)
            if np.max(cmax ** k * np.abs(s_k) / ref) <= tol or not np.any(Z):
                break
            Znew = np.zeros_like(Z)
            for R, Bt, Bc in terms:
                Znew[R] += (Bt @ Z) @ Bc       # |R| x chunk: cost nnz(Bt) chunk + |R| nnz(Bc)
            Z = Znew
        else:
            raise RuntimeError("labeled exact Gram did not converge; increase max_iter")
        iters = max(iters, k + 1)
        for c in cs:
            out[c][g0:, g0:g1] = acc[c]
            out[c][g0:g1, g0:] = acc[c].T
    return out, {"iterations": iters, "sec": time.perf_counter() - t0, "part": part, "parts": parts}


def grams(mats, vs, ws, cs, rho=1.0, **kwargs):
    if isinstance(mats[0], dict):
        return labeled_grams(mats, vs, ws, cs, rho, **kwargs)
    kwargs = {k: v for k, v in kwargs.items() if k in ("tol", "max_iter")}
    return unlabeled_grams(mats, vs, ws, cs, rho, **kwargs)


# ----------------------------------------------------------------------
#  Continuous vertex kernels (Gauss-Lanczos on dense product graphs)
# ----------------------------------------------------------------------
def lanczos_batch(apply, u, lam, m=24, nb=1):
    """u_b^T (I - lam S_b)^{-1} u_b for a batch of symmetric operators (Gauss quadrature, min(m, dim) nodes)."""
    B = int(np.prod(u.shape[:nb]))
    U = u.reshape(B, -1)
    D = U.shape[1]
    m = min(m, D)
    beta0 = np.sqrt((U * U).sum(1))
    q = U / np.where(beta0 > 0, beta0, 1.0)[:, None]
    Q = np.zeros((m, B, D))
    al, be, scale = np.zeros((B, m)), np.zeros((B, max(m - 1, 0))), np.zeros(B)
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
    T = np.zeros((B, m, m))
    i = np.arange(m)
    T[:, i, i] = al
    T[:, i[:-1], i[1:]] = be
    T[:, i[1:], i[:-1]] = be
    th, V = np.linalg.eigh(T)
    w = V[:, 0, :] ** 2 * (beta0 ** 2)[:, None]
    return (w[:, None, :] / (1.0 - np.asarray(lam)[None, :, None] * th[:, None, :])).sum(-1)


def dense_adjacency(mats):
    """(T, n, n) dense stacks from W or {label: W^(l)} (one slice per label present)."""
    out = []
    for m in mats:
        m = m if isinstance(m, dict) else {0: m}
        out.append(np.stack([sp.csr_matrix(M).toarray() for M in m.values()]) if m else None)
    return out


def vertex_kernel_grams(Ws, sqrt_g, lams, budget=4e5):
    """Gram per lambda of K(G,G') = sum_k lam^k sum over walk pairs prod_t W W' g(x_t, x'_t) / (n n')^2.

    Ws: list of (T, n, n) arrays (T edge types must match across graphs, i.e.
    labeled walks follow equal edge types); sqrt_g(ia, ib) -> (len(ia), len(ib), a, b)
    square root of the vertex kernel for index arrays of graphs of sizes a and b.
    Uniform v = w = 1/n. Exact up to the quadrature (exact once the Krylov space is exhausted).
    """
    lams = np.asarray(lams, float)
    N = len(Ws)
    K = np.zeros((len(lams), N, N))
    sizes = np.array([W.shape[1] for W in Ws])
    keys = np.unique(sizes)
    for ai, a in enumerate(keys):
        Ia = np.flatnonzero(sizes == a)
        Wa_all = np.stack([Ws[i] for i in Ia])
        for b in keys[ai:]:
            Ib = np.flatnonzero(sizes == b)
            Wb = np.stack([Ws[i] for i in Ib])
            step = max(1, int(budget // (len(Ib) * a * b)))
            for s in range(0, len(Ia), step):
                ia = Ia[s:s + step]
                Wa = Wa_all[s:s + step]
                R = sqrt_g(ia, Ib)

                def apply(Z, R=R, Wa=Wa):
                    Y = R * Z
                    return R * sum(Wa[:, t][:, None] @ Y @ Wb[:, t][None] for t in range(Wa.shape[1]))
                v = (lanczos_batch(apply, R, lams, nb=2) / float(a * b) ** 2).reshape(len(ia), len(Ib), len(lams))
                for c in range(len(lams)):
                    K[c][np.ix_(ia, Ib)] = v[..., c]
                    K[c][np.ix_(Ib, ia)] = v[..., c].T
    return list(K)


def gaussian_sqrt(Xs, sigma, labels=None):
    """sqrt of g(x, x') = exp(-|x - x'|^2 / (2 sigma^2)) [times 1[lab = lab'] if labels are given]."""
    def f(ia, ib):
        Xa = np.stack([Xs[i] for i in ia])
        Xb = np.stack([Xs[i] for i in ib])
        out = np.exp(-((Xa[:, None, :, None, :] - Xb[None, :, None, :, :]) ** 2).sum(-1) / (4 * sigma * sigma))
        if labels is not None:
            La = np.stack([labels[i] for i in ia])
            Lb = np.stack([labels[i] for i in ib])
            out = out * (La[:, None, :, None] == Lb[None, :, None, :])
        return out
    return f
