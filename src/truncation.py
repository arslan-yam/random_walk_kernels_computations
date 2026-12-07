"""Truncated RWK through explicit walk features (Kriege et al. 2014/2019), a deterministic baseline.

K_k0(G, G') = sum_{k <= k0} lambda^k sum_{s in labels^k} phi_s(G) phi_s(G'),
phi_s(G) = v^T W^(s_1) ... W^(s_k) w  (unlabeled: one word per length, phi_k = v^T W^k w).

Only nonzero coordinates are kept: per graph, a frontier of sparse left vectors
v^T W^(s_1)..W^(s_j) is extended label by label (O(arcs out of the support) per
kept word and step, no O(n) term). The number of kept words grows with k0 and the number of labels, which
is exactly the cost the paper attributes to truncation; it is reported as
n_features. The truncation bias is sum_{k > k0}, reported against the exact
kernel by the experiments.
"""

import time

import numpy as np
import scipy.sparse as sp


def _arcs(m, rho):
    """CSR-like arrays of all arcs (src, dst, weight / rho, label) sorted by source vertex."""
    src, dst, val, lab = [], [], [], []
    for l, M in m.items():
        M = sp.coo_matrix(M)
        src.append(M.row); dst.append(M.col); val.append(M.data / rho); lab.append(np.full(M.nnz, l))
    src, dst, val, lab = (np.concatenate(x) if x else np.empty(0) for x in (src, dst, val, lab))
    order = np.argsort(src, kind="stable")
    return src[order].astype(int), dst[order].astype(int), val[order], lab[order]


def features(mats, vs, ws, k0, rho=1.0, max_words=2_000_000):
    """[F_0, ..., F_k0]: sparse (graphs x words of length k) matrices of phi_s(G) with W / rho.

    The frontier keeps every left vector v^T W^(s_1)..W^(s_j) sparse (support indices and
    values). Extending a word gathers the arcs leaving its support in one vectorized step and
    sums them per (label, target), so the cost is O(arcs out of the support) per word, with no
    O(n) term: O(|E| sum_{j < k0} D_j) per graph for D_j words of length j.
    """
    labeled = isinstance(mats[0], dict)
    index = [dict() for _ in range(k0 + 1)]
    rows = [[] for _ in range(k0 + 1)]
    cols = [[] for _ in range(k0 + 1)]
    vals = [[] for _ in range(k0 + 1)]
    for g, (m, v, w) in enumerate(zip(mats, vs, ws)):
        src, dst, val, lab = _arcs(m if labeled else {0: m}, rho)
        n = len(v)
        indptr = np.searchsorted(src, np.arange(n + 1))
        v, w = np.asarray(v, float), np.asarray(w, float)
        nz = np.flatnonzero(v)
        frontier = {(): (nz, v[nz])}
        for k in range(k0 + 1):
            for word, (idx, r) in frontier.items():
                value = float(r @ w[idx])
                if value != 0.0:
                    rows[k].append(g)
                    cols[k].append(index[k].setdefault(word, len(index[k])))
                    vals[k].append(value)
            if k == k0:
                break
            nxt = {}
            for word, (idx, r) in frontier.items():
                cnt = indptr[idx + 1] - indptr[idx]
                total = int(cnt.sum())
                if not total:
                    continue
                # positions indptr[x] .. indptr[x+1]-1 of every support vertex x, without a Python loop
                pos = np.repeat(indptr[idx] - np.cumsum(cnt) + cnt, cnt) + np.arange(total)
                contrib = np.repeat(r, cnt) * val[pos]
                keys, inverse = np.unique(lab[pos] * n + dst[pos], return_inverse=True)
                sums = np.bincount(inverse, weights=contrib)
                labels, targets = keys // n, keys % n
                cut = np.flatnonzero(np.diff(labels)) + 1
                for a, b in zip(np.r_[0, cut], np.r_[cut, len(keys)]):
                    nxt[word + (int(labels[a]),)] = (targets[a:b], sums[a:b])
            if len(nxt) > max_words:
                raise MemoryError(f"more than {max_words} label words of length {k + 1} in one graph")
            frontier = nxt
    G = len(mats)
    return [sp.csr_matrix((vals[k], (rows[k], cols[k])), shape=(G, len(index[k]))) for k in range(k0 + 1)]


def grams(mats, vs, ws, cs, k0, rho=1.0, max_words=2_000_000):
    """{c: truncated Gram} with lambda = c / rho^2, plus timing and feature counts."""
    t0 = time.perf_counter()
    F = features(mats, vs, ws, k0, rho, max_words)
    t_feat = time.perf_counter() - t0
    blocks = [(Fk @ Fk.T).toarray() for Fk in F]
    out = {c: sum(c ** k * B for k, B in enumerate(blocks)) for c in cs}
    return out, {"k0": k0, "n_features": [int(Fk.shape[1]) for Fk in F],
                 "nnz": [int(Fk.nnz) for Fk in F], "feature_sec": t_feat,
                 "sec": time.perf_counter() - t0}
