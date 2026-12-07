"""MCRWK with a continuous vertex kernel through random Fourier features (RFF).

Target (geometric RWK with a vertex kernel g at every visited pair of vertices):
    K(G, G') = sum_k mu_k (v x v')^T  D_0 W_x D_1 W_x ... W_x D_k  (w x w'),
    D_t = diag(g(x, x')),  g(x, x') = exp(-|x - x'|^2 / (2 s^2)) [* 1[lab(x) = lab(x')]].
RFF: g(x, x') = E[phi(x) phi(x')], phi(x) = sqrt(2) cos(omega.x + b), omega ~ N(0, s^-2 I),
b ~ U[0, 2 pi]; discrete vertex labels add phi_l(x) = 1[lab(x) = l] / sqrt(q_l), l ~ q.
With independent (omega_t, b_t, l_t) per step, prod_t g(x_t, x'_t) = E[prod_t phi_t(x_t) phi_t(x'_t)].

Two estimators of the same kernel, sharing the frequencies across graphs:

walk   One random walk per graph and replica, as MCRWK: start x_0 ~ v; at x the
       next vertex is a uniform neighbour slot (query model: O(1), no row
       tables), weight count(x) * W[x, y]; the feature multiplies phi_t(x_t)
       at every step and w(x_K). Lengths K ~ (1 - beta) beta^k with column
       weight mu_K / pi_K. Cost O(K d) per walk, independent of the graph
       size. Two replicas give the unbiased diagonal (as src.mcrwk).
       Since E_{omega,b}[phi(x)^2 phi(x')^2] = 1 + E cos(2 omega.(x - x')) / 2 <= 3/2,
       the second moment is finite if 1.5 lambda^2 rho((Z1 W1) x (Z2 W2)) / q_min < beta
       (unlabeled: drop q_min), see src.variance.
matvec All walks at once given the frequencies: F(G) = v^T D_0 W D_1 ... W D_k w by
       k sparse mat-vecs; lengths are stratified, k = 0..k_max with c^k_max < tol
       and m_k ~ c^(k/2) columns (c = lambda rho_max^2). No walk variance, PSD,
       unbiased on and off the diagonal up to the truncation c^k_max.
       Cost O(m L (n d + |E|)) per graph: for small graphs (Letter, Fingerprint).
"""

import math
import time

import numpy as np
import scipy.sparse as sp

from .mcrwk import Features, length_weights


def _csr(W):
    W = sp.csr_matrix(W, dtype=float)
    W.sum_duplicates()
    W.eliminate_zeros()
    return W


def _frequencies(rng, m, kmax, d, sigma):
    return rng.normal(0.0, 1.0 / sigma, size=(m, kmax + 1, d)), rng.uniform(0.0, 2 * np.pi, size=(m, kmax + 1))


def _labels(rng, m, kmax, q):
    if q is None:
        return None, None
    ids = rng.choice(len(q), size=(m, kmax + 1), p=q)
    return ids, -0.5 * np.log(q)[ids]          # per-step log factor 1/sqrt(q_l)


def _walk_features(W, X, vlab, v, w, K, Om, B, L, logq, rng):
    """One replica for one graph; columns are sorted by decreasing length K."""
    m = len(K)
    n = len(v)
    x = rng.choice(n, size=m, p=v) if not np.allclose(v, v[0]) else rng.integers(n, size=m)
    val = np.ones(m)
    counts = np.diff(W.indptr)
    for t in range(int(K[0]) + 1 if m else 0):
        act = int(np.searchsorted(-K, -t, side="right"))     # columns with K >= t (a prefix)
        if act == 0:
            break
        xa = x[:act]
        phase = np.einsum("jd,jd->j", X[xa], Om[:act, t]) + B[:act, t]
        val[:act] *= np.sqrt(2.0) * np.cos(phase)
        if L is not None:
            val[:act] *= (vlab[xa] == L[:act, t]) * np.exp(logq[:act, t])
        # transition for columns with K > t
        mov = int(np.searchsorted(-K, -(t + 1), side="right"))
        if mov == 0:
            break
        xm = x[:mov]
        c = counts[xm]
        dead = c == 0
        slot = W.indptr[xm] + np.floor(rng.random(mov) * np.maximum(c, 1)).astype(int)
        slot = np.where(dead, 0, slot)
        y = W.indices[slot] if W.nnz else xm
        val[:mov] *= np.where(dead, 0.0, c * (W.data[slot] if W.nnz else 0.0))
        x[:mov] = np.where(dead, xm, y)
    return val * w[x]


def walk_features(Ws, Xs, vs, ws, lam, sigma, m, beta, seed=0, vlabs=None, q=None, kind="geom"):
    """Features(F, scale, unbiased diagonal) of the walk estimator; scale * F F^T is the biased Gram.

    Ws: per-graph nonnegative matrices (A, possibly weighted); Xs: (n, d) attributes;
    vlabs, q: optional vertex labels (ints indexing q) and their proposal.
    """
    if not 0 < beta < 1:
        raise ValueError("beta must be in (0, 1)")
    mu = (lambda k: lam ** k / math.factorial(k)) if kind == "exp" else (lambda k: lam ** k)
    rng = np.random.default_rng(seed)
    K = np.sort(rng.geometric(1 - beta, size=m) - 1)[::-1]
    d = Xs[0].shape[1]
    Om, B = _frequencies(rng, m, int(K[0]), d, sigma)
    L, logq = _labels(rng, m, int(K[0]), q)
    col = np.sqrt(length_weights(kind, mu, K, beta))
    streams = np.random.SeedSequence([seed, 1]).spawn(2 * len(Ws))
    F = np.empty((len(Ws), m))
    diag = np.empty(len(Ws))
    by_length = np.zeros((len(Ws), int(K[0]) + 1))
    for i, (W, X, v, w) in enumerate(zip(Ws, Xs, vs, ws)):
        W = _csr(W)
        lab = None if vlabs is None else np.asarray(vlabs[i])
        a = _walk_features(W, X, lab, v, w, K, Om, B, L, logq, np.random.default_rng(streams[2 * i])) * col
        b = _walk_features(W, X, lab, v, w, K, Om, B, L, logq, np.random.default_rng(streams[2 * i + 1])) * col
        F[i] = 0.5 * (a + b)
        diag[i] = np.mean(a * b)
        by_length[i] = np.bincount(K, weights=a * b, minlength=by_length.shape[1])
    if not np.isfinite(F).all():
        raise FloatingPointError("non-finite RFF walk features; increase beta")
    # lengths and per-length cross products let src.mcrwk.reweight give every smaller lambda from the same walks
    return Features(F, 1.0 / m, diag, K, by_length)


def stratified_lengths(c, m, tol=1e-4):
    kmax = max(0, int(np.ceil(np.log(tol) / np.log(c))))
    p = c ** (np.arange(kmax + 1) / 2)
    return np.maximum(1, np.round(p / p.sum() * m)).astype(int)


def matvec_features(Ws, Xs, vs, ws, lam, sigma, m, c, seed=0, vlabs=None, q=None, tol=1e-4, block=512):
    """Explicit features F (graphs x columns) with Gram F F^T (PSD, unbiased up to c^k_max)."""
    rng = np.random.default_rng(seed)
    sizes = np.array([len(v) for v in vs])
    seg = np.repeat(np.arange(len(Ws)), sizes)
    Wbd = sp.block_diag([_csr(W) for W in Ws], format="csr")
    Xcat = np.concatenate(Xs)
    lab = None if vlabs is None else np.concatenate(vlabs)
    S = sp.csr_matrix((np.concatenate(vs), (seg, np.arange(len(seg)))), shape=(len(Ws), len(seg)))
    wcat = np.concatenate(ws)
    cols = []
    for k, mk in enumerate(stratified_lengths(c, m, tol)):
        for j0 in range(0, mk, block):
            b = min(block, mk - j0)
            Om, B = _frequencies(rng, b, k, Xcat.shape[1], sigma)
            L, logq = _labels(rng, b, k, q)
            Z = np.repeat(wcat[:, None], b, axis=1)
            for t in range(k, -1, -1):
                Z *= np.sqrt(2.0) * np.cos(Xcat @ Om[:, t].T + B[:, t])
                if L is not None:
                    Z *= (lab[:, None] == L[None, :, t]) * np.exp(logq[None, :, t])
                if t > 0:
                    Z = Wbd @ Z
            cols.append(np.asarray(S @ Z) * np.sqrt(lam ** k / mk))
    return np.hstack(cols)


def timed(fun, *args, **kwargs):
    t0 = time.perf_counter()
    out = fun(*args, **kwargs)
    return out, time.perf_counter() - t0
