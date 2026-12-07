"""Finite-variance check of MCRWK and the choice of the length proposal beta.

One MCRWK feature of graph G given its label sequence L = (l_1..l_K) is
    F(G) = prod_t mass_{l_t}(x_{t-1}) / sqrt(q_{l_t}) * w(x_K),
so the second moment of the pair product F(G1) F(G2) is
    sum_k a_k (v1 x v2)^T M_q^k (w1^2 x w2^2),
    M_q = sum_l (Z1^l W1^l) x (Z2^l W2^l) / q_l,    Z^l = diag(row sums of W^l),
with a_k = C mu_k for lengths drawn from mu / C and a_k = mu_k^2 / pi_k for the
geometric proposal pi_k = (1 - beta) beta^k. For the geometric kernel the
variance is finite iff lambda rho(M_q) < 1, respectively lambda^2 rho(M_q) < beta.
Unlabeled inputs: M = (Z1 W1) x (Z2 W2), rho(M) = rho(Z1 W1) rho(Z2 W2).

With P = D^-1 A the row masses are <= 1, so rho(M) <= 1 unlabeled. With the
unnormalized A the walk weight is the product of degrees and rho(M) ~ d^2 rho^2,
so the mu / C lengths typically have infinite variance; beta fixes that.

Choosing beta needs rho(M_q) for some pairs: a one-time, per-dataset
calibration (power iteration on the n1 x n2 pair operator), not part of the
per-pair cost of the estimator; choose_beta reports its own time.
"""

import time

import numpy as np
import scipy.sparse as sp

from .utils import power_radius, spectral_radius


def _mass_weighted(M):
    M = sp.csr_matrix(M, dtype=float)
    return sp.diags(np.asarray(M.sum(axis=1)).ravel()) @ M


def mass_radius(M):
    """rho(Z W), Z = diag(row sums): for symmetric W through the similar D^1/2 W D^1/2."""
    M = sp.csr_matrix(M, dtype=float)
    if M.nnz and abs(M - M.T).max() <= 1e-12 * abs(M).max():
        r = np.sqrt(np.asarray(M.sum(axis=1)).ravel())
        return spectral_radius(sp.diags(r) @ M @ sp.diags(r))
    return spectral_radius(_mass_weighted(M))


def pair_radius(X, Y, q=None, tol=1e-6, max_iter=3000):
    """rho(M_q) of one pair: product of per-graph radii unlabeled, ARPACK on the n1 n2 operator labeled."""
    if not isinstance(X, dict):
        return mass_radius(X) * mass_radius(Y)
    common = sorted(set(X) & set(Y))
    if not common:
        return 0.0
    left = [(_mass_weighted(X[l]), _mass_weighted(Y[l]).T.tocsr(), 1.0 / q[l]) for l in common]
    n1, n2 = X[common[0]].shape[0], Y[common[0]].shape[0]

    def apply(x):
        Z = x.reshape(n1, n2)
        out = np.zeros_like(Z)
        for A, Bt, s in left:
            out += s * (A @ Z @ Bt)   # (A x B) vec(Z) = vec(A Z B^T), row-major
        return out.ravel()
    from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs
    try:
        op = LinearOperator((n1 * n2, n1 * n2), matvec=apply, dtype=float)
        values = eigs(op, k=1, which="LM", ncv=min(n1 * n2 - 1, 12), tol=tol, maxiter=max_iter,
                      return_eigenvectors=False, v0=np.ones(n1 * n2))
        return float(np.abs(values).max())
    except (ArpackNoConvergence, ValueError, TypeError):
        return power_radius(apply, n1 * n2, tol, max_iter)


def _perron(M, iters=2000, tol=1e-10):
    """Positive Perron-type vector of a nonnegative matrix by power iteration on I + M."""
    x = np.full(M.shape[0], 1.0 / np.sqrt(M.shape[0]))
    for _ in range(iters):
        y = x + M @ x
        y /= np.linalg.norm(y)
        if np.abs(y - x).max() <= tol:
            break
        x = y
    return y


def product_bound(X, Y, q, block=2048):
    """Collatz-Wielandt upper bound of rho(M_q) with the test vector h1 x h2 (Perron vectors of Z W).

    (M_q (h1 x h2))_{ij} / (h1_i h2_j) = sum_l a_l(i) b_l(j) / q_l with a_l = (Z1^l W1^l h1) / h1,
    so the bound is a max over an n1 x n2 table built by one (n1 x L)(L x n2) product per block:
    O(L (|E1| + |E2|) + n1 n2 L) time, no power iteration on the pair operator.
    """
    common = sorted(set(X) & set(Y))
    if not common:
        return 0.0
    def ratios(Z):
        total = _mass_weighted(sum(Z.values(), sp.csr_matrix(next(iter(Z.values())).shape)))
        h = _perron(total)
        h = np.maximum(h, 1e-300)
        return np.stack([(_mass_weighted(Z[l]) @ h) / h for l in common], axis=1)
    a = ratios(X) / np.array([q[l] for l in common])
    b = ratios(Y)
    best = 0.0
    for i in range(0, len(a), block):
        best = max(best, float((a[i:i + block] @ b.T).max()))
    return best


def choose_beta(mats, lam, q=None, n_pairs=150, safety=1.15, bounds=(0.3, 0.95), seed=0, max_nodes=400,
                mode="auto", step_factor=1.0):
    """beta = clip(safety * step_factor * max lambda^2 rho(M_q), bounds).

    Unlabeled: exact over all pairs (product of per-graph radii rho(Z W)).
    Labeled, mode "sampled": n_pairs random pairs among graphs with at most
    max_nodes vertices (power iteration on the pair operator). Mode "bound":
    Collatz-Wielandt bound with Perron test vectors (product_bound), for all pairs
    of the largest graphs (one-graph pools pair the graph with itself); "auto" uses
    it when fewer than two graphs are small enough.
    step_factor multiplies rho (1.5 for RFF vertex kernels, see src.mcrwk_rff).
    Returns beta, the worst lambda^2 rho, the share of (sampled) pairs with
    finite variance for this beta and for mu / C lengths, and the time.
    """
    t0 = time.perf_counter()
    labeled = isinstance(mats[0], dict)
    if labeled and q is None:
        raise ValueError("labeled inputs need the label proposal q")
    if labeled:
        sizes = np.array([next(iter(M.values())).shape[0] if M else 0 for M in mats])
        pool = np.flatnonzero((sizes > 0) & (sizes <= max_nodes))
        if len(pool) < 2 and len(mats) <= 4:
            pool = np.flatnonzero(sizes > 0)       # a few large graphs (exps/scaling): exact radii by ARPACK
        if mode == "auto":
            mode = "sampled" if len(pool) >= 2 else "bound"
    else:
        mode = "exact"
    if mode == "exact":
        radii = np.array([mass_radius(M) for M in mats])
        values = step_factor * lam**2 * np.outer(radii, radii)[np.triu_indices(len(radii))]
    elif mode == "bound":
        big = np.argsort(sizes)[::-1][:min(len(mats), 4)]
        pairs = [(i, j) for k, i in enumerate(big) for j in big[k:]]
        values = step_factor * lam**2 * np.array([product_bound(mats[i], mats[j], q) for i, j in pairs])
    elif mode == "sampled":
        rng = np.random.default_rng(seed)
        if len(pool) * (len(pool) - 1) // 2 <= n_pairs:
            pairs = [(i, j) for k, i in enumerate(pool) for j in pool[k + 1:]]
        else:
            pairs = set()
            while len(pairs) < n_pairs:
                i, j = sorted(rng.choice(pool, 2, replace=False))
                pairs.add((int(i), int(j)))
            pairs = sorted(pairs)
        values = step_factor * lam**2 * np.array([pair_radius(mats[i], mats[j], q) for i, j in pairs])
    else:
        raise ValueError("mode must be auto, sampled or bound")
    worst = float(values.max())
    beta = float(np.clip(safety * worst, *bounds))
    return {"beta": beta, "mode": mode, "max_lam2_rho": worst, "finite_share": float(np.mean(values < beta)),
            "finite_share_mu_lengths": float(np.mean(values / lam < 1)) if lam > 0 else 1.0,
            "calibration_sec": time.perf_counter() - t0}
