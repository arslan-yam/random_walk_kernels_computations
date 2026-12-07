"""MCRWK with a continuous vertex kernel through random Fourier features (Letter, Fingerprint).

Exact kernel (weights_check.py, family "RWK given graph, Gaussian vertex kernel on coordinates"):
    K(G, G') = sum_k lam^k / (n n')^2 * sum over pairs of k-walks  prod_{t=0..k} W W' g(x_t, x'_t),
    g(x, x') = exp(-|x - x'|^2 / (2 s^2)),  lam = c / rho_max^2,  uniform v = w.
Random features: g(x, x') = E_w[phi_w(x) phi_w(x')], phi_w(x) = sqrt(2) cos(w.x + b), w ~ N(0, s^-2 I), b ~ U[0, 2 pi].
With independent (w_0, ..., w_k) per walk step,  prod_t g(x_t, x'_t) = E[prod_t phi_{w_t}(x_t) phi_{w_t}(x'_t)],  so
    f(G) = lam^{k/2} / n^2 * 1^T D_0 W D_1 W ... W D_k 1,   D_t = diag(phi_{w_t}(x_i)),
is a feature with E[f(G) f(G')] = (length-k term of K). Discrete labels are the special case phi_l(x) = 1[x=l]/sqrt(q_l)
(the label sampling of MCRWK). Lengths are stratified rather than sampled: k = 0..k_max with c^{k_max} < 1e-4 and
m_k ~ c^{k/2} features of length k (sum m_k = m); the truncation bias is below 1e-4 of the k=0 term.
All features are exact walk sums given the frequencies (sparse mat-vecs on the block-diagonal adjacency), so
K_mc = F F^T is unbiased off and on the diagonal (up to truncation) and PSD.

Kernels: c in {0.1, 0.5, 0.9} x s in {0.25, 0.5, 1} x median distance, as for the exact family (9 kernels, chosen in
the inner CV). Accuracy: protocol of Table 4 (unit diagonal, nested CV 5x3, C up to 1e4, seeds 41-43; MC seed = CV seed).

usage: python -I mc_rff.py DATASET m[,m...]        (DATASET = Letter-med, Fingerprint, ...)
       python -I mc_rff.py --check                  (unbiasedness test against the exact kernel on small graphs)
"""
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import weights_check as w  # noqa: E402
import norm_check as nc  # noqa: E402

nc.C_VALUES = w.nc.C_VALUES
CS = w.C_RWK
SF = (0.25, 0.5, 1.0)
OUT = w.OUT


def unit(K):
    d = np.sqrt(np.clip(np.diag(K), 1e-300, None))
    return K / np.outer(d, d)


def lengths(c, m, tol=1e-4):
    kmax = int(np.ceil(np.log(tol) / np.log(c)))
    p = c ** (np.arange(kmax + 1) / 2)
    mk = np.maximum(1, np.round(p / p.sum() * m)).astype(int)
    return mk


def rff_gram(graphs, c, s, m, rho, seed, block=512):
    """K_mc for one (c, s): sum over lengths k of F_k F_k^T, F_k with m_k columns."""
    rng = np.random.default_rng(seed)
    sizes = np.array([g.n for g in graphs]); N = len(graphs)
    X = np.concatenate([g.X for g in graphs]); d = X.shape[1]
    Wbd = sp.block_diag([sp.csr_matrix(g.W.sum(0)) for g in graphs], format="csr")
    seg = np.repeat(np.arange(N), sizes)
    S = sp.csr_matrix((1.0 / sizes[seg] ** 2, (seg, np.arange(len(seg)))), shape=(N, len(seg)))  # 1/n^2 * sum over G
    lam = c / rho ** 2
    K = np.zeros((N, N))
    for k, mk in enumerate(lengths(c, m)):
        for j0 in range(0, mk, block):
            b = min(block, mk - j0)
            Z = np.ones((len(seg), b))
            for t in range(k + 1):
                Om = rng.normal(0.0, 1.0 / s, size=(d, b)); B = rng.uniform(0, 2 * np.pi, size=b)
                Z *= np.sqrt(2.0) * np.cos(X @ Om + B)
                if t < k:
                    Z = Wbd @ Z
            F = (S @ Z) * np.sqrt(lam ** k / mk)
            K += F @ F.T
    return K


def check():
    """Mean of K_mc over many seeds vs. the exact Lanczos kernel on 12 small Letter-med graphs."""
    graphs, y, _ = w.read_tu("Letter-med")
    idx = np.random.default_rng(0).choice(len(graphs), 12, replace=False)
    gs = [graphs[i] for i in idx]
    Ws = [g.W.sum(0)[None] for g in gs]
    med = w.median_dist(graphs); rho = w.rho_max([g.W for g in graphs])
    for c in (0.5, 0.9):
        s = 0.5 * med
        Kex = rwk_exact_rho(Ws, w.gauss_vertex(w.stack_by(gs, "X"), s), c, rho)
        Km = np.mean([rff_gram(gs, c, s, 20000, rho, seed) for seed in range(20)], 0)
        rel = np.abs(Km - Kex) / Kex
        print(f"c={c}: exact K[0,1..3] {Kex[0, 1:4]}, MC mean {Km[0, 1:4]}; max rel. dev. {rel.max():.3%}, "
              f"median {np.median(rel):.3%}", flush=True)


def rwk_exact_rho(Ws, sqrt_g, c, rho):
    """weights_check.rwk_exact with a fixed rho_max (that of the whole dataset)."""
    old = w.rho_max
    w.rho_max = lambda _: rho
    try:
        return w.rwk_exact(Ws, sqrt_g, (c,))[0]
    finally:
        w.rho_max = old


def main():
    if sys.argv[1] == "--check":
        return check()
    name = sys.argv[1]; ms = [int(x) for x in sys.argv[2].split(",")]
    graphs, y, empty = w.read_tu(name, min_class=20 if name == "Fingerprint" else 0)
    Ws = [g.W.sum(0)[None] for g in graphs]
    X = w.stack_by(graphs, "X")
    med = w.median_dist(graphs); rho = w.rho_max(Ws)
    print(f"== {name}: {len(y)} graphs, {len(np.unique(y))} classes, mean {np.mean([g.n for g in graphs]):.1f} vertices, "
          f"majority {max(np.mean(y == c) for c in np.unique(y)):.3f}; median distance {med:.3g}, rho_max {rho:.3g}",
          flush=True)
    t = time.perf_counter()
    Kex = sum((w.rwk_exact(Ws, w.gauss_vertex(X, f * med)) for f in SF), [])     # order: s outer, c inner
    t_ex = time.perf_counter() - t
    acc = [nc.nested(Kex, y, "classification", s)[0] for s in nc.SEEDS]
    print(f"  exact RWK, Gaussian vertex kernel (9 kernels)      accuracy {np.mean(acc):.3f} "
          f"({', '.join(f'{a:.3f}' for a in acc)})  Gram {t_ex:.0f}s", flush=True)
    E = [unit(K) for K in Kex]; spread = [np.linalg.norm(e - e.mean()) for e in E]
    for m in ms:
        accs, secs, errs = [], [], []
        for seed in nc.SEEDS:
            t = time.perf_counter()
            Kmc = [rff_gram(graphs, c, f * med, m, rho, seed * 1000 + 10 * i + j)
                   for i, f in enumerate(SF) for j, c in enumerate(CS)]
            secs.append(time.perf_counter() - t)
            accs.append(nc.nested(Kmc, y, "classification", seed)[0])
            errs.append(np.mean([np.linalg.norm(unit(K) - e) / sp_ for K, e, sp_ in zip(Kmc, E, spread)]))
        print(f"  MCRWK-RFF m={m:<7d} (9 kernels)                     accuracy {np.mean(accs):.3f} "
              f"({', '.join(f'{a:.3f}' for a in accs)})  Gram {np.mean(secs):.0f}s  "
              f"unit-diag error / spread of exact {np.mean(errs):.3f}", flush=True)


if __name__ == "__main__":
    main()
