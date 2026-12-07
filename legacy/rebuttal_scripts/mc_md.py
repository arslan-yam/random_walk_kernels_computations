"""MCRWK on the MD datasets: does the estimator reproduce the exact RWK where the exact RWK beats WL (7.7)?

Kernels as in md_check.py (composite arc labels (atom, bond, atom), uniform v = w):
  geometric, A : complete graph, weight exp(-(d / 1.5)^2), lambda = c / rho_max^2, c = 0.5
  geometric, P : the same weights, P = D^-1 W, lambda = 0.7 (the paper's setting: lengths mu/C, q uniform)
  bonds, A     : molecular graph only, unweighted, c = 0.5
MCRWK with A uses q ~ arc-label frequency and geometric length resampling (beta from scale_check.beta_rule).
Accuracy: protocol of Table 4 with C up to 1e4, seeds 41-43; error = |unit(K_mc) - unit(K)|_F / spread of unit(K).

usage: python -I mc_md.py DATASET m[,m...]
"""
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import md_check as md  # noqa: E402
import norm_check as nc  # noqa: E402
import scale_check as sc  # noqa: E402
from src import mcrwk, utils  # noqa: E402

nc.C_VALUES = [1e-3, 1e-2, 1e-1, 1., 10., 100., 1e3, 1e4]


def unit(K):
    d = np.sqrt(np.clip(np.diag(K), 1e-300, None))
    return K / np.outer(d, d)


def row_normalize(mats):
    out = []
    for m in mats:
        n = next(iter(m.values())).shape[0]
        deg = np.asarray(sum(m.values(), sp.csr_matrix((n, n))).sum(1)).ravel()
        inv = sp.diags(np.where(deg > 0, 1.0 / np.maximum(deg, 1e-300), 0.0))
        out.append({l: (inv @ M).tocsr() for l, M in m.items()})
    return out


def main():
    name = sys.argv[1]; ms = [int(x) for x in sys.argv[2].split(",")]
    graphs, y, task, node_lab = md.load_md(name)
    vs = [np.full(len(g), 1.0 / len(g)) for g in graphs]; ws = [v.copy() for v in vs]
    geo = lambda d: float(np.exp(-(d / 1.5) ** 2))
    one = lambda d: 1.0
    i05, i07 = nc.C_GRID.index(0.5), nc.C_GRID.index(0.7)
    print(f"== {name}: {len(graphs)} graphs, majority {max(np.mean(y == c) for c in np.unique(y)):.3f}", flush=True)
    for label, bonds_only, weight, normalize in (("geometric sigma=1.5, A", False, geo, False),
                                                 ("geometric sigma=1.5, P", False, geo, True),
                                                 ("bonds, A", True, one, False)):
        t = time.perf_counter()
        Kall = md.op_grams(md.graph_arrays(graphs, node_lab, bonds_only, weight), normalize)
        t_ex = time.perf_counter() - t
        ic = i07 if normalize else i05
        Kex = Kall[ic]
        acc_ex = [nc.nested([Kex], y, task, s)[0] for s in nc.SEEDS]
        mats = md.arc_mats(graphs, node_lab, bonds_only, weight)
        cnt = {}
        for M in mats:
            for l, X in M.items():
                cnt[l] = cnt.get(l, 0) + X.nnz
        if normalize:
            mats = row_normalize(mats)
            mu, qq, extra = utils.mu_func_gen("geom", 0.7), "uniform", {}
            setting = "paper: lam=0.7, mu/C, q uniform"
        else:
            rho = max(np.max(np.abs(np.linalg.eigvalsh(sum(m.values()).toarray()))) for m in mats if m)
            lam = 0.5 / rho ** 2
            q = {l: v / sum(cnt.values()) for l, v in cnt.items()}
            beta, share = sc.beta_rule(mats, lam, q)
            mu, qq, extra = utils.mu_func_gen("geom", lam), q, dict(length_beta=beta, row_normalized=False)
            setting = f"c=0.5, beta={beta:.2f} (finite var. {share:.0%}), q~p"
        print(f"  [{label}] {len(cnt)} arc labels; exact (c={'0.7' if normalize else '0.5'}) accuracy {np.mean(acc_ex):.3f} "
              f"({', '.join(f'{a:.3f}' for a in acc_ex)}), exact Gram for all 6 c {t_ex:.0f}s; MCRWK {setting}", flush=True)
        E = unit(Kex); spread = np.linalg.norm(E - E.mean())
        for m in ms:
            accs, secs, errs = [], [], []
            for s in nc.SEEDS:
                t = time.perf_counter()
                K = mcrwk.random_walk_kernel_mc_labeled_dataset(mats, vs, ws, mu, "geom", n_length_samples=m,
                                                                n_label_samples_per_length=1, q_sampling_kind=qq,
                                                                seed=s, diagonal="unbiased", **extra)
                secs.append(time.perf_counter() - t)
                accs.append(nc.nested([K], y, task, s)[0])
                errs.append(np.linalg.norm(unit(K) - E) / spread)
            print(f"    MCRWK m={m:<7d} accuracy {np.mean(accs):.3f} ({', '.join(f'{a:.3f}' for a in accs)})  "
                  f"Gram {np.mean(secs):.0f}s  unit-diag error / spread of exact {np.mean(errs):.2f}", flush=True)


if __name__ == "__main__":
    main()
