"""Why MCRWK is near chance on NCI1: error against the exact Gram matrix and SVM accuracy for several settings,
on the stratified subsample of scale_check.py (--sub N, exact Gram matrix computed there first).

usage: python mc_diag.py DATASET LABELS N m beta[,beta...]
Prints, per setting: median and 90th percentile of |K_mc - K| / K over pairs (unnormalized kernel values),
the relative Frobenius error of the unit-diagonal Gram matrix, the share of samples per length, accuracy (seed 41).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import scale_check as sc  # noqa: E402
import norm_check as nc  # noqa: E402
from src import mcrwk, utils  # noqa: E402


def unit(K):
    d = np.sqrt(np.clip(np.diag(K), 1e-300, None))
    return K / np.outer(d, d)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset"); p.add_argument("labels"); p.add_argument("sub", type=int)
    p.add_argument("m", type=int); p.add_argument("betas")
    a = p.parse_args()
    graphs, y, task, node_lab, _ = sc.load(a)
    vs = [np.full(len(g), 1.0 / len(g)) for g in graphs]; ws = [v.copy() for v in vs]
    As = sc.label_mats(graphs, node_lab, a.labels, False)
    Ps = sc.label_mats(graphs, node_lab, a.labels, True)
    ops = sc.operands(graphs, node_lab, a.labels)
    rho = sc.rho_max(ops)
    cnt = {}
    for M in As:
        for l, X in M.items():
            cnt[l] = cnt.get(l, 0) + X.nnz
    q = {l: v / sum(cnt.values()) for l, v in cnt.items()}
    ex = {v: np.load(sc.OUT / f"{a.dataset}_sub{a.sub}_{a.labels}_{v}.npz")["K"].astype(np.float64)
          for v in ("A", "P") if (sc.OUT / f"{a.dataset}_sub{a.sub}_{a.labels}_{v}.npz").exists()}
    i05, i07 = nc.C_GRID.index(0.5), nc.C_GRID.index(0.7)
    iu = np.triu_indices(len(graphs), 1)
    print(f"== {a.dataset}_sub{a.sub} [{a.labels}], {len(cnt)} arc labels, rho_max {rho:.2f}, m={a.m}", flush=True)
    for v, K in ex.items():
        for i, c in ((i05, 0.5), (i07, 0.7)):
            print(f"  exact {v} c={c}: accuracy {nc.nested([K[i]], y, task, 41)[0]:.3f}", flush=True)
    settings = [("paper: P, lam=0.7, mu/C, q uniform", Ps, utils.mu_func_gen("geom", 0.7), "uniform", {}, ex.get("P"), i07)]
    lamA = 0.5 / rho**2
    for b in [float(x) for x in a.betas.split(",")]:
        settings.append((f"A, c=0.5, beta={b}, q~p", As, utils.mu_func_gen("geom", lamA), q,
                         dict(length_beta=b, row_normalized=False), ex.get("A"), i05))
    for label, mats, mu, qq, extra, Kex, ic in settings:
        t = time.perf_counter()
        K = mcrwk.random_walk_kernel_mc_labeled_dataset(mats, vs, ws, mu, "geom", n_length_samples=a.m,
                                                        n_label_samples_per_length=1, q_sampling_kind=qq, seed=41,
                                                        diagonal="unbiased", **extra)
        sec = time.perf_counter() - t
        acc = nc.nested([K], y, task, 41)[0]
        msg = f"  {label:40s} accuracy {acc:.3f}  Gram {sec:.0f}s"
        if Kex is not None:
            E = Kex[ic]
            rel = np.abs(K[iu] - E[iu]) / np.abs(E[iu])
            fro = np.linalg.norm(unit(K) - unit(E)) / np.linalg.norm(unit(E) - unit(E).mean())
            msg += (f"  |err|/K median {np.median(rel):.3f}, p90 {np.quantile(rel, 0.9):.3f};"
                    f" unit-diag error / spread of exact {fro:.2f}")
        print(msg, flush=True)


if __name__ == "__main__":
    main()
