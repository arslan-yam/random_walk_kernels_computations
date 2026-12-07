"""Does MCRWK reproduce the exact RWK on Cuneiform (kNN graph from 3-D distances, vertex labels)?

Vertex labels enter MCRWK as composite arc labels (label(u), label(v)); for walks of length >= 1 this is the same
kernel as the exact one with the label-equality vertex kernel (weights_check.py); only the length-0 term differs
(1/(n n') here, label-histogram overlap there), so the exact composite kernel is obtained by swapping that term.

usage: python -I mc_cuneiform.py K m[,m...]
"""
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import weights_check as w  # noqa: E402
import norm_check as nc  # noqa: E402
import scale_check as sc  # noqa: E402
from src import mcrwk, utils  # noqa: E402

nc.C_VALUES = w.nc.C_VALUES


def unit(K):
    d = np.sqrt(np.clip(np.diag(K), 1e-300, None))
    return K / np.outer(d, d)


def main():
    k = int(sys.argv[1]); ms = [int(x) for x in sys.argv[2].split(",")]
    graphs, y, _ = w.read_tu("Cuneiform")
    A = w.knn_graph(graphs, k)
    N = len(graphs); cs = (0.5, 0.7)
    same = w.label_eq(w.stack_by(graphs, "lab"))
    t = time.perf_counter()
    Kv = w.rwk_exact([a[None] for a in A], same, cs)
    t_exact = time.perf_counter() - t
    n = np.array([g.n for g in graphs], float)
    k0 = np.array([[(graphs[i].lab[:, None] == graphs[j].lab[None]).sum() for j in range(N)] for i in range(N)]) / np.outer(n, n) ** 2
    Kc = [K - k0 + 1.0 / np.outer(n, n) for K in Kv]
    rho = max(np.abs(np.linalg.eigvalsh(a)).max() for a in A)
    codes, As, Ps = {}, [], []
    for g, a in zip(graphs, A):
        deg = np.maximum(a.sum(1), 1)
        Ma, Mp = {}, {}
        for (u, v) in np.argwhere(a > 0):
            l = codes.setdefault((int(g.lab[u]), int(g.lab[v])), len(codes))
            Ma.setdefault(l, []).append((u, v))
        for l, lst in Ma.items():
            r, c = np.array(lst).T
            Mp[l] = sp.csr_matrix((1.0 / deg[r], (r, c)), shape=(g.n, g.n))
            Ma[l] = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(g.n, g.n))
        As.append(Ma); Ps.append(Mp)
    cnt = {}
    for M in As:
        for l, X in M.items():
            cnt[l] = cnt.get(l, 0) + X.nnz
    q = {l: v / sum(cnt.values()) for l, v in cnt.items()}
    lamA = 0.5 / rho ** 2
    beta, share = sc.beta_rule(As, lamA, q)
    print(f"== Cuneiform kNN k={k}: {len(codes)} composite arc labels, rho_max {rho:.2f}; exact Gram (c=0.5, 0.7) {t_exact:.0f}s; "
          f"A: lambda {lamA:.3g}, beta {beta:.2f} (finite variance on {share:.0%} of sampled pairs)", flush=True)
    for name, K in (("exact, vertex-label kernel", Kv), ("exact, composite arc labels", Kc)):
        accs = [[nc.nested([K[i]], y, "classification", s)[0] for s in nc.SEEDS] for i in range(len(cs))]
        print(f"  {name:38s} c=0.5: {np.mean(accs[0]):.3f}   c=0.7: {np.mean(accs[1]):.3f}", flush=True)
    vs = [np.full(g.n, 1.0 / g.n) for g in graphs]; ws = [v.copy() for v in vs]
    iu = np.triu_indices(N, 1)
    for m in ms:
        for label, mats, mu, qq, extra, Kex in (
                ("paper: P, lam=0.7, mu/C, q uniform", Ps, utils.mu_func_gen("geom", 0.7), "uniform", {}, None),
                (f"A, c=0.5, beta={beta:.2f}, q~p", As, utils.mu_func_gen("geom", lamA), q,
                 dict(length_beta=beta, row_normalized=False), Kc[0])):
            accs, secs, errs = [], [], []
            for s in nc.SEEDS:
                t = time.perf_counter()
                K = mcrwk.random_walk_kernel_mc_labeled_dataset(mats, vs, ws, mu, "geom", n_length_samples=m,
                                                                n_label_samples_per_length=1, q_sampling_kind=qq,
                                                                seed=s, diagonal="unbiased", **extra)
                secs.append(time.perf_counter() - t)
                accs.append(nc.nested([K], y, "classification", s)[0])
                if Kex is not None:
                    E = unit(Kex)
                    errs.append(np.linalg.norm(unit(K) - E) / np.linalg.norm(E - E.mean()))
            msg = f"  m={m:<6d} {label:40s} accuracy {np.mean(accs):.3f} ({', '.join(f'{a:.3f}' for a in accs)})  Gram {np.mean(secs):.0f}s"
            if errs:
                msg += f"  unit-diag error / spread of exact {np.mean(errs):.2f}"
            print(msg, flush=True)


if __name__ == "__main__":
    main()
