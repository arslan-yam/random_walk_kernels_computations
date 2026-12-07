"""Preliminary results on the datasets proposed for the revision: NCI1, Mutagenicity, D&D.

Arc labels (LABELS):
  vertex    : (label(x), label(y))            NCI1, DD (no edge labels)
  bond      : bond type only                  Mutagenicity, as in the paper
  composite : (label(x), bond, label(y))      Mutagenicity with atoms
Exact RWK per pair on the labeled product graph (md_check.op_grams: Lanczos quadrature, every c at once),
uniform v = w = 1/n; A: lambda = c / rho_max^2, P = D^-1 A: lambda = c; c in {0.01, ..., 0.9}.
MCRWK: the paper's setting (P, lambda = 0.7, lengths ~ mu/C, uniform q) and A (c = 0.5, lengths ~ geometric(beta),
q ~ arc-label frequency, beta = clip(1.15 max lambda^2 rho(M_q), 0.3, 0.95) over sampled pairs).
Protocol of Table 4 (unit diagonal, nested CV 5x3, seeds 41-43; MC seed = CV seed) with C in 1e-3..1e4: with C <= 1e2
the length-0 term makes RWK underfit (k0_check.py); C up to 1e4 recovers most of it on MUTAG and is much faster than 1e6.

usage:
  python scale_check.py wl DATASET
  python scale_check.py cost DATASET LABELS [n_pairs]
  python scale_check.py exact DATASET VARIANT LABELS [--parts n --part k]
  python scale_check.py merge DATASET VARIANT LABELS
  python scale_check.py eval DATASET VARIANT LABELS
  python scale_check.py mc DATASET LABELS m[,m...]
  any mode: --sub N  stratified subsample of N graphs (seed 0), outputs tagged DATASET_subN
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from exps import common  # noqa: E402
import norm_check as nc  # noqa: E402
import md_check as md  # noqa: E402
import wl_baseline as wl  # noqa: E402

ROOT = REPO / "tu_datasets"
OUT = REPO / "rebuttal/norm_check/scale"
C_SVM = [1e-3, 1e-2, 1e-1, 1., 10., 100., 1e3, 1e4]
nc.C_VALUES = C_SVM


def load(a):
    """The dataset, or with --sub N a stratified random subsample of N graphs (seed 0, the same in every mode)."""
    name = a.dataset
    graphs, y, task, has_el = common.load_tu(name, str(ROOT), edge_labels=True)
    node_lab = np.loadtxt(ROOT / name / f"{name}_node_labels.txt", dtype=int, ndmin=1)
    y = np.asarray(y)
    if a.sub:
        rng = np.random.default_rng(0)
        cls, cnt = np.unique(y, return_counts=True)
        take = np.round(cnt / cnt.sum() * a.sub).astype(int)
        idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), k, replace=False) for c, k in zip(cls, take)]))
        graphs, y = [graphs[i] for i in idx], y[idx]
    return graphs, y, task, node_lab, has_el


def tag(a):
    return a.dataset + (f"_sub{a.sub}" if a.sub else "")


def arc_key(mode, la, bond, lb):
    return {"vertex": (la, lb), "bond": bond, "composite": (la, bond, lb)}[mode]


def operands(graphs, node_lab, mode, dense_max=150):
    """Per graph: (labels for the mask, {bond type t: A_t}, degree); A_t dense for small graphs, CSR otherwise."""
    out = []
    for g in graphs:
        nodes = list(g.nodes()); idx = {u: i for i, u in enumerate(nodes)}; n = len(nodes)
        ent = {}
        for u, v, d in g.edges(data=True):
            t = int(d.get("label", 0)) if mode != "vertex" else 0
            i, j = idx[u], idx[v]
            ent.setdefault(t, []).extend([(i, j), (j, i)])
        split = {}
        for t, e in ent.items():
            r, c = np.array(e).T
            M = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
            M.data[:] = 1.0                                   # duplicate arcs count once
            split[t] = M.toarray() if n <= dense_max else M
        deg = sum((np.asarray(M.sum(1)).ravel() for M in split.values()), np.zeros(n))
        lab = np.array([node_lab[u - 1] for u in nodes]) if mode != "bond" else np.zeros(n, dtype=int)
        out.append((lab, split, deg))
    return out


def rho_max(ops):
    return max(spectral_radius(sum(split.values())) for _, split, _ in ops if split)


def label_mats(graphs, node_lab, mode, normalized):
    """{arc label: matrix} per graph for MCRWK; P rows divided by the degree, A 0/1."""
    codes, mats = {}, []
    for g in graphs:
        nodes = list(g.nodes()); idx = {u: i for i, u in enumerate(nodes)}; n = len(nodes)
        deg = np.array([max(g.degree(u), 1) for u in nodes], float)
        arcs = {}
        for u, v, d in g.edges(data=True):
            for a, b in ((u, v), (v, u)):
                key = arc_key(mode, int(node_lab[a - 1]), int(d.get("label", 0)), int(node_lab[b - 1]))
                arcs.setdefault(codes.setdefault(key, len(codes)), []).append((idx[a], idx[b]))
        M = {}
        for l, lst in arcs.items():
            r = np.array([i for i, _ in lst]); c = np.array([j for _, j in lst])
            val = 1.0 / deg[r] if normalized else np.ones(len(r))
            M[l] = sp.csr_matrix((val, (r, c)), shape=(n, n))
        mats.append(M)
    return mats


def op_rows(ops, normalize, rows, rho=None, cols=None, m=24):
    """md_check.op_grams for the pairs (i, j), i in rows, j in cols (default: j >= i);
    returns (len(C_GRID), len(rows), G) float32."""
    G = len(ops)
    lam = np.array(nc.C_GRID) if normalize else np.array(nc.C_GRID) / rho**2
    hs = [np.where(d > 0, 1.0 / np.sqrt(np.where(d > 0, d, 1.0)), 0.0) if normalize else np.ones(len(d))
          for _, _, d in ops]
    K = np.zeros((len(lam), len(rows), G), dtype=np.float32)
    for r, i in enumerate(rows):
        la, Sa, _ = ops[i]
        for j in (range(i, G) if cols is None else cols):
            lb, Sb, _ = ops[j]
            s0 = 1.0 / (len(la) * len(lb))
            mask = (la[:, None] == lb[None, :]).astype(float)
            common_t = [t for t in Sa if t in Sb]
            val = np.full(len(lam), s0)
            if mask.any() and common_t:
                H = mask * np.outer(hs[i], hs[j])
                pairs_t = [(Sa[t], Sb[t]) for t in common_t]

                def apply(Z, H=H, pairs_t=pairs_t):
                    Y = H * Z
                    out = 0.0
                    for At, Bt in pairs_t:
                        YB = (Bt @ Y.T).T if sp.issparse(Bt) else Y @ Bt     # Bt is symmetric
                        out = out + np.asarray(At @ YB)
                    return H * out
                dim = int(mask.sum())
                if normalize:
                    good = H > 0
                    a = s0 * H
                    b = np.where(good, s0 / np.where(good, H, 1.0), 0.0)
                    val = val + 0.25 * (md.lanczos_op(apply, a + b, lam, dim, m) - md.lanczos_op(apply, a - b, lam, dim, m))
                else:
                    val = val + md.lanczos_op(apply, s0 * mask, lam, dim, m)
            K[:, r, j] = val
    return K


def spectral_radius(W):
    if W.shape[0] <= 300:
        W = W.toarray() if sp.issparse(W) else W
        return float(np.max(np.abs(np.linalg.eigvalsh(W))))
    from scipy.sparse.linalg import eigsh
    return float(abs(eigsh(sp.csr_matrix(W), k=1, which="LA", return_eigenvectors=False)[0]))


def report(rows, label, accs, **extra):
    rows.append(dict(model=label, mean=float(np.mean(accs)), per_seed=[float(a) for a in accs], **extra))
    print(f"  {label:52s} {np.mean(accs):.3f}  ({', '.join(f'{a:.3f}' for a in accs)})"
          + "".join(f"  {k} {v}" for k, v in extra.items()), flush=True)


def mode_wl(a):
    graphs, y, task, node_lab, has_el = load(a)
    print(f"== {tag(a)}: {len(graphs)} graphs, majority {max(np.mean(y == c) for c in np.unique(y)):.3f}; "
          f"C in {C_SVM[0]:g}..{C_SVM[-1]:g}", flush=True)
    rows = []
    variants = [("vertex", True, False)] + ([("edge", False, True), ("vertex+edge", True, True)] if has_el else [])
    for label, uv, ue in variants:
        t = time.perf_counter()
        Ks = wl.grams(wl.wl_features(graphs, node_lab, uv, ue, 5))
        sec = time.perf_counter() - t
        report(rows, f"WL ({label}), h in CV", [nc.nested([Ks[h] for h in wl.H_VALUES], y, task, s)[0] for s in nc.SEEDS],
               gram_sec=round(sec, 1))
        json.dump(rows, open(OUT / f"wl_{tag(a)}.json", "w"), indent=1)


def mode_cost(a):
    graphs, y, task, node_lab, _ = load(a)
    ops = operands(graphs, node_lab, a.labels)
    rho = rho_max(ops)
    G = len(graphs); rng = np.random.default_rng(0)
    pairs = [tuple(sorted(rng.choice(G, 2, replace=False))) for _ in range(a.n_pairs)]
    sizes = np.array([len(g) for g in graphs])
    for normalize in (False, True):
        t = time.process_time()
        for i, j in pairs:
            op_rows([ops[i], ops[j]], normalize, [0], rho, cols=[1])
        per = (time.process_time() - t) / len(pairs)
        total = per * G * (G + 1) / 2
        print(f"{a.dataset} [{a.labels}] {'P' if normalize else 'A'}: {per * 1e3:.2f} ms CPU per pair (mean over "
              f"{len(pairs)} random pairs, mean n1*n2 = {np.mean([sizes[i] * sizes[j] for i, j in pairs]):.0f}) -> "
              f"{G * (G + 1) // 2:,} pairs: {total / 3600:.1f} h CPU for the exact Gram matrix (all 6 values of c)",
              flush=True)


def stem(a):
    return f"{tag(a)}_{a.labels}_{a.variant}"


def mode_exact(a):
    graphs, y, task, node_lab, _ = load(a)
    ops = operands(graphs, node_lab, a.labels)
    rho = rho_max(ops)
    # rows dealt round-robin over a size-sorted order, so the parts get similar work
    order = np.argsort([-len(g) for g in graphs])
    rows = sorted(order[a.part::a.parts].tolist())
    t = time.perf_counter()
    K = op_rows(ops, a.variant == "P", rows, rho)
    sec = time.perf_counter() - t
    np.savez(OUT / f"{stem(a)}.part{a.part}of{a.parts}.npz", rows=np.array(rows), K=K, sec=sec)
    print(f"{stem(a)} part {a.part}/{a.parts}: {len(rows)} rows, {sec:.0f}s", flush=True)


def mode_merge(a):
    parts = sorted(OUT.glob(f"{stem(a)}.part*of*.npz"))
    zs = [np.load(p) for p in parts]
    G = zs[0]["K"].shape[2]
    K = np.zeros((len(nc.C_GRID), G, G), dtype=np.float32)
    for z in zs:
        K[:, z["rows"], :] = z["K"]
    for t in range(len(nc.C_GRID)):
        U = np.triu(K[t]); K[t] = U + np.triu(U, 1).T
    np.savez(OUT / f"{stem(a)}.npz", K=K, sec=sum(float(z["sec"]) for z in zs))
    print(f"merged {len(parts)} parts -> {stem(a)}.npz; total {sum(float(z['sec']) for z in zs) / 3600:.2f} h (wall, summed)")
    for p in parts:
        p.unlink()


def mode_eval(a):
    graphs, y, task, node_lab, _ = load(a)
    z = np.load(OUT / f"{stem(a)}.npz"); K = z["K"].astype(np.float64)
    rows = []
    print(f"== {tag(a)} exact RWK [{a.labels}] {a.variant}; Gram {float(z['sec']) / 3600:.2f} h summed over parts", flush=True)
    i07 = nc.C_GRID.index(0.7)
    report(rows, f"exact RWK {a.variant} [{a.labels}], c=0.7", [nc.nested([K[i07]], y, task, s)[0] for s in nc.SEEDS])
    res = [nc.nested(list(K), y, task, s) for s in nc.SEEDS]
    report(rows, f"exact RWK {a.variant} [{a.labels}], c in CV", [r[0] for r in res],
           c_picked=sorted({nc.C_GRID[i] for _, sel in res for i in sel}))
    json.dump(rows, open(OUT / f"eval_{stem(a)}.json", "w"), indent=1)


def beta_rule(mats, lam, q, n_pairs=40, max_nodes=120):
    """clip(1.15 * max lambda^2 rho(M_q), 0.3, 0.95) over random pairs of graphs with <= max_nodes vertices."""
    rng = np.random.default_rng(0)
    small = [i for i, M in enumerate(mats) if M and next(iter(M.values())).shape[0] <= max_nodes]
    vals = []
    for _ in range(n_pairs):
        i, j = rng.choice(small, 2, replace=False)
        X, Y = mats[i], mats[j]
        M = None
        for l in set(X) & set(Y):
            Zx = np.asarray(X[l].sum(1)).ravel(); Zy = np.asarray(Y[l].sum(1)).ravel()
            term = sp.kron(sp.diags(Zx) @ X[l], sp.diags(Zy) @ Y[l]) / q[l]
            M = term if M is None else M + term
        if M is None:
            vals.append(0.0); continue
        x = np.ones(M.shape[0]); r = 0.0
        for _ in range(300):                       # power iteration on the nonnegative M (Perron root)
            x2 = M @ x + 1e-3 * x; nrm = np.linalg.norm(x2)
            if nrm == 0:
                break
            r, x = nrm / np.linalg.norm(x) - 1e-3, x2 / nrm
        vals.append(lam**2 * r)
    vals = np.array(vals)
    return float(np.clip(1.15 * vals.max(), 0.3, 0.95)), float(np.mean(vals < np.clip(1.15 * vals.max(), 0.3, 0.95)))


def mode_mc(a):
    from src import mcrwk, utils
    graphs, y, task, node_lab, _ = load(a)
    vs = [np.full(len(g), 1.0 / len(g)) for g in graphs]; ws = [v.copy() for v in vs]
    Ps = label_mats(graphs, node_lab, a.labels, True)
    As = label_mats(graphs, node_lab, a.labels, False)
    rho = max(spectral_radius(sum(M.values())) for M in As if M)
    cnt = {}
    for M in As:
        for l, X in M.items():
            cnt[l] = cnt.get(l, 0) + X.nnz
    q = {l: v / sum(cnt.values()) for l, v in cnt.items()}
    lamA = 0.5 / rho**2
    beta, share = beta_rule(As, lamA, q)
    print(f"== {tag(a)} MCRWK [{a.labels}]: {len(cnt)} arc labels, rho_max {rho:.2f}; A: c=0.5, lambda {lamA:.4g}, "
          f"beta {beta:.2f} (finite variance on {share:.0%} of sampled pairs)", flush=True)
    rows = []
    for m in a.ms:
        for label, kw in (("paper: P, lam=0.7, mu/C, q uniform",
                           dict(mats=Ps, mu=utils.mu_func_gen("geom", 0.7), q="uniform", extra={})),
                          (f"A, c=0.5, beta={beta:.2f}, q~p",
                           dict(mats=As, mu=utils.mu_func_gen("geom", lamA), q=q,
                                extra=dict(length_beta=beta, row_normalized=False)))):
            accs, secs = [], []
            for s in nc.SEEDS:
                t = time.perf_counter()
                K = mcrwk.random_walk_kernel_mc_labeled_dataset(kw["mats"], vs, ws, kw["mu"], "geom", n_length_samples=m,
                                                                n_label_samples_per_length=1, q_sampling_kind=kw["q"],
                                                                seed=s, diagonal="unbiased", **kw["extra"])
                secs.append(time.perf_counter() - t)
                try:
                    accs.append(nc.nested([K], y, task, s)[0])
                except ValueError:
                    accs.append(float("nan"))
            report(rows, f"MCRWK m={m} {label}", accs, gram_sec=round(float(np.mean(secs)), 1))
            json.dump(rows, open(OUT / f"mc_{tag(a)}_{a.labels}.json", "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["wl", "cost", "exact", "merge", "eval", "mc"])
    p.add_argument("dataset")
    p.add_argument("rest", nargs="*")
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--sub", type=int, default=0)
    a = p.parse_args()
    if a.mode in ("exact", "merge", "eval"):
        a.variant, a.labels = a.rest[0], a.rest[1]
    elif a.mode == "cost":
        a.labels = a.rest[0]; a.n_pairs = int(a.rest[1]) if len(a.rest) > 1 else 100
    elif a.mode == "mc":
        a.labels = a.rest[0]; a.ms = [int(x) for x in a.rest[1].split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    {"wl": mode_wl, "cost": mode_cost, "exact": mode_exact, "merge": mode_merge, "eval": mode_eval, "mc": mode_mc}[a.mode](a)
