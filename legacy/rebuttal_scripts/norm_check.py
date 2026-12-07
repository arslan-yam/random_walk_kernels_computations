"""Is the weakness of RWK in Table 4 due to the normalization P = D^-1 A?

Exact geometric RWK for every pair of a TU dataset, for two walk matrices
  P : the paper's D^-1 A (labeled: D^-1 A^(l), full degree), lambda = c
  A : the unnormalized adjacency (classical Gaertner / Vishwanathan RWK),
      lambda = c / rho_max^2, rho_max = max_G rho(A_G), so every pair converges
and three boundary-vector choices (uniform, degree, normal; normal is redrawn
per seed as in exps/tu_svm.py, where args.seed drives build_inputs).

Labeled: all pairs at once. With block-diagonal BD_l over all graphs, the
iteration Z <- sum_l BD_l Z BD_l^T keeps the pair blocks Z_ij separate, and
s_k[i, j] = v_i^T (W_x^k w)_ij. One pass over k gives every lambda.
Unlabeled: k = sum_k mu_k a_k(G1) a_k(G2) with a_k = v^T M^k w (exact).

  python norm_check.py gram DATASET {labeled,unlabeled} {P,A} [--max-graphs M]
  python norm_check.py merge DATASET labeled {P,A} [--max-graphs M]     (after --part k --parts n runs)
  python norm_check.py eval DATASET [--max-graphs M]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exps import common  # noqa: E402
from src.benchmark import build_inputs  # noqa: E402

ROOT = str(REPO / "tu_datasets")
OUT = REPO / "rebuttal" / "norm_check"
C_GRID = [0.01, 0.1, 0.3, 0.5, 0.7, 0.9]
SEEDS = [41, 42, 43]
VECTORS = ["uniform", "degree"] + [f"normal@{s}" for s in SEEDS]
C_VALUES = [1e-3, 1e-2, 1e-1, 1., 10., 100.]
EPS_VALUES = [0.01, 0.1, 0.5]


def load(name, max_graphs):
    graphs, y, task, _ = common.load_tu(name, ROOT, edge_labels=True)
    idx = np.arange(len(graphs))
    if max_graphs and max_graphs < len(graphs):
        idx = np.sort(np.random.default_rng(0).choice(len(graphs), max_graphs, replace=False))
    return [graphs[i] for i in idx], np.asarray(y)[idx], task, idx


def vectors(graphs, labeled, only=None):
    """{choice: (vs, ws)} with the repo's builders (same node order as its P)."""
    out = {}
    for choice in VECTORS:
        if only and choice.split("@")[0] not in only:
            continue
        dist, seed = (choice.split("@")[0], int(choice.split("@")[1])) if "@" in choice else (choice, 42)
        _, vs, ws = build_inputs(graphs, dist, labeled, seed)
        out[choice] = (vs, ws)
    return out


def adjacency(graph, labeled):
    """{label: A^(l)} (unlabeled: one label) in graph.nodes() order, symmetric 0/1."""
    nodes = list(graph.nodes())
    idx = {u: i for i, u in enumerate(nodes)}
    n = len(nodes)
    entries = {}
    for u, v, d in graph.edges(data=True):
        lab = int(d["label"]) if labeled else 0
        i, j = idx[u], idx[v]
        entries.setdefault(lab, []).extend([(i, j), (j, i)] if i != j else [(i, i)])
    return {lab: sp.csr_matrix((np.ones(len(e)), tuple(np.array(e).T)), shape=(n, n)) for lab, e in entries.items()}


def walk_mats(graphs, labeled, variant):
    """Per-graph {label: M} and the scale s with lambda = c * s."""
    if variant == "P":
        Ps, _, _ = build_inputs(graphs, "uniform", labeled, 42)
        mats = Ps if labeled else [{0: P} for P in Ps]
        return mats, 1.0, 1.0
    As = [adjacency(g, labeled) for g in graphs]
    rho = max(np.max(np.abs(np.linalg.eigvalsh(sum(A.values()).toarray()))) if A else 0.0 for A in As)
    return [{l: M / rho for l, M in A.items()} for A in As], 1.0 / rho**2, rho


def labeled_grams(mats, vecs, part=0, parts=1, tol=1e-8, max_iter=600, chunk_nodes=400):
    """Upper triangle only: chunk (g0, g1) is paired with graphs g0..G-1; chunks are dealt round-robin to parts."""
    G = len(mats)
    sizes = np.array([len(next(iter(vecs.values()))[0][i]) for i in range(G)])
    off = np.concatenate([[0], np.cumsum(sizes)])
    N = off[-1]
    labels = sorted(set().union(*[m.keys() for m in mats]))
    BD = {l: sp.block_diag([m.get(l, sp.csr_matrix((n, n))) for m, n in zip(mats, sizes)], format="csr")
          for l in labels}
    gid = np.repeat(np.arange(G), sizes)
    Ss = {ch: sp.csr_matrix((np.concatenate(vs), (gid, np.arange(N))), shape=(G, N)) for ch, (vs, ws) in vecs.items()}
    out = {ch: {c: np.zeros((G, G), np.float32) for c in C_GRID} for ch in vecs}
    iters = {ch: 0 for ch in vecs}
    bounds, start = [], 0
    while start < G:
        end = start + 1
        while end < G and off[end + 1] - off[start] <= chunk_nodes:
            end += 1
        bounds.append((start, end))
        start = end
    for g0, g1 in bounds[part::parts]:
        r0, r1 = off[g0], off[g1]
        BDt = {l: BD[l][r0:, r0:] for l in labels}
        BDc = {l: BD[l][r0:r1, r0:r1] for l in labels}
        for ch, (vs, ws) in vecs.items():
            wcat = np.concatenate(ws)
            St, Sc = Ss[ch][g0:, r0:], Ss[ch][g0:g1, r0:r1]
            Z = np.outer(wcat[r0:], wcat[r0:r1])          # Z[b, a] = (W_x^k w)_{a b}, a in chunk, b in graphs >= g0
            acc = {c: np.zeros((G - g0, g1 - g0)) for c in C_GRID}
            for k in range(max_iter):
                s_k = np.asarray((St @ Z) @ Sc.T)
                for c in C_GRID:
                    acc[c] += c**k * s_k
                ref = acc[C_GRID[-1]]
                if np.max(C_GRID[-1]**k * np.abs(s_k) / np.maximum(np.abs(ref), 1e-300)) <= tol or not np.any(Z):
                    break
                Znew = np.zeros_like(Z)
                for l in labels:
                    Znew += (BDc[l] @ (BDt[l] @ Z).T).T
                Z = Znew
            iters[ch] = max(iters[ch], k + 1)
            for c in C_GRID:
                out[ch][c][g0:, g0:g1] = acc[c]
                out[ch][c][g0:g1, g0:] = acc[c].T
    return out, iters


def unlabeled_grams(mats, vecs, tol=1e-12, max_iter=2000):
    out, iters = {}, {}
    for choice, (vs, ws) in vecs.items():
        feats = []
        n_it = 0
        for m, v, w in zip(mats, vs, ws):
            M = m[0] if m else None
            z, a = w.copy(), []
            for k in range(max_iter):
                a.append(float(v @ z))
                if C_GRID[-1]**(k / 2) * np.abs(z).max() <= tol * max(abs(a[0]), 1e-300) or M is None:
                    break
                z = M @ z
            feats.append(a)
            n_it = max(n_it, len(a))
        F = np.zeros((len(feats), n_it))
        for i, a in enumerate(feats):
            F[i, :len(a)] = a
        out[choice] = {c: (F * c**np.arange(n_it)) @ F.T for c in C_GRID}
        iters[choice] = n_it
    return out, iters


def gram_mode(a):
    graphs, y, task, idx = load(a.dataset, a.max_graphs)
    labeled = a.case == "labeled"
    vecs = vectors(graphs, labeled, a.vectors)
    mats, scale, rho = walk_mats(graphs, labeled, a.variant)
    t = time.perf_counter()
    if labeled:
        grams, iters = labeled_grams(mats, vecs, a.part, a.parts, chunk_nodes=a.chunk_nodes)
    else:
        grams, iters = unlabeled_grams(mats, vecs)
    sec = time.perf_counter() - t
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f".part{a.part}of{a.parts}" if labeled and a.parts > 1 else ""
    path = OUT / f"{a.dataset}_{len(graphs)}_{a.case}_{a.variant}{tag}.npz"
    np.savez_compressed(path, idx=idx, y=y, c=np.array(C_GRID), scale=scale, rho=rho, sec=sec,
                        **{f"{ch}|{c}": K for ch, d in grams.items() for c, K in d.items()})
    print(f"{a.dataset} {a.case} {a.variant}: {len(graphs)} graphs, rho_max {rho:.3f}, "
          f"iterations {iters}, {sec:.1f}s -> {path.name}", flush=True)


def merge_mode(a):
    """Sum the part files of one (dataset, case, variant); every pair is filled by exactly one part."""
    G = len(load(a.dataset, a.max_graphs)[0])
    stem = f"{a.dataset}_{G}_{a.case}_{a.variant}"
    parts = sorted(OUT.glob(f"{stem}.part*of*.npz"))
    zs = [np.load(f) for f in parts]
    keys = [k for k in zs[0].files if "|" in k]
    merged = {k: sum(z[k].astype(np.float64) for z in zs) for k in keys}
    meta = {k: zs[0][k] for k in ("idx", "y", "c", "scale", "rho")}
    np.savez_compressed(OUT / f"{stem}.npz", sec=sum(float(z["sec"]) for z in zs), **meta, **merged)
    print(f"merged {len(parts)} parts -> {stem}.npz (total CPU {sum(float(z['sec']) for z in zs):.0f}s)")


def nested(Ks, y, task, seed):
    """Ks: list of Gram matrices (candidate kernels); returns score and selected kernel indices."""
    Ks = [K / np.sqrt(np.outer(np.diag(K), np.diag(K))) for K in Ks]
    if task == "classification":
        grid = [(i, C) for i in range(len(Ks)) for C in C_VALUES]

        def fit(train, test, j):
            i, C = grid[int(j)]
            K = Ks[i]
            return SVC(C=C, kernel="precomputed").fit(K[np.ix_(train, train)], y[train]).predict(K[np.ix_(test, train)])
        cand = list(range(len(grid)))
    else:
        grid = [(i, C, e) for i in range(len(Ks)) for C in C_VALUES for e in EPS_VALUES]

        def fit(train, test, j):
            i, C, e = grid[int(j[0])]
            K = Ks[i]
            return common._svr_predict(K[np.ix_(train, train)], y[train], K[np.ix_(test, train)], C, e)
        cand = [(j,) for j in range(len(grid))]
    r = common.nested_cv(y, task, cand, fit, n_splits=5, n_repeats=1, inner_splits=3, seed=seed)
    sel = r.get("selected_cs") or [p[0] for p in r["selected_c_epsilon"]]
    return (r["mean_accuracy"] if task == "classification" else r["mean_rmse"]), [grid[int(j)][0] for j in sel]


def eval_mode(a):
    import wl_baseline as wl
    graphs, y, task, idx = load(a.dataset, a.max_graphs)
    y = y.astype(float) if task == "regression" else y
    G = len(graphs)
    rows = []

    def report(label, per_seed, extra=""):
        rows.append(dict(dataset=a.dataset, n_graphs=G, model=label, mean=float(np.mean(per_seed)), per_seed=per_seed))
        print(f"  {label:44s} {np.mean(per_seed):.3f}  ({', '.join(f'{v:.3f}' for v in per_seed)}){extra}", flush=True)

    metric = "accuracy" if task == "classification" else "RMSE"
    const = max(np.mean(y == c) for c in np.unique(y)) if task == "classification" else float(np.std(y))
    print(f"== {a.dataset}: {G} graphs, {metric}; constant predictor {const:.3f}", flush=True)
    node_lab = np.loadtxt(f"{ROOT}/{a.dataset}/{a.dataset}_node_labels.txt", dtype=int, ndmin=1)
    for variant in ("edge", "vertex+edge"):
        Ks = wl.grams(wl.wl_features(graphs, node_lab, variant != "edge", True, 5))
        report(f"WL ({variant}), h in CV", [nested([Ks[h] for h in wl.H_VALUES], y, task, s)[0] for s in SEEDS])
    H = np.array([[sum(1 for *_, d in g.edges(data=True) if d["label"] == l) for l in
                   sorted({d["label"] for g2 in graphs for *_, d in g2.edges(data=True)})] for g in graphs], float)
    H = np.hstack([H, np.ones((G, 1))])
    report("edge-label histogram (linear)", [nested([H @ H.T], y, task, s)[0] for s in SEEDS])
    for case in ("labeled", "unlabeled"):
        for variant in ("P", "A"):
            path = OUT / f"{a.dataset}_{G}_{case}_{variant}.npz"
            if not path.exists():
                print(f"  missing {path.name}")
                continue
            z = np.load(path)
            for choice in ("uniform", "degree", "normal"):
                key = (lambda s: f"normal@{s}") if choice == "normal" else (lambda s: choice)
                name = f"RWK {case:9s} {variant} {choice:7s}"
                try:
                    fixed = [nested([z[f"{key(s)}|0.7"]], y, task, s)[0] for s in SEEDS]
                    report(f"{name} c=0.7", fixed)
                    res = [nested([z[f"{key(s)}|{c}"] for c in C_GRID], y, task, s) for s in SEEDS]
                    picked = sorted({C_GRID[i] for _, sel in res for i in sel})
                    report(f"{name} c in CV", [r[0] for r in res], f"  c picked {picked}")
                except KeyError:
                    pass
                except ValueError as exc:
                    print(f"  {name}: {exc}")
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(OUT / f"eval_{a.dataset}_{G}.json", "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["gram", "eval", "merge"])
    p.add_argument("dataset")
    p.add_argument("case", nargs="?", choices=["labeled", "unlabeled"])
    p.add_argument("variant", nargs="?", choices=["P", "A"])
    p.add_argument("--max-graphs", type=int, default=None)
    p.add_argument("--vectors", default=None, help="comma list of uniform,degree,normal (default: all)")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--chunk-nodes", type=int, default=400)
    p.add_argument("--parts", type=int, default=1)
    a = p.parse_args()
    a.vectors = a.vectors.split(",") if a.vectors else None
    {"gram": gram_mode, "eval": eval_mode, "merge": merge_mode}[a.mode](a)
