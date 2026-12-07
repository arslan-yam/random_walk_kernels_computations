"""WL subtree kernel (Shervashidze et al., 2011) as a reference row for Table 4.

Same protocol as exps/tu_svm.py: unit-diagonal Gram, nested CV with 5 outer and
3 inner folds, C in {1e-3..1e2} (and SVR epsilon in {0.01, 0.1, 0.5} on
standardized targets), mean over three seeds. The number of WL iterations h is
selected in the inner CV together with C, from {1, ..., 5}.

Initial colours / messages per variant:
  unlabeled : constant colour, neighbour colours only (as Table 5)
  edge      : constant colour, messages (bond label, neighbour colour); the
              information the labeled RWK of the paper uses
  vertex    : atom labels, neighbour colours (standard WL subtree)
  vertex+edge: atom labels, messages (bond label, neighbour colour)

Usage: python rebuttal/scripts/wl_baseline.py MUTAG,PTC_MR,ZINC_test [out.json] [variant,...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from exps import common  # noqa: E402

ROOT = str(REPO / "tu_datasets")
H_VALUES = [1, 2, 3, 4, 5]
C_VALUES = [1e-3, 1e-2, 1e-1, 1., 10., 100.]
EPS_VALUES = [0.01, 0.1, 0.5]
SEEDS = [41, 42, 43]
VARIANTS = {"unlabeled": (False, False), "edge": (False, True),
            "vertex": (True, False), "vertex+edge": (True, True)}


def wl_features(graphs, node_lab, use_vertex, use_edge, h_max):
    """Per iteration i = 0..h_max a sparse graphs x colours count matrix."""
    colours = [{u: (int(node_lab[u - 1]) if use_vertex else 0) for u in g} for g in graphs]
    mats = []
    for it in range(h_max + 1):
        if it > 0:
            table = {}
            new = []
            for g, col in zip(graphs, colours):
                c2 = {}
                for u in g:
                    msgs = sorted(((d.get("label", 0) if use_edge else 0), col[v]) for v, d in g[u].items())
                    c2[u] = table.setdefault((col[u], tuple(msgs)), len(table))
                new.append(c2)
            colours = new
        rows, cols = [], []
        index = {}
        for i, col in enumerate(colours):
            for c in col.values():
                rows.append(i)
                cols.append(index.setdefault(c, len(index)))
        mats.append(sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(graphs), len(index))))
    return mats


def grams(mats):
    """K_h = sum_{i<=h} X_i X_i^T, unit diagonal, for every h in H_VALUES."""
    K = np.zeros((mats[0].shape[0],) * 2)
    out = {}
    for i, X in enumerate(mats):
        K = K + (X @ X.T).toarray()
        if i in H_VALUES:
            d = np.sqrt(np.diag(K))
            out[i] = K / np.outer(d, d)
    return out


def evaluate(Ks, y, task, seed):
    """nested_cv over (h, C[, eps]); candidates are grid indices because nested_cv casts the selection to float."""
    if task == "classification":
        grid = [(h, C) for h in H_VALUES for C in C_VALUES]

        def fit(train, test, i):
            h, C = grid[int(i)]
            K = Ks[h]
            return SVC(C=C, kernel="precomputed").fit(K[np.ix_(train, train)], y[train]).predict(K[np.ix_(test, train)])
        cand = list(range(len(grid)))
    else:
        grid = [(h, C, e) for h in H_VALUES for C in C_VALUES for e in EPS_VALUES]

        def fit(train, test, i):
            h, C, e = grid[int(i[0])]
            K = Ks[h]
            return common._svr_predict(K[np.ix_(train, train)], y[train], K[np.ix_(test, train)], C, e)
        cand = [(i,) for i in range(len(grid))]
    res = common.nested_cv(y, task, cand, fit, n_splits=5, n_repeats=1, inner_splits=3, seed=seed)
    sel = res.get("selected_cs") or [p[0] for p in res["selected_c_epsilon"]]
    res["selected_h"] = [grid[int(i)][0] for i in sel]
    return res


def main():
    names = sys.argv[1].split(",")
    out_path = sys.argv[2] if len(sys.argv) > 2 else "wl_baseline.json"
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else list(VARIANTS)
    results = []
    for name in names:
        graphs, y, task, has_edge = common.load_tu(name, ROOT, edge_labels=True)
        y = np.asarray(y, dtype=float) if task == "regression" else np.asarray(y)
        node_lab = np.loadtxt(f"{ROOT}/{name}/{name}_node_labels.txt", dtype=int, ndmin=1)
        if task == "classification":
            const = max(np.mean(y == c) for c in np.unique(y))
            print(f"== {name}: {len(graphs)} graphs, majority class {const:.3f}", flush=True)
        else:
            print(f"== {name}: {len(graphs)} graphs, target std {np.std(y):.3f}", flush=True)
        for variant, (use_vertex, use_edge) in VARIANTS.items():
            if (use_edge and not has_edge) or variant not in only:
                continue
            t0 = time.perf_counter()
            Ks = grams(wl_features(graphs, node_lab, use_vertex, use_edge, max(H_VALUES)))
            t_gram = time.perf_counter() - t0
            per_seed = [evaluate(Ks, y, task, s) for s in SEEDS]
            key = "mean_accuracy" if task == "classification" else "mean_rmse"
            vals = [r[key] for r in per_seed]
            hs = [h for r in per_seed for h in r["selected_h"]]
            row = dict(dataset=name, task=task, variant=variant, metric=key, mean=float(np.mean(vals)),
                       per_seed=vals, gram_time_sec=t_gram, selected_h=hs)
            results.append(row)
            print(f"   WL {variant:12s} {key[5:]} {row['mean']:.3f}  (seeds {', '.join(f'{v:.3f}' for v in vals)})"
                  f"  h picked {sorted(set(hs))}  Gram for all h: {t_gram:.2f}s", flush=True)
            json.dump(results, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
