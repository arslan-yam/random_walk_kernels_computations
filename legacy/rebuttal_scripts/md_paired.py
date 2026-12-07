"""Paired comparison RWK vs WL on one MD dataset: the same outer/inner folds, the same C grid (1e-3..1e6) for all.

usage: python md_paired.py DATASET [n_seeds]
Per model: accuracy per seed and per fold. Per RWK model vs WL bonds: mean difference over all seed x fold pairs,
Wilcoxon signed-rank p-value, and the Nadeau-Bengio corrected resampled t-test (accounts for overlapping training
sets in repeated CV; test/train ratio 1/4).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from exps import common  # noqa: E402
import md_check as md  # noqa: E402
import wl_baseline as wl  # noqa: E402

C_GRID = md.WIDE_C


def nested_scores(Ks, y, seed):
    Ks = [K / np.sqrt(np.outer(np.diag(K), np.diag(K))) for K in Ks]
    grid = [(i, C) for i in range(len(Ks)) for C in C_GRID]

    def fit(train, test, j):
        i, C = grid[int(j)]
        return SVC(C=C, kernel="precomputed").fit(Ks[i][np.ix_(train, train)], y[train]).predict(Ks[i][np.ix_(test, train)])
    r = common.nested_cv(y, "classification", list(range(len(grid))), fit, n_splits=5, n_repeats=1, inner_splits=3,
                         seed=seed)
    return r["scores"]


def main():
    name = sys.argv[1]; n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    seeds = list(range(41, 41 + n_seeds))
    graphs, y, task, node_lab = md.load_md(name)
    one = lambda d: 1.0
    models = {}
    t = time.perf_counter()
    Ks = wl.grams(wl.wl_features(md.relabeled(graphs, True, False), node_lab, True, True, 5))
    models["WL bonds (h in CV)"] = [Ks[h] for h in wl.H_VALUES]
    for label, bonds_only, normalize in (("RWK bonds, P", True, True), ("RWK bonds, A", True, False),
                                         ("RWK complete, A, unweighted", False, False)):
        models[label] = md.op_grams(md.graph_arrays(graphs, node_lab, bonds_only, one), normalize)
    for normalize, tag in ((False, "A"), (True, "P")):
        pooled = []
        for s in md.SIGMAS:
            pooled += md.op_grams(md.graph_arrays(graphs, node_lab, False, lambda d, s=s: float(np.exp(-(d / s) ** 2))),
                                  normalize)
        models[f"RWK complete, geometric weights, {tag}, sigma in CV"] = pooled
    print(f"== {name}: {len(graphs)} graphs; Grams {time.perf_counter() - t:.0f}s; C in 1e-3..1e6; seeds {seeds}",
          flush=True)
    scores = {}
    for label, Ks in models.items():
        scores[label] = np.array([nested_scores(Ks, y, s) for s in seeds])        # seeds x folds
        per_seed = scores[label].mean(1)
        print(f"  {label:48s} {per_seed.mean():.3f} ± {per_seed.std():.3f} over seeds", flush=True)
    base = scores["WL bonds (h in CV)"].ravel()
    out = {"dataset": name, "seeds": seeds, "C_grid": C_GRID,
           "scores": {k: v.tolist() for k, v in scores.items()}, "tests": {}}
    print("  paired vs WL bonds (all seed x fold pairs):")
    for label, sc in scores.items():
        if label.startswith("WL"):
            continue
        d = sc.ravel() - base
        k = len(d); r = 1 / 4                                   # test/train ratio for 5-fold CV
        var = d.var(ddof=1)
        t_nb = d.mean() / np.sqrt((1 / k + r) * var) if var > 0 else np.inf
        p_nb = 2 * stats.t.sf(abs(t_nb), k - 1)
        p_w = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        out["tests"][label] = dict(mean_diff=float(d.mean()), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                                   p_wilcoxon=float(p_w), p_nadeau_bengio=float(p_nb))
        print(f"    {label:48s} diff {d.mean():+.3f}  wins/losses {(d > 0).sum()}/{(d < 0).sum()} of {k}  "
              f"Wilcoxon p={p_w:.3f}  corrected t-test p={p_nb:.3f}", flush=True)
    json.dump(out, open(Path(__file__).resolve().parents[1] / f"norm_check/md_paired_{name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
