"""Evaluation protocol of the TMLR experiments (one for all methods).

Unit-diagonal Gram; nested CV (outer x inner folds) in which the inner CV picks
the kernel (c, sigma, h, ... of one method family) together with the SVM
penalty C (and the SVR epsilon on standardized targets); seeds 41-43, the same
splits for every method (they depend only on the seed). Graphs whose diagonal
entry is not positive (possible for unbiased Monte Carlo diagonals) get a zero
row and a unit diagonal; their number is reported.

Datasets with a fixed benchmark split (LRGB Peptides, Dataset.split: 0 train, 1 valid,
2 test) use fixed_split() instead: the valid part picks the kernel and the penalty, the
test part is reported, as in LRGB. Peptides-func (10 binary tasks): one-vs-rest SVC per task,
C per task, the kernel by the mean valid AP; score = mean test AP over tasks. Peptides-struct
(11 standardized targets): kernel ridge regression (one eigendecomposition per kernel gives
every target and ridge), ridge per target, the kernel by the mean valid MAE; score = mean
test MAE over targets.
"""

from pathlib import Path
import json
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exps import common  # noqa: E402

SEEDS = (41, 42, 43)
C_VALUES = (1e-3, 1e-2, 1e-1, 1., 10., 100., 1e3, 1e4)
EPS_VALUES = (0.01, 0.1, 0.5)
RIDGE_VALUES = (1e-4, 1e-3, 1e-2, 1e-1, 1., 10., 100.)
CS = (0.05, 0.1, 0.2, 0.3, 0.5)


def unit(K):
    """K_ij / sqrt(K_ii K_jj); rows with K_ii <= 0 become zero with unit diagonal. Returns (U, bad)."""
    K = 0.5 * (K + K.T)
    d = np.diag(K).copy()
    bad = ~(d > 0) | ~np.isfinite(d)
    s = np.sqrt(np.where(bad, 1.0, d))
    U = K / np.outer(s, s)
    U[bad, :] = 0.0
    U[:, bad] = 0.0
    U[bad, bad] = 1.0
    return U, int(bad.sum())


def nested(Ks, y, task, seed, n_splits=10, inner_splits=3, c_values=C_VALUES, eps_values=EPS_VALUES):
    """Nested CV over (kernel index, C[, eps]) on unit-diagonal Grams; returns the summary dict.

    "selected_kernel" lists the inner-CV choice of every outer fold.
    """
    Us = [unit(K)[0] for K in Ks]
    if task == "classification":
        grid = [(i, C) for i in range(len(Us)) for C in c_values]

        def fit(train, test, j):
            i, C = grid[int(j)]
            U = Us[i]
            return SVC(C=C, kernel="precomputed").fit(U[np.ix_(train, train)], y[train]).predict(U[np.ix_(test, train)])
        cand = list(range(len(grid)))
    else:
        grid = [(i, C, e) for i in range(len(Us)) for C in c_values for e in eps_values]

        def fit(train, test, j):
            i, C, e = grid[int(j[0])]
            U = Us[i]
            return common._svr_predict(U[np.ix_(train, train)], y[train], U[np.ix_(test, train)], C, e)
        cand = [(j,) for j in range(len(grid))]
    res = common.nested_cv(y, task, cand, fit, n_splits=n_splits, n_repeats=1, inner_splits=inner_splits, seed=seed)
    sel = res.pop("selected_cs", None) or [p[0] for p in res.pop("selected_c_epsilon")]
    res["selected_kernel"] = [int(grid[int(j)][0]) for j in sel]
    res["selected_C"] = [float(grid[int(j)][1]) for j in sel]
    res["n_bad_diagonal"] = max(unit(K)[1] for K in Ks)
    return res


def fixed_split(Ks, y, task, split, c_values=C_VALUES, ridge_values=RIDGE_VALUES):
    """Valid-selected test score on a fixed train / valid / test split (see the module docstring).

    Returns the summary dict: "score" (test, at the valid-selected kernel), "valid", the
    selected kernel index and per-target penalty, and the test score of every kernel with its
    own valid-selected penalties ("per_kernel").
    """
    tr, va, te = (np.flatnonzero(split == k) for k in range(3))
    Y = np.asarray(y).reshape(len(y), -1)
    per_kernel = []
    for K in Ks:
        U, bad = unit(K)
        Utr = U[np.ix_(tr, tr)]
        if task == "multilabel":
            valid, test, pen = [], [], []
            for t in range(Y.shape[1]):
                best = None
                for C in c_values:
                    m = SVC(C=C, kernel="precomputed").fit(Utr, Y[tr, t])
                    v = average_precision_score(Y[va, t], m.decision_function(U[np.ix_(va, tr)]))
                    if best is None or v > best[0]:
                        best = (v, C, average_precision_score(Y[te, t], m.decision_function(U[np.ix_(te, tr)])))
                valid.append(best[0]); pen.append(best[1]); test.append(best[2])
            per_kernel.append({"valid": float(np.mean(valid)), "test": float(np.mean(test)), "penalty": pen,
                               "valid_per_target": valid, "test_per_target": test, "n_bad_diagonal": bad})
        elif task == "multiregression":
            lam, Q = np.linalg.eigh(Utr)
            QtY = Q.T @ Y[tr]
            Uva, Ute = U[np.ix_(va, tr)] @ Q, U[np.ix_(te, tr)] @ Q
            err_va, err_te = [], []
            for r in ridge_values:
                coef = QtY / (np.maximum(lam, 0.0) + r)[:, None]
                err_va.append(np.abs(Uva @ coef - Y[va]).mean(0))
                err_te.append(np.abs(Ute @ coef - Y[te]).mean(0))
            err_va, err_te = np.array(err_va), np.array(err_te)      # (ridge, target)
            j = err_va.argmin(0)
            cols = np.arange(Y.shape[1])
            per_kernel.append({"valid": float(err_va[j, cols].mean()), "test": float(err_te[j, cols].mean()),
                               "penalty": [ridge_values[i] for i in j],
                               "valid_per_target": err_va[j, cols].tolist(), "test_per_target": err_te[j, cols].tolist(),
                               "n_bad_diagonal": bad})
        else:
            raise ValueError(f"fixed_split supports multilabel and multiregression, not {task}")
    better = max if task == "multilabel" else min
    i = per_kernel.index(better(per_kernel, key=lambda r: r["valid"]))
    return {"score": per_kernel[i]["test"], "valid": per_kernel[i]["valid"], "selected_kernel": i,
            "metric": "AP" if task == "multilabel" else "MAE", "per_kernel": per_kernel,
            "sizes": [int(len(tr)), int(len(va)), int(len(te))]}


def score(res):
    if "score" in res:
        return res["score"]
    return res["mean_accuracy"] if "mean_accuracy" in res else res["mean_rmse"]


def errors(K, K_exact):
    """Errors of the unit-diagonal Gram: relative Frobenius and relative to the spread of the exact one."""
    U, _ = unit(K)
    E, _ = unit(K_exact)
    diff = np.linalg.norm(U - E)
    return {"rel_fro": float(diff / np.linalg.norm(E)),
            "rel_spread": float(diff / max(np.linalg.norm(E - E.mean()), 1e-300)),
            "raw_rel_fro": float(np.linalg.norm(K - K_exact) / max(np.linalg.norm(K_exact), 1e-300))}


class Results:
    """JSON file of rows, rewritten atomically after every row; finished keys are skipped on resume."""

    def __init__(self, path, meta):
        self.path = Path(path)
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
        else:
            self.data = {"meta": meta, "rows": []}
        self.data.setdefault("runs", []).append({"started": common.datetime.now(common.timezone.utc).isoformat(),
                                                 "host": os.uname().nodename,
                                                 "slurm_job": os.environ.get("SLURM_JOB_ID")})
        self.save()

    def done(self, **key):
        return any(all(r.get(k) == v for k, v in key.items()) for r in self.data["rows"])

    def add(self, row):
        self.data["rows"].append(row)
        self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, allow_nan=False, default=float) + "\n")
        tmp.replace(self.path)


def single_thread_note():
    return {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
