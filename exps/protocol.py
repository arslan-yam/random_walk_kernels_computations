"""Evaluation protocol of the TMLR experiments (one for all methods).

Unit-diagonal Gram; nested CV (outer x inner folds) in which the inner CV picks
the kernel (c, sigma, h, ... of one method family) together with the SVM
penalty C (and the SVR epsilon on standardized targets); seeds 41-43, the same
splits for every method (they depend only on the seed). Graphs whose diagonal
entry is not positive (possible for unbiased Monte Carlo diagonals) get a zero
row and a unit diagonal; their number is reported.
"""

from pathlib import Path
import json
import os
import sys

import numpy as np
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exps import common  # noqa: E402

SEEDS = (41, 42, 43)
C_VALUES = (1e-3, 1e-2, 1e-1, 1., 10., 100., 1e3, 1e4)
EPS_VALUES = (0.01, 0.1, 0.5)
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


def score(res):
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
