"""Pilot of the MCRWK sampling schemes (src.sampling) on one TU dataset: error vs the exact Gram,
nested-CV accuracy and time, for every scheme x prefix x head k0 x m x seed, both diagonals.

Schemes: iid (A1, the current MCRWK with label-frequency q), markov (A2), emp (A3),
free (B1) with sketch<D> (B2) from the same walks; --prefix 0 1 and --k0s -1 1 (A4: exact
lengths <= k0) are crossed with every scheme. Lengths K = k0 + 1 + Geom(beta) with one beta per
dataset (src.variance.choose_beta for the largest c and the label-frequency q, as exps/predict.py),
c in --cs from the same walks (reweighting), W = A by default.

The exact Grams come from (or go to) the cache of exps/predict.py (results/tmlr/exact/).
Rows: results/tmlr/pilot/<dataset>/<labels>_<W>_<schemes>[_sub<n>].json, keyed by
(variant, prefix, k0, m, seed, diagonal); a requeued job resumes.

    python exps/pilot_sampling.py --dataset MUTAG --labels edge --ms 1000
    python exps/pilot_sampling.py --dataset NCI1 --labels vertex --max-graphs 1000 --schemes markov free
"""

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from exps import predict, protocol
from src import mcrwk, sampling, variance
from src.benchmark import runtime_metadata

RESULTS = Path("results/tmlr")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--root", default="tu_datasets")
    p.add_argument("--labels", default="edge")
    p.add_argument("--matrix", default="A", choices=["A", "P"])
    p.add_argument("--cs", type=float, nargs="+", default=list(protocol.CS))
    p.add_argument("--seeds", type=int, nargs="+", default=list(protocol.SEEDS))
    p.add_argument("--ms", type=int, nargs="+", default=[1000, 10000])
    p.add_argument("--schemes", nargs="+", default=["iid", "markov", "emp", "free"],
                   choices=list(sampling.SHARED) + ["free"])
    p.add_argument("--prefix", type=int, nargs="+", default=[0, 1], choices=[0, 1])
    p.add_argument("--k0s", type=int, nargs="+", default=[-1, 1, 2], help="-1 = no exact head (A4 off)")
    p.add_argument("--sketch-dims", type=int, nargs="*", default=[1024])
    p.add_argument("--eps", type=float, default=0.01, help="uniform share of every markov step")
    p.add_argument("--emp-eps", type=float, default=0.1, help="markov share of the empirical prefix law")
    p.add_argument("--n-pilot", type=int, default=10000)
    p.add_argument("--k-pilot", type=int, default=30)
    p.add_argument("--beta", default="auto")
    p.add_argument("--outer", type=int, default=10)
    p.add_argument("--inner", type=int, default=3)
    p.add_argument("--max-graphs", type=int)
    p.add_argument("--chunk-nodes", type=int, default=400)
    p.add_argument("--no-eval", action="store_true", help="Errors and times only (no SVM).")
    p.add_argument("--exact-only", action="store_true", help="Compute (cache) the exact Grams and stop.")
    p.add_argument("--output")
    return p.parse_args(argv)


def predict_args(a):
    argv = ["--dataset", a.dataset, "--root", a.root, "--labels", a.labels, "--matrix", a.matrix,
            "--family", "exact", "--chunk-nodes", str(a.chunk_nodes), "--cs", *map(str, a.cs)]
    if a.max_graphs:
        argv += ["--max-graphs", str(a.max_graphs)]
    return predict.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    pa = predict_args(a)
    data, mats, vs, ws, rho, y, setup = predict.load_inputs(pa)
    labeled = isinstance(mats[0], dict)
    sub = "" if a.max_graphs is None else f"_sub{a.max_graphs}"
    path = Path(a.output) if a.output else \
        RESULTS / "pilot" / a.dataset / f"{a.labels}_{a.matrix}_{'-'.join(a.schemes)}{sub}.json"
    print(f"== pilot {a.dataset} labels={a.labels} W={a.matrix}: {len(y)} graphs, rho_max {rho:.4g}", flush=True)
    reference = predict.load_exact(pa)
    if reference is None or any(c not in reference for c in a.cs):
        t0 = time.perf_counter()
        predict.family_exact(pa, mats, vs, ws, rho)
        reference = predict.load_exact(pa)
        print(f"  exact Grams in {time.perf_counter() - t0:.1f}s", flush=True)
    if a.exact_only:
        return 0
    cmax = max(a.cs)
    lam_max = cmax / rho ** 2 if a.matrix == "A" else cmax
    n_labels = (max(max(W) for W in mats if W) + 1) if labeled else 1
    if a.beta == "auto":
        q = None
        if labeled:
            labels = sorted(set().union(*(W.keys() for W in mats)))
            q = dict(zip(labels, mcrwk.q_sampling_dataset(mats, labels, "label_freq")))
        choice = variance.choose_beta(mats, lam_max, q, seed=0)
    else:
        choice = {"beta": float(a.beta), "mode": "fixed"}
    beta = choice["beta"]
    setup.update(n_labels=n_labels, beta=choice)
    print(f"  beta {beta:.3g} ({choice.get('mode')}), {n_labels} labels", flush=True)
    results = protocol.Results(path, {"args": vars(a), "setup": setup, "runtime": runtime_metadata(),
                                      "threads": protocol.single_thread_note()})
    for seed in ([] if a.no_eval else a.seeds):                  # reference score of the exact kernel
        key = dict(variant="exact", prefix=-1, k0=-1, m=0, seed=seed, diagonal="exact")
        if not results.done(**key):
            t0 = time.perf_counter()
            r = protocol.nested([reference[c] for c in a.cs], y, data.task, seed, a.outer, a.inner)
            results.add({**key, "score": protocol.score(r), "result": r, "eval_sec": time.perf_counter() - t0})
            print(f"  exact s{seed}: score {protocol.score(r):.4f}", flush=True)
    for m in a.ms:
        for scheme in a.schemes:
            names = [scheme] if scheme != "free" else ["free"] + [f"sketch{D}" for D in a.sketch_dims]
            for prefix in a.prefix:
                for k0 in a.k0s:
                    for seed in a.seeds:
                        key = dict(prefix=prefix, k0=k0, m=m, seed=seed)
                        if all(results.done(variant=n, diagonal=d, **key) for n in names for d in ("biased", "unbiased")):
                            continue
                        try:
                            res, times, diag = sampling.build(
                                scheme, mats, vs, ws, rho, a.cs, m, beta, k0=k0, prefix=bool(prefix), seed=seed,
                                eps=a.eps, emp_eps=a.emp_eps, n_pilot=a.n_pilot, k_pilot=a.k_pilot,
                                sketch_dims=tuple(a.sketch_dims), n_labels=n_labels)
                        except (FloatingPointError, MemoryError) as exc:
                            for n in names:
                                for d in ("biased", "unbiased"):
                                    results.add({"variant": n, "diagonal": d, **key, "failed": repr(exc)})
                            print(f"  {scheme} pre{prefix} k{k0} m{m} s{seed}: FAILED {exc!r}", flush=True)
                            continue
                        for n in names:
                            for d in ("biased", "unbiased"):
                                if results.done(variant=n, diagonal=d, **key):
                                    continue
                                Ks = [res[n][c][d] for c in a.cs]
                                errs = {f"{c:g}": protocol.errors(K, reference[c]) for c, K in zip(a.cs, Ks)}
                                row = {"variant": n, "diagonal": d, **key, "times": times, "diagnostics": diag,
                                       "errors": errs, "beta": beta}
                                if not a.no_eval:
                                    t0 = time.perf_counter()
                                    r = protocol.nested(Ks, y, data.task, seed, a.outer, a.inner)
                                    row.update(score=protocol.score(r), result=r, eval_sec=time.perf_counter() - t0)
                                results.add(row)
                                spread = np.median([e["rel_spread"] for e in errs.values()])
                                print(f"  {n:11s} pre{prefix} k{k0:2d} m{m:6d} s{seed} {d:8s}: rel_spread {spread:.3f}"
                                      + (f"  score {row['score']:.4f}" if "score" in row else "")
                                      + f"  walk+gram {times['walk_gram_sec']:.1f}s", flush=True)
    print(f"saved {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
