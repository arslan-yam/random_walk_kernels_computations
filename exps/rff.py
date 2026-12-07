"""TMLR continuous-attribute experiment: RWK with a Gaussian vertex kernel, exact vs. RFF (walk / matvec) vs. WL.

Kernel: geometric RWK on the given graph (W = A), uniform v = w, vertex kernel
g(x, x') = exp(-|x - x'|^2 / (2 sigma^2)) [* 1[lab(x) = lab(x')] with --with-labels],
lambda = c / rho_max^2. Attributes are standardized per dimension over the dataset;
sigma = f * median within-graph distance, f in --sigma-factors. Kernel grid: c x f
(chosen in the inner CV with C, as every family in exps.protocol).

Families:
  exact   Gauss-Lanczos on dense product graphs (src.exact.vertex_kernel_grams), all c per sigma;
          cached in results/tmlr/exact/ and the reference for the errors of the others.
  walk    src.mcrwk_rff.walk_features: one walk per graph and replica, O(K d) per walk;
          beta for the largest c, smaller c by reweighting the same walks; both diagonals.
  matvec  src.mcrwk_rff.matvec_features: exact walk sums given the frequencies,
          stratified lengths; one run per (c, sigma); PSD.
  wl      WL subtree on the given graph (vertex labels if present, else constant colours).

    python exps/rff.py --dataset Letter-med --family exact
    python exps/rff.py --dataset Letter-med --family walk --m 1000
"""

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from exps import protocol
from src import datasets, exact, mcrwk, mcrwk_rff, utils, variance, wl
from src.benchmark import runtime_metadata

RESULTS = Path("results/tmlr")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--root", default="tu_datasets")
    p.add_argument("--family", choices=["exact", "walk", "matvec", "wl"], required=True)
    p.add_argument("--with-labels", action="store_true", help="Multiply g by 1[same vertex label].")
    p.add_argument("--cs", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    p.add_argument("--sigma-factors", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    p.add_argument("--seeds", type=int, nargs="+", default=list(protocol.SEEDS))
    p.add_argument("--outer", type=int, default=10)
    p.add_argument("--inner", type=int, default=3)
    p.add_argument("--m", type=int, default=1000)
    p.add_argument("--beta", default="auto")
    p.add_argument("--hs", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--max-graphs", type=int)
    p.add_argument("--max-nodes-exact", type=int, default=150,
                   help="Refuse the dense exact family above this many vertices per graph.")
    p.add_argument("--output")
    return p.parse_args(argv)


def inputs(a):
    data = datasets.load(a.dataset, a.root)
    if a.max_graphs and a.max_graphs < len(data.graphs):
        data = datasets.subset(data, np.sort(np.random.default_rng(0).choice(len(data.graphs), a.max_graphs, replace=False)))
    if data.info["vertex_attributes"] is None:
        raise SystemExit(f"{a.dataset} has no vertex attributes")
    if a.with_labels and not data.info["vertex_labels"]:
        raise SystemExit(f"{a.dataset} has no vertex labels")
    allX = np.concatenate([g.X for g in data.graphs])
    mean, sd = allX.mean(0), allX.std(0)
    Xs = [(g.X - mean) / np.where(sd > 0, sd, 1.0) for g in data.graphs]
    rng = np.random.default_rng(0)
    dists = []
    for X in Xs:
        if len(X) > 1:
            i = rng.integers(len(X), size=min(200, len(X) ** 2))
            j = rng.integers(len(X), size=len(i))
            keep = i != j
            dists.append(np.linalg.norm(X[i[keep]] - X[j[keep]], axis=1))
    med = float(np.median(np.concatenate(dists)))
    Ws = datasets.walk_matrices(data, "A", "none")
    vs, ws = datasets.boundary(data, "uniform")
    rho = utils.rho_max(Ws)
    labs = [g.vlab for g in data.graphs] if a.with_labels else None
    y = data.y.astype(float) if data.task == "regression" else data.y
    setup = {**data.info, "median_distance": med, "rho_max": rho}
    return data, Ws, Xs, labs, vs, ws, rho, med, y, setup


def exact_path(a):
    sub = "" if a.max_graphs is None else f"_sub{a.max_graphs}"
    return RESULTS / "exact" / f"{a.dataset}_rff{'_lab' if a.with_labels else ''}{sub}.npz"


def key(f, c):
    return f"s{f:g}_c{c:g}"


def grid(a):
    return [(f, c) for f in a.sigma_factors for c in a.cs]


def family_exact(a, data, Ws, Xs, labs, rho, med):
    path = exact_path(a)
    if path.exists():
        z = np.load(path)
        return {"all": ([z[key(f, c)] for f, c in grid(a)], float(z["sec"]), {})}
    if max(g.n for g in data.graphs) > a.max_nodes_exact:
        raise SystemExit(f"dense exact kernel refused: graphs up to {max(g.n for g in data.graphs)} vertices")
    dense = [W.toarray()[None] for W in Ws]
    t0 = time.perf_counter()
    out = {}
    for f in a.sigma_factors:
        Ks = exact.vertex_kernel_grams(dense, exact.gaussian_sqrt(Xs, f * med, labs), [c / rho ** 2 for c in a.cs])
        out.update({key(f, c): K for c, K in zip(a.cs, Ks)})
    sec = time.perf_counter() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, sec=sec, **out)
    return {"all": ([out[key(f, c)] for f, c in grid(a)], sec, {})}


def label_proposal(data):
    counts = np.bincount(np.concatenate([g.vlab for g in data.graphs]))
    return counts / counts.sum()


def family_walk(a, data, Ws, Xs, labs, vs, ws, rho, med, seed):
    cmax = max(a.cs)
    q = label_proposal(data) if labs is not None else None
    lam_max = cmax / rho ** 2
    if a.beta == "auto":
        factor = 1.5 / (q[q > 0].min() if q is not None else 1.0)
        choice = variance.choose_beta(Ws, lam_max, step_factor=factor, seed=seed)
    else:
        choice = {"beta": float(a.beta), "mode": "fixed"}
    t0 = time.perf_counter()
    out = {"biased": [], "unbiased": []}
    for i, f in enumerate(a.sigma_factors):
        sample = mcrwk_rff.walk_features(Ws, Xs, vs, ws, lam_max, f * med, a.m, choice["beta"],
                                         seed=seed * 1000 + i, vlabs=labs, q=q)
        for c in a.cs:
            s = mcrwk.reweight(sample, (c / cmax) ** (np.arange(sample.cross_by_length.shape[1]) / 2))
            B = s.scale * (s.features @ s.features.T)
            U = B.copy()
            np.fill_diagonal(U, s.diagonal)
            out["biased"].append(B)
            out["unbiased"].append(U)
    sec = time.perf_counter() - t0
    return {d: (Ks, sec, {"beta": choice}) for d, Ks in out.items()}


def family_matvec(a, data, Ws, Xs, labs, vs, ws, rho, med, seed):
    q = label_proposal(data) if labs is not None else None
    t0 = time.perf_counter()
    Ks = []
    for i, (f, c) in enumerate(grid(a)):
        F = mcrwk_rff.matvec_features(Ws, Xs, vs, ws, c / rho ** 2, f * med, a.m, c, seed=seed * 1000 + i,
                                      vlabs=labs, q=q)
        Ks.append(F @ F.T)
    return {"psd": (Ks, time.perf_counter() - t0, {})}


def main(argv=None):
    a = parse_args(argv)
    fam = {"exact": "exact", "walk": f"walk_m{a.m}_b{a.beta}", "matvec": f"matvec_m{a.m}", "wl": "wl"}[a.family]
    sub = "" if a.max_graphs is None else f"_sub{a.max_graphs}"
    path = Path(a.output) if a.output else RESULTS / "rff" / a.dataset / f"{'lab_' if a.with_labels else ''}{fam}{sub}.json"
    data, Ws, Xs, labs, vs, ws, rho, med, y, setup = inputs(a)
    print(f"== {a.dataset} RFF family={fam}: {len(y)} graphs, median distance {med:.3g}, rho_max {rho:.3g}", flush=True)
    results = protocol.Results(path, {"args": vars(a), "setup": setup, "runtime": runtime_metadata(),
                                      "threads": protocol.single_thread_note()})
    reference = None
    if a.family != "exact" and exact_path(a).exists():
        z = np.load(exact_path(a))
        reference = [z[key(f, c)] for f, c in grid(a)]
    names = [f"h{h}" for h in a.hs] if a.family == "wl" else [key(f, c) for f, c in grid(a)]
    seeded = a.family in ("walk", "matvec")
    built = None
    for seed in a.seeds:
        if seeded or built is None:
            if seeded and results.done(seed=seed, selection="cv"):
                continue
            t0 = time.perf_counter()
            if a.family == "exact":
                built = family_exact(a, data, Ws, Xs, labs, rho, med)
            elif a.family == "walk":
                built = family_walk(a, data, Ws, Xs, labs, vs, ws, rho, med, seed)
            elif a.family == "matvec":
                built = family_matvec(a, data, Ws, Xs, labs, vs, ws, rho, med, seed)
            else:
                grams, sec = wl.grams(data.graphs, tuple(a.hs), use_vertex=a.with_labels or data.info["vertex_labels"])
                built = {"all": ([grams[h] for h in a.hs], sec, {})}
            print(f"  seed {seed}: Grams in {time.perf_counter() - t0:.1f}s", flush=True)
        for diagonal, (Ks, sec, info) in built.items():
            errs = None
            if reference is not None and a.family != "wl":
                errs = {n: protocol.errors(K, R) for n, K, R in zip(names, Ks, reference)}
            for selection, idx in [("cv", list(range(len(Ks))))] + [(n, [i]) for i, n in enumerate(names)]:
                if results.done(seed=seed, selection=selection, diagonal=diagonal):
                    continue
                t0 = time.perf_counter()
                res = protocol.nested([Ks[i] for i in idx], y, data.task, seed, a.outer, a.inner)
                results.add({"seed": seed, "selection": selection, "diagonal": diagonal, "score": protocol.score(res),
                             "result": res, "gram_sec": sec, "eval_sec": time.perf_counter() - t0, "info": info,
                             "errors": errs if selection == "cv" else None})
                if selection == "cv":
                    print(f"  seed {seed} {diagonal:8s}: {protocol.score(res):.4f}", flush=True)
    print(f"saved {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
