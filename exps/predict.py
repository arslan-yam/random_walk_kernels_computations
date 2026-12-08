"""TMLR prediction experiment: one method family on one TU dataset, all c (and h, k0, ...) at once.

Families (--family), all on the same inputs (W = A or P, labels as in src.datasets):
  exact   exact geometric RWK for every c from one pass over walk lengths (src.exact);
          the Grams are cached in results/tmlr/exact/ and give the errors of the other families.
          Labeled exact Grams of large datasets can be split over jobs: --parts n --part k
          writes one part; --merge then sums the parts and evaluates.
  mc      MCRWK with m columns (--m). Lengths ~ (1-beta) beta^k with weights mu_K / pi_K;
          beta is chosen for the largest c (src.variance.choose_beta) and the walks
          are reused for every smaller c by reweighting (src.mcrwk.reweight), so the
          time covers all c, like the exact family. Both diagonals are evaluated:
          biased (PSD) and unbiased (replica cross products).
  gvoys   GVoys with --n-samples-gvoys outer samples and --anchor-fraction r/N; one run per c.
          Labeled GVoys needs symmetric label matrices, so only --labels edge.
  trunc   explicit truncated features up to length --k0 (src.truncation), all c.
  wl      Weisfeiler-Lehman subtree, h in 1..5 (vertex and/or edge labels as in --labels).

Evaluation (exps.protocol): unit diagonal, nested CV (--outer x --inner), the inner CV
picks c (or h) together with C; also every fixed c alone (lambda sensitivity).
Seeds 41-43 drive both the estimator and the CV splits. Results:
results/tmlr/predict/<dataset>/<labels>_<matrix>[_<weight>]_<family tag>.json, one row
per (seed, selection, diagonal), rewritten after every row; a requeued job resumes.

    python exps/predict.py --dataset MUTAG --labels edge --family exact
    python exps/predict.py --dataset MUTAG --labels edge --family mc --m 1000
"""

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from exps import protocol
from src import datasets, exact, gvoys, mcrwk, truncation, utils, variance, wl
from src.benchmark import runtime_metadata

RESULTS = Path("results/tmlr")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--root", default="tu_datasets")
    p.add_argument("--labels", choices=datasets.LABEL_MODES, default="none")
    p.add_argument("--matrix", choices=utils.MATRICES, default="A")
    p.add_argument("--edge-weight", choices=["none", "inv_dist", "gauss"], default="none",
                   help="Weighted W from the first edge attribute (MD datasets: distances).")
    p.add_argument("--edge-weight-scale", type=float, default=1.0, help="gauss: sigma = scale * median distance.")
    p.add_argument("--family", choices=["exact", "mc", "gvoys", "trunc", "wl"], required=True)
    p.add_argument("--cs", type=float, nargs="+", default=list(protocol.CS))
    p.add_argument("--seeds", type=int, nargs="+", default=list(protocol.SEEDS))
    p.add_argument("--outer", type=int, default=10)
    p.add_argument("--inner", type=int, default=3)
    p.add_argument("--m", type=int, default=1000)
    p.add_argument("--q", default="label_freq", choices=["uniform", "label_freq", "norm_fro", "norm_l1"])
    p.add_argument("--beta", default="auto", help="'auto' or a float in (0, 1)")
    p.add_argument("--n-samples-gvoys", type=int, default=100)
    p.add_argument("--anchor-fraction", type=float, default=1.0)
    p.add_argument("--p-halt", type=float, default=0.2)
    p.add_argument("--k0", type=int, default=3)
    p.add_argument("--hs", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--merge", action="store_true")
    p.add_argument("--chunk-nodes", type=int, default=400)
    p.add_argument("--max-graphs", type=int, help="Random subset (smoke tests only).")
    p.add_argument("--no-eval", action="store_true", help="Only build (and cache) the Grams.")
    p.add_argument("--output")
    return p.parse_args(argv)


def tag(a):
    base = f"{a.labels}_{a.matrix}" + ("" if a.edge_weight == "none" else f"_{a.edge_weight}{a.edge_weight_scale:g}")
    fam = {"exact": "exact", "mc": f"mc_m{a.m}_q{a.q}_b{a.beta}", "trunc": f"trunc_k{a.k0}",
           "gvoys": f"gvoys_s{a.n_samples_gvoys}_a{a.anchor_fraction:g}", "wl": "wl"}[a.family]
    sub = "" if a.max_graphs is None else f"_sub{a.max_graphs}"
    return base, fam + sub


def load_inputs(a):
    data = datasets.load(a.dataset, a.root)
    if a.max_graphs and a.max_graphs < len(data.graphs):
        idx = np.sort(np.random.default_rng(0).choice(len(data.graphs), a.max_graphs, replace=False))
        data = datasets.subset(data, idx)
    if a.labels not in datasets.available_label_modes(data):
        raise SystemExit(f"{a.dataset} has no '{a.labels}' labels (available: {datasets.available_label_modes(data)})")
    weight = None
    if a.edge_weight != "none":
        dist = np.concatenate([g.eattr[:, 0] for g in data.graphs if g.eattr is not None and len(g.edges)])
        sigma = a.edge_weight_scale * float(np.median(dist))
        weight = (lambda g: 1.0 / np.maximum(g.eattr[:, 0], 1e-12)) if a.edge_weight == "inv_dist" else \
                 (lambda g: np.exp(-g.eattr[:, 0] ** 2 / (2 * sigma ** 2)))
    t0 = time.perf_counter()
    mats = datasets.walk_matrices(data, a.matrix, a.labels, weight)
    vs, ws = datasets.boundary(data, "uniform")
    rho = utils.rho_max(mats) if a.matrix == "A" else 1.0
    setup = {"input_sec": time.perf_counter() - t0, "rho_max": rho, **data.info}
    if a.labels != "none":
        setup["n_arc_labels"] = len(set().union(*(m.keys() for m in mats)))
    y = data.y.astype(float) if data.task == "regression" else data.y
    return data, mats, vs, ws, rho, y, setup


def lam(a, c, rho):
    return utils.lambda_from_c(c, rho) if a.matrix == "A" else c


def exact_path(a):
    base, _ = tag(a)
    sub = "" if a.max_graphs is None else f"_sub{a.max_graphs}"
    name = datasets.SAME_GRAPHS.get(a.dataset, a.dataset)          # Peptides-struct reuses Peptides-func
    return RESULTS / "exact" / f"{name}_{base}{sub}.npz"


def load_exact(a):
    path = exact_path(a)
    if not path.exists():
        return None
    z = np.load(path)
    return {c: z[f"c{c:g}"] for c in a.cs if f"c{c:g}" in z.files}


# ----------------------------------------------------------------------------- families
def family_exact(a, mats, vs, ws, rho):
    path = exact_path(a)
    if a.merge:
        parts = sorted(path.parent.glob(path.stem + ".part*of*.npz"))
        if len(parts) != a.parts:
            raise SystemExit(f"found {len(parts)} of {a.parts} parts of {path.name}")
        zs = [np.load(f) for f in parts]
        grams = {c: sum(z[f"c{c:g}"] for z in zs) for c in a.cs}
        sec = sum(float(z["sec"]) for z in zs)
    elif path.exists():
        z = np.load(path)
        grams, sec = {c: z[f"c{c:g}"] for c in a.cs}, float(z["sec"])
    elif a.parts > 1 and path.with_name(f"{path.stem}.part{a.part}of{a.parts}.npz").exists():
        print("part already computed", flush=True)
        return None
    elif a.dataset in datasets.SAME_GRAPHS:
        raise SystemExit(f"{path} missing: compute it for {datasets.SAME_GRAPHS[a.dataset]} first "
                         f"({a.dataset} only reuses that Gram)")
    else:
        grams, info = exact.grams(mats, vs, ws, a.cs, rho, part=a.part, parts=a.parts, chunk_nodes=a.chunk_nodes) \
            if isinstance(mats[0], dict) else exact.grams(mats, vs, ws, a.cs, rho)
        sec = info["sec"]
        if a.parts > 1:
            out = path.with_name(f"{path.stem}.part{a.part}of{a.parts}.npz")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, sec=sec, **{f"c{c:g}": K for c, K in grams.items()})
            print(f"wrote part {out} ({sec:.0f}s)", flush=True)
            return None
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        np.savez_compressed(path, sec=sec, **{f"c{c:g}": K for c, K in grams.items()})
    return {"all": ([grams[c] for c in a.cs], sec, {})}


def family_mc(a, mats, vs, ws, rho, seed):
    labeled = isinstance(mats[0], dict)
    cmax = max(a.cs)
    lam_max = lam(a, cmax, rho)
    mu = utils.mu_func_gen("geom", lam_max)
    q = None
    if labeled:
        labels = sorted(set().union(*(m.keys() for m in mats)))
        q = dict(zip(labels, mcrwk.q_sampling_dataset(mats, labels, a.q)))
    if a.beta == "auto":
        choice = variance.choose_beta(mats, lam_max, q, seed=seed)
    else:
        choice = {"beta": float(a.beta), "mode": "fixed"}
    t0 = time.perf_counter()
    sample = mcrwk.random_walk_kernel_mc_features(mats, vs, ws, mu, "geom", n_length_samples=a.m,
        n_label_samples_per_length=1, n_walk_reps=1, q_sampling_kind=q if labeled else "uniform", seed=seed,
        labeled=labeled, length_beta=choice["beta"], row_normalized=a.matrix == "P")
    walk_sec = time.perf_counter() - t0
    out = {"biased": [], "unbiased": []}
    for c in a.cs:
        s = mcrwk.reweight(sample, (c / cmax) ** (np.arange(sample.cross_by_length.shape[1]) / 2))
        B = s.scale * (s.features @ s.features.T)
        U = B.copy()
        np.fill_diagonal(U, s.diagonal)
        out["biased"].append(B)
        out["unbiased"].append(U)
    sec = time.perf_counter() - t0
    info = {"beta": choice, "walk_sec": walk_sec, "q": None if q is None else {str(k): float(v) for k, v in q.items()}}
    return {d: (Ks, sec, info) for d, Ks in out.items()}


def family_gvoys(a, mats, vs, ws, rho, seed):
    labeled = isinstance(mats[0], dict)
    if labeled and a.labels != "edge":
        raise SystemExit("GVoys needs symmetric label matrices: use --labels edge or none")
    t0 = time.perf_counter()
    Ks = []
    for c in a.cs:
        X = gvoys.random_walk_kernel_gvoys_features(mats, vs, ws, labeled, anchor_fraction=a.anchor_fraction,
            kind="geom", lambda_coeff=lam(a, c, rho), p_halt=a.p_halt, nb_random_walks=a.n_samples_gvoys,
            seed=seed, row_normalized=a.matrix == "P")
        Ks.append(X @ X.T)
    return {"psd": (Ks, time.perf_counter() - t0, {})}


def family_trunc(a, mats, vs, ws, rho):
    grams, info = truncation.grams(mats, vs, ws, a.cs, a.k0, rho)
    return {"all": ([grams[c] for c in a.cs], info["sec"], info)}


def family_wl(a, data):
    use_vertex = a.labels in ("vertex", "composite")
    use_edge = a.labels in ("edge", "composite")
    grams, sec = wl.grams(data.graphs, tuple(a.hs), use_vertex, use_edge)
    return {"all": ([grams[h] for h in a.hs], sec, {"hs": a.hs})}


# ----------------------------------------------------------------------------- main
def main(argv=None):
    a = parse_args(argv)
    base, fam = tag(a)
    path = Path(a.output) if a.output else RESULTS / "predict" / a.dataset / f"{base}_{fam}.json"
    data, mats, vs, ws, rho, y, setup = load_inputs(a)
    print(f"== {a.dataset} labels={a.labels} W={a.matrix} family={fam}: {len(y)} graphs, rho_max {rho:.4g}", flush=True)
    seeded = a.family in ("mc", "gvoys")
    if a.family == "exact" and a.parts > 1 and not a.merge:
        family_exact(a, mats, vs, ws, rho)
        return 0
    results = protocol.Results(path, {"args": vars(a), "setup": setup, "runtime": runtime_metadata(),
                                      "threads": protocol.single_thread_note()})
    reference = load_exact(a) if a.family != "exact" else None
    kernels_named = a.hs if a.family == "wl" else a.cs
    built = None
    for seed in a.seeds:
        if seeded or built is None:
            if seeded and all(results.done(seed=seed, selection="cv" if data.split is None else "valid", diagonal=d)
                              for d in (("biased", "unbiased") if a.family == "mc" else ("psd",))):
                continue
            t0 = time.perf_counter()
            if a.family == "exact":
                built = family_exact(a, mats, vs, ws, rho)
            elif a.family == "mc":
                built = family_mc(a, mats, vs, ws, rho, seed)
            elif a.family == "gvoys":
                built = family_gvoys(a, mats, vs, ws, rho, seed)
            elif a.family == "trunc":
                built = family_trunc(a, mats, vs, ws, rho)
            else:
                built = family_wl(a, data)
            print(f"  seed {seed}: Grams in {time.perf_counter() - t0:.2f}s", flush=True)
        for diagonal, (Ks, sec, info) in built.items():
            errs = None
            if reference is not None and a.family != "wl":
                errs = {f"{c:g}": protocol.errors(K, reference[c]) for c, K in zip(a.cs, Ks) if c in reference}
            if a.no_eval:
                if not results.done(seed=seed, selection="none", diagonal=diagonal):
                    results.add({"seed": seed, "selection": "none", "diagonal": diagonal, "gram_sec": sec,
                                 "info": info, "errors": errs})
                continue
            if data.split is not None:                      # fixed benchmark split (LRGB): valid picks, test reported
                if results.done(seed=seed, selection="valid", diagonal=diagonal):
                    continue
                t0 = time.perf_counter()
                res = protocol.fixed_split(Ks, y, data.task, data.split)
                res["selected_name"] = kernels_named[res["selected_kernel"]]
                results.add({"seed": seed, "selection": "valid", "diagonal": diagonal, "score": res["score"],
                             "result": res, "gram_sec": sec, "eval_sec": time.perf_counter() - t0, "info": info,
                             "errors": errs})
                print(f"  seed {seed} {diagonal:8s} valid: test {res['metric']} {res['score']:.4f} "
                      f"(valid {res['valid']:.4f}, kernel {res['selected_name']:g})", flush=True)
                continue
            selections = [("cv", list(range(len(Ks))))] + [(f"{k:g}", [i]) for i, k in enumerate(kernels_named)]
            for selection, idx in selections:
                if results.done(seed=seed, selection=selection, diagonal=diagonal):
                    continue
                t0 = time.perf_counter()
                res = protocol.nested(Ks if selection == "cv" else [Ks[i] for i in idx], y, data.task, seed,
                                      a.outer, a.inner)
                row = {"seed": seed, "selection": selection, "diagonal": diagonal, "score": protocol.score(res),
                       "result": res, "gram_sec": sec, "eval_sec": time.perf_counter() - t0, "info": info,
                       "errors": errs if selection == "cv" else None}
                results.add(row)
                print(f"  seed {seed} {diagonal:8s} {selection:>4s}: {row['score']:.4f}"
                      + (f"  (kernels picked {sorted(set(res['selected_kernel']))})" if selection == "cv" else ""),
                      flush=True)
    print(f"saved {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
