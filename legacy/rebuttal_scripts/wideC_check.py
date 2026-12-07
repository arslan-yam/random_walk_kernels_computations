"""The same wide C grid (1e-3..1e6) for the baselines: WL subtree and MCRWK at m = 1e4 (MUTAG).
Protocol of Table 4 otherwise (unit diagonal, nested CV 5x3, seeds 41-43; MC seed = CV seed, as mcrwk_A_svm.py).
usage: python wideC_check.py wl DATASET[,...] | python wideC_check.py mc
"""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import norm_check as nc
import wl_baseline as wl

PAPER_C = list(nc.C_VALUES)
WIDE_C = PAPER_C + [1e3, 1e4, 1e5, 1e6]


def both(make_K, label, y, task, rows, **meta):
    res = {}
    for tag, grid in (("C<=1e2", PAPER_C), ("C<=1e6", WIDE_C)):
        nc.C_VALUES = grid
        res[tag] = [nc.nested(make_K(s), y, task, s)[0] for s in nc.SEEDS]
    nc.C_VALUES = PAPER_C
    rows.append(dict(model=label, **meta, **res))
    print(f"  {label:44s} C<=1e2: {np.mean(res['C<=1e2']):.3f}   C<=1e6: {np.mean(res['C<=1e6']):.3f}", flush=True)


rows = []
if sys.argv[1] == "wl":
    for name in sys.argv[2].split(","):
        graphs, y, task, idx = nc.load(name, None)
        node_lab = np.loadtxt(f"{nc.ROOT}/{name}/{name}_node_labels.txt", dtype=int, ndmin=1)
        print(f"== {name}", flush=True)
        for variant in ("edge", "vertex+edge"):
            Ks = wl.grams(wl.wl_features(graphs, node_lab, variant != "edge", True, 5))
            both(lambda s: [Ks[h] for h in wl.H_VALUES], f"WL ({variant}), h in CV", y, task, rows, dataset=name)
            json.dump(rows, open(REPO / "rebuttal/norm_check/wideC_wl.json", "w"), indent=1)
else:
    from src import mcrwk, utils
    from src.benchmark import build_inputs
    graphs, y, task, idx = nc.load("MUTAG", None)
    Ps, vs, ws = build_inputs(graphs, "uniform", True, 42)
    As = [nc.adjacency(g, True) for g in graphs]
    cnt = {}
    for A in As:
        for l, M in A.items():
            cnt[l] = cnt.get(l, 0) + M.nnz
    q = {l: v / sum(cnt.values()) for l, v in cnt.items()}
    settings = json.load(open(REPO / "rebuttal/norm_check/mcrwk_A_svm_MUTAG.json"))["settings"]
    print("== MUTAG, MCRWK m=1e4, unbiased diagonal", flush=True)
    for label, cfg in [("paper: P, lam=0.7, mu/C, q uniform", None)] + \
                      [(f"A, c={c}, beta={b:.2f}, q~p", (lam, b)) for c, lam, b, _ in settings if c in (0.5, 0.7)]:
        cache = {}
        def make(s, cfg=cfg, cache=cache):
            if s not in cache:
                if cfg is None:
                    cache[s] = mcrwk.random_walk_kernel_mc_labeled_dataset(Ps, vs, ws, utils.mu_func_gen("geom", 0.7),
                               "geom", n_length_samples=10000, n_label_samples_per_length=1, q_sampling_kind="uniform",
                               seed=s, diagonal="unbiased")
                else:
                    lam, b = cfg
                    cache[s] = mcrwk.random_walk_kernel_mc_labeled_dataset(As, vs, ws, utils.mu_func_gen("geom", lam),
                               "geom", n_length_samples=10000, n_label_samples_per_length=1, q_sampling_kind=q, seed=s,
                               diagonal="unbiased", length_beta=b, row_normalized=False)
            return [cache[s]]
        both(make, label, y, task, rows, dataset="MUTAG", m=10000)
        json.dump(rows, open(REPO / "rebuttal/norm_check/wideC_mc.json", "w"), indent=1)
