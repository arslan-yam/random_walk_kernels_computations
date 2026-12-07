"""Unlabeled Gram: deterministic truncated walk moments (gram_series) vs MCRWK."""
import sys, time
import numpy as np
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from exps.common import load_tu
from src.benchmark import build_inputs, KernelConfig, compute_kernel
from src.gram import matrix_errors

root = str(REPO / "tu_datasets")
names = sys.argv[1].split(",")
ms = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [100, 1000]
with_direct = "direct" in sys.argv[3:]
for name in names:
    graphs, y, task, _ = load_tu(name, root_dir=root, edge_labels=False)
    Ps, vs, ws = build_inputs(graphs, "normal", labeled=False, seed=42)
    out = {}
    for tol in (1e-10, 1e-4):
        cfg = KernelConfig(kind="geom", lmbd=0.7, solver_tol=tol)
        t = time.perf_counter(); G = compute_kernel("series", Ps, vs, ws, cfg); out[f"series tol={tol:g}"] = (time.perf_counter() - t, G)
    ref = out["series tol=1e-10"][1]
    if with_direct:
        cfg = KernelConfig(kind="geom", lmbd=0.7)
        t = time.perf_counter(); Gd = compute_kernel("direct", Ps, vs, ws, cfg); td = time.perf_counter() - t
        e = matrix_errors(Gd, ref)
        print(f"{name}: direct {td:.1f}s; series(1e-10) vs direct: mean_rel={e['mean_rel']:.2e} max_rel={e['max_rel']:.2e}")
        ref = Gd
    for m in ms:
        cfg = KernelConfig(kind="geom", lmbd=0.7, n_samples_mc=m)
        t = time.perf_counter(); G = compute_kernel("mc", Ps, vs, ws, cfg, seed=0); out[f"MCRWK m={m}"] = (time.perf_counter() - t, G)
    print(f"{name} ({len(graphs)} graphs, mean N={np.mean([len(g) for g in graphs]):.1f})")
    for key, (sec, G) in out.items():
        e = matrix_errors(ref, G)
        print(f"   {key:18s} time {sec:9.3f}s   mean rel err {e['mean_rel']:.2e}")
