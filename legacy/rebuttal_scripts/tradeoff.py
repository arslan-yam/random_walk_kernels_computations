"""Runtime-error trade-off for one labeled BA pair: CG/FPI tolerance, GVoys anchors, MCRWK m.

Reference: CG at 1e-10 (as in the paper). Same graphs/vectors as exps/scaling.py.
"""
import sys, time, json
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from exps import scaling, common
from src.benchmark import KernelConfig, build_inputs, method_seed

sizes = [int(x) for x in sys.argv[1].split(",")]
repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3
labeled = (sys.argv[3] if len(sys.argv) > 3 else "labeled") == "labeled"
out_path = sys.argv[4] if len(sys.argv) > 4 else "tradeoff.json"
args = SimpleNamespace(graph_type="ba", p_er=None, ba_m=2, ws_k=None, n_labels=3, n_graphs=2, graph_seed=0)
base = KernelConfig(kind="geom", lmbd=0.7, n_samples_gvoys=100, solver_tol=1e-10, max_iter=5000)

runs = [("cg", dict(solver_tol=t), f"CG tol={t:g}") for t in (1e-2, 1e-3, 1e-4, 1e-6)]
runs += [("fixed_point", dict(solver_tol=t), f"FPI tol={t:g}") for t in (1e-2, 1e-4)]
runs += [("gvoys", dict(anchor_fraction=a), f"GVoys anchors={a:g}N") for a in (1.0, 0.25, 0.05, 0.01)]
runs += [("mc", dict(n_samples_mc=m), f"MCRWK m={m}") for m in (100, 1000, 10000)]

rows = []
for n in sizes:
    for r in range(repeats):
        graphs = scaling.make_graphs(n, args, labeled, 10_000 * r)
        seed = 42 + r
        Ps, vs, ws = build_inputs(graphs, "normal", labeled, seed)
        t = time.perf_counter(); ref = scaling.pair_kernel("cg", Ps, vs, ws, base, method_seed(seed, "cg"), labeled)
        rows.append(dict(N=n, rep=r, name="CG tol=1e-10 (reference)", time=time.perf_counter() - t, rel=0.0))
        for method, kw, name in runs:
            cfg = replace(base, **kw).validate()
            t = time.perf_counter(); val = scaling.pair_kernel(method, Ps, vs, ws, cfg, method_seed(seed, method), labeled)
            rows.append(dict(N=n, rep=r, name=name, time=time.perf_counter() - t, rel=abs(val - ref) / abs(ref)))
            print(f"N={n} r={r} {name:32s} {rows[-1]['time']:8.3f}s  rel {rows[-1]['rel']:.2e}", flush=True)
        json.dump(rows, open(out_path, "w"))

print("\nSUMMARY (mean over repeats)")
for n in sizes:
    for name in dict.fromkeys(r["name"] for r in rows if r["N"] == n):
        sel = [r for r in rows if r["N"] == n and r["name"] == name]
        print(f"N={n:5d} {name:32s} time {np.mean([s['time'] for s in sel]):9.3f}s  rel.err {np.mean([s['rel'] for s in sel]):.2e}")
