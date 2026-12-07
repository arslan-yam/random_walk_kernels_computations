"""Effect of edge density on runtime and relative error.

For every edge probability p in --densities (default 0.1, ..., 0.9) and repeat,
a pair of Erdos-Renyi graphs G(N, p) with --n-nodes vertices (default 128) is
built with normal boundary vectors, as in exps/scaling.py; labeled graphs get
--n-labels edge labels, each with probability 1/n_labels. Every method computes
only k(G1, G2). The error is |k_hat - k| / k against direct (N < 128) or CG.
Unlike exps/scaling.py, direct also runs at N = 128 (--direct-inclusive), on the
first --direct-repeats repeats only: one pair takes about 4 minutes at N = 128
whatever p, since the LU factors of the product graph fill in.

The exact methods slow down with the number of edges, the walk-based ones do
not, so c of mc_matched is calibrated anew for every p and case (on separate
graphs of the same size and density) unless --mc-c is given.

Paper run:
    python exps/aistats/density.py
Quick check:
    python exps/aistats/density.py --densities 0.1 0.9 --n-nodes 16 --n-repeats 1 --n-samples-gvoys 5 \\
        --mc-fixed-m 100 --calibration-repeats 1
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exps import common
from exps.scaling import add_graph_arguments, run_size, synthetic_calibration, validate_graph_arguments, validate_pair
from src.benchmark import option


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_kernel_arguments(parser, gvoys_samples=100, output_dir="results/exps/density")
    add_graph_arguments(parser)
    parser.set_defaults(graph_type="er")
    option(parser,"densities",type=float,nargs="+",default=[round(0.1*i,1) for i in range(1,10)],
           help="Edge probabilities p of G(N, p).")
    option(parser,"n_nodes",type=int,default=128,help="Graph size.")
    option(parser,"direct_inclusive",action=argparse.BooleanOptionalAction,default=True,
           help="Run direct at N = 128, the cap itself.")
    option(parser,"direct_repeats",type=int,default=3,help="Repeats on which direct runs (the first ones).")
    args = parser.parse_args(argv)
    common.validate_kernel_arguments(parser, args)
    validate_graph_arguments(parser, args, [args.n_nodes])
    validate_pair(parser, args)
    if args.graph_type != "er":
        parser.error("the density experiment uses Erdos-Renyi graphs (--graph-type er)")
    if args.direct_repeats < 0:
        parser.error("direct_repeats must be nonnegative")
    if not all(0 < p <= 1 for p in args.densities):
        parser.error("densities must lie in (0, 1]")
    return args


def main(argv=None):
    args = parse_args(argv)
    path = common.output_path(args)
    payload = common.new_payload("density", args)
    config = common.kernel_config(args)
    for case in args.cases:
        labeled = case == "labeled"
        for p in args.densities:
            args.p_er = p
            print(f"== {case} | p={p}", flush=True)
            c, calibration = synthetic_calibration(args, config, labeled, args.n_nodes)
            if calibration:
                payload["calibrations"].append({"case": case, "p_er": p, "lmbd": config.lmbd, **calibration})
            methods = args.methods
            for repeat in range(args.n_repeats):
                args.methods = methods if repeat < args.direct_repeats else [m for m in methods if m != "direct"]
                rows = run_size(args.n_nodes, args, config, labeled, c, repeat, f"[{case} p={p} r={repeat}]")
                payload["records"] += [{"case": case, "p_er": p, **row} for row in rows]
                common.save(payload, path)
            args.methods = methods
    common.save(payload, path)
    print(f"Saved {path}", flush=True)
    return int(common.failed(payload["records"]))


if __name__ == "__main__":
    raise SystemExit(main())
