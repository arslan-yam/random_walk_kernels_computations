"""Markdown tables of the sampling pilot (exps/pilot_sampling.py) and the engine benchmark (exps/walk_engines.py).

Per dataset and m: one row per (variant, prefix, k0, diagonal) with the Gram error
(rel_spread on unit-diagonal Grams at the largest c, where it is largest and where the exact
kernel's CV usually picks; mean +- std over seeds), the nested-CV score
(mean +- std over seeds) and the time of walks + Grams (mean over seeds). Rows are sorted by error.

    python exps/pilot_report.py results/tmlr/pilot/*/*.json --engines results/tmlr/engines/*.json
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def pilot_tables(paths):
    groups = defaultdict(list)
    for p in paths:
        d = json.loads(Path(p).read_text())
        a = d["meta"]["args"]
        name = f"{a['dataset']} {a['labels']} W={a['matrix']}" + (f" (subset {a['max_graphs']})" if a.get("max_graphs") else "")
        for r in d["rows"]:
            groups[(name, r["m"])].append(r)
    out = []
    exact = defaultdict(list)
    for (name, m), rows in groups.items():
        exact[name] += [r["score"] for r in rows if r["variant"] == "exact"]
    for (name, m), rows in sorted(groups.items()):
        if m == 0:
            continue
        cell = defaultdict(lambda: {"err": [], "score": [], "sec": [], "failed": 0})
        for r in rows:
            k = (r["variant"], r["prefix"], r["k0"], r["diagonal"])
            if "failed" in r:
                cell[k]["failed"] += 1
                continue
            cell[k]["err"].append(r["errors"][max(r["errors"], key=float)]["rel_spread"])
            if "score" in r:
                cell[k]["score"].append(r["score"])
            cell[k]["sec"].append(r["times"]["walk_gram_sec"])
        ref = f" (exact kernel: {np.mean(exact[name]):.4f} ± {np.std(exact[name]):.4f})" if exact[name] else ""
        lines = [f"### {name}, m = {m}{ref}", "",
                 "| variant | prefix | k0 | diagonal | rel_spread at c max | score | walk+Gram s | failed |",
                 "|---|---|---|---|---|---|---|---|"]
        order = sorted(cell, key=lambda k: np.mean(cell[k]["err"]) if cell[k]["err"] else np.inf)
        for k in order:
            c = cell[k]
            err = f"{np.mean(c['err']):.3f} ± {np.std(c['err']):.3f}" if c["err"] else "-"
            sc = f"{np.mean(c['score']):.4f} ± {np.std(c['score']):.4f}" if c["score"] else "-"
            sec = f"{np.mean(c['sec']):.1f}" if c["sec"] else "-"
            lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {err} | {sc} | {sec} | {c['failed'] or ''} |")
        out.append("\n".join(lines))
    return out


def engine_tables(paths):
    out = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        for r in d["rows"]:
            lines = [f"### engines: {r['name']} ({r['graphs']} graphs, {r['nodes']} nodes, {r['arcs']} arcs, "
                     f"{r['labels']} labels)", "", "| engine | prep s | ns / step | walked graphs | mean value |",
                     "|---|---|---|---|---|"]
            for e, v in r["engines"].items():
                lines.append(f"| {e} | {v['prep_sec']:.3f} | {v['ns_per_step']:.0f} | {v['walked_graphs']} | "
                             f"{v['mean_value']:.4g} |")
            out.append("\n".join(lines))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pilot", nargs="*")
    p.add_argument("--engines", nargs="*", default=[])
    p.add_argument("--out", default="results/tmlr/pilot/report.md")
    a = p.parse_args(argv)
    text = "\n\n".join(pilot_tables(a.pilot) + engine_tables(a.engines)) + "\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
