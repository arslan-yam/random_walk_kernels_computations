"""Markdown table of md_check.py results: rows = models, columns = MD datasets (mean accuracy, seeds 41-43).
usage: python md_table.py [mean | mean_wideC | both]   (both: "C<=1e2 / C<=1e6" in every cell)
"""
import json
import sys
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "norm_check"
names = ["BZR_MD", "COX2_MD", "DHFR_MD", "ER_MD"]
key = sys.argv[1] if len(sys.argv) > 1 else "mean"
rows = {n: {r["model"]: r for r in json.load(open(OUT / f"md_{n}.json"))} for n in names if (OUT / f"md_{n}.json").exists()}
models = []
for n in rows:
    models += [m for m in rows[n] if m not in models]


def cell(r):
    if r is None:
        return "…"
    if key == "both":
        return f"{r['mean']:.3f} / {r['mean_wideC']:.3f}" if "mean_wideC" in r else f"{r['mean']:.3f} / …"
    return f"{r[key]:.3f}" if key in r else "…"


print("| model | " + " | ".join(rows) + " |")
print("|---|" + "---|" * len(rows))
for m in models:
    print(f"| {m} | " + " | ".join(cell(rows[n].get(m)) for n in rows) + " |")
