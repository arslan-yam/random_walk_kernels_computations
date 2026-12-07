"""Figures for the paper, drawn from the summary tables written by exps/plot_results.py.

    python exps/aistats/paper_figures.py --results-dir fig/exps --out-dir "plots for paper"

Reads the summary JSON files of <results-dir> (means over repeats) and writes:
  scaling_<case>.pdf/.png    runtime and relative error of k(G1, G2) against
                             graph size, as lines without error bars;
  gram_time_<case>.pdf/.png  Gram-matrix time per dataset as horizontal bars:
                             the full Gram time of every method (solid) and, for
                             GVoys and MCRWK, the feature construction alone
                             (hatched), on a logarithmic time axis.
  convergence_{rmse,tails,bound}.pdf/.png
                             relative RMSE against m (with the m^(-1/2) guide),
                             tail frequency at eps = 0.1 against its bound, and
                             variance bound / measured variance, one panel per
                             case and lambda, one line per graph size;
  q_sampling_lambda<l>.pdf/.png
                             relative MSE and Gram time per label proposal q as
                             grouped bars (one bar per budget m), per dataset;
  n_sampling_lambda<l>.pdf/.png
                             relative MSE and Gram time against the number n of
                             label sequences per length, per dataset;
  lambda_synthetic.pdf/.png  runtime and relative error of k(G1, G2) against
                             lambda on synthetic pairs, one row per case;
  lambda_tu_<case>.pdf/.png  Gram time, relative Gram error and SVC accuracy
                             against lambda, one column per TU dataset;
  density.pdf/.png           runtime and relative error of k(G1, G2) against
                             the edge probability of G(N, p), one row per case;
  application_<case>.pdf/.png
                             SVC accuracy / SVR RMSE against Gram time, one
                             panel per dataset; MCRWK budgets joined by a line.
                             application_<case>_lambda0.5: the same at
                             lambda = 0.5 from the lambda-sweep summaries.
Power-of-ten ticks; colors and markers follow exps/plot_results.py.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.patches import Patch

from exps.aistats.plot_results import EXACT, GRID, MUTED, STYLE, fixed_m, marker_colors, method_order, ramp, style

# Heights in inches of the main-text figures, at the 6.75in text width of the AISTATS layout.
# Lowering these shrinks the plot area only: matplotlib keeps the font sizes below, so the labels
# stay as readable as the body text. Scaling the figure in LaTeX instead shrinks the fonts too.
HEIGHT = {"scaling": 2.45, "application": 2.35, "gram_row": 0.26, "gram_pad": 1.0}

# Paper names: FPI as in the text, budgets without thousands separators.
LABELS = {"fixed_point": "FPI", "mc_cN": "MCRWK, m = cN"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.titleweight": "bold",
                     "legend.fontsize": 7.5, "savefig.dpi": 300})


def paper_label(name, names):
    if name in LABELS:
        return LABELS[name]
    if fixed_m(name) is not None:
        return f"MCRWK, m = {fixed_m(name)}"
    return style(name, names)["label"]


def load_summary(path):
    """{("runtime" | "error", method): {x: mean}} from a plot_results summary JSON."""
    out = defaultdict(dict)
    for row in json.loads(path.read_text()):
        kind = "runtime" if "runtime" in row["table"] else "error"
        out[kind, row["method"]][row["x"]] = row["mean"]
    return out


def power_ticks(axis, base, locations=None):
    """Ticks labelled as base^k (10^3 rather than 1000); no minor labels."""
    axis.set_major_locator(ticker.FixedLocator(locations) if locations else ticker.LogLocator(base=base))
    axis.set_major_formatter(ticker.LogFormatterMathtext(base=base))
    axis.set_minor_formatter(ticker.NullFormatter())


def scaling_figure(path, out_dir, case):
    data = load_summary(path)
    names = method_order({name for _, name in data})
    sizes = sorted({x for values in data.values() for x in values})
    fig, axes = plt.subplots(1, 2, figsize=(6.75, HEIGHT["scaling"]))
    panels = [(axes[0], "runtime", "Runtime vs graph size", "runtime (s)", True),
              (axes[1], "error", "Relative error vs graph size", "relative error", False)]
    for ax, kind, title, ylabel, with_exact in panels:
        plotted = []
        for rank, name in enumerate(names):
            points = sorted((x, y) for x, y in data.get((kind, name), {}).items() if y > 0)
            if not points or (name in EXACT and not with_exact):
                continue
            plotted += [y for _, y in points]
            st = style(name, names)
            x, y = zip(*points)
            ax.plot(x, y, color=st["color"], marker=st["marker"], linestyle=st["linestyle"],
                    label=paper_label(name, names), linewidth=1.4, markersize=4, markeredgewidth=0.7,
                    zorder=3+len(names)-rank, **marker_colors(st))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        # Whole decades at both ends, so the extreme ticks are labelled.
        ax.set_ylim(10**math.floor(math.log10(min(plotted))), 10**math.ceil(math.log10(max(plotted))))
        power_ticks(ax.xaxis, 2, [s for s in sizes if s.bit_length() % 2 == 0] or sizes)
        power_ticks(ax.yaxis, 10)
        ax.set(xlabel="graph size", ylabel=ylabel, title=title)
        ax.grid(True, which="major", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    handles = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    fig.tight_layout()
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.0),
               frameon=False, columnspacing=1.2, handlelength=2.2)
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        target = out_dir/f"scaling_{case}.{suffix}"
        fig.savefig(target, bbox_inches="tight")
        print(f"wrote {target}")
    plt.close(fig)


def load_table(path):
    """{(method, dataset): mean} from a plot_results summary JSON with one table."""
    return {(row["method"], row["x"]): row["mean"] for row in json.loads(path.read_text())}


# Graphs per full TU dataset (the Gram-time runs use full datasets).
TU_GRAPHS = {"MUTAG": 188, "PTC_MR": 344, "ENZYMES": 600, "AIDS": 2000, "NCI1": 4110, "ZINC_test": 5000}


def bar_order(names):
    """Fixed MCRWK budgets, then MCRWK with m = cN directly above GVoys, then the exact methods."""
    order = method_order(names)
    fixed = [name for name in order if fixed_m(name) is not None]
    rest = [name for name in order if name not in fixed and name not in ("mc_cN", "gvoys")]
    return fixed+[name for name in ("mc_cN", "gvoys") if name in order]+rest


def gram_time_figure(results_dir, out_dir, case):
    """Per dataset: full Gram time (solid) for every method and, for GVoys and MCRWK, the
    feature construction before the Gram (hatched) as a separate bar; log time axis."""
    total = load_table(results_dir/f"gram_time_{case}.json")
    features = load_table(results_dir/f"gram_time_features_{case}.json")
    datasets = sorted({dataset for _, dataset in total})
    names = bar_order({name for name, _ in total})
    values = [v for v in list(total.values())+list(features.values()) if v > 0]
    # Bars start at a common decade below the fastest bar.
    base, top = 10**math.floor(math.log10(min(values))), 10**math.ceil(math.log10(max(values)))
    decades = range(round(math.log10(base)), round(math.log10(top))+1)
    step = 1 if len(decades) <= 5 else 2
    fig, axes = plt.subplots(1, len(datasets), sharey=True, squeeze=False,
                             figsize=(6.75, HEIGHT["gram_row"]*len(names)+HEIGHT["gram_pad"]))
    height = 0.38
    for ax, dataset in zip(axes[0], datasets):
        for y, name in enumerate(names):
            full = total.get((name, dataset))
            if full is None:
                continue
            color = style(name, names)["color"]
            part = features.get((name, dataset))
            if part is None:
                ax.barh(y, full-base, left=base, height=height, color=color, edgecolor=color, linewidth=0.6)
                continue
            # Same outline on both bars, so equal times have equal lengths.
            ax.barh(y-height/2, full-base, left=base, height=height, color=color, edgecolor=color, linewidth=0.6)
            ax.barh(y+height/2, part-base, left=base, height=height, color="white", edgecolor=color,
                    hatch="//////", linewidth=0.6)
        ax.set_xscale("log")
        ax.set_xlim(base, top)
        power_ticks(ax.xaxis, 10, [10.**k for k in decades[::step]])
        ax.set_yticks(range(len(names)), [paper_label(name, names) for name in names])
        ax.set_ylim(len(names)-0.5, -0.5)
        count = TU_GRAPHS.get(dataset)
        ax.set(title=f"{dataset}\n({count} graphs)" if count else dataset, xlabel="time (s)")
        ax.grid(True, axis="x", which="major", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    legend = [Patch(facecolor="#898781", label="Gram matrix (total)"),
              Patch(facecolor="white", edgecolor="#898781", hatch="//////",
                    label="feature construction (GVoys, MCRWK)")]
    fig.legend(handles=legend, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0), frameon=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        target = out_dir/f"gram_time_{case}.{suffix}"
        fig.savefig(target, bbox_inches="tight")
        print(f"wrote {target}")
    plt.close(fig)


def load_metric(path, key):
    """{(series, x): mean} of the table whose metric name (after ": ") is exactly key."""
    return {(row["method"], row["x"]): row["mean"] for row in json.loads(path.read_text())
            if row["table"].split(": ")[-1] == key}


def decade_limits(values):
    values = [v for v in values if v and v > 0]
    return 10**math.floor(math.log10(min(values))), 10**math.ceil(math.log10(max(values)))


def bottom_legend(fig, handles, ncol):
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 0.0), frameon=False,
               columnspacing=1.2, handlelength=2.2)


def save_figure(fig, out_dir, stem):
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        target = out_dir/f"{stem}.{suffix}"
        fig.savefig(target, bbox_inches="tight")
        print(f"wrote {target}")
    plt.close(fig)


# ----------------------------------------------------------------------
#  Convergence: one panel per case and lambda, one line per graph size
# ----------------------------------------------------------------------
GUIDE = "∝ m^(−1/2)"


def size_of(series):
    return int(series.split(" = ")[1].split(",")[0])


def convergence_figures(results_dir, out_dir):
    panels = [(case, lmbd) for case in ("unlabeled", "labeled") for lmbd in ("0.3", "0.7")
              if (results_dir/f"convergence_{case}_lambda{lmbd}.json").exists()]
    if not panels:
        return
    title = lambda case, lmbd: f"{case.capitalize()}, λ = {lmbd}"
    sizes = sorted({size_of(series) for case, lmbd in panels
                    for series, _ in load_metric(results_dir/f"convergence_{case}_lambda{lmbd}.json", "relative RMSE")
                    if series != GUIDE})
    color = {n: ramp(sizes, n) for n in sizes}
    size_handles = [plt.Line2D([], [], color=color[n], marker="o", markersize=4, markeredgecolor="white",
                               markeredgewidth=0.6, label=f"N = {n}") for n in sizes]

    def panel_lines(ax, data, dotted=False):
        for n in sizes:
            for suffix, linestyle, hollow in (("", "-", False), (", bound", ":", True)):
                if suffix and not dotted:
                    continue
                points = sorted((x, y) for (series, x), y in data.items() if series == f"N = {n}{suffix}" and y > 0)
                if points:
                    x, y = zip(*points)
                    face = dict(markerfacecolor="white", markeredgecolor=color[n]) if hollow else \
                        dict(markerfacecolor=color[n], markeredgecolor="white")
                    ax.plot(x, y, color=color[n], marker="o", linestyle=linestyle, linewidth=1.3, markersize=3.5,
                            markeredgewidth=0.6, **face)

    def finish_panel(ax, values, xlabel, ylabel, case, lmbd):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(*decade_limits(values))
        power_ticks(ax.xaxis, 10)
        power_ticks(ax.yaxis, 10)
        ax.set(title=title(case, lmbd), xlabel=xlabel, ylabel=ylabel)
        ax.grid(True, which="major", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)

    # Relative RMSE with the m^(-1/2) guide.
    fig, axes = plt.subplots(1, len(panels), figsize=(6.75, 2.1), squeeze=False)
    for i, (ax, (case, lmbd)) in enumerate(zip(axes[0], panels)):
        data = load_metric(results_dir/f"convergence_{case}_lambda{lmbd}.json", "relative RMSE")
        guide = sorted((x, y) for (series, x), y in data.items() if series == GUIDE)
        if guide:
            ax.plot(*zip(*guide), color=MUTED, linewidth=1, zorder=1)
        panel_lines(ax, data)
        finish_panel(ax, data.values(), "samples m", "relative RMSE" if i == 0 else "", case, lmbd)
    bottom_legend(fig, size_handles+[plt.Line2D([], [], color=MUTED, linewidth=1, label=GUIDE)], len(sizes)+1)
    save_figure(fig, out_dir, "convergence_rmse")

    # Tail frequency at eps = 0.1 against its bound (Hoeffding unlabeled, Chebyshev labeled).
    fig, axes = plt.subplots(1, len(panels), figsize=(6.75, 2.1), squeeze=False)
    for i, (ax, (case, lmbd)) in enumerate(zip(axes[0], panels)):
        data = load_metric(results_dir/f"convergence_tails_{case}_lambda{lmbd}.json", "P(|k̂ − k| > 0.1·k)")
        panel_lines(ax, data, dotted=True)
        finish_panel(ax, data.values(), "samples m", "P(|k̂ − k| > 0.1 k)" if i == 0 else "", case, lmbd)
        ax.set_ylim(top=1.5)
    bound = plt.Line2D([], [], color=MUTED, marker="o", linestyle=":", markersize=4, markerfacecolor="white",
                       markeredgecolor=MUTED, label="bound (7) / (11)")
    bottom_legend(fig, size_handles+[bound], len(sizes)+1)
    save_figure(fig, out_dir, "convergence_tails")

    # Variance bound / measured variance (finite bounds only).
    finite = [(case, lmbd) for case, lmbd in panels
              if load_metric(results_dir/f"convergence_{case}_lambda{lmbd}.json", "variance bound / measured (median)")]
    fig, axes = plt.subplots(1, len(finite), figsize=(6.75*len(finite)/4+0.4, 2.1), squeeze=False)
    for i, (ax, (case, lmbd)) in enumerate(zip(axes[0], finite)):
        data = load_metric(results_dir/f"convergence_{case}_lambda{lmbd}.json", "variance bound / measured (median)")
        panel_lines(ax, data)
        finish_panel(ax, data.values(), "samples m", "variance bound / measured" if i == 0 else "", case, lmbd)
    bottom_legend(fig, size_handles, len(sizes))
    save_figure(fig, out_dir, "convergence_bound")


# ----------------------------------------------------------------------
#  Label proposals q and label sequences per length n (labeled TU datasets)
# ----------------------------------------------------------------------
LABELED_DATASETS = ("MUTAG", "PTC_MR", "AIDS")
PROPOSALS = {"uniform": "uniform", "freq:0.5": r"$q \propto p^{1/2}$", "freq:1": r"$q \propto p$",
             "freq:2": r"$q \propto p^{2}$", "sq_mean": r"$q \propto \overline{p_i^{2}}$",
             "norm_l1": r"$q \propto \|P^{(l)}\|_1$", "norm_fro": r"$q \propto \|P^{(l)}\|_F$",
             "random": "random", "inverse": r"$q \propto 1/p$"}


def budget_of(label):
    """'m = 1,000' -> 1000."""
    return int(label.split("= ")[1].replace(",", ""))


def q_figure(results_dir, out_dir, lmbd):
    datasets = [d for d in LABELED_DATASETS if (results_dir/f"q_{d}_lambda{lmbd}.json").exists()]
    if not datasets:
        return
    metrics = [("relative MSE over seeds", "relative MSE"), ("Gram time, s", "Gram time (s)")]
    proposals = [p for p in PROPOSALS
                 if any(row["method"] == p for d in datasets
                        for row in json.loads((results_dir/f"q_{d}_lambda{lmbd}.json").read_text()))]
    budgets = sorted({budget_of(x) for d in datasets
                      for _, x in load_metric(results_dir/f"q_{d}_lambda{lmbd}.json", "relative MSE over seeds")})
    height = 0.8/len(budgets)
    fig, axes = plt.subplots(len(metrics), len(datasets), figsize=(6.75, 2*(0.22*len(proposals)+0.7)),
                             sharey=True, squeeze=False)
    for r, (key, xlabel) in enumerate(metrics):
        for c, dataset in enumerate(datasets):
            ax = axes[r][c]
            data = {(p, budget_of(x)): v for (p, x), v in
                    load_metric(results_dir/f"q_{dataset}_lambda{lmbd}.json", key).items()}
            base, top = decade_limits(data.values())
            for y, proposal in enumerate(proposals):
                for k, m in enumerate(budgets):
                    value = data.get((proposal, m))
                    if value:
                        ax.barh(y+(k-(len(budgets)-1)/2)*height, value-base, left=base, height=height,
                                color=ramp(budgets, m), edgecolor=ramp(budgets, m), linewidth=0.4)
            ax.set_xscale("log")
            ax.set_xlim(base, top)
            power_ticks(ax.xaxis, 10)
            ax.set_yticks(range(len(proposals)), [PROPOSALS[p] for p in proposals])
            ax.set_ylim(len(proposals)-0.5, -0.5)
            ax.set_xlabel(xlabel)
            if r == 0:
                ax.set_title(dataset)
            ax.grid(True, axis="x", which="major", color=GRID, linewidth=0.5)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0)
    handles = [Patch(facecolor=ramp(budgets, m), label=f"m = {m}") for m in budgets]
    bottom_legend(fig, handles, len(budgets))
    save_figure(fig, out_dir, f"q_sampling_lambda{lmbd}")


def n_series(label):
    """('budget', nominal B) or ('lengths', m); a budget rounded down by B // n maps to its nominal power of 10."""
    value = int(label.split("= ")[1].split(" ")[0].replace(",", ""))
    if "fixed budget" in label:
        return "budget", 10**round(math.log10(value))
    return "lengths", value


def n_figure(results_dir, out_dir, lmbd):
    datasets = [d for d in LABELED_DATASETS if (results_dir/f"n_{d}_lambda{lmbd}.json").exists()]
    if not datasets:
        return
    metrics = [("relative MSE", "relative MSE"), ("Gram time, s", "Gram time (s)")]
    fig, axes = plt.subplots(len(metrics), len(datasets), figsize=(6.75, 4.0), squeeze=False)
    budgets = set()
    for r, (key, ylabel) in enumerate(metrics):
        for c, dataset in enumerate(datasets):
            ax = axes[r][c]
            series = defaultdict(dict)
            for (label, n), value in load_metric(results_dir/f"n_{dataset}_lambda{lmbd}.json", key).items():
                series[n_series(label)].setdefault(n, value)
            budgets |= {size for kind, size in series if kind == "budget"}
            for (kind, size), points in sorted(series.items()):
                x, y = zip(*sorted(points.items()))
                if kind == "budget":
                    st = dict(color=ramp(sorted(budgets), size), marker="o", linestyle="-")
                else:
                    st = dict(color=STYLE["mc_cN"][0], marker="s", linestyle="--")
                ax.plot(x, y, linewidth=1.4, markersize=4, markeredgecolor="white", markeredgewidth=0.6, **st)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.xaxis.set_major_locator(ticker.FixedLocator([1, 2, 4, 8, 16]))
            ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
            ax.xaxis.set_minor_formatter(ticker.NullFormatter())
            power_ticks(ax.yaxis, 10)
            ax.set_ylim(*decade_limits([v for points in series.values() for v in points.values()]))
            ax.set(xlabel="label sequences per length n", ylabel=ylabel if c == 0 else "")
            if r == 0:
                ax.set_title(dataset)
            ax.grid(True, which="major", color=GRID, linewidth=0.5)
            ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], color=ramp(sorted(budgets), b), marker="o", markeredgecolor="white",
                          label=f"fixed budget B = mn = {b}") for b in sorted(budgets)]
    handles.append(plt.Line2D([], [], color=STYLE["mc_cN"][0], marker="s", linestyle="--", markeredgecolor="white",
                              label="fixed lengths m = 1000"))
    bottom_legend(fig, handles, len(handles))
    save_figure(fig, out_dir, f"n_sampling_lambda{lmbd}")


# ----------------------------------------------------------------------
#  Lambda sweep: one line per method against lambda (linear axis)
# ----------------------------------------------------------------------
# Datasets with the complete sweep (NCI1 finished only lambda <= 0.3).
LAMBDA_TU = {"unlabeled": ("AIDS", "ENZYMES", "MUTAG", "PTC_MR"), "labeled": ("AIDS", "MUTAG", "PTC_MR")}
# Fraction of the most frequent class: what a constant classifier attains.
MAJORITY = {"AIDS": 0.8, "ENZYMES": 1/6, "MUTAG": 125/188, "PTC_MR": 192/344}


def lambda_lines(ax, data, names, skip=()):
    for rank, name in enumerate(names):
        points = sorted((x, y) for (series, x), y in data.items() if series == name and y > 0)
        if not points or name in skip:
            continue
        st = style(name, names)
        x, y = zip(*points)
        ax.plot(x, y, color=st["color"], marker=st["marker"], linestyle=st["linestyle"],
                label=paper_label(name, names), linewidth=1.3, markersize=3.5, markeredgewidth=0.6,
                zorder=3+len(names)-rank, **marker_colors(st))


def lambda_axes(ax, title, ylabel, values=None):
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    ax.set_xlim(0.05, 0.95)
    if values is not None:
        ax.set_yscale("log")
        ax.set_ylim(*decade_limits(values))
        power_ticks(ax.yaxis, 10)
    ax.set(xlabel="λ", ylabel=ylabel, title=title)
    ax.grid(True, which="major", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def lambda_legend(fig, axes, names, ncol=5):
    handles = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    order = [paper_label(name, names) for name in names] + ["majority class"]
    bottom_legend(fig, [handles[label] for label in order if label in handles], ncol)


def unbiased(data):
    return {key: value for key, value in data.items() if not key[0].endswith("_biased")}


def lambda_figures(results_dir, out_dir):
    cases = [case for case in ("unlabeled", "labeled") if (results_dir/f"lambda_synthetic_{case}.json").exists()]
    if cases:
        tables = {case: (load_metric(results_dir/f"lambda_synthetic_{case}.json", "runtime, s"),
                         load_metric(results_dir/f"lambda_synthetic_{case}.json", "relative error of k(G1, G2)"))
                  for case in cases}
        names = method_order({name for runtime, _ in tables.values() for name, _ in runtime})
        fig, axes = plt.subplots(len(cases), 2, figsize=(6.75, 2.3*len(cases)), squeeze=False)
        for row, case in zip(axes, cases):
            runtime, error = tables[case]
            lambda_lines(row[0], runtime, names)
            lambda_axes(row[0], f"Runtime vs λ ({case})", "runtime (s)", runtime.values())
            lambda_lines(row[1], error, names, skip=EXACT)
            lambda_axes(row[1], f"Relative error vs λ ({case})", "relative error", error.values())
        lambda_legend(fig, axes.ravel(), names)
        save_figure(fig, out_dir, "lambda_synthetic")
    for case, datasets in LAMBDA_TU.items():
        paths = {d: results_dir/f"lambda_{d}_{case}.json" for d in datasets}
        datasets = [d for d in datasets if paths[d].exists()]
        if not datasets:
            continue
        metrics = [("Gram time, s", "Gram time (s)", True), ("relative error", "relative error", True),
                   ("accuracy, SVC", "accuracy (SVC)", False)]
        data = {(d, key): unbiased(load_metric(paths[d], key)) for d in datasets for key, _, _ in metrics}
        names = method_order({name for table in data.values() for name, _ in table})
        fig, axes = plt.subplots(len(metrics), len(datasets), figsize=(6.75, 6.0), squeeze=False)
        for r, (key, ylabel, log) in enumerate(metrics):
            for c, dataset in enumerate(datasets):
                ax, table = axes[r][c], data[dataset, key]
                # The exact methods compute the same kernel, hence the same accuracy: Direct only.
                skip = EXACT if key == "relative error" else [n for n in EXACT if n != "direct"] if not log else ()
                lambda_lines(ax, table, names, skip=skip)
                if not log and dataset in MAJORITY:
                    ax.axhline(MAJORITY[dataset], color=MUTED, linestyle=":", linewidth=1.0, label="majority class",
                               zorder=1)
                count = TU_GRAPHS.get(dataset)
                title = (f"{dataset}\n({count} graphs)" if count else dataset) if r == 0 else None
                lambda_axes(ax, title, ylabel if c == 0 else "", table.values() if log else None)
                if r < len(metrics)-1:
                    ax.set_xlabel("")
        lambda_legend(fig, axes.ravel(), names)
        save_figure(fig, out_dir, f"lambda_tu_{case}")


# ----------------------------------------------------------------------
#  Density: runtime and error against the edge probability of G(N, p)
# ----------------------------------------------------------------------
def density_figure(results_dir, out_dir):
    cases = [case for case in ("unlabeled", "labeled") if (results_dir/f"density_{case}.json").exists()]
    if not cases:
        return
    tables = {case: (load_metric(results_dir/f"density_{case}.json", "runtime, s"),
                     load_metric(results_dir/f"density_{case}.json", "relative error of k(G1, G2)"))
              for case in cases}
    names = method_order({name for runtime, _ in tables.values() for name, _ in runtime})
    fig, axes = plt.subplots(len(cases), 2, figsize=(6.75, 2.3*len(cases)), squeeze=False)
    for row, case in zip(axes, cases):
        runtime, error = tables[case]
        lambda_lines(row[0], runtime, names)
        lambda_axes(row[0], f"Runtime vs density ({case})", "runtime (s)", runtime.values())
        lambda_lines(row[1], error, names, skip=EXACT)
        lambda_axes(row[1], f"Relative error vs density ({case})", "relative error", error.values())
        for ax in row:
            ax.set_xlabel("edge probability p")
    lambda_legend(fig, axes.ravel(), names)
    save_figure(fig, out_dir, "density")


# ----------------------------------------------------------------------
#  Application: prediction quality against Gram time
# ----------------------------------------------------------------------
APPLICATION_DATASETS = ("MUTAG", "ZINC_test")
# Constant predictor: majority-class accuracy, or the target standard deviation (ZINC_test).
BASELINE = {**MAJORITY, "NCI1": 0.500, "ZINC_test": 1.988}


def application_figure(results_dir, out_dir, case="labeled", datasets=APPLICATION_DATASETS, lmbd=None, stem=None):
    """From the tu_svm summaries (their lambda), or with lmbd from the lambda-sweep summaries at that lambda.
    Filled markers: SVC/SVR on the Gram matrix (unbiased diagonal). Hollow markers: the linear model on the
    explicit features (tu_svm summaries only), placed at the Gram time of the same estimator, which feature
    construction dominates."""
    quality, linear, time = {}, {}, {}
    if lmbd is None:
        for task in ("classification", "regression"):
            path = results_dir/f"tu_{task}_{case}.json"
            if path.exists():
                for row in json.loads(path.read_text()):
                    if not row["method"].endswith("_biased"):
                        quality[row["method"], row["x"]] = row["mean"]
            path = results_dir/f"tu_{task}_linear_{case}.json"
            if path.exists():
                for row in json.loads(path.read_text()):
                    linear[row["method"].removesuffix("_biased"), row["x"]] = row["mean"]
        time = load_table(results_dir/f"tu_gram_time_{case}.json")
    else:
        for dataset in datasets:
            path = results_dir/f"lambda_{dataset}_{case}.json"
            if not path.exists():
                continue
            metric = "RMSE" if dataset == "ZINC_test" else "accuracy"
            for key, table in ((f"{metric}, SVC", quality), ("Gram time, s", time)):
                for (name, x), y in load_metric(path, key).items():
                    if x == lmbd and not name.endswith("_biased"):
                        table[name, dataset] = y
    datasets = [d for d in datasets if any(x == d for _, x in quality)]
    if not datasets:
        return
    # The exact methods give the same predictions; Direct is the fastest of them.
    names = [n for n in method_order({n for n, _ in quality}) if n not in EXACT or n == "direct"]
    budgets = sorted((n for n in names if fixed_m(n) is not None), key=fixed_m)
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.75, HEIGHT["application"]), squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        regression = dataset == "ZINC_test"
        points = {n: (time[n, dataset], quality[n, dataset]) for n in names
                  if (n, dataset) in time and (n, dataset) in quality}
        hollow = {n: (time[n, dataset], linear[n, dataset]) for n in names
                  if (n, dataset) in time and (n, dataset) in linear}
        line_color = style(budgets[-1], names)["color"] if budgets else MUTED
        for series, linestyle in ((points, "-"), (hollow, "--")):
            line = [series[n] for n in budgets if n in series]
            if line:
                ax.plot(*zip(*line), color=line_color, linewidth=1.0, linestyle=linestyle, zorder=2)
        for rank, name in enumerate(names):
            st = style(name, names)
            if name in points:
                ax.plot(*points[name], color=st["color"], marker=st["marker"], linestyle="none", markersize=6,
                        markeredgewidth=0.7, label=paper_label(name, names), zorder=3+len(names)-rank,
                        **marker_colors(st))
            if name in hollow:
                # Transparent face and a larger ring keep a coinciding kernel-model marker visible.
                ax.plot(*hollow[name], color=st["color"], marker=st["marker"], linestyle="none", markersize=8.5,
                        markeredgewidth=1.0, markerfacecolor="none", markeredgecolor=st["color"],
                        zorder=3+len(names)-rank)
        if dataset in BASELINE:
            ax.axhline(BASELINE[dataset], color=MUTED, linestyle=":", linewidth=1.0, zorder=1,
                       label="constant predictor")
        ax.set_xscale("log")
        ax.set_xlim(*decade_limits([x for x, _ in points.values()]))
        power_ticks(ax.xaxis, 10)
        count = TU_GRAPHS.get(dataset)
        ax.set(title=f"{dataset}\n({count} graphs)" if count else dataset, xlabel="Gram time (s)",
               ylabel="RMSE (SVR) ↓" if regression else "accuracy (SVC) ↑")
        ax.grid(True, which="major", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    handles = {}
    for ax in axes[0]:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    if linear:
        handles["kernel model on the Gram matrix"] = plt.Line2D([], [], color=MUTED, marker="o", linestyle="-",
                                                               markeredgecolor="white",
                                                               label="kernel model on the Gram matrix")
        handles["linear model on the features"] = plt.Line2D([], [], color=MUTED, marker="o", linestyle="--",
                                                            markerfacecolor="white", markeredgecolor=MUTED,
                                                            label="linear model on the features")
    bottom_legend(fig, list(handles.values()), 4)
    save_figure(fig, out_dir, stem or f"application_{case}" + (f"_lambda{lmbd:g}" if lmbd is not None else ""))


# ----------------------------------------------------------------------
#  Application tables: every model and estimator, one column per dataset
# ----------------------------------------------------------------------
TABLE_DATASETS = ("MUTAG", "PTC_MR", "ENZYMES", "AIDS", "NCI1", "ZINC_test")
TABLE_ESTIMATORS = ("mc_m=100", "mc_m=1000", "mc_m=10000", "mc_cN", "gvoys")
TABLE_LABELS = {"exact": "Exact", "gvoys": "GVoys", "mc_cN": "MCRWK, $m=cN$",
                **{f"mc_m={m}": f"MCRWK, $m=10^{len(str(m))-1}$" for m in (100, 1000, 10000)}}


def summary_values(results_dir, stem, case, suffix=""):
    """{(method, dataset): mean} over the classification and regression summaries of one model."""
    out = {}
    for task in ("classification", "regression"):
        path = results_dir/f"{stem}_{task}{suffix}_{case}.json"
        if path.exists():
            out.update(load_table(path))
    return out


def tu_table(results_dir, out_dir, case, ridge_dir=None, uw=None):
    """LaTeX booktabs table (tu_table_<case>.tex): accuracy (RMSE for ZINC_test) of every model.

    ridge_dir reads the ridge blocks from another directory, for instance when the SVM and the ridge
    runs use different boundary vectors; uw = {"tu": ..., "ridge": ...} then names each in its heading.
    """
    ridge_dir = ridge_dir or results_dir
    note = lambda stem: f" ({uw[stem]} $v, w$)" if uw and uw.get(stem) else ""
    blocks = [("SVM / SVR on the Gram matrix"+note("tu"), summary_values(results_dir, "tu", case), ""),
              ("SVM / SVR on the Gram matrix, biased diagonal"+note("tu"),
               summary_values(results_dir, "tu", case), "_biased"),
              ("Linear SVM / SVR on the features"+note("tu"),
               summary_values(results_dir, "tu", case, "_linear"), "_biased"),
              ("Kernel ridge on the Gram matrix"+note("ridge"), summary_values(ridge_dir, "ridge", case), ""),
              ("Ridge on the features"+note("ridge"),
               summary_values(ridge_dir, "ridge", case, "_linear"), "_biased")]
    datasets = [d for d in TABLE_DATASETS if any(x == d for _, x in blocks[0][1])]
    if not datasets:
        return
    lines = [r"\begin{tabular}{l" + "c"*len(datasets) + "}", r"\toprule",
             " & ".join(["Method", *[d.replace("_", r"\_") + (" (RMSE)" if d == "ZINC_test" else "")
                                     for d in datasets]]) + r" \\", r"\midrule"]
    for title, values, suffix in blocks:
        rows = []
        for name in ("exact", *TABLE_ESTIMATORS):
            key = "direct" if name == "exact" else name if name == "gvoys" else name+suffix
            # Exact: no explicit features; GVoys: one Gram matrix, already in the first block.
            if (name == "exact" and suffix) or (name == "gvoys" and title.endswith("biased diagonal")):
                continue
            cells = [values.get((key, d)) for d in datasets]
            if any(c is not None for c in cells):
                rows.append(" & ".join([TABLE_LABELS[name], *("--" if c is None else f"{c:.3f}" for c in cells)])
                            + r" \\")
        if rows:
            lines += [rf"\multicolumn{{{len(datasets)+1}}}{{l}}{{\emph{{{title}}}}} \\", *rows, r"\midrule"]
    lines += [" & ".join(["Constant predictor", *(f"{BASELINE[d]:.3f}" for d in datasets)]) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir/f"tu_table_{case}.tex"
    target.write_text("\n".join(lines) + "\n")
    print(f"wrote {target}")


# ----------------------------------------------------------------------
#  Boundary vectors: the same experiment under three choices of v, w
# ----------------------------------------------------------------------
# Distinct color slots, as the choice of v, w is the series here.
UW_STYLE = {"normal": ("#2a78d6", "o"), "uniform": ("#eb6834", "s"), "degree": ("#1baf7a", "^")}


def uw_figure(results_dir, out_dir, distributions=("normal", "uniform", "degree"),
              datasets=("MUTAG", "ZINC_test")):
    """One panel per dataset: the metric of every estimator under each choice of v, w.

    results_dir holds one subdirectory per distribution, each with the tu_svm summaries.
    """
    data = {d: summary_values(results_dir/d, "tu", "labeled") for d in distributions}
    data = {d: v for d, v in data.items() if v}
    if len(data) < 2:
        return
    datasets = [ds for ds in datasets if any((m, ds) in v for v in data.values() for m in ("direct",))]
    # The unbiased diagonal only; Direct stands for the exact methods, which agree.
    names = [n for n in bar_order({m for v in data.values() for m, _ in v if not m.endswith("_biased")})
             if n not in EXACT or n == "direct"]
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.75, 0.3*len(names)+1.2), squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        for y, name in enumerate(names):
            for dist in data:
                value = data[dist].get((name, dataset))
                if value is None:
                    continue
                color, marker = UW_STYLE[dist]
                ax.plot(value, y, marker=marker, color=color, markersize=6, markeredgecolor="white",
                        markeredgewidth=0.6, linestyle="none", label=dist if y == 0 else None, zorder=3)
        if dataset in BASELINE:
            ax.axvline(BASELINE[dataset], color=MUTED, linestyle=":", linewidth=1.0, zorder=1,
                       label="constant predictor")
        ax.set_yticks(range(len(names)), [paper_label(name, names) for name in names])
        ax.set_ylim(len(names)-0.5, -0.5)
        count = TU_GRAPHS.get(dataset)
        ax.set(title=f"{dataset}\n({count} graphs)" if count else dataset,
               xlabel="RMSE (SVR) \u2193" if dataset == "ZINC_test" else "accuracy (SVC) \u2191")
        ax.grid(True, axis="x", which="major", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    handles = {}
    for ax in axes[0]:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    bottom_legend(fig, list(handles.values()), len(handles))
    save_figure(fig, out_dir, "boundary_vectors")


def uw_table(results_dir, out_dir, distributions=("normal", "uniform", "degree"),
             datasets=("MUTAG", "PTC_MR", "AIDS", "ZINC_test")):
    """LaTeX table (boundary_vectors.tex): accuracy (RMSE for ZINC_test) per choice of v, w."""
    data = {d: summary_values(results_dir/d, "tu", "labeled") for d in distributions}
    data = {d: v for d, v in data.items() if v}
    datasets = [ds for ds in datasets if any(("direct", ds) in v for v in data.values())]
    if len(data) < 2 or not datasets:
        return
    names = [n for n in bar_order({m for v in data.values() for m, _ in v if not m.endswith("_biased")})
             if n not in EXACT or n == "direct"]
    label = {"direct": "Exact", **TABLE_LABELS}
    # A wider gap between the dataset blocks, but not after the last one.
    spec = ("@{\\hspace{1.2em}}".join(["c"*len(data)]*len(datasets)))
    lines = [rf"\begin{{tabular}}{{l{spec}}}", r"\toprule",
             "Method & " + " & ".join(rf"\multicolumn{{{len(data)}}}{{c}}{{{ds.replace('_', chr(92)+'_')}"
                                      + (" (RMSE)" if ds == "ZINC_test" else "") + "}" for ds in datasets)
             + r" \\",
             " & ".join([""] + [d for _ in datasets for d in data]) + r" \\", r"\midrule"]
    for name in names:
        cells = [data[d].get((name, ds)) for ds in datasets for d in data]
        lines.append(" & ".join([label.get(name, name)]
                                + ["--" if c is None else f"{c:.3f}" for c in cells]) + r" \\")
    lines += [r"\midrule",
              " & ".join(["Constant predictor"]
                         + [f"{BASELINE[ds]:.3f}" if ds in BASELINE else "--" for ds in datasets
                            for _ in data]) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir/"boundary_vectors.tex"
    target.write_text("\n".join(lines) + "\n")
    print(f"wrote {target}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=Path("fig/exps"),
                        help="Directory with the summary JSON files of exps/plot_results.py.")
    parser.add_argument("--out-dir", type=Path, default=Path("fig/paper"))
    parser.add_argument("--height-scale", type=float, default=1.0,
                        help="Multiply the main-text figure heights by this (fonts are unaffected).")
    args = parser.parse_args(argv)
    if args.height_scale != 1.0:
        HEIGHT.update({k: v*args.height_scale for k, v in HEIGHT.items() if k != "gram_pad"})
    for case in ("unlabeled", "labeled"):
        path = args.results_dir/f"scaling_{case}.json"
        if path.exists():
            scaling_figure(path, args.out_dir, case)
        else:
            print(f"missing {path}, skipped")
        paths = [args.results_dir/f"gram_time{part}_{case}.json" for part in ("", "_features")]
        if all(path.exists() for path in paths):
            gram_time_figure(args.results_dir, args.out_dir, case)
        else:
            print(f"missing {paths[0]} or {paths[1]}, skipped")
    convergence_figures(args.results_dir, args.out_dir)
    lambda_figures(args.results_dir, args.out_dir)
    density_figure(args.results_dir, args.out_dir)
    if (args.results_dir/"tu_gram_time_labeled.json").exists():
        application_figure(args.results_dir, args.out_dir)
        application_figure(args.results_dir, args.out_dir, datasets=("PTC_MR", "AIDS"),
                           stem="application_labeled_appendix")
    for case in ("unlabeled", "labeled"):
        tu_table(args.results_dir, args.out_dir, case)
    for lmbd in ("0.3", "0.7"):
        q_figure(args.results_dir, args.out_dir, lmbd)
        n_figure(args.results_dir, args.out_dir, lmbd)


if __name__ == "__main__":
    main()
