"""Slurm job files for the TMLR experiments on the HSE cluster (cHARISMa), one job per run.

    python scripts/make_jobs.py CAMPAIGN --account proj_XXXX            # writes jobs/CAMPAIGN/*.sbatch
    python scripts/make_jobs.py CAMPAIGN --account proj_XXXX --submit   # ... and submits them (login node)
    python scripts/make_jobs.py smoke --account proj_XXXX --submit      # -p test, 30 min, tiny inputs

Campaigns:
  smoke    tiny versions of every script on the test partition (run first).
  scaling  exps/scaling.py, kernel k(G1, G2) vs N (BA, m=2), W = A and P: Direct, CG and FPI at
           tol 1e-10 (reference) and --tols, Sylvester, GVoys with every anchor fraction,
           MCRWK m in {1e2, 1e3, 1e4}; one job per (case, N) for N >= 512, one per case below.
  exact    exact Grams for every c (exps/predict.py --family exact); labeled Grams of large
           datasets are split into --parts jobs and merged (afterok) by an evaluating job.
  predict  every other family (MCRWK m, GVoys anchors, truncation k0, WL) per dataset,
           label mode and W; each job waits (afterany) for its exact job, whose cached
           Grams give the errors.
  rff      exps/rff.py on the coordinate datasets: exact, walk and matvec RFF, WL.
  pilot    exps/pilot_sampling.py: MCRWK sampling schemes (iid / markov / emp / free + sketch)
           x prefix x exact head k0 x m, per dataset and scheme; one exact job per dataset first.
  engines  exps/walk_engines.py: preparation and per-step time of the walk engines R0-R5.
  peptides LRGB Peptides (scripts/convert_peptides.py, data rsynced by hand): exact Grams of the
           full Peptides-func (W = A, PEPTIDES label modes) in PEPTIDE_PARTS jobs merged without
           evaluation (Peptides-struct has the same graphs and reuses them), and the sampling
           pilot on a PEPTIDE_SUB-graph subset (its own exact Grams first), errors and times only.
           Evaluation on the LRGB split (exps/protocol.fixed_split): func (AP) and struct (MAE) of
           the exact kernel after its merge, and WL (composite labels) for every Peptides set.

Rules of the cluster (docs: ~/Desktop/hse_hpc_cluster.md): -c 1 (single-threaded jobs, full
CPU load), always -t, -A <project>, --constraint=type_d for comparable timings, no --mem,
GNU time -v for wall time and peak RSS. Results are JSON files rewritten after every row,
so a job requeued by the monthly maintenance resumes where it stopped.
"""

import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
PY = "python -u"

# dataset: (label modes, size class); size class sets time limits and exact-Gram parts
TU = {
    "MUTAG": (["none", "edge", "composite"], "s"), "PTC_MR": (["none", "edge", "composite"], "s"),
    "ENZYMES": (["none", "vertex"], "s"), "PROTEINS": (["none", "vertex"], "m"),
    "AIDS": (["none", "edge", "composite"], "m"), "NCI1": (["none", "vertex"], "l"),
    "Mutagenicity": (["none", "edge", "composite"], "l"), "DD": (["none", "vertex"], "xl"),
    "ZINC_test": (["none", "edge", "composite"], "m"), "Cuneiform": (["edge", "composite"], "s"),
    "BZR_MD": (["edge", "composite"], "s"), "COX2_MD": (["edge", "composite"], "s"),
    "DHFR_MD": (["edge", "composite"], "s"), "ER_MD": (["edge", "composite"], "s"),
}
MD = {"BZR_MD", "COX2_MD", "DHFR_MD", "ER_MD"}
PARTS = {"s": 1, "m": 4, "l": 16, "xl": 32}
TIME = {  # (exact part, other family) wall-time limits per size class
    "s": ("0-06:00:00", "0-12:00:00"), "m": ("1-00:00:00", "1-00:00:00"),
    "l": ("3-00:00:00", "2-00:00:00"), "xl": ("5-00:00:00", "3-00:00:00"),
}
# pilot of the sampling schemes: (dataset, labels, subset size or None)
PILOT = [("MUTAG", "none", None), ("MUTAG", "edge", None), ("PTC_MR", "edge", None), ("AIDS", "edge", None),
         ("Mutagenicity", "edge", 1000), ("NCI1", "vertex", 1000), ("PROTEINS", "vertex", None), ("DD", "vertex", 400)]
ENGINES = [("MUTAG", "edge"), ("AIDS", "edge"), ("Mutagenicity", "composite"), ("NCI1", "vertex"),
           ("PROTEINS", "vertex"), ("DD", "vertex")]
# LRGB peptides: dataset -> label modes; exact Grams of the full set (~90 single-thread hours for
# "edge", measured on 300 graphs) in PEPTIDE_PARTS jobs; the pilot runs on a PEPTIDE_SUB subset
# (on the full set one dense float64 Gram is 1.9 GB, a pilot run would hold 20-30 of them).
PEPTIDES = {"Peptides-func": ["edge", "composite"], "Peptides-func-full": ["composite"]}
PEPTIDE_PARTS = 32
PEPTIDE_SUB = 2000
RFF = {"Letter-low": False, "Letter-med": False, "Letter-high": False, "Fingerprint": False,
       "Cuneiform": True, "ENZYMES": True}


class Job:
    def __init__(self, name, cmd, time, after=(), after_kind="afterok", test=False):
        self.name, self.cmd, self.time, self.after, self.after_kind, self.test = name, cmd, time, list(after), after_kind, test


def sbatch_text(job, account, constraint, logs):
    lines = ["#!/bin/bash", f"#SBATCH -J {job.name}", f"#SBATCH -o {logs}/{job.name}.%j.out",
             "#SBATCH -c 1", f"#SBATCH -t {job.time}", f"#SBATCH -A {account}"]
    if job.test:
        lines.append("#SBATCH -p test")
    if constraint:
        lines.append(f"#SBATCH --constraint={constraint}")
    lines += ["set -eo pipefail", f"cd {shlex.quote(str(REPO))}", "source scripts/hpc_env.sh",
              "echo \"host $(hostname) job $SLURM_JOB_ID start $(date -Is) commit $(git rev-parse --short HEAD)\"",
              f"${{GTIME:-/usr/bin/time}} -v -o {logs}/{job.name}.$SLURM_JOB_ID.time {job.cmd}",
              "echo \"end $(date -Is)\""]
    return "\n".join(lines) + "\n"


def predict(dataset, labels, matrix, family, extra="", weight=None):
    w = f" --edge-weight {weight[0]} --edge-weight-scale {weight[1]}" if weight else ""
    return f"{PY} exps/predict.py --dataset {dataset} --labels {labels} --matrix {matrix} --family {family}{w} {extra}".strip()


def slug(*parts):
    return re.sub(r"[^A-Za-z0-9_.=-]+", "-", "_".join(str(p) for p in parts if p != ""))


def campaign_exact_predict(a, with_predict):
    jobs = []
    for dataset, (modes, size) in TU.items():
        if a.datasets and dataset not in a.datasets:
            continue
        t_exact, t_other = TIME[size]
        weights = [None, ("gauss", 1.0)] if dataset in MD else [None]
        for labels in modes:
            for matrix in a.matrices:
                for weight in weights:
                    wtag = "" if weight is None else f"w{weight[0]}{weight[1]:g}"
                    base = slug(dataset, labels, matrix, wtag)
                    parts = PARTS[size] if labels != "none" else 1
                    if parts > 1:
                        ids = []
                        for k in range(parts):
                            jobs.append(Job(slug("ex", base, f"p{k}"), predict(dataset, labels, matrix, "exact",
                                            f"--parts {parts} --part {k} --no-eval", weight), t_exact))
                            ids.append(jobs[-1].name)
                        jobs.append(Job(slug("ex", base, "merge"), predict(dataset, labels, matrix, "exact",
                                        f"--parts {parts} --merge", weight), t_other, after=ids))
                    else:
                        jobs.append(Job(slug("ex", base), predict(dataset, labels, matrix, "exact", "", weight), t_exact))
                    exact_job = jobs[-1].name
                    if not with_predict:
                        continue
                    runs = [("mc", f"--m {m}", f"mc{m}") for m in a.ms]
                    if labels in ("none", "edge"):
                        runs += [("gvoys", f"--anchor-fraction {r:g} --n-samples-gvoys {a.gvoys_samples}", f"gv{r:g}")
                                 for r in a.anchors]
                    runs += [("trunc", f"--k0 {k}", f"tr{k}") for k in a.k0s
                             if labels == "none" or k <= (3 if labels == "composite" else 4)]
                    for family, extra, short in runs:
                        jobs.append(Job(slug("pr", base, short), predict(dataset, labels, matrix, family, extra, weight),
                                        t_other, after=[exact_job], after_kind="afterany"))
            if with_predict:
                jobs.append(Job(slug("pr", dataset, labels, "wl"), predict(dataset, labels, "A", "wl"), TIME[size][1]))
    if with_predict:
        jobs = [j for j in jobs if j.name.startswith("pr")] + [j for j in jobs if j.name.startswith("ex")]
    return jobs


def campaign_scaling(a):
    """W = A (lambda = c / rho^2, MCRWK with beta from src.variance) and W = P (lambda = c, since rho(P) = 1; the same --c for both)."""
    jobs = []
    common = (f"--methods direct cg fixed_point sylvester gvoys mc_fixed "
              f"--solver-tols {' '.join(f'{t:g}' for t in a.tols)} --anchor-fractions {' '.join(f'{r:g}' for r in a.anchors)} "
              f"--mc-fixed-m 100 1000 10000 --n-samples-gvoys {a.gvoys_samples} --n-repeats {a.repeats}")
    for matrix in a.matrices:
        w = f"--matrix A --c {a.c}" if matrix == "A" else f"--matrix P --lmbd {a.c}"
        for case in ("unlabeled", "labeled"):
            groups = [[2 ** p for p in range(3, 9)]] + [[2 ** p] for p in range(9, 14)]
            for sizes in groups:
                n = sizes[-1]
                name = slug("sc", matrix, case, f"N{sizes[0]}" + (f"-{n}" if len(sizes) > 1 else ""))
                out = f"results/tmlr/scaling/{name}.json"
                time = "0-12:00:00" if n <= 2048 else ("1-00:00:00" if n == 4096 else "2-00:00:00")
                jobs.append(Job(name, f"{PY} exps/scaling.py --cases {case} --sizes {' '.join(map(str, sizes))} {w} "
                                      f"{common} --output {out}", time))
    return jobs


def campaign_rff(a):
    jobs = []
    for dataset, labels in RFF.items():
        for with_labels in ([False, True] if labels else [False]):
            lab = " --with-labels" if with_labels else ""
            tag = "lab" if with_labels else "att"
            ex = slug("rf", dataset, tag, "exact")
            jobs.append(Job(ex, f"{PY} exps/rff.py --dataset {dataset} --family exact{lab}", "2-00:00:00"))
            for m in a.rff_walk_ms:
                jobs.append(Job(slug("rf", dataset, tag, f"walk{m}"), f"{PY} exps/rff.py --dataset {dataset} --family walk "
                                f"--m {m}{lab}", "2-00:00:00", after=[ex], after_kind="afterany"))
            for m in a.rff_matvec_ms:
                jobs.append(Job(slug("rf", dataset, tag, f"matvec{m}"), f"{PY} exps/rff.py --dataset {dataset} "
                                f"--family matvec --m {m}{lab}", "2-00:00:00", after=[ex], after_kind="afterany"))
        jobs.append(Job(slug("rf", dataset, "wl"), f"{PY} exps/rff.py --dataset {dataset} --family wl", "0-06:00:00"))
    return jobs


def campaign_pilot(a):
    jobs = []
    for dataset, labels, sub in PILOT:
        if a.datasets and dataset not in a.datasets:
            continue
        t_exact, t_other = TIME["l" if sub else TU[dataset][1]]
        common = f"--dataset {dataset} --labels {labels}" + (f" --max-graphs {sub}" if sub else "")
        base = slug("pi", dataset, labels)
        jobs.append(Job(slug(base, "exact"), f"{PY} exps/pilot_sampling.py {common} --exact-only", t_exact))
        exact_job = jobs[-1].name
        schemes = ["iid", "free"] if labels == "none" else ["iid", "markov", "emp", "free"]
        for scheme in schemes:
            jobs.append(Job(slug(base, scheme), f"{PY} exps/pilot_sampling.py {common} --schemes {scheme} "
                            f"--ms {' '.join(map(str, a.pilot_ms))} --k0s {' '.join(map(str, a.pilot_k0s))}",
                            t_other, after=[exact_job], after_kind="afterany"))
    return jobs


def campaign_peptides(a):
    jobs = []
    for dataset, modes in PEPTIDES.items():
        if a.datasets and dataset not in a.datasets:
            continue
        for labels in modes:
            base = slug(dataset, labels, "A")
            ids = []
            for k in range(PEPTIDE_PARTS):
                jobs.append(Job(slug("ex", base, f"p{k}"), predict(dataset, labels, "A", "exact",
                                f"--parts {PEPTIDE_PARTS} --part {k} --no-eval"), "1-00:00:00"))
                ids.append(jobs[-1].name)
            jobs.append(Job(slug("ex", base, "merge"), predict(dataset, labels, "A", "exact",
                            f"--parts {PEPTIDE_PARTS} --merge --no-eval"), "1-00:00:00", after=ids))
            merge = jobs[-1].name
            for target in (dataset, dataset.replace("func", "struct")):      # struct reuses the func Gram
                jobs.append(Job(slug("ev", target, labels, "exact"), predict(target, labels, "A", "exact", "--seeds 41"),
                                "5-00:00:00", after=[merge]))
            common = f"--dataset {dataset} --labels {labels} --max-graphs {PEPTIDE_SUB} --no-eval"
            pbase = slug("pi", dataset, labels)
            jobs.append(Job(slug(pbase, "exact"), f"{PY} exps/pilot_sampling.py {common} --exact-only", "2-00:00:00"))
            for target in (dataset, dataset.replace("func", "struct")):
                if labels == "composite":
                    jobs.append(Job(slug("wl", target, labels), predict(target, labels, "A", "wl", "--seeds 41"),
                                    "5-00:00:00"))
            for scheme in ("iid", "markov", "emp", "free"):
                jobs.append(Job(slug(pbase, scheme), f"{PY} exps/pilot_sampling.py {common} --schemes {scheme} "
                                f"--ms {' '.join(map(str, a.pilot_ms))} --k0s {' '.join(map(str, a.pilot_k0s))}",
                                "2-00:00:00", after=[slug(pbase, "exact")], after_kind="afterany"))
    return jobs


def campaign_engines(a):
    jobs = [Job(slug("en", d, l), f"{PY} exps/walk_engines.py --dataset {d} --labels {l}", "1-00:00:00")
            for d, l in ENGINES if not a.datasets or d in a.datasets]
    jobs.append(Job("en_BA", f"{PY} exps/walk_engines.py --ba-sizes 512 1024 2048 4096 8192", "1-00:00:00"))
    return jobs


def campaign_smoke(a):
    out = "results/tmlr/smoke"
    small = "--max-graphs 40 --outer 3 --inner 2 --seeds 41"
    jobs = [Job("sm_exact", predict("MUTAG", "edge", "A", "exact", small), "00:30:00", test=True)]
    for fam, extra in (("mc", "--m 300"), ("gvoys", "--n-samples-gvoys 10 --anchor-fraction 0.25"),
                       ("trunc", "--k0 2"), ("wl", "")):
        jobs.append(Job(f"sm_{fam}", predict("MUTAG", "edge", "A", fam, f"{extra} {small}"), "00:30:00",
                        after=["sm_exact"], after_kind="afterany", test=True))
    jobs.append(Job("sm_nci1_vertex", predict("NCI1", "vertex", "A", "mc", f"--m 300 {small}"), "00:30:00", test=True))
    jobs.append(Job("sm_rff", f"{PY} exps/rff.py --dataset Letter-med --family matvec --m 200 --max-graphs 150 "
                              f"--outer 3 --inner 2 --seeds 41 --output {out}/rff.json", "00:30:00", test=True))
    jobs.append(Job("sm_pilot", f"{PY} exps/pilot_sampling.py --dataset MUTAG --labels edge --max-graphs 40 "
                                f"--ms 300 --seeds 41 --outer 3 --inner 2 --schemes iid free --k0s -1 1 "
                                f"--output {out}/pilot.json", "00:30:00", after=["sm_exact"], after_kind="afterany",
                    test=True))
    jobs.append(Job("sm_engines", f"{PY} exps/walk_engines.py --dataset MUTAG --labels edge --walks 200 "
                                  f"--walk-graphs 5 --ba-sizes 256 --output {out}/engines.json", "00:30:00", test=True))
    jobs.append(Job("sm_scaling", f"{PY} exps/scaling.py --sizes 16 128 --n-repeats 1 --matrix A --methods direct cg "
                                  f"fixed_point gvoys mc_fixed --solver-tols 1e-2 --anchor-fractions 1 0.25 "
                                  f"--mc-fixed-m 100 --n-samples-gvoys 5 --output {out}/scaling.json",
                    "00:30:00", test=True))
    return jobs


def _days(t):
    d, hms = t.split("-") if "-" in t else ("0", t)
    h, m, sec = map(int, hms.split(":"))
    return int(d) + (h + m / 60 + sec / 3600) / 24


def group_jobs(jobs):
    """One job per (dataset, labels, W) for the pr_ runs: fewer Slurm jobs, still -c 1 and resumable.

    Commands run one after another (a failing run does not stop the rest);
    the wall-time limit is the sum, capped at the 30 days of the rocky partition.
    """
    out, groups = [], {}
    for job in jobs:
        if not job.name.startswith("pr_") or job.name.endswith("_wl"):
            out.append(job)
            continue
        key = job.name.rsplit("_", 1)[0]
        groups.setdefault(key, []).append(job)
    for key, members in groups.items():
        days = min(29.9, sum(_days(j.time) for j in members))
        time = f"{int(days)}-{int(days % 1 * 24):02d}:00:00"
        cmd = "bash -c " + shlex.quote("; ".join(j.cmd for j in members))
        after = sorted({n for j in members for n in j.after})
        out.append(Job(key + "_all", cmd, time, after=after, after_kind="afterany"))
    return out


def submit(jobs, directory, only):
    ids_path = directory / "submitted.json"
    ids = json.loads(ids_path.read_text()) if ids_path.exists() else {}
    for job in jobs:
        if only and not re.search(only, job.name):
            continue
        deps = [ids[n] for n in job.after if n in ids]
        cmd = ["sbatch", "--parsable"]
        if deps:
            cmd.append(f"--dependency={job.after_kind}:{':'.join(deps)}")
        cmd.append(str(directory / f"{job.name}.sbatch"))
        out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()
        ids[job.name] = out.split(";")[0]
        ids_path.write_text(json.dumps(ids, indent=1))
        print(f"{job.name}: {ids[job.name]}" + (f" (after {','.join(deps)})" if deps else ""), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("campaign", choices=["smoke", "scaling", "exact", "predict", "rff", "pilot", "engines", "peptides"])
    p.add_argument("--account", required=True, help="Slurm project (-A), see `mp` on the cluster.")
    p.add_argument("--constraint", default="type_d", help="Node type; '' disables.")
    p.add_argument("--submit", action="store_true")
    p.add_argument("--only", help="Regex on job names (submit a subset).")
    p.add_argument("--group", action="store_true",
                   help="predict: one job per (dataset, labels, W) running its families in sequence "
                        "(about 100 jobs instead of ~1100, if the cluster limits submitted jobs).")
    p.add_argument("--datasets", nargs="+")
    p.add_argument("--matrices", nargs="+", default=["A", "P"])
    p.add_argument("--ms", type=int, nargs="+", default=[100, 1000, 10000, 100000])
    p.add_argument("--anchors", type=float, nargs="+", default=[1.0, 0.25, 0.05, 0.01])
    p.add_argument("--gvoys-samples", type=int, default=100)
    p.add_argument("--k0s", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--tols", type=float, nargs="+", default=[1e-2, 1e-4, 1e-6])
    p.add_argument("--c", type=float, default=0.3)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--rff-walk-ms", type=int, nargs="+", default=[1000, 10000, 100000])
    p.add_argument("--rff-matvec-ms", type=int, nargs="+", default=[200, 1000, 5000])
    p.add_argument("--pilot-ms", type=int, nargs="+", default=[1000, 10000])
    p.add_argument("--pilot-k0s", type=int, nargs="+", default=[-1, 1, 2])
    a = p.parse_args()
    jobs = {"smoke": campaign_smoke, "scaling": campaign_scaling, "rff": campaign_rff,
            "pilot": campaign_pilot, "engines": campaign_engines, "peptides": campaign_peptides,
            "exact": lambda a: campaign_exact_predict(a, False),
            "predict": lambda a: campaign_exact_predict(a, True)}[a.campaign](a)
    if a.group:
        jobs = group_jobs(jobs)
    names = [j.name for j in jobs]
    if len(set(names)) != len(names):
        sys.exit("duplicate job names")
    directory = REPO / "jobs" / a.campaign
    logs = f"logs/{a.campaign}"
    directory.mkdir(parents=True, exist_ok=True)
    (REPO / logs).mkdir(parents=True, exist_ok=True)
    order = {j.name: j for j in jobs}
    ordered, seen = [], set()

    def visit(job):                                   # dependencies first
        if job.name in seen:
            return
        seen.add(job.name)
        for n in job.after:
            visit(order[n])
        ordered.append(job)
    for job in jobs:
        visit(job)
    for job in ordered:
        (directory / f"{job.name}.sbatch").write_text(sbatch_text(job, a.account, a.constraint, logs))
    (directory / "manifest.json").write_text(json.dumps(
        [{"name": j.name, "cmd": j.cmd, "time": j.time, "after": j.after, "after_kind": j.after_kind} for j in ordered],
        indent=1))
    print(f"{len(ordered)} jobs in {directory.relative_to(REPO)}")
    if a.submit:
        submit(ordered, directory, a.only)


if __name__ == "__main__":
    main()
