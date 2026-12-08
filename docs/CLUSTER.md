# TMLR experiments on the HSE cluster (cHARISMa)

Cluster rules: see the group notes (`hse_hpc_cluster.md`). In short: nothing heavy on the login node,
no internet on compute nodes, `-c 1 -t ... -A <project> --constraint=type_d`, no `--mem`, monthly
maintenance requeues jobs (all scripts here resume from their JSON).

## 0. Once (login node)

```bash
git clone <repo-url> ~/mcrwk && cd ~/mcrwk
```

```bash
bash scripts/hpc_setup.sh
```

```bash
source scripts/hpc_env.sh && python scripts/download_data.py
```

`download_data.py` fetches only the datasets in `src/datasets.py:APPROVED`. Datasets in `PENDING`
(PROTEINS_full, SYNTHETICnew, Synthie, FRANKENSTEIN, BZR/COX2/DHFR with coordinates) need the
authors' approval first, then `--pending NAME`.

LRGB Peptides are not TU archives: convert them on the Mac (`python -I scripts/convert_peptides.py`,
needs RDKit; raw files in `tu_datasets/Peptides_raw/`) and copy the four converted sets:

```bash
rsync -av tu_datasets/Peptides-func tu_datasets/Peptides-func-full tu_datasets/Peptides-struct tu_datasets/Peptides-struct-full hse-hpc:mcrwk/tu_datasets/
```

## 1. Smoke test (test partition, 30 min)

```bash
python scripts/make_jobs.py smoke --account <proj> --submit
```

Check `logs/smoke/*.out` and `results/tmlr/smoke/`, `results/tmlr/predict/MUTAG/*_sub40.json`.

## 2. Campaigns

| campaign | what | jobs |
|---|---|---|
| `scaling` | k(G1,G2) vs N (BA, m=2), W=A and W=P at the same c=0.3 (`--c`; lambda = c / rho_max^2, = c for P): Direct, CG/FPI at 1e-10 + 1e-2/1e-4/1e-6, Sylvester, GVoys r/N in {1, .25, .05, .01}, MCRWK m in {1e2,1e3,1e4}; 10 repeats | 24 |
| `exact` | exact Grams for c in {.05,.1,.2,.3,.5} (one pass), A and P, every label mode; big labeled sets split in parts + merge | 266 |
| `predict` | `exact` + MCRWK m in {1e2..1e5}, GVoys anchors, truncation k0 in 1..4, WL; nested CV 10x3, seeds 41-43 | 1111 (381 with `--group`) |
| `rff` | Letter x3, Fingerprint, Cuneiform, ENZYMES: exact Gaussian vertex kernel, RFF walk and matvec, WL | 62 |
| `pilot` | sampling schemes of MCRWK (`src/sampling.py`): iid (current), markov, emp, free + sketch, each x prefix {0,1} x exact head k0 {-1,1,2} x m {1e3,1e4} x seeds 41-43, both diagonals, nested CV; MUTAG (none, edge), PTC_MR, AIDS, Mutagenicity (1000), NCI1 (1000, vertex), PROTEINS (vertex), D&D (400, vertex); one exact job per dataset first | 38 |
| `engines` | walk engines R0-R5: preparation time and ns per step on six TU label modes and BA N = 512..8192 | 7 |
| `peptides` | exact Grams of the full Peptides-func (15 535 graphs, W=A; edge, composite; -full composite) in 32 parts + merge, no evaluation (~90 CPU-hours for edge, measured on 300 graphs; merge peaks at ~10 GB); Peptides-struct reuses them (`SAME_GRAPHS`). Sampling pilot (iid, markov, emp, free) on a 2000-graph subset, errors and times only. Evaluation on the LRGB split (`protocol.fixed_split`): exact kernel after the merge and WL (composite), func = one-vs-rest SVC, mean test AP; struct = kernel ridge, mean test MAE; valid picks c / h and the penalty | 124 |

```bash
python scripts/make_jobs.py scaling --account <proj> --submit
```

```bash
python scripts/make_jobs.py predict --account <proj> --submit --group
```

```bash
python scripts/make_jobs.py rff --account <proj> --submit
```

```bash
python scripts/make_jobs.py pilot --account <proj> --submit
```

```bash
python scripts/make_jobs.py peptides --account <proj> --submit
```

```bash
python scripts/make_jobs.py engines --account <proj> --submit
```

Pilot tables (after rsync): `python exps/pilot_report.py results/tmlr/pilot/*/*.json --engines results/tmlr/engines/*.json`
writes `results/tmlr/pilot/report.md`.

Dependencies are set automatically (`afterok` from parts to merge, `afterany` from the exact job to the
other families, which read its cached Grams for the errors). Job ids: `jobs/<campaign>/submitted.json`.
`--only REGEX` submits a subset (e.g. `--only 'MUTAG|PTC_MR'`), `--datasets`, `--matrices A`,
`--ms`, `--anchors`, `--k0s`, `--tols`, `--repeats` change the grids.

Resubmitting a job is safe: finished rows (seed x selection x diagonal) are skipped, exact parts that
exist are not recomputed. The job files contain the absolute repo path, so generate them on the cluster.

## 3. Monitoring and results

```bash
squeue -u $USER
```

```bash
sacct -u $USER -S today --format=JobID,JobName%40,State,Elapsed,MaxRSS
```

On the Mac:

```bash
rsync -av --partial --timeout=60 hse-hpc:mcrwk/results/tmlr/ results/tmlr/ --exclude '*.npz'
```

(drop `--exclude '*.npz'` to copy the cached exact Grams as well; they are large for NCI1/DD.)

## Output

- `results/tmlr/predict/<dataset>/<labels>_<W>[_weight]_<family>.json`: `meta` (args, rho_max, dataset
  info, versions), `rows` with `seed`, `selection` (`cv` = c chosen in the inner CV, or a fixed c / h),
  `diagonal` (`biased`/`unbiased` for MCRWK, `psd` for GVoys, `all` otherwise), `score` (accuracy or RMSE),
  fold details, `gram_sec` (one value for all c of a family run), `errors` vs the exact Grams
  (`rel_spread` = |U - U_exact|_F / |U_exact - mean|_F on unit-diagonal Grams), `info.beta` (length
  proposal and the share of pairs with finite variance).
- `results/tmlr/exact/*.npz`: exact Grams per c (`c0.3`, ...), `sec` = time for all c together.
- `results/tmlr/scaling/*.json`: as `exps/scaling.py` (records per method, size, repeat; `setup` holds
  rho_max, lambda and beta).
- `logs/<campaign>/<job>.<id>.time`: GNU time (wall time, peak RSS).
