#!/bin/zsh
# usage: run_weights.sh DATASET [DATASET ...]   (sequential; logs to rebuttal/norm_check/weights/DATASET.log)
PY=${PY:-$HOME/.pyenv/versions/3.12.5/bin/python}
cd "$(dirname "$0")/../.."
export VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for d in "$@"; do
  $PY -I rebuttal/scripts/weights_check.py "$d" >> rebuttal/norm_check/weights/$d.log 2>&1
done
