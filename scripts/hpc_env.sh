# Sourced by every cluster job (and by hand on the login node): conda env, single-threaded BLAS, GNU time.
# Env name: MCRWK_ENV (default mcrwk), created by scripts/hpc_setup.sh.
if type module > /dev/null 2>&1; then module purge > /dev/null 2>&1; module load python > /dev/null 2>&1; fi
eval "$(conda shell.bash hook)"
conda activate "${MCRWK_ENV:-mcrwk}"
export GTIME=$CONDA_PREFIX/bin/time   # GNU time from conda: wall time and peak RSS of a run
# One thread per job: timings are single-core, as in the paper, and -c 1 keeps the CPU load at 100%.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
