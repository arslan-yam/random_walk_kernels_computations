#!/bin/bash
# Login node, once: conda env with pinned major versions. Compute nodes have no internet.
#   bash scripts/hpc_setup.sh            (env name: MCRWK_ENV, default mcrwk)
set -euo pipefail
if type module > /dev/null 2>&1; then module purge; module load python; fi
eval "$(conda shell.bash hook)"
ENV=${MCRWK_ENV:-mcrwk}
if ! conda env list | awk '{print $1}' | grep -qx "$ENV"; then
  conda create -y -n "$ENV" --override-channels -c conda-forge \
    python=3.12 "numpy>=2,<3" "scipy>=1.13" "networkx>=3.3" "scikit-learn>=1.5" matplotlib time
fi
conda activate "$ENV"
python - <<'PY'
import numpy, scipy, networkx, sklearn
print("numpy", numpy.__version__, "scipy", scipy.__version__, "networkx", networkx.__version__, "sklearn", sklearn.__version__)
PY
mkdir -p logs results/tmlr
echo "env $ENV ready; next: python scripts/download_data.py"
