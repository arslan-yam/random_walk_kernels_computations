"""AIDS, exact labeled RWK at c = 0.7 (uniform and degree v, w): paper C grid vs C up to 1e6 (k0_check.py, short)."""
import sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import norm_check as nc
graphs, y, task, idx = nc.load("AIDS", None)
PAPER_C = list(nc.C_VALUES); WIDE_C = PAPER_C + [1e3, 1e4, 1e5, 1e6]
for var in ("P", "A"):
    z = np.load(REPO / f"rebuttal/norm_check/AIDS_2000_labeled_{var}.npz")
    for vec in ("uniform", "degree"):
        K = z[f"{vec}|0.7"].astype(float)
        nc.C_VALUES = WIDE_C
        acc = [nc.nested([K], y, task, s) for s in nc.SEEDS]
        nc.C_VALUES = PAPER_C
        print(f"AIDS {var} {vec:7s} c=0.7, C<=1e6: {np.mean([a[0] for a in acc]):.3f} "
              f"({', '.join(f'{a[0]:.3f}' for a in acc)})", flush=True)
