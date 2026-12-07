"""Number of non-zero coordinates of the exact labeled feature map phi_G(i), i in [d]^k."""
import sys
import numpy as np
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from exps.common import load_tu
from src.utils import normalized_adj_matrix_labeled
name = sys.argv[1]; kmax = int(sys.argv[2])
graphs, *_ = load_tu(name, root_dir=str(REPO / "tu_datasets"), edge_labels=True)
Ps = [normalized_adj_matrix_labeled(g) for g in graphs]
labels = sorted({l for P in Ps for l in P})
per_graph = np.zeros((len(Ps), kmax + 1)); union = [set() for _ in range(kmax + 1)]
for gi, P in enumerate(Ps):
    n = P[next(iter(P))].shape[0]
    frontier = {(): np.full(n, 1.0 / n)}
    for k in range(kmax + 1):
        per_graph[gi, k] = len(frontier); union[k].update(frontier)
        if k == kmax: break
        nxt = {}
        for seq, row in frontier.items():
            for l, A in P.items():
                r = A.T @ row
                if r.any(): nxt[seq + (l,)] = r
        frontier = nxt
        if len(frontier) > 2_000_000: kmax = k + 1
for k in range(1, len(union)):
    if per_graph[:, k].any():
        print(f"k={k:2d}: d^k={len(labels)**k:>12,d}  nonzero coords per graph: mean {per_graph[:,k].mean():10.1f}, max {per_graph[:,k].max():9.0f};  dataset union {len(union[k]):>10,d}")
