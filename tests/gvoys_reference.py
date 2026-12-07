"""Dense-tensor GVoys (the layout of the authors' reference code), for tests only.

Like the original implementation it stores the loads of every walk in an
(samples x anchors x N) tensor per side and contracts it with the boundary
vectors afterwards; memory O(m r N). The estimator itself follows src.gvoys
(convolution square root f of mu, importance weight deg * S[x, y] per step,
survival correction, shared halting lengths and Rademacher signs per sample),
so both must target the same kernel; tests compare their means with Direct.
"""

import math

import numpy as np

from src.gvoys import f_func_geometric
from src.normalization import symmetric_inputs


def loads(S, length, signs, lam, p_halt, anchors, rng):
    n = S.shape[0]
    T = np.zeros((len(anchors), n))
    for start in range(n):
        x, amp = start, 1.0
        for step in range(length + 1):
            if x in anchors:
                T[anchors[x], start] += amp * signs[step]
            if step == length:
                break
            a, b = S.indptr[x], S.indptr[x + 1]
            if a == b:
                break
            p = a + int(rng.integers(b - a))
            k = step + 1
            amp *= (b - a) * S.data[p] * math.sqrt(f_func_geometric(k, lam) / f_func_geometric(k - 1, lam) / (1 - p_halt))
            x = int(S.indices[p])
    return T


def gram(Ps, vs, ws, lam, p_halt=0.2, samples=200, anchor_fraction=1.0, seed=0, row_normalized=True):
    rng = np.random.default_rng(seed)
    inputs = [symmetric_inputs(P, v, w, False, row_normalized) for P, v, w in zip(Ps, vs, ws)]
    features = np.zeros((len(Ps), samples))
    for j in range(samples):
        sides = []
        for _ in range(2):
            length = int(rng.geometric(p_halt) - 1)
            sides.append((length, rng.choice([-1.0, 1.0], size=length + 1)))
        for g, (S, v, w) in enumerate(inputs):
            n = len(v)
            r = max(1, int(anchor_fraction * n))
            ids = np.sort(rng.choice(n, r, replace=False))
            anchors = {int(x): i for i, x in enumerate(ids)}
            left = loads(S, *sides[0], lam, p_halt, anchors, rng) @ v
            right = loads(S, *sides[1], lam, p_halt, anchors, rng) @ w
            features[g, j] = n / r * float(left @ right)
    return features @ features.T / samples
