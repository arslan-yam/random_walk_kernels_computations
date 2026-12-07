"""Weisfeiler-Lehman subtree kernel (Shervashidze et al., 2011) on src.datasets graphs.

Initial colours: vertex labels (use_vertex) or one constant colour. Messages:
neighbour colours, or (edge label, neighbour colour) with use_edge. The kernel
for h iterations is K_h = sum_{i <= h} X_i X_i^T with X_i the colour counts of
iteration i; experiments use the unit-diagonal K_h and choose h in the inner CV.
"""

import time

import numpy as np
import scipy.sparse as sp


def _neighbours(g, use_edge):
    nb = [[] for _ in range(g.n)]
    for e, (a, b) in enumerate(g.edges):
        lab = int(g.elab[e]) if use_edge else 0
        nb[a].append((lab, b))
        if a != b:
            nb[b].append((lab, a))
    return nb


def features(graphs, h_max, use_vertex=True, use_edge=False):
    """[X_0, ..., X_hmax]: sparse graphs x colours count matrices."""
    colours = [np.asarray(g.vlab, int).copy() if use_vertex and g.vlab is not None else np.zeros(g.n, int)
               for g in graphs]
    nbs = [_neighbours(g, use_edge and g.elab is not None) for g in graphs]
    mats = []
    for it in range(h_max + 1):
        if it > 0:
            table, new = {}, []
            for col, nb in zip(colours, nbs):
                new.append(np.array([table.setdefault((int(col[u]), tuple(sorted((l, int(col[v])) for l, v in nb[u]))),
                                                      len(table)) for u in range(len(col))], dtype=int))
            colours = new
        index, rows, cols = {}, [], []
        for i, col in enumerate(colours):
            for c in col:
                rows.append(i)
                cols.append(index.setdefault(int(c), len(index)))
        mats.append(sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(graphs), len(index))))
    return mats


def grams(graphs, hs=(1, 2, 3, 4, 5), use_vertex=True, use_edge=False):
    """{h: raw K_h} and the time to compute all of them."""
    t0 = time.perf_counter()
    X = features(graphs, max(hs), use_vertex, use_edge)
    K = np.zeros((len(graphs), len(graphs)))
    out = {}
    for i, Xi in enumerate(X):
        K = K + (Xi @ Xi.T).toarray()
        if i in hs:
            out[i] = K.copy()
    return out, time.perf_counter() - t0
