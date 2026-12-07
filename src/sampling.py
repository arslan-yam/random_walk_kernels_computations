"""Pilot of MCRWK samplers: walk engines (R0-R5) and label-sequence schemes (A1-A4, B1, B2).

Kernel (geometric, W = A or P): k(G, G') = sum_j c^j sum_{L in labels^j} s_L(G) s_L(G'),
s_L(G) = v^T W~^(l_1) ... W~^(l_j) w,  W~ = W / rho  (rho = rho_max for A, 1 for P),
i.e. lambda = c / rho^2 on the unscaled matrices, as in src.exact and src.truncation.

One walk: start x_0 ~ v / |v|_1 with weight |v|_1; a step from x with label l takes an arc of
the group (x, l) with probability proportional to its weight and multiplies the walk weight by
the group mass; the value after j steps is weight * w(x_j), an unbiased estimate of s_L(G).

Walk engines (same distribution of values, different cost):
  R0 legacy   src.mcrwk._rows + _features: Python loop over all n rows of every label (O(n L_G)).
  R1 grouped  arcs sorted by (source, label) in numpy, O(|E|) (plus the sort); the group of (x, l)
              is found by a dense n x L table when it is small, else by binary search; the arc
              inside the group by binary search on cumulative weights ("cdf").
  R2 uniform  unweighted groups: arc = start + floor(u * count), O(1), weight = group mass.
  R3 alias    weighted groups: Vose alias tables (O(|E|) build), O(1) per step.
  R4 lazy     no preparation: a row is built from the input CSR of its label on first visit.
  R5 vector   all walks of one graph advance together, one numpy operation per step
              (R1 + R2, alias tables for weighted groups). The schemes below use R5.
R0-R4 run one Python loop iteration per step (walk_loop), R5 one numpy pass per step (walk_shared).

Label-sequence schemes (all unbiased; scale * F F^T estimates K for every c <= cmax):
  iid     (A1) L ~ q^K, q = arc-label frequencies of the dataset (the current MCRWK).
  markov  (A2) L_1 ~ q_1, L_{t+1} ~ T(L_t, .): first-label and bigram frequencies of P-walks over
              the dataset, mixed with eps * uniform per step. Every sequence of a dataset graph has
              positive probability already for eps = 0 (its bigrams were counted).
  emp     (A3) the first min(K, k_pilot) labels from the empirical law of n_pilot free walks over
              the dataset, mixed with emp_eps * markov, continued by markov transitions.
  free    (B1) no shared sequence: every graph runs its own free walks (arc proportional to weight
              among all labels); feature = sparse vector over label sequences (trie ids).
  sketch  (B2) free features projected to D dimensions by a random signed hash (count sketch).
Options: prefix (every prefix j <= K of a walk is a feature, weight mu_j / P(K >= j)) and head k0
(A4: lengths j <= k0 exactly by src.truncation, Monte Carlo only for j > k0, K = k0 + 1 + Geom(beta)).
Both diagonals: "biased" (PSD, Gram of the replica mean) and "unbiased" (replica cross products).
"""

import math
import time

import numpy as np
import scipy.sparse as sp

from . import mcrwk, truncation

SHARED = ("iid", "markov", "emp")
FREE = ("free", "sketch")
SCHEMES = SHARED + FREE
ENGINES = ("R0", "R1", "R2", "R3", "R4", "R5")


# ----------------------------------------------------------------------------- preparation (R1-R3)
def _arcs(W, scale=1.0):
    """src, dst, weight * scale, label of all arcs; W is a matrix (label 0) or {label: matrix}."""
    items = list(W.items()) if isinstance(W, dict) else [(0, W)]
    parts = []
    for l, M in items:
        M = sp.coo_matrix(M)
        parts.append((M.row.astype(np.int64), M.col.astype(np.int64), M.data.astype(float) * scale,
                      np.full(M.nnz, int(l), dtype=np.int64)))
    if not parts:
        e = np.empty(0, dtype=np.int64)
        return e, e, np.empty(0), e
    return tuple(np.concatenate(x) for x in zip(*parts))


def _vose(p):
    """Alias table (prob, alias) of the distribution proportional to p (local indices)."""
    n = len(p)
    p = np.asarray(p, float) * n / p.sum()
    prob, alias = np.ones(n), np.arange(n)
    small = [i for i in range(n) if p[i] < 1.0]
    large = [i for i in range(n) if p[i] >= 1.0]
    while small and large:
        s, l = small.pop(), large.pop()
        prob[s], alias[s] = p[s], l
        p[l] -= 1.0 - p[s]
        (small if p[l] < 1.0 else large).append(l)
    return prob, alias


def _reduceat(fn, x, starts, counts):
    out = np.zeros(len(starts))
    nz = counts > 0
    if nz.any():
        out[nz] = fn.reduceat(x, starts[nz])
    return out


class Prep:
    """Arcs of one graph sorted by (source, label), grouped by (x, l) and by x (R1-R3).

    All arrays are O(|E| + n); the optional dense lookup table has n * L entries and is
    built only when n * L <= dense_factor * |E| + 4096.
    """

    def __init__(self, W, n, n_labels, scale=1.0, alias=True, dense_factor=8):
        src, dst, val, lab = _arcs(W, scale)
        order = np.lexsort((lab, src))
        src, dst, val, lab = src[order], dst[order], val[order], lab[order]
        self.n, self.L = int(n), int(n_labels)
        self.dst, self.val, self.lab = dst, val, lab
        key = src * self.L + lab
        if len(key):
            self.gkey, self.gstart, self.gcount = np.unique(key, return_index=True, return_counts=True)
        else:
            self.gkey = self.gstart = self.gcount = np.empty(0, dtype=np.int64)
        self.gmass = _reduceat(np.add, val, self.gstart, self.gcount)
        gmax = _reduceat(np.maximum, val, self.gstart, self.gcount)
        gmin = _reduceat(np.minimum, val, self.gstart, self.gcount)
        self.guniform = gmax <= gmin * (1 + 1e-12)
        self.cum = np.cumsum(val)
        self.gbase = (self.cum[self.gstart] - val[self.gstart]) if len(key) else np.empty(0)
        self.table = None
        if self.n * self.L <= dense_factor * len(key) + 4096:
            self.table = np.full(self.n * self.L, -1, dtype=np.int64)
            self.table[self.gkey] = np.arange(len(self.gkey))
        nodes = np.arange(self.n)
        self.vstart = np.searchsorted(src, nodes)
        self.vcount = np.searchsorted(src, nodes, side="right") - self.vstart
        self.vmass = np.bincount(src, weights=val, minlength=self.n)
        vmax = _reduceat(np.maximum, val, self.vstart, self.vcount)
        vmin = _reduceat(np.minimum, val, self.vstart, self.vcount)
        self.vuniform = vmax <= vmin * (1 + 1e-12)
        has = self.vcount > 0
        self.vbase = np.zeros(self.n)
        self.vbase[has] = self.cum[self.vstart[has]] - val[self.vstart[has]]
        self.weighted = not (bool(self.guniform.all()) and bool(self.vuniform.all()))
        self.alias_prob = np.ones(len(val))
        self.alias_idx = np.zeros(len(val), dtype=np.int64)
        self.has_alias = bool(alias)
        if alias:
            for g in np.flatnonzero(~self.guniform):
                a, b = self.gstart[g], self.gstart[g] + self.gcount[g]
                self.alias_prob[a:b], self.alias_idx[a:b] = _vose(val[a:b])

    def group(self, x, l):
        """Group index of (x, l), -1 if x has no arc with label l (vectorized)."""
        key = np.asarray(x, dtype=np.int64) * self.L + np.asarray(l, dtype=np.int64)
        if self.table is not None:
            return self.table[key]
        if not len(self.gkey):
            return np.full(np.shape(key), -1, dtype=np.int64)
        i = np.minimum(np.searchsorted(self.gkey, key), len(self.gkey) - 1)
        return np.where(self.gkey[i] == key, i, -1)

    def pick(self, g, rng, sampler="alias"):
        """Arc index for every group in g: uniform slot (R2), alias (R3) or binary search (cdf)."""
        start, cnt = self.gstart[g], self.gcount[g]
        u = rng.random(len(g))
        if self.weighted and (sampler == "cdf" or not self.has_alias):
            arc = np.searchsorted(self.cum, self.gbase[g] + u * self.gmass[g], side="right")
            return np.clip(arc, start, start + cnt - 1)
        slot = np.minimum((u * cnt).astype(np.int64), cnt - 1)
        if self.weighted:
            u2 = rng.random(len(g))
            keep = self.guniform[g] | (u2 < self.alias_prob[start + slot])
            slot = np.where(keep, slot, self.alias_idx[start + slot])
        return start + slot

    def pick_free(self, x, rng):
        """Arc out of x proportional to its weight among all labels (uniform when unweighted)."""
        start, cnt = self.vstart[x], self.vcount[x]
        u = rng.random(len(x))
        if self.weighted:
            arc = np.searchsorted(self.cum, self.vbase[x] + u * self.vmass[x], side="right")
            return np.clip(arc, start, start + cnt - 1)
        return start + np.minimum((u * cnt).astype(np.int64), cnt - 1)


def _starts(v, size, rng):
    v = np.asarray(v, float)
    if np.all(v == v[0]):
        return rng.integers(len(v), size=size)
    return rng.choice(len(v), size=size, p=v / v.sum())


# ----------------------------------------------------------------------------- R5: vectorized walks
def walk_shared(prep, v, w, seq, lengths, rng, sampler="alias"):
    """values (M x (Kmax + 1)): value of walk s after j <= lengths[s] steps along seq[s] (0 if killed)."""
    lengths = np.asarray(lengths, dtype=np.int64)
    M = len(lengths)
    K = int(lengths.max()) if M else 0
    out = np.zeros((M, K + 1))
    if M == 0:
        return out
    vsum = float(np.sum(v))
    x = _starts(v, M, rng)
    weight = np.full(M, vsum)
    out[:, 0] = weight * w[x]
    alive = np.arange(M)
    for t in range(K):
        alive = alive[lengths[alive] > t]
        if not len(alive):
            break
        lab = seq[alive, t]
        g = prep.group(x[alive], np.maximum(lab, 0))
        ok = (g >= 0) & (lab >= 0)
        alive, g = alive[ok], g[ok]
        if not len(alive):
            break
        arc = prep.pick(g, rng, sampler)
        weight[alive] *= prep.gmass[g]
        x[alive] = prep.dst[arc]
        out[alive, t + 1] = weight[alive] * w[x[alive]]
    return out


def walk_free(prep, v, w, lengths, rng, start_with_arcs=False):
    """Free walks (arc proportional to weight among all labels): values (M x (K+1)), labels (M x K, -1 unused)."""
    lengths = np.asarray(lengths, dtype=np.int64)
    M = len(lengths)
    K = int(lengths.max()) if M else 0
    vals = np.zeros((M, K + 1))
    labs = np.full((M, K), -1, dtype=np.int64)
    if M == 0:
        return vals, labs
    v = np.asarray(v, float)
    if start_with_arcs:
        v = np.where(prep.vcount > 0, v, 0.0)
    vsum = float(v.sum())
    if vsum <= 0:
        return vals, labs
    x = _starts(v, M, rng)
    weight = np.full(M, vsum)
    vals[:, 0] = weight * w[x]
    alive = np.arange(M)
    for t in range(K):
        alive = alive[(lengths[alive] > t) & (prep.vcount[x[alive]] > 0)]
        if not len(alive):
            break
        arc = prep.pick_free(x[alive], rng)
        weight[alive] *= prep.vmass[x[alive]]
        x[alive] = prep.dst[arc]
        labs[alive, t] = prep.lab[arc]
        vals[alive, t + 1] = weight[alive] * w[x[alive]]
    return vals, labs


# ----------------------------------------------------------------------------- R0-R4: per-walk loops
class LazyRows:
    """R4: CDF rows of (label, x) built from the input CSR on first visit and memoized."""

    def __init__(self, W, scale=1.0):
        items = W.items() if isinstance(W, dict) else [(0, W)]
        self.csr = {int(l): sp.csr_matrix(M) for l, M in items}
        self.scale = scale
        self.memo = {}

    def row(self, l, x):
        key = (l, x)
        r = self.memo.get(key)
        if r is None:
            M = self.csr.get(l)
            if M is None:
                r = (None, None, 0.0)
            else:
                a, b = M.indptr[x], M.indptr[x + 1]
                wts = M.data[a:b] * self.scale
                mass = float(wts.sum())
                r = (M.indices[a:b], np.cumsum(wts) / mass if mass else None, mass)
            self.memo[key] = r
        return r


def prepare_engine(engine, W, n, n_labels, scale=1.0):
    """The per-graph structure of an engine (R0: legacy rows dict, R1-R3/R5: Prep, R4: LazyRows)."""
    if engine == "R0":
        items = W.items() if isinstance(W, dict) else [(0, W)]
        return {int(l): mcrwk._rows(sp.csr_matrix(M) * scale) for l, M in items}
    if engine == "R4":
        return LazyRows(W, scale)
    return Prep(W, n, n_labels, scale, alias=engine in ("R3", "R5"))


def walk_loop(engine, state, v, w, seq, lengths, rng):
    """Values after exactly lengths[s] steps (one Python iteration per step), engines R0-R4."""
    lengths = np.asarray(lengths, dtype=np.int64)
    x0 = _starts(v, len(lengths), rng)
    vsum = float(np.sum(v))
    out = np.zeros(len(lengths))
    for s, K in enumerate(lengths):
        x, weight = int(x0[s]), vsum
        for t in range(int(K)):
            l = int(seq[s, t])
            u = rng.random()
            if engine == "R0":
                rows = state.get(l)
                if rows is None:
                    weight = 0.0
                    break
                nbrs, cdf, mass = rows[x]
                if mass == 0:
                    weight = 0.0
                    break
                x = int(nbrs[np.searchsorted(cdf, u, side="right")])
            elif engine == "R4":
                nbrs, cdf, mass = state.row(l, x)
                if not mass:
                    weight = 0.0
                    break
                x = int(nbrs[min(np.searchsorted(cdf, u, side="right"), len(nbrs) - 1)])
            else:
                key = x * state.L + l
                if state.table is not None:
                    g = int(state.table[key])
                else:
                    i = int(np.searchsorted(state.gkey, key))
                    g = i if i < len(state.gkey) and state.gkey[i] == key else -1
                if g < 0:
                    weight = 0.0
                    break
                start, cnt, mass = int(state.gstart[g]), int(state.gcount[g]), float(state.gmass[g])
                if engine == "R1" or (state.weighted and engine == "R2"):
                    arc = min(max(int(np.searchsorted(state.cum, state.gbase[g] + u * mass, side="right")), start),
                              start + cnt - 1)
                else:   # R2 uniform slot, R3 alias
                    slot = min(int(u * cnt), cnt - 1)
                    if engine == "R3" and not state.guniform[g] and rng.random() >= state.alias_prob[start + slot]:
                        slot = int(state.alias_idx[start + slot])
                    arc = start + slot
                x = int(state.dst[arc])
            weight *= mass
        out[s] = weight * w[x]
    return out


# ----------------------------------------------------------------------------- label proposals
def _cum_sample(cum, rng, size):
    return np.minimum(np.searchsorted(cum, rng.random(size) * cum[-1], side="right"), len(cum) - 1)


class IID:
    """A1: L_t i.i.d. from q."""

    def __init__(self, q):
        self.q = np.asarray(q, float) / np.sum(q)
        self.logq = np.log(self.q)
        self.cum = np.cumsum(self.q)

    def sample(self, lengths, rng):
        K = int(np.max(lengths)) if len(lengths) else 0
        seq = _cum_sample(self.cum, rng, (len(lengths), K))
        return seq, self.prefix_logq(seq, lengths)

    def prefix_logq(self, seq, lengths):
        K = seq.shape[1]
        step = self.logq[seq] * (np.arange(K)[None, :] < np.asarray(lengths)[:, None])
        return np.concatenate([np.zeros((len(seq), 1)), np.cumsum(step, axis=1)], axis=1)


def label_frequencies(mats, n_labels):
    """Arc-label counts over the dataset (the 'label_freq' proposal of src.mcrwk)."""
    counts = np.zeros(n_labels)
    for W in mats:
        for l, M in (W.items() if isinstance(W, dict) else [(0, W)]):
            counts[int(l)] += sp.csr_matrix(M).nnz
    return counts


class Markov:
    """A2: first label q1, transitions T (CSR, rows sum to 1 or are empty), each mixed with eps / L."""

    def __init__(self, q1, T, eps=0.01):
        self.L = len(q1)
        self.eps = float(eps)
        self.q1 = (1 - self.eps) * np.asarray(q1, float) / np.sum(q1) + self.eps / self.L
        self.cum1 = np.cumsum(self.q1)
        T = sp.csr_matrix(T)
        T.sort_indices()
        self.T = T
        self.rowsum = np.asarray(T.sum(axis=1)).ravel()
        self.tcum = np.cumsum(T.data)
        self.tbase = np.zeros(self.L)
        nz = np.diff(T.indptr) > 0
        self.tbase[nz] = self.tcum[T.indptr[:-1][nz]] - T.data[T.indptr[:-1][nz]]

    @classmethod
    def from_dataset(cls, mats, vs, n_labels, eps=0.01):
        """q1(a) = mean over graphs of P(first arc of a P-walk from v has label a);
        T(a, b) proportional to sum over graphs of sum_x in_a(x) out_b(x) / out(x) / |E_G|."""
        q1 = np.zeros(n_labels)
        C = sp.csr_matrix((n_labels, n_labels))
        for W, v in zip(mats, vs):
            src, dst, val, lab = _arcs(W)
            if not len(src):
                continue
            n = len(v)
            out_tot = np.bincount(src, weights=val, minlength=n)
            inv = np.where(out_tot > 0, 1.0 / np.where(out_tot > 0, out_tot, 1.0), 0.0)
            Out = sp.csr_matrix((val, (src, lab)), shape=(n, n_labels))
            In = sp.csr_matrix((val, (dst, lab)), shape=(n, n_labels))
            p = np.asarray(v, float) / np.sum(v)
            q1 += np.asarray(Out.T @ (p * inv)).ravel()
            C = C + (In.T @ sp.diags(inv) @ Out) / val.sum()
        C = sp.csr_matrix(C)
        rs = np.asarray(C.sum(axis=1)).ravel()
        T = sp.diags(np.where(rs > 0, 1.0 / np.where(rs > 0, rs, 1.0), 0.0)) @ C
        if q1.sum() == 0:
            q1[:] = 1.0
        return cls(q1, T, eps)

    def _next(self, prev, rng):
        M = len(prev)
        out = rng.integers(self.L, size=M)
        use_t = (rng.random(M) >= self.eps) & (self.rowsum[prev] > 0)
        if use_t.any():
            p = prev[use_t]
            target = self.tbase[p] + rng.random(len(p)) * self.rowsum[p]
            idx = np.searchsorted(self.tcum, target, side="right")
            idx = np.clip(idx, self.T.indptr[p], self.T.indptr[p + 1] - 1)
            out[use_t] = self.T.indices[idx]
        return out

    def continue_from(self, seq, start, lengths, rng):
        """Fill seq[:, t] for t >= start (start >= 1) by transitions from seq[:, t-1]."""
        for t in range(start, seq.shape[1]):
            seq[:, t] = self._next(seq[:, t - 1], rng)
        return seq

    def sample(self, lengths, rng):
        K = int(np.max(lengths)) if len(lengths) else 0
        seq = np.zeros((len(lengths), K), dtype=np.int64)
        if K:
            seq[:, 0] = _cum_sample(self.cum1, rng, len(lengths))
            self.continue_from(seq, 1, lengths, rng)
        return seq, self.prefix_logq(seq, lengths)

    def step_logq(self, seq):
        """log q of every step: first label, then transitions (M x K)."""
        M, K = seq.shape
        out = np.zeros((M, K))
        if K == 0:
            return out
        out[:, 0] = np.log(self.q1[seq[:, 0]])
        for t in range(1, K):
            a, b = seq[:, t - 1], seq[:, t]
            tab = np.asarray(self.T[a, b]).ravel()
            p = np.where(self.rowsum[a] > 0, (1 - self.eps) * tab + self.eps / self.L, 1.0 / self.L)
            out[:, t] = np.log(p)
        return out

    def prefix_logq(self, seq, lengths):
        K = seq.shape[1]
        step = self.step_logq(seq) * (np.arange(K)[None, :] < np.asarray(lengths)[:, None])
        return np.concatenate([np.zeros((len(seq), 1)), np.cumsum(step, axis=1)], axis=1)


class Trie:
    """Integer ids of label sequences: id(L + (l,)) = child of id(L); root 0 = empty sequence."""

    def __init__(self, n_labels):
        self.L = int(n_labels)
        self.children = {}
        self.depth = [0]

    def extend(self, parent, labels, insert=True):
        """Ids of parent + label (vectorized); -1 for missing ones when insert=False or parent < 0."""
        parent = np.asarray(parent, dtype=np.int64)
        out = np.full(len(parent), -1, dtype=np.int64)
        ok = (parent >= 0) & (np.asarray(labels) >= 0)
        if not ok.any():
            return out
        keys = parent[ok] * self.L + np.asarray(labels, dtype=np.int64)[ok]
        uniq, inv = np.unique(keys, return_inverse=True)
        ids = np.empty(len(uniq), dtype=np.int64)
        for i, k in enumerate(uniq.tolist()):
            j = self.children.get(k)
            if j is None and insert:
                j = len(self.depth)
                self.children[k] = j
                self.depth.append(self.depth[k // self.L] + 1)
            ids[i] = -1 if j is None else j
        out[ok] = ids[inv]
        return out

    def ids(self, labs, insert=True):
        """(M x (K+1)) ids of all prefixes of the rows of labs (M x K, -1 = no step)."""
        M, K = labs.shape
        out = np.full((M, K + 1), -1, dtype=np.int64)
        out[:, 0] = 0
        for t in range(K):
            out[:, t + 1] = self.extend(out[:, t], labs[:, t], insert)
        return out


class Empirical:
    """A3: prefixes up to k_pilot from (1 - emp_eps) * pilot-walk frequencies + emp_eps * markov,
    later labels from markov transitions; the law of every prefix is known exactly."""

    def __init__(self, preps, vs, markov, n_pilot=10000, k_pilot=30, emp_eps=0.1, seed=0):
        rng = np.random.default_rng(seed)
        self.markov, self.k, self.eps = markov, int(k_pilot), float(emp_eps)
        usable = np.array([len(p.dst) > 0 for p in preps])
        which = rng.choice(np.flatnonzero(usable), size=n_pilot)
        labs = []
        for g in np.unique(which):
            cnt = int(np.sum(which == g))
            ones = np.ones(len(vs[g]))
            _, lab = walk_free(preps[g], vs[g], ones, np.full(cnt, self.k), rng, start_with_arcs=True)
            labs.append(lab)
        pilot = np.concatenate(labs)
        self.pilot = pilot[(pilot >= 0).all(axis=1)]
        self.n_pilot = len(self.pilot)
        self.trie = Trie(markov.L)
        ids = self.trie.ids(self.pilot)
        self.count = np.bincount(ids[ids >= 0].ravel(), minlength=len(self.trie.depth)).astype(float)

    def sample(self, lengths, rng):
        lengths = np.asarray(lengths)
        M = len(lengths)
        K = int(lengths.max()) if M else 0
        seq = np.zeros((M, K), dtype=np.int64)
        if K == 0:
            return seq, np.zeros((M, 1))
        kp = min(self.k, K)
        from_pilot = rng.random(M) >= self.eps
        idx = rng.integers(self.n_pilot, size=M)
        seq[:, :kp] = self.pilot[idx, :kp]
        mk = np.flatnonzero(~from_pilot)
        if len(mk):
            seq[mk, 0] = _cum_sample(self.markov.cum1, rng, len(mk))
            sub = seq[mk, :kp]
            self.markov.continue_from(sub, 1, lengths[mk], rng)
            seq[mk, :kp] = sub
        if K > kp:
            self.markov.continue_from(seq, kp, lengths, rng)
        return seq, self.prefix_logq(seq, lengths)

    def prefix_logq(self, seq, lengths):
        M, K = seq.shape
        mlog = self.markov.prefix_logq(seq, lengths)          # (M x (K+1))
        kp = min(self.k, K)
        ids = self.trie.ids(seq[:, :kp], insert=False)         # (M x (kp+1))
        cnt = np.where(ids >= 0, self.count[np.maximum(ids, 0)], 0.0) / self.n_pilot
        out = mlog.copy()
        with np.errstate(divide="ignore"):
            head = np.log((1 - self.eps) * cnt + self.eps * np.exp(mlog[:, :kp + 1]))
        out[:, :kp + 1] = head
        out[:, kp + 1:] = head[:, kp:kp + 1] + (mlog[:, kp + 1:] - mlog[:, kp:kp + 1])
        return out


# ----------------------------------------------------------------------------- Grams
def _lengths(m, beta, k0, rng):
    return k0 + 1 + rng.geometric(1 - beta, size=m) - 1


def _log_survival(j, beta, k0):
    """log P(K >= j) for K = k0 + 1 + Geom(beta) (j >= k0 + 1)."""
    return (j - k0 - 1) * math.log(beta)


def _entries(lengths, beta, k0, prefix):
    """(column, j, log length weight without mu) of the features: all j in (k0, K] or j = K only."""
    lengths = np.asarray(lengths)
    if prefix:
        counts = np.maximum(lengths - k0, 0)
        cols = np.repeat(np.arange(len(lengths)), counts)
        offsets = np.repeat(np.cumsum(counts) - counts, counts)
        js = np.arange(len(cols)) - offsets + k0 + 1
        logw = -_log_survival(js, beta, k0)
    else:
        cols, js = np.arange(len(lengths)), lengths.copy()
        logw = -(math.log(1 - beta) + _log_survival(js, beta, k0))
    return cols.astype(np.int64), js.astype(np.int64), logw


def _head(mats, vs, ws, cs, k0, rho):
    if k0 < 0:
        return {c: 0.0 for c in cs}, 0.0
    grams, info = truncation.grams(mats, vs, ws, cs, k0, rho)
    return grams, info["sec"]


def _finish(acc_b, acc_d, head, cs):
    out = {}
    for c in cs:
        B = acc_b[c] + head[c]
        U = B.copy()
        np.fill_diagonal(U, acc_d[c] + (np.diag(head[c]) if np.ndim(head[c]) else 0.0))
        if not (np.isfinite(B).all() and np.isfinite(U).all()):
            raise FloatingPointError("non-finite Monte Carlo Gram")
        out[c] = {"biased": B, "unbiased": U}
    return out


def shared_grams(preps, vs, ws, proposal, m, beta, cs, k0=-1, prefix=False, seed=0, block_entries=2_000_000,
                 diagnostics=None):
    """A1-A3 (+A4, prefix): {c: {"biased", "unbiased"}} with one walk per graph, replica and column."""
    cs = sorted(cs)
    cmax = cs[-1]
    G = len(preps)
    rng = np.random.default_rng([seed, 0])
    lengths = _lengths(m, beta, k0, rng)
    seq, logq = proposal.sample(lengths, rng)
    cols, js, logw = _entries(lengths, beta, k0, prefix)
    logfac = 0.5 * (js * math.log(cmax) + logw - logq[cols, js])
    acc_b = {c: np.zeros((G, G)) for c in cs}
    acc_d = {c: np.zeros(G) for c in cs}
    per_block = max(1, block_entries // max(G, 1))
    killed = total = 0
    walk_sec = 0.0
    t_all = time.perf_counter()
    start = 0
    b = 0
    bounds = np.searchsorted(cols, np.arange(m + 1))      # first entry of every column
    while start < m:
        # column block with at most per_block feature entries
        stop = start + 1
        while stop < m and bounds[stop + 1] - bounds[start] <= per_block:
            stop += 1
        e0, e1 = bounds[start], bounds[stop]
        bc, bj = cols[e0:e1] - start, js[e0:e1]
        fac = np.exp(logfac[e0:e1])
        Fa = np.empty((G, e1 - e0))
        Fb = np.empty((G, e1 - e0))
        t_w = time.perf_counter()
        for g in range(G):
            for r, F in ((1, Fa), (2, Fb)):
                vals = walk_shared(preps[g], vs[g], ws[g], seq[start:stop], lengths[start:stop],
                                   np.random.default_rng([seed, b, g, r]))
                F[g] = np.where(vals[bc, bj] != 0, vals[bc, bj] * fac, 0.0)
                total += stop - start
                killed += int(np.sum(vals[np.arange(stop - start), lengths[start:stop]] == 0))
        walk_sec += time.perf_counter() - t_w
        Fm = 0.5 * (Fa + Fb)
        for c in cs:
            f = (c / cmax) ** bj
            acc_b[c] += (Fm * f) @ Fm.T
            acc_d[c] += (Fa * Fb * f).sum(1)
        start, b = stop, b + 1
    for c in cs:
        acc_b[c] /= m
        acc_d[c] /= m
    if diagnostics is not None:
        diagnostics.update(killed_share=killed / max(total, 1), mean_length=float(np.mean(lengths)),
                           n_entries=int(len(cols)), walk_sec=walk_sec,
                           gram_sec=time.perf_counter() - t_all - walk_sec)
    return acc_b, acc_d


_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_ROOT = np.uint64(0x2545F4914F6CDD1D)


def _mix(z):
    """splitmix64 finalizer (uint64, wrapping)."""
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def prefix_hashes(labs):
    """(M x (K+1)) 64-bit hashes of all prefixes of the label rows (column 0 = empty sequence).

    Sequences are identified by their hash: exact up to 64-bit collisions (probability
    ~ n^2 / 2^64 for n distinct sequences), fully vectorized (no Python dictionary).
    """
    M, K = labs.shape
    h = np.empty((M, K + 1), dtype=np.uint64)
    h[:, 0] = _ROOT
    with np.errstate(over="ignore"):
        for t in range(K):
            h[:, t + 1] = _mix(h[:, t] ^ ((labs[:, t].astype(np.uint64) + np.uint64(1)) * _GOLDEN))
    return h


def free_grams(preps, vs, ws, n_labels, m, beta, cs, k0=-1, prefix=False, seed=0, sketch_dims=(),
               diagnostics=None):
    """B1 (and B2 for every D in sketch_dims): {name: (acc_b, acc_d)} from the same free walks."""
    cs = sorted(cs)
    cmax = cs[-1]
    G = len(preps)
    trip = {1: ([], [], [], []), 2: ([], [], [], [])}
    t0 = time.perf_counter()
    for g in range(G):
        for r in (1, 2):
            rng = np.random.default_rng([seed, g, r])
            lengths = _lengths(m, beta, k0, rng)
            vals, labs = walk_free(preps[g], vs[g], ws[g], lengths, rng)
            hashes = prefix_hashes(labs)
            cols, js, logw = _entries(lengths, beta, k0, prefix)
            # E[val 1[prefix = L]] = P(K >= j) s_L (prefix) or pi_K s_L: divide by it, times sqrt(mu_j)
            fac = np.exp(0.5 * js * math.log(cmax) + logw) / m
            vv = vals[cols, js] * fac
            keep = vv != 0
            hh = hashes[cols[keep], js[keep]]
            uniq, first, inv = np.unique(hh, return_index=True, return_inverse=True)   # same sequence: sum
            rows_, keys_, vals_, deps_ = trip[r]
            rows_.append(np.full(len(uniq), g))
            keys_.append(uniq)
            vals_.append(np.bincount(inv, weights=vv[keep], minlength=len(uniq)))
            deps_.append(js[keep][first])
    walk_sec = time.perf_counter() - t0
    allkeys = np.concatenate([np.concatenate(trip[r][1]) for r in (1, 2)])
    alldeps = np.concatenate([np.concatenate(trip[r][3]) for r in (1, 2)])
    keys, first = np.unique(allkeys, return_index=True)
    depth = alldeps[first]
    n_ids = len(keys)
    Phi = {}
    for r in (1, 2):
        cols_ = np.searchsorted(keys, np.concatenate(trip[r][1]))
        Phi[r] = sp.csr_matrix((np.concatenate(trip[r][2]), (np.concatenate(trip[r][0]), cols_)), shape=(G, n_ids))
    Pm = (0.5 * (Phi[1] + Phi[2])).tocsc()
    prod = Phi[1].multiply(Phi[2]).tocsc()                 # unbiased diagonal: sum over columns
    P1, P2 = Phi[1].tocsc(), Phi[2].tocsc()
    sk_rng = np.random.default_rng([seed, 99])
    S = {}
    for D in sketch_dims:
        h = sk_rng.integers(D, size=n_ids)
        s = sk_rng.choice([-1.0, 1.0], size=n_ids)
        S[D] = sp.csr_matrix((s, (np.arange(n_ids), h)), shape=(n_ids, D))
    acc = {"free": ({c: np.zeros((G, G)) for c in cs}, {c: np.zeros(G) for c in cs})}
    sk = {D: ({c: np.zeros((G, D)) for c in cs}, {c: np.zeros((G, D)) for c in cs}, {c: np.zeros((G, D)) for c in cs})
          for D in S}
    # one sparse product per walk length j; c enters only as the factor (c / cmax)^j
    for j in np.unique(depth):
        idx = np.flatnonzero(depth == j)
        Pj = Pm[:, idx]
        Bj = np.asarray((Pj @ Pj.T).todense())
        dj = np.asarray(prod[:, idx].sum(axis=1)).ravel()
        Xs = {D: (np.asarray((Pj @ SD[idx]).todense()), np.asarray((P1[:, idx] @ SD[idx]).todense()),
                  np.asarray((P2[:, idx] @ SD[idx]).todense())) for D, SD in S.items()}
        for c in cs:
            f = (c / cmax) ** float(j)
            acc["free"][0][c] += f * Bj
            acc["free"][1][c] += f * dj
            for D, (xa, x1, x2) in Xs.items():
                r = math.sqrt(f)
                sk[D][0][c] += r * xa
                sk[D][1][c] += r * x1
                sk[D][2][c] += r * x2
    out = {"free": acc["free"]}
    for D, (xa, x1, x2) in sk.items():
        out[f"sketch{D}"] = ({c: xa[c] @ xa[c].T for c in cs}, {c: (x1[c] * x2[c]).sum(1) for c in cs})
    if diagnostics is not None:
        diagnostics.update(n_sequences=int(n_ids), nnz_per_graph=float(Pm.nnz / max(G, 1)),
                           max_depth=int(depth.max()) if n_ids else 0, walk_sec=walk_sec,
                           gram_sec=time.perf_counter() - t0 - walk_sec)
    return out


def build(scheme, mats, vs, ws, rho, cs, m, beta, k0=-1, prefix=False, seed=0, eps=0.01, emp_eps=0.1,
          n_pilot=10000, k_pilot=30, sketch_dims=(1024,), n_labels=None):
    """Gram estimates of one scheme for all c: {variant name: {c: {"biased", "unbiased"}}}, times, diagnostics.

    The preparation (Prep per graph, proposal) is timed apart from the walks and the Gram products.
    """
    labeled = isinstance(mats[0], dict)
    if n_labels is None:
        n_labels = (max((max(W) for W in mats if W), default=-1) + 1) if labeled else 1
    times, diag = {}, {}
    t0 = time.perf_counter()
    preps = [Prep(W, len(v), n_labels, 1.0 / rho) for W, v in zip(mats, vs)]
    times["prep_sec"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    head, times["head_sec"] = _head(mats, vs, ws, cs, k0, rho)
    if scheme in SHARED:
        t1 = time.perf_counter()
        if scheme == "iid":
            prop = IID(label_frequencies(mats, n_labels) + 1e-12 if labeled else np.ones(1))
        else:
            prop = Markov.from_dataset(mats, vs, n_labels, eps)
            if scheme == "emp":
                prop = Empirical(preps, vs, prop, n_pilot, k_pilot, emp_eps, seed=[seed, 7])
        times["proposal_sec"] = time.perf_counter() - t1
        t1 = time.perf_counter()
        acc_b, acc_d = shared_grams(preps, vs, ws, prop, m, beta, cs, k0, prefix, seed, diagnostics=diag)
        times["walk_gram_sec"] = time.perf_counter() - t1
        res = {scheme: _finish(acc_b, acc_d, head, cs)}
    elif scheme == "free":
        t1 = time.perf_counter()
        parts = free_grams(preps, vs, ws, n_labels, m, beta, cs, k0, prefix, seed, tuple(sketch_dims), diag)
        times["walk_gram_sec"] = time.perf_counter() - t1
        res = {name: _finish(b, d, head, cs) for name, (b, d) in parts.items()}
    else:
        raise ValueError(f"scheme must be one of {SHARED + ('free',)} (sketch comes with free)")
    times["total_sec"] = time.perf_counter() - t0 + times["prep_sec"]
    return res, times, diag
