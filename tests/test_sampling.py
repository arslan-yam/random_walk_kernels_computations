"""Checks of src.sampling: walk engines R0-R5, label proposals and unbiasedness of every scheme."""

import itertools
import unittest

import numpy as np
import scipy.sparse as sp

from src import exact, sampling as S, utils


def labeled_graph(rng, n, L, p=0.45, weighted=False):
    A = np.triu(rng.random((n, n)) < p, 1)
    A = A | A.T
    lab = np.triu(rng.integers(L, size=(n, n)), 1)
    lab = lab + lab.T
    wt = np.triu(rng.uniform(0.5, 2.0, (n, n)), 1)
    wt = wt + wt.T
    return {l: sp.csr_matrix(np.where(A & (lab == l), wt if weighted else 1.0, 0.0))
            for l in range(L) if (A & (lab == l)).any()}


def best_sequence(W, v, w, K):
    best = None
    for cand in itertools.product(sorted(W), repeat=K):
        x = v.copy()
        for l in cand:
            x = x @ W[l].toarray()
        if best is None or x @ w > best[1]:
            best = (cand, float(x @ w))
    return np.array([best[0]]), best[1]


class EngineTest(unittest.TestCase):
    def test_engines_unbiased(self):
        rng = np.random.default_rng(0)
        for weighted in (False, True):
            W = labeled_graph(rng, 7, 3, weighted=weighted)
            v, w = np.full(7, 1 / 7), rng.random(7)
            seq, sL = best_sequence(W, v, w, 4)
            for eng in S.ENGINES:
                state = S.Prep(W, 7, 3) if eng == "R5" else S.prepare_engine(eng, W, 7, 3)
                M = 100000 if eng == "R5" else 15000
                r = np.random.default_rng(1)
                if eng == "R5":
                    vals = S.walk_shared(state, v, w, np.repeat(seq, M, 0), np.full(M, 4), r)[:, 4]
                else:
                    vals = S.walk_loop(eng, state, v, w, np.repeat(seq, M, 0), np.full(M, 4), r)
                se = vals.std() / np.sqrt(M)
                self.assertLess(abs(vals.mean() - sL), 5 * se + 1e-12, f"{eng} weighted={weighted}")

    def test_group_lookup_dense_and_search_agree(self):
        rng = np.random.default_rng(2)
        W = labeled_graph(rng, 9, 4)
        dense, search = S.Prep(W, 9, 4, dense_factor=1e9), S.Prep(W, 9, 4, dense_factor=0)
        self.assertIsNotNone(dense.table)
        x, l = np.repeat(np.arange(9), 4), np.tile(np.arange(4), 9)
        np.testing.assert_array_equal(dense.group(x, l), search.group(x, l))


class ProposalTest(unittest.TestCase):
    def check_law(self, prop, K=2, L=3, n=60000):
        rng = np.random.default_rng(3)
        lengths = np.full(n, K)
        seq, logq = prop.sample(lengths, rng)
        codes = (seq * L ** np.arange(K)).sum(1)
        freq = np.bincount(codes, minlength=L ** K) / n
        for code in np.unique(codes):
            i = np.flatnonzero(codes == code)[0]
            p = np.exp(logq[i, K])
            self.assertLess(abs(freq[code] - p), 5 * np.sqrt(p * (1 - p) / n) + 1e-4)
            # prefix law: probability of the first label
            p1 = np.exp(logq[i, 1])
            f1 = np.mean(seq[:, 0] == seq[i, 0])
            self.assertLess(abs(f1 - p1), 5 * np.sqrt(p1 * (1 - p1) / n) + 1e-4)

    def setUp(self):
        rng = np.random.default_rng(4)
        self.mats = [labeled_graph(rng, n, 3) for n in (5, 6, 7)]
        self.vs = [np.full(next(iter(m.values())).shape[0], 1.0) for m in self.mats]

    def test_iid_law(self):
        self.check_law(S.IID(np.array([0.5, 0.3, 0.2])))

    def test_markov_law(self):
        self.check_law(S.Markov.from_dataset(self.mats, self.vs, 3, eps=0.05))

    def test_empirical_law(self):
        markov = S.Markov.from_dataset(self.mats, self.vs, 3, eps=0.05)
        preps = [S.Prep(W, len(v), 3) for W, v in zip(self.mats, self.vs)]
        self.check_law(S.Empirical(preps, self.vs, markov, n_pilot=300, k_pilot=1, emp_eps=0.2, seed=0))

    def test_prefix_hashes_identify_sequences(self):
        rng = np.random.default_rng(5)
        labs = rng.integers(3, size=(400, 5))
        h = S.prefix_hashes(labs)
        ids = S.Trie(3).ids(labs)
        for j in range(6):
            n_h = len(np.unique(h[:, j]))
            n_t = len(np.unique(ids[:, j]))
            n_pairs = len({(int(a), int(b)) for a, b in zip(h[:, j], ids[:, j])})
            self.assertEqual(n_h, n_t)          # the same partition of the rows
            self.assertEqual(n_pairs, n_t)


class SchemeTest(unittest.TestCase):
    """Mean over seeds of every scheme's Gram (unbiased diagonal) against the exact Gram."""

    def test_schemes_unbiased(self):
        rng = np.random.default_rng(0)
        mats = [labeled_graph(rng, n, 3, p=0.4) for n in (5, 6, 7, 8)]
        vs = [np.full(next(iter(m.values())).shape[0], 1.0 / next(iter(m.values())).shape[0]) for m in mats]
        ws = [v.copy() for v in vs]
        rho = utils.rho_max(mats)
        cs = [0.3, 0.8]
        ex, _ = exact.grams(mats, vs, ws, cs, rho)
        for scheme in ("iid", "markov", "emp", "free"):
            for prefix, k0 in ((False, -1), (True, -1), (True, 1)):
                acc = {}
                for s in range(25):
                    res, _, _ = S.build(scheme, mats, vs, ws, rho, cs, m=300, beta=0.85, k0=k0, prefix=prefix,
                                        seed=s, n_pilot=300, k_pilot=3, sketch_dims=(32,))
                    for name, byc in res.items():
                        for c, d in byc.items():
                            acc.setdefault((name, c), []).append(d["unbiased"])
                for (name, c), Ks in acc.items():
                    Ks = np.array(Ks)
                    se = Ks.std(0) / np.sqrt(len(Ks))
                    err = np.abs(Ks.mean(0) - ex[c])
                    self.assertTrue(np.all(err <= 5 * se + 1e-3 * np.abs(ex[c]).max()),
                                    f"{name} prefix={prefix} k0={k0} c={c}: max z {np.max(err / (se + 1e-15)):.1f}")


if __name__ == "__main__":
    unittest.main()
