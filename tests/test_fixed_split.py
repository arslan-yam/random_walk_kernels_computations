"""exps.protocol.fixed_split: the LRGB-style valid-selected evaluation (Peptides)."""

import unittest

import numpy as np

from exps import protocol


class FixedSplitTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = rng.standard_normal((240, 5))
        self.split = np.repeat([0, 1, 2], [160, 40, 40])
        self.good = self.X @ self.X.T + 1e-6 * np.eye(240)            # informative kernel
        self.noise = np.eye(240) + 0.01 * rng.random((240, 240))       # uninformative kernel

    def test_multilabel_picks_informative_kernel(self):
        Y = np.c_[self.X[:, 0] > 0, self.X[:, 1] + self.X[:, 2] > 0.5].astype(int)
        res = protocol.fixed_split([self.noise, self.good], Y, "multilabel", self.split, c_values=(0.1, 1., 10.))
        self.assertEqual(res["selected_kernel"], 1)
        self.assertGreater(res["score"], 0.8)
        self.assertEqual(res["metric"], "AP")

    def test_multiregression_matches_direct_krr(self):
        Y = np.c_[self.X[:, 0], self.X[:, 1] - self.X[:, 3]]
        res = protocol.fixed_split([self.noise, self.good], Y, "multiregression", self.split, ridge_values=(0.1,))
        self.assertEqual(res["selected_kernel"], 1)
        U, _ = protocol.unit(self.good)
        tr, te = self.split == 0, self.split == 2
        coef = np.linalg.solve(U[np.ix_(tr, tr)] + 0.1 * np.eye(tr.sum()), Y[tr])
        mae = np.abs(U[np.ix_(te, tr)] @ coef - Y[te]).mean()
        self.assertAlmostEqual(res["score"], mae, places=8)


if __name__ == "__main__":
    unittest.main()
