"""Checks of the TMLR additions: adjacency A, exact all-c Grams, truncation, beta, RFF, GVoys reference.

Statistical tests average independent runs and require |mean - exact| <= 4.5 SE
for every entry (a false alarm has probability ~1e-5 per entry), plus a small
absolute slack for entries whose SE underestimates heavy tails.
run: python -m pytest tests/test_tmlr.py -q
"""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import networkx as nx
import numpy as np
import scipy.sparse as sp
from numpy.testing import assert_allclose

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import datasets, exact, gram, gvoys, mcrwk, mcrwk_rff, truncation, utils, variance, wl  # noqa: E402
from src.benchmark import KernelConfig, build_inputs, compute_kernel  # noqa: E402
import gvoys_reference  # noqa: E402

TU = ROOT / "tu_datasets"


def small_graphs(labeled):
    graphs = [nx.cycle_graph(4), nx.path_graph(5), nx.star_graph(3), nx.complete_graph(4)]
    for k, g in enumerate(graphs):
        for u, v in g.edges:
            g[u][v]["label"] = (u + v + k) % 2
    return graphs


def mean_matches(test, runs, reference, slack=0.0):
    runs = np.asarray(runs)
    mean = runs.mean(0)
    se = runs.std(0, ddof=1) / np.sqrt(len(runs))
    bad = np.abs(mean - reference) > 4.5 * se + slack * np.abs(reference) + 1e-12
    test.assertFalse(bad.any(), f"mean {mean[bad]} vs exact {reference[bad]} (SE {se[bad]})")


class AdjacencyTests(unittest.TestCase):
    def test_spectral_radius_and_lambda(self):
        A = utils.adj_matrix(nx.barabasi_albert_graph(80, 2, seed=1))
        self.assertAlmostEqual(utils.spectral_radius(A), np.max(np.abs(np.linalg.eigvalsh(A.toarray()))), places=8)
        M = sp.random(30, 30, density=0.2, random_state=2, format="csr")
        self.assertAlmostEqual(utils.spectral_radius(M), np.max(np.abs(np.linalg.eigvals(M.toarray()))), places=5)
        self.assertAlmostEqual(utils.lambda_from_c(0.5, 2.0), 0.125)

    def test_exact_solvers_agree_with_A(self):
        for labeled in (False, True):
            Ps, vs, ws = build_inputs(small_graphs(labeled), "random", labeled, seed=5, matrix="A")
            lam = utils.lambda_from_c(0.8, utils.rho_max(Ps))
            config = KernelConfig(kind="geom", lmbd=lam, solver_tol=1e-12, matrix="A")
            ref = compute_kernel("direct", Ps, vs, ws, config, labeled=labeled)
            methods = ["cg", "fixed_point", "gmres"] + ([] if labeled else ["series", "sylvester"])
            for method in methods:
                assert_allclose(compute_kernel(method, Ps, vs, ws, config, labeled=labeled), ref, rtol=1e-8,
                                err_msg=method)

    def test_exact_all_c_and_truncation(self):
        for labeled in (False, True):
            Ps, vs, ws = build_inputs(small_graphs(labeled), "normal", labeled, seed=3, matrix="A")
            rho = utils.rho_max(Ps)
            grams, _ = exact.grams(Ps, vs, ws, [0.3, 0.9], rho)
            trunc, _ = truncation.grams(Ps, vs, ws, [0.3], 12 if labeled else 60, rho)
            for c in (0.3, 0.9):
                ref = gram.gram_direct(Ps, vs, ws, utils.mu_func_gen("geom", c / rho**2), "geom", labeled)
                assert_allclose(grams[c], ref, rtol=1e-7)
            assert_allclose(trunc[0.3], grams[0.3], rtol=1e-5 if labeled else 1e-10)

    def test_dataset_matrices_match_networkx_builders(self):
        if not (TU / "MUTAG").exists():
            self.skipTest("MUTAG not downloaded")
        data = datasets.subset(datasets.load("MUTAG", str(TU)), range(8))
        for matrix in ("A", "P"):
            for W, g in zip(datasets.walk_matrices(data, matrix, "none"), data.graphs):
                G = nx.Graph()
                G.add_nodes_from(range(g.n))
                G.add_edges_from(map(tuple, g.edges))
                assert_allclose(W.toarray(), utils.walk_matrix(G, matrix).toarray())
            labeled = datasets.walk_matrices(data, matrix, "edge")
            for m, W in zip(labeled, datasets.walk_matrices(data, matrix, "none")):
                assert_allclose(sum(M.toarray() for M in m.values()), W.toarray())


class MonteCarloTests(unittest.TestCase):
    def test_mcrwk_with_A_is_unbiased(self):
        for labeled in (False, True):
            Ps, vs, ws = build_inputs(small_graphs(labeled), "random", labeled, seed=7, matrix="A")
            lam = utils.lambda_from_c(0.5, utils.rho_max(Ps))
            mu = utils.mu_func_gen("geom", lam)
            ref = gram.gram_direct(Ps, vs, ws, mu, "geom", labeled)
            fun = mcrwk.random_walk_kernel_mc_labeled_dataset if labeled else mcrwk.random_walk_kernel_mc_dataset
            kwargs = {"n_length_samples": 400, "q_sampling_kind": "uniform"} if labeled else {"n_samples": 400}
            runs = [fun(Ps, vs, ws, mu, "geom", seed=s, length_beta=0.6, row_normalized=False, **kwargs)
                    for s in range(150)]
            mean_matches(self, runs, ref, slack=0.02)

    def test_reweight_equals_a_fresh_run(self):
        Ps, vs, ws = build_inputs(small_graphs(True), "random", True, seed=7, matrix="A")
        rho = utils.rho_max(Ps)
        run = lambda c: mcrwk.random_walk_kernel_mc_features(Ps, vs, ws, utils.mu_func_gen("geom", c / rho**2),
            "geom", n_length_samples=300, labeled=True, seed=11, length_beta=0.7, row_normalized=False)
        high, low = run(0.9), run(0.3)
        moved = mcrwk.reweight(high, (0.3 / 0.9) ** (np.arange(high.cross_by_length.shape[1]) / 2))
        assert_allclose(moved.features, low.features, rtol=1e-10, atol=1e-300)
        assert_allclose(moved.diagonal, low.diagonal, rtol=1e-10)

    def test_beta_radius_matches_dense(self):
        Ps, _, _ = build_inputs(small_graphs(True), "uniform", True, seed=0, matrix="A")
        q = {0: 0.4, 1: 0.6}
        X, Y = Ps[0], Ps[3]
        M = sum(np.kron((sp.diags(np.asarray(X[l].sum(1)).ravel()) @ X[l]).toarray(),
                        (sp.diags(np.asarray(Y[l].sum(1)).ravel()) @ Y[l]).toarray()) / q[l] for l in set(X) & set(Y))
        self.assertAlmostEqual(variance.pair_radius(X, Y, q), np.max(np.abs(np.linalg.eigvals(M))), places=4)
        choice = variance.choose_beta(Ps, 0.05, q)
        self.assertTrue(0 < choice["beta"] < 1)

    def test_gvoys_sparse_and_dense_reference_are_unbiased_with_A(self):
        graphs = [nx.cycle_graph(4), nx.path_graph(4), nx.star_graph(3)]
        Ps, vs, ws = build_inputs(graphs, "random", False, seed=2, matrix="A")
        lam = utils.lambda_from_c(0.5, utils.rho_max(Ps))
        ref = gram.gram_direct(Ps, vs, ws, utils.mu_func_gen("geom", lam), "geom")
        for anchors in (1.0, 0.5):
            sparse = [gvoys.random_walk_kernel_gvoys_dataset(Ps, vs, ws, anchor_fraction=anchors, kind="geom",
                      lambda_coeff=lam, nb_random_walks=100, seed=s, row_normalized=False) for s in range(60)]
            dense = [gvoys_reference.gram(Ps, vs, ws, lam, samples=100, anchor_fraction=anchors, seed=s,
                                          row_normalized=False) for s in range(60)]
            # GVoys squares one feature realization: only off-diagonal entries are unbiased.
            off = ~np.eye(len(ref), dtype=bool)
            mean_matches(self, [K[off] for K in sparse], ref[off], slack=0.03)
            mean_matches(self, [K[off] for K in dense], ref[off], slack=0.03)

    def test_rff_walk_and_matvec_are_unbiased(self):
        rng = np.random.default_rng(0)
        graphs = [nx.path_graph(3), nx.cycle_graph(4), nx.star_graph(3)]
        Ws = [utils.adj_matrix(g) for g in graphs]
        Xs = [rng.normal(size=(len(g), 2)) for g in graphs]
        labs = [rng.integers(2, size=len(g)) for g in graphs]
        vs = [np.full(len(g), 1 / len(g)) for g in graphs]
        rho = utils.rho_max(Ws)
        c, sigma = 0.5, 1.0
        lam = c / rho**2
        for vlabs, q in ((None, None), (labs, np.array([0.5, 0.5]))):
            ref = exact.vertex_kernel_grams([W.toarray()[None] for W in Ws], exact.gaussian_sqrt(Xs, sigma, vlabs), [lam])[0]
            walk = []
            for s in range(80):
                f = mcrwk_rff.walk_features(Ws, Xs, vs, vs, lam, sigma, 2000, 0.5, seed=s, vlabs=vlabs, q=q)
                K = f.scale * f.features @ f.features.T
                np.fill_diagonal(K, f.diagonal)
                walk.append(K)
            matvec = []
            for s in range(80):
                F = mcrwk_rff.matvec_features(Ws, Xs, vs, vs, lam, sigma, 300, c, seed=s, vlabs=vlabs, q=q, tol=1e-9)
                matvec.append(F @ F.T)
            mean_matches(self, walk, ref, slack=0.02)
            mean_matches(self, matvec, ref, slack=0.02)


class BaselineTests(unittest.TestCase):
    def test_wl_isomorphic_graphs_have_equal_rows(self):
        g1 = datasets.Graph(4, np.array([[0, 1], [1, 2], [2, 3]]), vlab=np.array([0, 1, 1, 0]))
        g2 = datasets.Graph(4, np.array([[3, 2], [2, 1], [1, 0]]), vlab=np.array([0, 1, 1, 0]))
        g3 = datasets.Graph(4, np.array([[0, 1], [0, 2], [0, 3]]), vlab=np.array([0, 1, 1, 0]))
        K, _ = wl.grams([g1, g2, g3], hs=(1, 2, 3))
        for h in (1, 2, 3):
            assert_allclose(K[h][0], K[h][1])
            self.assertLess(K[h][0, 2], K[h][0, 0])


@unittest.skipUnless((TU / "MUTAG").exists() and (TU / "Letter-med").exists(), "datasets not downloaded")
class ScriptSmokeTests(unittest.TestCase):
    def test_predict_and_rff_scripts(self):
        from exps import predict, rff
        with tempfile.TemporaryDirectory() as tmp:
            old = predict.RESULTS, rff.RESULTS
            predict.RESULTS = rff.RESULTS = Path(tmp)
            try:
                common = ["--dataset", "MUTAG", "--labels", "edge", "--max-graphs", "30", "--outer", "2",
                          "--inner", "2", "--seeds", "41", "--cs", "0.3", "0.7", "--root", str(TU)]
                for fam in (["exact"], ["mc", "--m", "200"], ["gvoys", "--n-samples-gvoys", "5"], ["trunc", "--k0", "2"],
                            ["wl", "--hs", "1", "2"]):
                    out = Path(tmp) / f"{fam[0]}.json"
                    predict.main(common + ["--family", *fam, "--output", str(out)])
                    rows = json.loads(out.read_text())["rows"]
                    self.assertTrue(any(r["selection"] == "cv" for r in rows), fam)
                    if fam[0] in ("mc", "trunc"):
                        self.assertIsNotNone(next(r for r in rows if r["selection"] == "cv")["errors"])
                out = Path(tmp) / "rff.json"
                rff.main(["--dataset", "Letter-med", "--family", "matvec", "--m", "50", "--max-graphs", "120",
                          "--outer", "2", "--inner", "2", "--seeds", "41", "--cs", "0.5", "--sigma-factors", "1",
                          "--root", str(TU), "--output", str(out)])
                self.assertTrue(json.loads(out.read_text())["rows"])
            finally:
                predict.RESULTS, rff.RESULTS = old


if __name__ == "__main__":
    unittest.main()
