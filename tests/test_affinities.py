import logging
import pickle
import unittest
import warnings
from functools import partial
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import squareform, pdist
from scipy.special import logsumexp, softmax
from scipy.stats import entropy
from sklearn import datasets
from sklearn.model_selection import train_test_split

from openTSNE import _tsne, affinity, nearest_neighbors
from openTSNE.utils import is_package_installed
from tests.test_tsne import check_mock_called_with_kwargs

affinity.log.setLevel(logging.ERROR)

Multiscale = partial(affinity.Multiscale, method="exact")
MultiscaleMixture = partial(affinity.MultiscaleMixture, method="exact")
PerplexityBasedNN = partial(affinity.PerplexityBasedNN, method="exact")
GammaSmoothedPerplexityNN = partial(affinity.GammaSmoothedPerplexityNN, method="exact")
FixedSigmaNN = partial(affinity.FixedSigmaNN, method="exact")
Uniform = partial(affinity.Uniform, method="exact")

AFFINITY_CLASSES = [
    ("PerplexityBasedNN", PerplexityBasedNN),
    ("GammaSmoothedPerplexityNN", partial(GammaSmoothedPerplexityNN, gamma=0.7)),
    ("FixedSigmaNN", partial(FixedSigmaNN, sigma=1)),
    ("MultiscaleMixture", partial(MultiscaleMixture, perplexities=[10, 20])),
    ("Multiscale", partial(Multiscale, perplexities=[10, 20])),
    ("UniformMean", partial(Uniform, k_neighbors=5, symmetrize="mean")),
    ("UniformMax", partial(Uniform, k_neighbors=5, symmetrize="max")),
]


class TestPerplexityBased(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rs = np.random.RandomState(0)
        cls.x = rs.normal(100, 50, (91, 4))

    def test_doesnt_change_perplexity_parameter_value(self):
        aff = PerplexityBasedNN(self.x, perplexity=140)
        self.assertEqual(aff.perplexity, 140)
        self.assertEqual(aff.effective_perplexity_, 30)

    def test_handles_reducing_perplexity_value(self):
        perplexity = 20  # initial perplexity values
        k_neighbors = perplexity * 3
        aff = PerplexityBasedNN(self.x, perplexity=perplexity)

        self.assertEqual(aff.perplexity, perplexity)
        self.assertEqual(aff.effective_perplexity_, perplexity)

        # Check that the initial `P` matrix is allright
        n_samples = self.x.shape[0]
        original_P = aff.P.copy()
        # Can't check for equality because the matrix is symmetrized therefore
        # each point may have non-zero values in more than just the k neighbors
        self.assertTrue(original_P.nnz >= n_samples * k_neighbors)

        # Check that lowering the perplexity properly changes affinity matrix
        perplexity = 10  # lower the perplexity value
        k_neighbors = perplexity * 3

        aff.set_perplexity(perplexity)
        self.assertEqual(aff.perplexity, perplexity)
        self.assertEqual(aff.effective_perplexity_, perplexity)

        reduced_P = aff.P.copy()
        self.assertTrue(reduced_P.nnz >= n_samples * k_neighbors)
        self.assertTrue(reduced_P.nnz < original_P.nnz,
                        "Lower perplexities should consider less neighbors, "
                        "resulting in a sparser affinity matrix")
                        
        # Check that increasing the perplexity works (with a warning)
        # Larger than the original perplexity, but still less than the number of
        # nearest neighbors
        perplexity = 40
        with self.assertLogs(affinity.log, level="WARNING"):
            aff.set_perplexity(perplexity)
            self.assertEqual(aff.perplexity, perplexity)
            self.assertEqual(aff.effective_perplexity_, perplexity)

        # Raising the perplexity above the number of neighbors in the kNN graph
        # would need to recompute the nearest neighbors, so it should raise an error
        with self.assertRaises(RuntimeError):
            aff.set_perplexity(70)  # more than the number of nearest neighbors

    def test_set_perplexity_respects_symmetrization(self):
        # Apply symmetrization
        symmetrize = True
        aff = PerplexityBasedNN(self.x, perplexity=30, symmetrize=symmetrize)
        self.assertAlmostEqual(np.sum(aff.P - aff.P.T), 0, delta=1e-16)

        aff.set_perplexity(20)
        self.assertAlmostEqual(np.sum(aff.P - aff.P.T), 0, delta=1e-16)

        # Skip symmetrization
        symmetrize = False
        aff = PerplexityBasedNN(self.x, perplexity=30, symmetrize=symmetrize)
        self.assertAlmostEqual(np.sum(aff.P - aff.P.T), 0, delta=1e-16)

        aff.set_perplexity(20)
        self.assertAlmostEqual(np.sum(aff.P - aff.P.T), 0, delta=1e-16)


class TestGammaSmoothedPerplexityNN(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.RandomState(42)
        cls.x = rng.normal(0, 1, (200, 5))

    def test_gamma_one_is_identical_to_perplexity_based(self):
        standard = PerplexityBasedNN(self.x, perplexity=20, random_state=0)
        gamma_one = GammaSmoothedPerplexityNN(
            self.x, perplexity=20, random_state=0, gamma=1.0
        )
        self.assertEqual(gamma_one.P.nnz, standard.P.nnz)
        np.testing.assert_allclose(
            gamma_one.P.toarray(), standard.P.toarray(), rtol=0, atol=1e-12
        )

    def test_gamma_preserves_support_and_normalization(self):
        standard = PerplexityBasedNN(self.x, perplexity=20, random_state=0)
        for gamma in [0.0, 0.5, 0.7, 1.5, 2.0]:
            aff = GammaSmoothedPerplexityNN(
                self.x, perplexity=20, random_state=0, gamma=gamma
            )
            self.assertEqual(aff.P.nnz, standard.P.nnz)
            self.assertAlmostEqual(aff.P.sum(), 1.0)
            self.assertTrue((aff.P.data >= 0).all())

    def test_gamma_smooths_and_sharpens(self):
        # Compare how much mass the largest affinity of each row carries
        def max_row_mass(aff):
            return np.asarray(aff.P.max(axis=1).todense()).ravel().mean()

        standard = PerplexityBasedNN(self.x, perplexity=20, random_state=0)
        smooth = GammaSmoothedPerplexityNN(
            self.x, perplexity=20, random_state=0, gamma=0.5
        )
        sharp = GammaSmoothedPerplexityNN(
            self.x, perplexity=20, random_state=0, gamma=2.0
        )
        self.assertLess(max_row_mass(smooth), max_row_mass(standard))
        self.assertGreater(max_row_mass(sharp), max_row_mass(standard))

    def test_gamma_zero_gives_uniform_rows(self):
        # Without symmetrization, every row is uniform over its k neighbors
        aff = GammaSmoothedPerplexityNN(
            self.x, perplexity=20, random_state=0, gamma=0.0, symmetrize=False
        )
        n = self.x.shape[0]
        k = aff.knn_index.k
        np.testing.assert_allclose(aff.P.data, 1.0 / (n * k))

    def test_negative_gamma_raises(self):
        with self.assertRaises(ValueError):
            GammaSmoothedPerplexityNN(self.x, perplexity=20, gamma=-0.5)

    def test_gamma_is_kept_by_set_perplexity(self):
        aff = GammaSmoothedPerplexityNN(
            self.x, perplexity=30, random_state=0, gamma=0.7
        )
        aff.set_perplexity(20)
        direct = GammaSmoothedPerplexityNN(
            self.x, perplexity=20, random_state=0, gamma=0.7
        )
        self.assertEqual(aff.gamma, 0.7)
        self.assertAlmostEqual(abs(aff.P - direct.P).max(), 0, places=6)

    def test_gamma_is_used_for_new_points(self):
        standard = PerplexityBasedNN(self.x[:150], perplexity=20, random_state=0)
        smooth = GammaSmoothedPerplexityNN(
            self.x[:150], perplexity=20, random_state=0, gamma=0.5
        )
        new_standard = standard.to_new(self.x[150:])
        new_smooth = smooth.to_new(self.x[150:])
        # Rows are normalized, and smoothing makes the largest entry smaller
        np.testing.assert_allclose(np.asarray(new_smooth.sum(axis=1)).ravel(), 1.0)
        self.assertLess(new_smooth.max(axis=1).mean(), new_standard.max(axis=1).mean())


class TestMultiscale(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rs = np.random.RandomState(0)
        cls.x = rs.normal(100, 50, (91, 4))
        cls.x2 = rs.normal(100, 50, (30, 4))

    def test_handles_too_large_perplexities(self):
        # x has 91 samples, this means that the max perplexity that we allow is
        # (91 - 1) / 3 = 30. -1 because we don't consider ith point. Anything
        # above that should be ignored or corrected

        ms = Multiscale(self.x, perplexities=[20])
        np.testing.assert_array_equal(ms.perplexities, [20])
        np.testing.assert_array_equal(
            ms.effective_perplexities_, [20],
            "Incorrectly changed perplexity that was within a valid range",
        )

        ms = Multiscale(self.x, perplexities=[20, 40])
        np.testing.assert_array_equal(ms.perplexities, [20, 40])
        np.testing.assert_array_equal(
            ms.effective_perplexities_, [20, 30],
            "Did not lower large perplexity."
        )

        ms = Multiscale(self.x, perplexities=[20, 40, 60])
        np.testing.assert_array_equal(ms.perplexities, [20, 40, 60])
        np.testing.assert_array_equal(
            ms.effective_perplexities_, [20, 30],
            "Did not drop large perplexities when more than one was too large."
        )

        ms = Multiscale(self.x, perplexities=[20, 30, 40, 60])
        np.testing.assert_array_equal(ms.perplexities, [20, 30, 40, 60])
        np.testing.assert_array_equal(
            ms.effective_perplexities_, [20, 30],
            "Did not drop duplicate corrected perplexity."
        )

    def test_handles_changing_perplexities(self):
        perplexities = [15, 25]
        k_neighbors = perplexities[-1] * 3

        ms = Multiscale(self.x, perplexities=perplexities)
        np.testing.assert_equal(ms.perplexities, perplexities)
        np.testing.assert_equal(ms.effective_perplexities_, perplexities)

        # Check that the initial `P` matrix is allright
        n_samples = self.x.shape[0]
        original_P = ms.P.copy()
        # Can't check for equality because the matrix is symmetrized therefore
        # each point may have non-zero values in more than just the k neighbors
        self.assertTrue(original_P.nnz >= n_samples * k_neighbors)

        # Check that lowering the perplexity properly changes affinity matrix
        new_perplexities = [10, 20]
        k_neighbors = new_perplexities[-1] * 3
        ms.set_perplexities(new_perplexities)
        np.testing.assert_equal(ms.perplexities, new_perplexities)
        np.testing.assert_equal(ms.effective_perplexities_, new_perplexities)

        reduced_P = ms.P.copy()
        self.assertTrue(reduced_P.nnz >= n_samples * k_neighbors)
        self.assertTrue(reduced_P.nnz < original_P.nnz,
                        "Lower perplexities should consider less neighbors, "
                        "resulting in a sparser affinity matrix")

        # Raising the perplexity above the initial value would need to recompute
        # the nearest neighbors, so it should raise an error
        with self.assertRaises(RuntimeError):
            ms.set_perplexities([20, 30])

    def test_set_perplexities_respects_symmetrization(self):
        # Apply symmetrization
        symmetrize = True
        aff = Multiscale(self.x, perplexities=[10, 20], symmetrize=symmetrize)
        self.assertAlmostEqual(np.sum(aff.P - aff.P.T), 0, delta=1e-16)

        aff.set_perplexities([5, 10])
        self.assertAlmostEqual(np.sum(aff.P - aff.P.T), 0, delta=1e-16)

        # Skip symmetrization
        symmetrize = False
        aff = Multiscale(self.x, perplexities=[10, 20], symmetrize=symmetrize)
        self.assertAlmostEqual(np.sum(aff.P - aff.P.T), 0, delta=1e-16)

        aff.set_perplexities([5, 10])
        self.assertAlmostEqual(np.sum(aff.P - aff.P.T), 0, delta=1e-16)

    def test_single_perplexity_produces_same_result_as_perplexity_based_nn(self):
        for perplexity in [5, 30, 50, 100]:
            ms1 = MultiscaleMixture(self.x, perplexities=[perplexity])
            ms2 = Multiscale(self.x, perplexities=[perplexity])
            perp = PerplexityBasedNN(self.x, perplexity=perplexity)

            # 1e-14 instead of 1e-16: It looks like a machine precision issue
            # There are no noticeable differences between the matrices
            self.assertAlmostEqual(
                np.sum(ms1.P - perp.P), 0, delta=1e-14, msg=f"perplexity={perplexity}"
            )
            self.assertAlmostEqual(
                np.sum(ms2.P - perp.P), 0, delta=1e-14, msg=f"perplexity={perplexity}"
            )

    def test_single_perplexity_produces_same_result_as_perplexity_based_nn_to_new(self):
        for perplexity in [5, 30, 50, 100]:
            ms1 = MultiscaleMixture(self.x, perplexities=[perplexity])
            ms2 = Multiscale(self.x, perplexities=[perplexity])
            perp = PerplexityBasedNN(self.x, perplexity=perplexity)

            ms1_new = ms1.to_new(self.x2)
            ms2_new = ms2.to_new(self.x2)
            perp_new = perp.to_new(self.x2)

            # 1e-14 instead of 1e-16: It looks like a machine precision issue
            # There are no noticeable differences between the matrices
            self.assertAlmostEqual(
                np.sum(ms1_new - perp_new), 0, delta=1e-14, msg=f"perplexity={perplexity}"
            )
            self.assertAlmostEqual(
                np.sum(ms2_new - perp_new), 0, delta=1e-14, msg=f"perplexity={perplexity}"
            )

    def test_accepts_single_perplexity_value(self):
        perplexity = 30

        ms = MultiscaleMixture(self.x, perplexities=perplexity)
        self.assertEqual(ms.perplexities, 30)
        self.assertEqual(ms.effective_perplexities_, [30])

        ms = MultiscaleMixture(self.x, perplexities=perplexity)
        self.assertEqual(ms.perplexities, 30)
        self.assertEqual(ms.effective_perplexities_, [30])

    def test_perplexity_of_concentrated_distances(self):
        # In high dimensions the neighbor distances are large and nearly equal
        x = np.random.default_rng(0).normal(size=(200, 1000))
        perplexities = [10, 30]
        aff = MultiscaleMixture(x, perplexities=perplexities, symmetrize=False)
        neighbors, distances = aff.knn_index.build()

        # Rebuild the kernels in log space from the fitted bandwidths
        sigmas = aff.sigmas_[:, None, :]
        log_kernels = -((distances[:, :, None] / sigmas) ** 2) / 2
        achieved = np.exp(entropy(softmax(log_kernels, axis=1), axis=1))
        np.testing.assert_allclose(achieved, np.tile(perplexities, (200, 1)), rtol=1e-6)

        mixture = softmax(logsumexp(log_kernels - np.log(sigmas), axis=2), axis=1)
        np.testing.assert_allclose(
            np.take_along_axis(aff.P.toarray(), neighbors, axis=1), mixture / 200
        )

    def test_multiscale_mixture_resets_bounds_across_scales(self):
        rng = np.random.default_rng(0)
        x = rng.normal(scale=5.0, size=(120, 4))
        knn = nearest_neighbors.Sklearn(x, k=75)
        _, distances = knn.build()

        p_asc, tau_asc, _ = _tsne.compute_gaussian_perplexity(
            distances, np.array([5.0, 25.0])
        )
        p_desc, tau_desc, _ = _tsne.compute_gaussian_perplexity(
            distances, np.array([25.0, 5.0])
        )
        np.testing.assert_allclose(
            np.asarray(p_asc), np.asarray(p_desc), rtol=1e-10, atol=1e-12
        )

        # Each scale of the mixture for [p, q] must be fit exactly as it is for
        # [p] and [q] alone, whichever order the perplexities come in
        for h, perplexity in enumerate([5.0, 25.0]):
            _, tau_single, _ = _tsne.compute_gaussian_perplexity(
                distances, np.array([perplexity])
            )
            np.testing.assert_allclose(
                np.asarray(tau_asc)[:, h], np.asarray(tau_single)[:, 0], rtol=1e-12
            )
            np.testing.assert_allclose(
                np.asarray(tau_desc)[:, 1 - h], np.asarray(tau_single)[:, 0],
                rtol=1e-12,
            )


class TestUniform(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rs = np.random.RandomState(0)
        cls.x = rs.normal(100, 50, (91, 4))
        cls.y = rs.normal(100, 50, (31, 4))

    def test_all_unsymmetrized_values_the_same(self):
        aff = Uniform(self.x, k_neighbors=10, symmetrize=False)
        values = aff.P.data
        np.testing.assert_allclose(values, values[0])

    def test_to_new_all_equal(self):
        aff = Uniform(self.x, k_neighbors=10, symmetrize=False)
        new_p = aff.to_new(self.y)

        values = new_p.data
        np.testing.assert_allclose(values, values[0])

        new_p = new_p.toarray()
        np.testing.assert_allclose(new_p.sum(axis=1), np.ones(self.y.shape[0]))

    def test_symmetrize_mean_has_two_distinct_values(self):
        aff = Uniform(self.x, k_neighbors=10, symmetrize="mean")
        values = aff.P.data
        self.assertEqual(len(np.unique(values)), 2)

    def test_symmetrize_max_has_one_distinct_value(self):
        aff = Uniform(self.x, k_neighbors=10, symmetrize="max")
        values = aff.P.data
        self.assertEqual(len(np.unique(values)), 1)

    def test_symmetrize_with_invalid_parameter(self):
        with self.assertRaises(ValueError):
            Uniform(self.x, k_neighbors=10, symmetrize="invalid")


class TestAffinityMatrixCorrectness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.iris = datasets.load_iris().data

    def test_that_regular_matrix_sums_to_one(self):
        for method_name, cls in AFFINITY_CLASSES:
            aff: affinity.Affinities = cls(self.iris)
            self.assertAlmostEqual(np.sum(aff.P), 1, msg=method_name)

    def test_that_to_new_transform_matrix_treats_each_datapoint_separately(self):
        x_train, x_test = train_test_split(self.iris, test_size=0.33, random_state=42)

        for method_name, cls in AFFINITY_CLASSES:
            aff: affinity.Affinities = cls(x_train)
            P = aff.to_new(x_test)
            np.testing.assert_allclose(
                np.asarray(np.sum(P, axis=1)).ravel(),
                np.ones(len(x_test)),
                err_msg=method_name,
            )

    def test_handles_precomputed_distance_matrices(self):
        rs = np.random.RandomState(0)
        x = rs.normal(0, 1, (200, 5))
        d = squareform(pdist(x))

        for method_name, cls in AFFINITY_CLASSES:
            aff = cls(d, metric="precomputed")
            self.assertIsInstance(
                aff.knn_index, nearest_neighbors.PrecomputedDistanceMatrix, msg=method_name
            )

    def test_affinity_matrix_matches_precomputed_distance_affinity_matrix_random(self):
        rs = np.random.RandomState(0)
        x = rs.normal(0, 1, (200, 5))
        d = squareform(pdist(x))

        for method_name, cls in AFFINITY_CLASSES:
            aff1 = cls(d, metric="precomputed")
            aff2 = cls(x, metric="euclidean")

            np.testing.assert_almost_equal(
                aff1.P.toarray(), aff2.P.toarray(), err_msg=method_name
            )

    def test_affinity_matrix_matches_precomputed_distance_affinity_matrix_iris(self):
        rs = np.random.RandomState(0)
        x = self.iris + rs.normal(0, 1e-3, self.iris.shape)  # iris contains duplicate rows
        d = squareform(pdist(x))

        for method_name, cls in AFFINITY_CLASSES:
            aff1 = cls(d, metric="precomputed")
            aff2 = cls(x, metric="euclidean")

            np.testing.assert_almost_equal(
                aff1.P.toarray(), aff2.P.toarray(), err_msg=method_name
            )


class TestAffinityAcceptsKnnIndexAsParameter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rs = np.random.RandomState(0)
        cls.iris = datasets.load_iris().data
        cls.iris += rs.normal(0, 1e-3, cls.iris.shape)

    def test_fails_if_neither_data_nor_index_specified(self):
        for method_name, cls in AFFINITY_CLASSES:
            with self.assertRaises(ValueError, msg=method_name):
                cls(data=None, knn_index=None)

    def test_fails_if_both_data_and_index_specified(self):
        knn_index = nearest_neighbors.Sklearn(self.iris, k=30)
        for method_name, cls in AFFINITY_CLASSES:
            with self.assertRaises(ValueError, msg=method_name):
                cls(data=self.iris, knn_index=knn_index)

    def test_accepts_knn_index(self):
        knn_index = nearest_neighbors.Sklearn(self.iris, k=30)
        for method_name, cls in AFFINITY_CLASSES:
            aff = cls(knn_index=knn_index)
            self.assertIs(aff.knn_index, knn_index, msg=method_name)
            self.assertEqual(aff.n_samples, self.iris.shape[0])

    def test_to_new(self):
        knn_index = nearest_neighbors.Sklearn(self.iris, k=30)
        for method_name, cls in AFFINITY_CLASSES:
            aff = cls(knn_index=knn_index)
            aff.to_new(self.iris)


class TestPrecomputedAffinity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.iris = datasets.load_iris().data

    def test_precomputed_affinity_matches(self):
        aff1 = PerplexityBasedNN(self.iris)
        aff2 = affinity.PrecomputedAffinities(aff1.P)
        np.testing.assert_allclose(
            aff1.P.toarray(),
            aff2.P.toarray(),
            err_msg="Precomputed affinities are not passed in correctly.",
        )

    def test_precomputed_affinity_normalization(self):
        aff1 = PerplexityBasedNN(self.iris)
        aff2 = affinity.PrecomputedAffinities(aff1.P * 2)
        np.testing.assert_allclose(
            aff1.P.toarray(),
            aff2.P.toarray(),
            err_msg="Precomputed affinities are not normalized to sum to 1.",
        )


class TestKNNIndexSelection(unittest.TestCase):
    """Which nearest neighbor index `auto` and `approx` choose."""

    def setUp(self):
        self.x = np.random.RandomState(0).normal(size=(1000, 5))

    def selected(self, data, method="auto", metric="euclidean"):
        return type(affinity.get_knn_index(data, method, k=15, metric=metric))

    def test_auto_uses_exact_search_for_small_data(self):
        self.assertIs(self.selected(self.x[:999]), nearest_neighbors.Sklearn)

    def test_rinnd_for_dense_data(self):
        for method in ["auto", "approx", "rinnd"]:
            for metric in ["euclidean", "cosine", "manhattan", "dot", "correlation"]:
                with self.subTest(method=method, metric=metric):
                    self.assertIs(
                        self.selected(self.x, method, metric), nearest_neighbors.RINND
                    )

    @unittest.skipUnless(is_package_installed("pynndescent"), "pynndescent not installed")
    def test_pynndescent_where_rinnd_does_not_apply(self):
        import scipy.sparse as sp

        def metric(x, y):
            return np.sum(np.abs(x - y))

        for data, metric in [
            (sp.csr_matrix(self.x), "euclidean"),  # sparse data
            (self.x, metric),  # callable metric
            (self.x, "minkowski"),  # a metric rinnd lacks
        ]:
            with self.subTest(metric=metric, sparse=sp.issparse(data)):
                for method in ["auto", "approx"]:
                    self.assertIs(
                        self.selected(data, method, metric), nearest_neighbors.NNDescent
                    )


class TestGenericAffinity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = datasets.load_iris().data

    def test_knn_kwargs(self):
        import sklearn

        for method_name, cls in AFFINITY_CLASSES:
            with patch(
                "sklearn.neighbors.NearestNeighbors",
                wraps=sklearn.neighbors.NearestNeighbors,
            ) as mock:
                params = dict(algorithm="kd_tree", leaf_size=10)
                cls(self.x, method="exact", knn_kwargs=params)
                check_mock_called_with_kwargs(mock, params)

    @unittest.skipUnless(is_package_installed("pynndescent"), "pynndescent not installed")
    def test_call_with_custom_metric(self):
        from numba import njit

        # Let's define some custom metric. Compile it once here: given a plain
        # function, every affinity would compile its own copy, and numba would
        # recompile most of pynndescent for each of them
        @njit(fastmath=True)
        def metric(x, y):
            return np.sum(x + y ** 2)

        for method_name, cls in AFFINITY_CLASSES:
            for neighbor_method in ["exact", "approx"]:
                cls(self.x[:50], metric=metric, method=neighbor_method)

    def test_call_with_custom_metric_with_unsupported_knn(self):
        # Let's define some custom metric
        def metric(x, y):
            return np.sum(x + y ** 2)

        for method_name, cls in AFFINITY_CLASSES:
            for neighbor_method in ["rinnd", "annoy", "hnsw"]:
                with self.assertRaisesRegex(ValueError, "does not support callable metrics"):
                    cls(self.x[:50], metric=metric, method=neighbor_method)


def normalize_rows(P):
    """Scale every row to sum to 1."""
    return P / P.sum(axis=1, keepdims=True)


class TestBandwidths(unittest.TestCase):
    """The fitted Gaussian bandwidths ``sigmas_`` exposed by the affinities.

    Affinities are rebuilt from the reported bandwidths with the library's own
    Gaussian kernel, ``FixedSigmaNN``, rather than with a kernel written out in
    the test.
    """

    @classmethod
    def setUpClass(cls):
        random_state = np.random.RandomState(0)
        cls.x = random_state.normal(0, 1, (91, 4))
        cls.neighbors, cls.distances = nearest_neighbors.Sklearn(cls.x, k=90).build()

    @staticmethod
    def fixed_sigma_rows(knn_index, sigmas):
        """Row i: the conditional affinities of point i, from ``FixedSigmaNN``
        with bandwidth ``sigmas[i]`` on the same kNN graph."""
        rows = []
        for i, sigma in enumerate(sigmas):
            fixed = FixedSigmaNN(
                knn_index=knn_index, sigma=sigma, k=knn_index.k, symmetrize=False
            )
            rows.append(fixed.P[i].toarray().ravel())
        return normalize_rows(np.vstack(rows))

    def test_sigmas_reproduce_conditional_affinities(self):
        # Rebuilding each row with a fixed-bandwidth Gaussian at the reported
        # sigma must give back the rows the perplexity search produced. Without
        # symmetrization P is the conditional matrix divided by N, so rows are
        # renormalized before comparing.
        aff = PerplexityBasedNN(self.x, perplexity=10, symmetrize=False)
        self.assertEqual(aff.sigmas_.shape, (91,))
        self.assertEqual(aff.bandwidth_converged_.shape, (91,))
        self.assertTrue(aff.bandwidth_converged_.all())
        np.testing.assert_allclose(
            normalize_rows(aff.P.toarray()),
            self.fixed_sigma_rows(aff.knn_index, aff.sigmas_),
            rtol=1e-10, atol=1e-14,
        )

    def test_unconverged_bandwidths_match_returned_affinities(self):
        # Cap the search at 3 iterations so no row converges. The reported
        # sigma must still be the one that produced P, not a further bisection
        # step that was never evaluated.
        k = 30
        stopped_early = partial(_tsne.compute_gaussian_perplexity, max_iter=3)
        with patch.object(_tsne, "compute_gaussian_perplexity", stopped_early):
            P, sigmas, converged = affinity.joint_probabilities_nn(
                self.neighbors[:, :k], self.distances[:, :k], [10],
                symmetrize=False, normalization="point-wise",
                return_bandwidths=True,
            )
        self.assertFalse(converged.any())
        knn_index = nearest_neighbors.PrecomputedNeighbors(
            self.neighbors[:, :k], self.distances[:, :k]
        )
        np.testing.assert_allclose(
            P.toarray(), self.fixed_sigma_rows(knn_index, sigmas[:, 0]),
            rtol=1e-10, atol=1e-14,
        )

    def test_set_perplexity_updates_sigmas(self):
        # Changing the perplexity in place must leave the same bandwidths as
        # fitting at the new perplexity from scratch. If set_perplexity kept
        # the old sigmas_, they would be the wider perplexity-20 bandwidths.
        aff = PerplexityBasedNN(self.x, perplexity=20)
        aff.set_perplexity(5)
        fresh = PerplexityBasedNN(self.x, perplexity=5)
        np.testing.assert_allclose(aff.sigmas_, fresh.sigmas_, rtol=1e-12)
        np.testing.assert_array_equal(
            aff.bandwidth_converged_, fresh.bandwidth_converged_
        )

    @staticmethod
    def fixed_sigma_new_rows(knn_index, data, sigmas, k):
        """Row i: the affinities of new point i to the initial samples, from
        ``FixedSigmaNN.to_new`` with bandwidth ``sigmas[i]``."""
        fixed = FixedSigmaNN(knn_index=knn_index, sigma=1, k=knn_index.k)
        return np.vstack([
            fixed.to_new(data[[i]], k=k, sigma=sigma).toarray()
            for i, sigma in enumerate(sigmas)
        ])

    def test_to_new_return_values(self):
        # The bandwidths are appended to the return value, after the neighbors
        # and distances when those are requested, and leave P unchanged
        aff = PerplexityBasedNN(self.x, perplexity=10)
        sigmas_before = aff.sigmas_.copy()
        new = self.x[:7] + 0.1
        P = aff.to_new(new)
        P_b, sigmas, converged = aff.to_new(new, return_bandwidths=True)
        P_d, neighbors, distances, sigmas_d, converged_d = aff.to_new(
            new, return_distances=True, return_bandwidths=True
        )
        for other in (P_b, P_d):
            np.testing.assert_array_equal(other.toarray(), P.toarray())
        self.assertEqual(sigmas.shape, (7,))
        self.assertEqual(converged.dtype, bool)
        np.testing.assert_array_equal(sigmas_d, sigmas)
        np.testing.assert_array_equal(converged_d, converged)
        self.assertEqual(neighbors.shape, distances.shape)

        # The new points' bandwidths are returned, not stored on the affinities
        np.testing.assert_array_equal(aff.sigmas_, sigmas_before)

    def test_to_new_sigmas_reproduce_new_affinities(self):
        # As for the initial samples: a fixed-bandwidth Gaussian at each new
        # point's sigma gives back its affinities. For gamma-smoothed
        # affinities, sigma is the bandwidth of the smoothed kernel.
        new = np.random.RandomState(1).normal(0, 1, (12, 4))
        k = 30
        for aff in (
            PerplexityBasedNN(self.x, perplexity=10),
            GammaSmoothedPerplexityNN(self.x, perplexity=10, gamma=0.5),
        ):
            P, sigmas, converged = aff.to_new(
                new, k_neighbors=k, return_bandwidths=True
            )
            self.assertTrue(converged.all())
            np.testing.assert_allclose(
                P.toarray(),
                self.fixed_sigma_new_rows(aff.knn_index, new, sigmas, k),
                rtol=1e-10, atol=1e-14,
            )

    def test_multiscale_to_new_sigmas_match_single_scale_fits(self):
        # Column h holds the new points' bandwidths at perplexities[h], the
        # same as fitting that perplexity alone on the same neighbors
        new = np.random.RandomState(1).normal(0, 1, (12, 4))
        for cls in (MultiscaleMixture, Multiscale):
            aff = cls(self.x, perplexities=[5, 20])
            _, neighbors, distances, sigmas, converged = aff.to_new(
                new, return_distances=True, return_bandwidths=True
            )
            self.assertEqual(sigmas.shape, (12, 2))
            self.assertEqual(converged.shape, (12, 2))
            for h, perplexity in enumerate([5, 20]):
                _, single, _ = affinity.joint_probabilities_nn(
                    neighbors, distances, [perplexity],
                    symmetrize=False, normalization="point-wise",
                    n_reference_samples=91, return_bandwidths=True,
                )
                np.testing.assert_allclose(sigmas[:, h], single[:, 0], rtol=1e-12)

    def test_gamma_smoothed_sigmas_reproduce_smoothed_affinities(self):
        # Smoothing with gamma rescales each bandwidth to sigma / sqrt(gamma);
        # the reported sigma must reproduce the smoothed rows. gamma = 0 gives
        # uniform rows, which an infinite bandwidth reproduces.
        for gamma in (0.7, 0.0):
            aff = GammaSmoothedPerplexityNN(
                self.x, perplexity=10, gamma=gamma, symmetrize=False
            )
            np.testing.assert_allclose(
                normalize_rows(aff.P.toarray()),
                self.fixed_sigma_rows(aff.knn_index, aff.sigmas_),
                rtol=1e-10, atol=1e-14,
            )
        self.assertTrue(np.all(np.isinf(aff.sigmas_)))

    def test_multiscale_sigmas_match_single_scale_fits(self):
        # Column h holds the bandwidths at perplexities[h], the same as fitting
        # that perplexity alone. Both classes are checked because Multiscale
        # computes its affinities separately from MultiscaleMixture.
        perplexities = [5, 20]
        for cls in (MultiscaleMixture, Multiscale):
            aff = cls(self.x, perplexities=perplexities)
            self.assertEqual(aff.sigmas_.shape, (91, 2))
            self.assertEqual(aff.bandwidth_converged_.shape, (91, 2))
            self.assertTrue(aff.bandwidth_converged_.all())
            neighbors, distances = aff.knn_index.build()
            for h, perplexity in enumerate(perplexities):
                _, sigmas, _ = affinity.joint_probabilities_nn(
                    neighbors, distances, [perplexity], return_bandwidths=True
                )
                np.testing.assert_allclose(
                    aff.sigmas_[:, h], sigmas[:, 0], rtol=1e-12
                )

    def test_set_perplexities_updates_sigmas(self):
        # Changing the perplexities in place must leave the same bandwidths as
        # fitting at the new perplexities from scratch. If set_perplexities
        # kept the old sigmas_, the second column would still hold the wider
        # perplexity-20 bandwidths.
        aff = MultiscaleMixture(self.x, perplexities=[5, 20])
        aff.set_perplexities([5, 10])
        fresh = MultiscaleMixture(self.x, perplexities=[5, 10])
        np.testing.assert_allclose(aff.sigmas_, fresh.sigmas_, rtol=1e-12)

    def test_fixed_sigma(self):
        # The bandwidth is given, not searched for, so every point reports it
        # and there is no convergence flag
        aff = FixedSigmaNN(self.x, sigma=2)
        np.testing.assert_array_equal(aff.sigmas_, np.full(91, 2.0))
        self.assertFalse(hasattr(aff, "bandwidth_converged_"))

        # New points get the affinities' sigma, or the one passed to to_new
        new = self.x[:7] + 0.1
        _, sigmas = aff.to_new(new, return_bandwidths=True)
        np.testing.assert_array_equal(sigmas, np.full(7, 2.0))
        _, sigmas = aff.to_new(new, sigma=0.5, return_bandwidths=True)
        np.testing.assert_array_equal(sigmas, np.full(7, 0.5))

    def test_non_gaussian_affinities_have_no_sigmas(self):
        for aff in (
            Uniform(self.x, k_neighbors=5),
            affinity.PrecomputedAffinities(np.eye(91)),
        ):
            self.assertFalse(hasattr(aff, "sigmas_"))
            self.assertFalse(hasattr(aff, "bandwidth_converged_"))

    def test_unpickling_affinities_without_sigmas(self):
        # Affinities pickled before the bandwidths were stored have no such
        # instance attributes; unpickling sets them to None. These are the
        # classes that define __setstate__; the others inherit it.
        for aff, names in [
            (PerplexityBasedNN(self.x, perplexity=10),
             ["sigmas_", "bandwidth_converged_"]),
            (MultiscaleMixture(self.x, perplexities=[5, 20]),
             ["sigmas_", "bandwidth_converged_"]),
            (FixedSigmaNN(self.x, sigma=1), ["sigmas_"]),
        ]:
            for name in names:
                delattr(aff, name)
            loaded = pickle.loads(pickle.dumps(aff))
            for name in names:
                self.assertIsNone(getattr(loaded, name))
            np.testing.assert_array_equal(loaded.P.toarray(), aff.P.toarray())


class TestMissingNeighbors(unittest.TestCase):
    """Neighbors the nearest neighbor search did not find have index -1 and
    distance inf; the affinities leave them out."""

    class Neighbors(nearest_neighbors.PrecomputedNeighbors):
        def query(self, query, k):
            return self.indices[:len(query), :k], self.distances[:len(query), :k]

    def setUp(self):
        x = np.random.RandomState(0).normal(size=(50, 4))
        d = squareform(pdist(x))
        np.fill_diagonal(d, np.inf)
        self.neighbors = np.argsort(d, axis=1)[:, :15]
        self.distances = np.take_along_axis(d, self.neighbors, axis=1)
        # The search found only 10 neighbors for the first ten points
        self.neighbors[:10, 10:] = -1
        self.distances[:10, 10:] = np.inf
        self.found = self.neighbors >= 0

    def knn_index(self):
        return self.Neighbors(self.neighbors, self.distances)

    def check_P(self, P):
        """P has entries only between each point and the neighbors found."""
        self.assertTrue(np.all(np.isfinite(P.data)))
        rows, cols = np.nonzero(self.found)
        found = sp.csr_matrix(
            (np.ones(len(rows)), (rows, self.neighbors[rows, cols])), shape=P.shape
        )
        allowed = (found + found.T) > 0
        outside = (P != 0) > allowed
        self.assertEqual(outside.nnz, 0)

    def check_P_new(self, P, k):
        """Row i of P has an entry for each neighbor found among the first k."""
        self.assertTrue(np.all(np.isfinite(P.data)))
        for i in range(P.shape[0]):
            np.testing.assert_array_equal(
                np.sort(P[i].indices), np.sort(self.neighbors[i, :k][self.found[i, :k]])
            )
        np.testing.assert_allclose(P.sum(axis=1), 1)

    def test_joint_probabilities_nn(self):
        def P_of(neighbors, distances, perplexities, **kwargs):
            return affinity.joint_probabilities_nn(
                neighbors, distances, perplexities, symmetrize=False,
                normalization="point-wise", return_bandwidths=True, **kwargs
            )

        for perplexities in ([3], [2, 4]):
            with self.subTest(perplexities=perplexities):
                P, sigmas, converged = P_of(self.neighbors, self.distances, perplexities)
                np.testing.assert_array_equal(np.diff(P.indptr), self.found.sum(axis=1))
                np.testing.assert_allclose(P.sum(axis=1), 1)
                self.assertTrue(np.all(converged))

                # A point with missing neighbors gets the affinities and
                # bandwidths of a point with only the neighbors found
                P0, sigmas0, _ = P_of(
                    self.neighbors[:1, :10], self.distances[:1, :10], perplexities,
                    n_reference_samples=50,
                )
                np.testing.assert_allclose(P[0].toarray(), P0.toarray())
                np.testing.assert_allclose(sigmas[0], sigmas0[0])

                # Missing neighbors need not be at the end of the row
                order = np.random.RandomState(1).permutation(15)
                P_perm, sigmas_perm, _ = P_of(
                    self.neighbors[:, order], self.distances[:, order], perplexities
                )
                np.testing.assert_allclose(P_perm.toarray(), P.toarray())
                np.testing.assert_allclose(sigmas_perm, sigmas)

    def test_kernel_ignores_infinite_distances(self):
        distances = self.distances.copy()
        distances[10:20, -3:] = np.inf
        # A point with no neighbors found
        distances[20] = np.inf

        P, tau, converged = map(np.asarray, _tsne.compute_gaussian_perplexity(
            distances, np.array([2.0, 4.0])
        ))
        for i in (0, 10, 30):
            found = np.isfinite(distances[i])
            P_i, tau_i, _ = map(np.asarray, _tsne.compute_gaussian_perplexity(
                distances[i:i + 1, found], np.array([2.0, 4.0])
            ))
            np.testing.assert_allclose(P[i, found], P_i[0])
            np.testing.assert_array_equal(P[i, ~found], 0)
            np.testing.assert_allclose(tau[i], tau_i[0])
        np.testing.assert_array_equal(P[20], 0)
        self.assertTrue(np.all(np.isnan(tau[20])))
        self.assertFalse(np.any(converged[20]))
        self.assertTrue(np.all(np.isfinite(np.delete(P, 20, axis=0))))

    def test_affinities(self):
        cases = {
            "perplexity": lambda: affinity.PerplexityBasedNN(
                perplexity=3, knn_index=self.knn_index()
            ),
            "gamma": lambda: affinity.GammaSmoothedPerplexityNN(
                perplexity=3, gamma=0.5, knn_index=self.knn_index()
            ),
            "multiscale": lambda: affinity.MultiscaleMixture(
                perplexities=[2, 4], knn_index=self.knn_index()
            ),
            "fixed sigma": lambda: affinity.FixedSigmaNN(
                sigma=1, k=15, knn_index=self.knn_index()
            ),
            "uniform": lambda: affinity.Uniform(knn_index=self.knn_index()),
        }
        for name, make in cases.items():
            with self.subTest(affinity=name), warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                aff = make()
                self.check_P(aff.P)
                np.testing.assert_allclose(aff.P.sum(), 1)

    def test_to_new(self):
        new = np.zeros((20, 4))
        cases = {
            "perplexity": lambda a: a.to_new(new, perplexity=3, k_neighbors=15),
            "multiscale": lambda a: a.to_new(new, perplexities=[2, 4]),
            "fixed sigma": lambda a: a.to_new(new, k=15),
            "uniform": lambda a: a.to_new(new, k_neighbors=15),
        }
        makers = {
            "perplexity": lambda: affinity.PerplexityBasedNN(
                perplexity=3, knn_index=self.knn_index()
            ),
            "multiscale": lambda: affinity.MultiscaleMixture(
                perplexities=[2, 4], knn_index=self.knn_index()
            ),
            "fixed sigma": lambda: affinity.FixedSigmaNN(
                sigma=1, k=15, knn_index=self.knn_index()
            ),
            "uniform": lambda: affinity.Uniform(knn_index=self.knn_index()),
        }
        for name, to_new in cases.items():
            with self.subTest(affinity=name), warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                P = to_new(makers[name]()).tocsr()
                k = 12 if name == "multiscale" else 15
                self.check_P_new(P, k)
