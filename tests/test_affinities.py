import logging
import pickle
import unittest
from functools import partial
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import squareform, pdist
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
        cls.x = np.random.normal(100, 50, (91, 4))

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

    def test_gamma_equals_rescaled_gaussian_bandwidth(self):
        """p^gamma renormalized equals a Gaussian with precision gamma * beta_i."""
        gamma = 0.7
        n = self.x.shape[0]
        standard = PerplexityBasedNN(
            self.x, perplexity=20, random_state=0, symmetrize=False
        )
        smooth = GammaSmoothedPerplexityNN(
            self.x, perplexity=20, random_state=0, symmetrize=False, gamma=gamma
        )
        neighbors, distances = standard.knn_index.build()
        rows = np.arange(n)[:, None]
        # Without symmetrization, P is the conditional matrix divided by n
        p1 = n * standard.P.toarray()[rows, neighbors]
        pg = n * smooth.P.toarray()[rows, neighbors]

        # Recover the precision beta_i of each row from the standard affinities,
        # using log p_ij = -beta_i * d_ij^2 + const
        d2 = distances ** 2
        beta = -(np.log(p1[:, 0]) - np.log(p1[:, -1])) / (d2[:, 0] - d2[:, -1])

        expected = np.exp(-gamma * beta[:, None] * d2)
        expected /= expected.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(pg, expected, rtol=1e-4, atol=1e-8)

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
        cls.x = np.random.normal(100, 50, (91, 4))
        cls.x2 = np.random.normal(100, 50, (30, 4))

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

    def test_multiscale_mixture_resets_bounds_across_scales(self):
        rng = np.random.default_rng(0)
        x = rng.normal(scale=5.0, size=(120, 4))
        knn = nearest_neighbors.Sklearn(x, k=75)
        _, distances = knn.build()

        p_asc = np.asarray(
            _tsne.compute_gaussian_perplexity(distances, np.array([5.0, 25.0]))[0]
        )
        p_desc = np.asarray(
            _tsne.compute_gaussian_perplexity(distances, np.array([25.0, 5.0]))[0]
        )
        np.testing.assert_allclose(p_asc, p_desc, rtol=1e-10, atol=1e-12)

        # The mixture for [p, q] must be built from the kernels fit for [p] and
        # [q] individually. Scale h adds sqrt(tau_h) * exp(-tau_h * d^2 / 2),
        # which is its single-scale row scaled by that kernel's total mass
        components = []
        for perplexity in [5.0, 25.0]:
            p_single, tau_single, _ = _tsne.compute_gaussian_perplexity(
                distances, np.array([perplexity])
            )
            tau = np.asarray(tau_single)
            mass = np.sqrt(tau) * np.exp(-tau * distances ** 2 / 2).sum(
                axis=1, keepdims=True
            )
            components.append(mass * np.asarray(p_single))
        expected = components[0] + components[1]
        expected /= expected.sum(axis=1, keepdims=True)
        self.assertTrue(np.all(np.isfinite(expected)))
        np.testing.assert_allclose(p_asc, expected, rtol=1e-10, atol=1e-12)


class TestUniform(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = np.random.normal(100, 50, (91, 4))
        cls.y = np.random.normal(100, 50, (31, 4))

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
        x = np.random.normal(0, 1, (200, 5))
        d = squareform(pdist(x))

        for method_name, cls in AFFINITY_CLASSES:
            aff = cls(d, metric="precomputed")
            self.assertIsInstance(
                aff.knn_index, nearest_neighbors.PrecomputedDistanceMatrix, msg=method_name
            )

    def test_affinity_matrix_matches_precomputed_distance_affinity_matrix_random(self):
        x = np.random.normal(0, 1, (200, 5))
        d = squareform(pdist(x))

        for method_name, cls in AFFINITY_CLASSES:
            aff1 = cls(d, metric="precomputed")
            aff2 = cls(x, metric="euclidean")

            np.testing.assert_almost_equal(
                aff1.P.toarray(), aff2.P.toarray(), err_msg=method_name
            )

    def test_affinity_matrix_matches_precomputed_distance_affinity_matrix_iris(self):
        x = self.iris + np.random.normal(0, 1e-3, self.iris.shape)  # iris contains duplicate rows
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
        cls.iris = datasets.load_iris().data
        cls.iris += np.random.normal(0, 1e-3, cls.iris.shape)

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
        # Let's define some custom metric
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
            for neighbor_method in ["annoy", "hnsw"]:
                with self.assertRaisesRegex(ValueError, "does not support callable metrics"):
                    cls(self.x[:50], metric=metric, method=neighbor_method)


class TestBandwidths(unittest.TestCase):
    """The fitted Gaussian bandwidths ``sigmas_`` exposed by the affinities."""

    @classmethod
    def setUpClass(cls):
        # Unit scale, so that every kernel below is finite; NaN rows would
        # compare equal and hide a mismatch
        random_state = np.random.RandomState(0)
        cls.x = random_state.normal(0, 1, (91, 4))
        # Exact kNN, excluding each point itself
        D = squareform(pdist(cls.x))
        order = np.argsort(D, axis=1)[:, 1:]
        cls.neighbors = order
        cls.distances = np.take_along_axis(D, order, axis=1)

    @staticmethod
    def kernel_rows(sigmas, distances):
        """Row-normalized exp(-d_ij^2 / (2 sigma_i^2))."""
        K = np.exp(-(distances ** 2) / (2 * sigmas[:, None] ** 2))
        K = K / K.sum(axis=1, keepdims=True)
        assert np.all(np.isfinite(K))
        return K

    @staticmethod
    def perplexity(rows):
        return np.exp(-np.sum(rows * np.log(rows), axis=1))

    def test_sigmas_reproduce_conditional_affinities(self):
        k = 30
        neighbors, distances = self.neighbors[:, :k], self.distances[:, :k]
        P, sigmas, converged = affinity.joint_probabilities_nn(
            neighbors, distances, [10],
            symmetrize=False, normalization="point-wise", return_bandwidths=True,
        )
        self.assertEqual(sigmas.shape, (91, 1))
        self.assertTrue(converged.all())

        expected = self.kernel_rows(sigmas[:, 0], distances)
        actual = np.take_along_axis(P.toarray(), neighbors, axis=1)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(self.perplexity(expected), 10, rtol=1e-6)

    def test_sigmas_reproduce_mixture_affinities(self):
        # The mixture adds the per-scale kernels with weights 1 / sigma
        k = 60
        neighbors, distances = self.neighbors[:, :k], self.distances[:, :k]
        P, sigmas, converged = affinity.joint_probabilities_nn(
            neighbors, distances, [5, 20],
            symmetrize=False, normalization="point-wise", return_bandwidths=True,
        )
        self.assertEqual(sigmas.shape, (91, 2))
        self.assertTrue(converged.all())

        K = sum(
            np.exp(-(distances ** 2) / (2 * sigmas[:, [h]] ** 2)) / sigmas[:, [h]]
            for h in range(2)
        )
        expected = K / K.sum(axis=1, keepdims=True)
        actual = np.take_along_axis(P.toarray(), neighbors, axis=1)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-14)

    def test_default_return_is_unchanged(self):
        P = affinity.joint_probabilities_nn(
            self.neighbors[:, :30], self.distances[:, :30], [10]
        )
        self.assertEqual(P.shape, (91, 91))

    def test_mixture_scales_are_fit_independently(self):
        # Each scale's bisection must start from a fresh bracket, so the
        # mixture's precisions equal those fit one scale at a time, in either
        # order of the perplexities
        distances = np.ascontiguousarray(self.distances[:, :60])
        for perplexities in ([5.0, 20.0], [20.0, 5.0]):
            _, tau, converged = _tsne.compute_gaussian_perplexity(
                distances, np.array(perplexities)
            )
            self.assertTrue(np.asarray(converged).all())
            for h, perplexity in enumerate(perplexities):
                _, tau_single, _ = _tsne.compute_gaussian_perplexity(
                    distances, np.array([perplexity])
                )
                np.testing.assert_allclose(
                    np.asarray(tau)[:, h], np.asarray(tau_single)[:, 0], rtol=1e-12
                )

    def test_unconverged_bandwidths_match_returned_affinities(self):
        distances = np.ascontiguousarray(self.distances[:, :30])
        P, tau, converged = _tsne.compute_gaussian_perplexity(
            distances, np.array([10.0]), max_iter=3
        )
        self.assertFalse(np.asarray(converged).any())
        expected = self.kernel_rows(1 / np.sqrt(np.asarray(tau)[:, 0]), distances)
        np.testing.assert_allclose(np.asarray(P), expected, rtol=1e-10, atol=1e-14)

    def test_perplexity_based(self):
        aff = PerplexityBasedNN(self.x, perplexity=10)
        self.assertEqual(aff.sigmas_.shape, (91,))
        self.assertEqual(aff.bandwidth_converged_.shape, (91,))
        self.assertTrue(aff.bandwidth_converged_.all())

        # Same kNN graph, so the bandwidths match the direct computation
        _, sigmas, _ = affinity.joint_probabilities_nn(
            self.neighbors[:, :30], self.distances[:, :30], [10],
            return_bandwidths=True,
        )
        np.testing.assert_allclose(aff.sigmas_, sigmas[:, 0], rtol=1e-12)

    def test_set_perplexity_updates_sigmas(self):
        aff = PerplexityBasedNN(self.x, perplexity=20)
        sigmas_20 = aff.sigmas_.copy()
        aff.set_perplexity(5)
        # A smaller perplexity means narrower kernels
        self.assertTrue(np.all(aff.sigmas_ < sigmas_20))

    def test_to_new_does_not_change_sigmas(self):
        aff = PerplexityBasedNN(self.x, perplexity=10)
        sigmas = aff.sigmas_.copy()
        aff.to_new(self.x[:10] + 1)
        np.testing.assert_array_equal(aff.sigmas_, sigmas)

    def test_gamma_smoothing_narrows_sigmas(self):
        plain = PerplexityBasedNN(self.x, perplexity=10)
        smoothed = GammaSmoothedPerplexityNN(self.x, perplexity=10, gamma=0.7)
        np.testing.assert_allclose(
            smoothed.sigmas_, plain.sigmas_ / np.sqrt(0.7), rtol=1e-12
        )
        # gamma = 0 gives uniform rows: an infinitely wide kernel
        uniform = GammaSmoothedPerplexityNN(self.x, perplexity=10, gamma=0)
        self.assertTrue(np.all(np.isinf(uniform.sigmas_)))
        np.testing.assert_array_equal(
            smoothed.bandwidth_converged_, plain.bandwidth_converged_
        )

    def test_multiscale_classes_agree(self):
        mixture = MultiscaleMixture(self.x, perplexities=[5, 20])
        averaged = Multiscale(self.x, perplexities=[5, 20])
        for aff in (mixture, averaged):
            self.assertEqual(aff.sigmas_.shape, (91, 2))
            self.assertEqual(aff.bandwidth_converged_.shape, (91, 2))
            self.assertTrue(aff.bandwidth_converged_.all())
            self.assertTrue(np.all(aff.sigmas_[:, 0] < aff.sigmas_[:, 1]))
        # Both fit each scale on the same kNN graph
        np.testing.assert_allclose(mixture.sigmas_, averaged.sigmas_, rtol=1e-12)

    def test_set_perplexities_updates_sigmas(self):
        aff = MultiscaleMixture(self.x, perplexities=[5, 20])
        aff.set_perplexities([5, 10])
        self.assertEqual(aff.sigmas_.shape, (91, 2))
        self.assertTrue(np.all(aff.sigmas_[:, 0] < aff.sigmas_[:, 1]))

    def test_fixed_sigma(self):
        aff = FixedSigmaNN(self.x, sigma=2)
        np.testing.assert_array_equal(aff.sigmas_, np.full(91, 2.0))
        # The bandwidth is given, not searched for
        self.assertFalse(hasattr(aff, "bandwidth_converged_"))

    def test_non_gaussian_affinities_have_no_sigmas(self):
        for aff in (
            Uniform(self.x, k_neighbors=5),
            affinity.PrecomputedAffinities(np.eye(91)),
        ):
            self.assertFalse(hasattr(aff, "sigmas_"))
            self.assertFalse(hasattr(aff, "bandwidth_converged_"))

    def test_pickle_round_trip(self):
        aff = PerplexityBasedNN(self.x, perplexity=10)
        loaded = pickle.loads(pickle.dumps(aff))
        np.testing.assert_array_equal(loaded.sigmas_, aff.sigmas_)
        np.testing.assert_array_equal(
            loaded.bandwidth_converged_, aff.bandwidth_converged_
        )

    def test_unpickling_affinities_without_sigmas(self):
        # Affinities pickled before `sigmas_` existed have no such instance
        # attribute; they fall back to the class-level default
        aff = PerplexityBasedNN(self.x, perplexity=10)
        del aff.sigmas_, aff.bandwidth_converged_
        loaded = pickle.loads(pickle.dumps(aff))
        self.assertIsNone(loaded.sigmas_)
        self.assertIsNone(loaded.bandwidth_converged_)
