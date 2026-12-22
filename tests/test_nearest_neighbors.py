import base64
import pickle
import tempfile
import unittest
import warnings
from os import path
from unittest.mock import patch, MagicMock

import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import pdist, cdist, squareform
from sklearn import datasets

from sklearn.utils import check_random_state

from openTSNE import nearest_neighbors
from openTSNE.utils import is_package_installed
from .test_tsne import check_mock_called_with_kwargs


def check_neighbor_lists(test, data, query, indices, distances, exclude_self):
    """Check that each row lists the neighbors found, each once and at its
    true distance, followed by the missing ones as index -1 at distance inf."""
    found = indices >= 0
    test.assertTrue(np.all(indices < data.shape[0]))
    test.assertTrue(np.all(np.diff(found.astype(int), axis=1) <= 0))
    test.assertTrue(np.all(np.isinf(distances[~found])))
    for i, (idx, dist) in enumerate(zip(indices, distances)):
        idx, dist = idx[idx >= 0], dist[idx >= 0]
        test.assertEqual(len(np.unique(idx)), len(idx))
        if exclude_self:
            test.assertNotIn(i, idx)
        np.testing.assert_allclose(
            dist, cdist(query[i:i + 1], data[idx])[0], rtol=1e-4, atol=1e-3
        )


def two_blobs():
    """400 points and, far away, 40 points. The small blob forms a component
    of the NN-descent search graph on its own, so a search from its points
    cannot find 60 neighbors."""
    rs = np.random.RandomState(0)
    return np.vstack([rs.normal(0, 1, (400, 10)), rs.normal(100, 1, (40, 10))])


class KNNIndexTestMixin:
    knn_index = NotImplemented

    def __init__(self, *args, **kwargs):
        rs = np.random.RandomState(0)
        self.x1 = rs.normal(100, 50, (150, 50))
        self.x2 = rs.normal(100, 50, (100, 50))
        self.iris = datasets.load_iris().data
        super().__init__(*args, **kwargs)

    def test_returns_correct_number_neighbors_query_train(self):
        ks = [1, 5, 10, 30, 50]
        n_samples = self.x1.shape[0]

        for k in ks:
            index: nearest_neighbors.KNNIndex = self.knn_index(self.x1, k, "euclidean")
            indices, distances = index.build()
            self.assertEqual(indices.shape, (n_samples, k))
            self.assertEqual(distances.shape, (n_samples, k))

    def test_returns_proper_distances_query_train(self):
        index: nearest_neighbors.KNNIndex = self.knn_index(self.iris, 30, "euclidean")
        indices, distances = index.build()
        self.assertTrue(np.isfinite(distances).all())

    def test_returns_euclidean_distances_query_train(self):
        index: nearest_neighbors.KNNIndex = self.knn_index(self.x1, 15, "euclidean")
        indices, distances = index.build()

        true_distances = np.vstack(
            [cdist(x[None, :], self.x1[idx]) for x, idx in zip(self.x1, indices)]
        )
        np.testing.assert_allclose(distances, true_distances, rtol=1e-4)

    def test_returns_euclidean_distances_query(self):
        index: nearest_neighbors.KNNIndex = self.knn_index(self.x1, 15, "euclidean")
        index.build()
        indices, distances = index.query(self.x2, 15)

        true_distances = np.vstack(
            [cdist(x[None, :], self.x1[idx]) for x, idx in zip(self.x2, indices)]
        )
        np.testing.assert_allclose(distances, true_distances, rtol=1e-4)

    def test_returns_consistent_dtypes(self):
        index: nearest_neighbors.KNNIndex = self.knn_index(self.x1, 15, "euclidean")
        build_indices, build_distances = index.build()
        query_indices, query_distances = index.query(self.x2, 15)

        for indices in (build_indices, query_indices):
            self.assertTrue(np.issubdtype(indices.dtype, np.signedinteger))
        for distances in (build_distances, query_distances):
            self.assertEqual(distances.dtype, np.float64)

    def test_returns_correct_number_neighbors_query(self):
        ks = [1, 5, 10, 30, 50]
        n_samples = self.x2.shape[0]
        index: nearest_neighbors.KNNIndex = self.knn_index(self.x1, 30, "euclidean")
        index.build()

        for k in ks:
            indices, distances = index.query(self.x2, k)
            self.assertEqual(indices.shape, (n_samples, k))
            self.assertEqual(distances.shape, (n_samples, k))

    def test_query_train_same_result_with_fixed_random_state(self):
        knn_index1 = self.knn_index(self.x1, 20, "euclidean", random_state=1)
        indices1, distances1 = knn_index1.build()

        knn_index2 = self.knn_index(self.x1, 20, "euclidean", random_state=1)
        indices2, distances2 = knn_index2.build()

        np.testing.assert_equal(indices1, indices2)
        np.testing.assert_equal(distances1, distances2)

    def test_query_same_result_with_fixed_random_state(self):
        knn_index1 = self.knn_index(self.x1, 30, "euclidean", random_state=1)
        indices1, distances1 = knn_index1.build()

        knn_index2 = self.knn_index(self.x1, 30, "euclidean", random_state=1)
        indices2, distances2 = knn_index2.build()

        np.testing.assert_equal(indices1, indices2)
        np.testing.assert_equal(distances1, distances2)

    def test_query_same_result_with_fixed_random_state_instance(self):
        random_state = np.random.RandomState(42)
        knn_index1 = self.knn_index(self.x1, 30, "euclidean", random_state=random_state)
        indices1, distances1 = knn_index1.build()

        random_state = np.random.RandomState(42)
        knn_index2 = self.knn_index(self.x1, 30, "euclidean", random_state=random_state)
        indices2, distances2 = knn_index2.build()

        np.testing.assert_equal(indices1, indices2)
        np.testing.assert_equal(distances1, distances2)

    def test_build_excludes_point_itself_with_duplicate_points(self):
        # A point and its duplicate are both at distance zero, so the index may
        # return either one first. k = 5 and k = 30 cover the NNDescent paths
        # with and without a follow-up query.
        x = np.vstack([self.x1, self.x1])
        n = self.x1.shape[0]
        twins = np.concatenate([np.arange(n, 2 * n), np.arange(n)])

        for k in [5, 30]:
            with self.subTest(k=k):
                knn_index = self.knn_index(x, k, "euclidean", random_state=0)
                indices, distances = knn_index.build()

                self.assertEqual(indices.shape, (2 * n, k))
                self.assertFalse(np.any(indices == np.arange(2 * n)[:, None]))
                # Each point's duplicate is its nearest neighbor
                np.testing.assert_array_equal(indices[:, 0], twins)
                np.testing.assert_allclose(distances[:, 0], 0, atol=1e-3)


class TestExcludeSelf(unittest.TestCase):
    def test_removes_one_entry_per_row(self):
        indices = np.array([
            [0, 1, 2],  # self first
            [0, 1, 2],  # self in the middle
            [0, 1, 3],  # self absent: drop the furthest
            [3, 0, 3],  # self listed twice: drop the first
        ])
        distances = np.arange(12, dtype=float).reshape(4, 3)

        new_indices, new_distances = nearest_neighbors._exclude_self(
            indices, distances
        )

        np.testing.assert_array_equal(
            new_indices, [[1, 2], [0, 2], [0, 1], [0, 3]]
        )
        np.testing.assert_array_equal(
            new_distances, [[1, 2], [3, 5], [6, 7], [10, 11]]
        )


class TestKNNIndexCoverage(unittest.TestCase):
    # These take neighbors or distances from the user and are tested separately
    not_searching = {
        nearest_neighbors.PrecomputedDistanceMatrix,
        nearest_neighbors.PrecomputedNeighbors,
    }

    def test_every_knn_index_runs_shared_tests(self):
        def subclasses(cls):
            for sub in cls.__subclasses__():
                yield sub
                yield from subclasses(sub)

        indices = {
            cls for cls in subclasses(nearest_neighbors.KNNIndex)
            if cls.__module__ == nearest_neighbors.__name__
        } - self.not_searching
        tested = {cls.knn_index for cls in subclasses(KNNIndexTestMixin)}

        self.assertEqual(
            indices - tested, set(),
            "Every KNNIndex must have a test case that subclasses "
            "KNNIndexTestMixin",
        )


class TestAnnoy(KNNIndexTestMixin, unittest.TestCase):
    knn_index = nearest_neighbors.Annoy

    def test_pickle_without_built_index(self):
        knn_index = nearest_neighbors.Annoy(self.iris, k=30)
        self.assertIsNone(knn_index.index)

        with tempfile.TemporaryDirectory() as dirname:
            with open(path.join(dirname, "index.pkl"), "wb") as f:
                pickle.dump(knn_index, f)

            with open(path.join(dirname, "index.pkl"), "rb") as f:
                loaded_obj = pickle.load(f)

        self.assertIsNone(loaded_obj.index)

    def test_pickle_without_built_index_cleans_up_fname(self):
        knn_index = nearest_neighbors.Annoy(self.iris, k=30)
        with tempfile.TemporaryDirectory() as dirname:
            with open(path.join(dirname, "index.pkl"), "wb") as f:
                pickle.dump(knn_index, f)

            with open(path.join(dirname, "index.pkl"), "rb") as f:
                loaded_obj = pickle.load(f)

        self.assertIsNone(loaded_obj.index)

    def test_pickle_with_built_index(self):
        knn_index = nearest_neighbors.Annoy(self.iris, k=30)
        knn_index.build()
        self.assertIsNotNone(knn_index.index)

        with tempfile.TemporaryDirectory() as dirname:
            with open(path.join(dirname, "index.pkl"), "wb") as f:
                pickle.dump(knn_index, f)

            with open(path.join(dirname, "index.pkl"), "rb") as f:
                loaded_obj = pickle.load(f)

        load_idx, load_dist = loaded_obj.query(self.iris, 15)
        orig_idx, orig_dist = knn_index.query(self.iris, 15)

        np.testing.assert_array_equal(load_idx, orig_idx)
        np.testing.assert_array_almost_equal(load_dist, orig_dist)

    def test_pickle_round_trips_repeatedly(self):
        # An unpickled index must itself be picklable, giving the same index
        knn_index = nearest_neighbors.Annoy(self.iris, k=30)
        knn_index.build()

        once = pickle.loads(pickle.dumps(knn_index))
        twice = pickle.loads(pickle.dumps(once))

        self.assertEqual(once.index.serialize(), knn_index.index.serialize())
        self.assertEqual(twice.index.serialize(), knn_index.index.serialize())
        np.testing.assert_array_equal(
            twice.query(self.iris, 15)[0], knn_index.query(self.iris, 15)[0]
        )

    def test_serialize_matches_index_file(self):
        # Pickles store the bytes `AnnoyIndex.save` writes, so pickles made by
        # versions that went through a file still load, and vice versa
        knn_index = nearest_neighbors.Annoy(self.iris, k=30)
        knn_index.build()
        serialized = knn_index.index.serialize()

        with tempfile.TemporaryDirectory() as dirname:
            fname = path.join(dirname, "index.ann")
            knn_index.index.save(fname)
            with open(fname, "rb") as f:
                saved = f.read()
            # `save` leaves the index memory-mapped onto the file, which keeps
            # Windows from deleting it, so let go of the file before cleanup
            knn_index.index.unload()

        self.assertEqual(serialized, saved)

    def test_loads_pickles_from_file_based_versions(self):
        knn_index = nearest_neighbors.Annoy(self.iris, k=30)
        knn_index.build()
        state = dict(knn_index.__dict__)
        state["b64_index"] = base64.b64encode(knn_index.index.serialize())
        del state["index"]

        loaded_obj = nearest_neighbors.Annoy.__new__(nearest_neighbors.Annoy)
        loaded_obj.__setstate__(state)

        np.testing.assert_array_equal(
            loaded_obj.query(self.iris, 15)[0], knn_index.query(self.iris, 15)[0]
        )

    def test_deserialize_rejects_bad_bytes(self):
        from openTSNE.dependencies.annoy import AnnoyIndex

        index = AnnoyIndex(4, "euclidean")
        with self.assertRaises(IOError):
            index.deserialize(b"")
        with self.assertRaises(IOError):
            index.deserialize(b"\x00" * 7)
        with self.assertRaises(IOError):
            AnnoyIndex(4, "euclidean").serialize()

    def test_returns_cosine_distances(self):
        knn_index = nearest_neighbors.Annoy(self.x1, 15, "cosine")
        indices, distances = knn_index.build()
        query_indices, query_distances = knn_index.query(self.x2, 15)

        for x, idx, dist in [
            (self.x1, indices, distances),
            (self.x2, query_indices, query_distances),
        ]:
            true_distances = np.vstack(
                [cdist(xi[None, :], self.x1[i], "cosine") for xi, i in zip(x, idx)]
            )
            np.testing.assert_allclose(dist, true_distances, rtol=1e-4, atol=1e-6)

    def test_returns_one_minus_inner_product_for_dot(self):
        # Normalized data, for which one minus the inner product is a distance
        x_train = self.x1 / np.linalg.norm(self.x1, axis=1, keepdims=True)
        x_test = self.x2 / np.linalg.norm(self.x2, axis=1, keepdims=True)

        knn_index = nearest_neighbors.Annoy(x_train, 15, "dot")
        indices, distances = knn_index.build()
        query_indices, query_distances = knn_index.query(x_test, 15)

        for x, idx, dist in [
            (x_train, indices, distances),
            (x_test, query_indices, query_distances),
        ]:
            true_distances = np.vstack([1 - x_train[i] @ xi for xi, i in zip(x, idx)])
            np.testing.assert_allclose(dist, true_distances, rtol=1e-4, atol=1e-6)
            # The most similar neighbors come first
            self.assertTrue(np.all(np.diff(dist, axis=1) >= -1e-6))

    def test_build_excludes_point_itself_with_dot(self):
        knn_index = nearest_neighbors.Annoy(self.x1, 15, "dot")
        indices, distances = knn_index.build()

        self.assertEqual(indices.shape, (self.x1.shape[0], 15))
        self.assertFalse(np.any(indices == np.arange(self.x1.shape[0])[:, None]))

    def test_knn_kwargs(self):
        with patch(
            "openTSNE.dependencies.annoy.AnnoyIndex",
            autospec=True,
        ) as mock:
            params = dict(n_trees=10)
            knn_index = nearest_neighbors.Annoy(
                self.x1, 5, knn_kwargs=params
            )
            try:
                knn_index.build()
            except ValueError as e:
                # The build fails once we try to query the index, but at that
                # point, build was already called, and we can tell if it was
                # called properly
                if "not enough values to unpack (expected 2, got 0)" not in str(e):
                    raise

            check_mock_called_with_kwargs(mock.return_value.build, params)


class TestSklearn(KNNIndexTestMixin, unittest.TestCase):
    knn_index = nearest_neighbors.Sklearn

    def test_cosine_distance(self):
        k = 15
        # Compute cosine distance nearest neighbors using ball tree
        knn_index = self.knn_index(self.x1, k, "cosine")
        indices, distances = knn_index.build()

        # Compute the exact nearest neighbors as a reference
        true_distances = squareform(pdist(self.x1, metric="cosine"))
        true_indices_ = np.argsort(true_distances, axis=1)[:, 1:k + 1]
        true_distances_ = np.vstack([d[i] for d, i in zip(true_distances, true_indices_)])

        np.testing.assert_array_equal(
            indices, true_indices_, err_msg="Nearest neighbors do not match"
        )
        np.testing.assert_allclose(
            distances, true_distances_, err_msg="Distances do not match"
        )

    def test_cosine_distance_query(self):
        k = 15
        # Compute cosine distance nearest neighbors using ball tree
        knn_index = self.knn_index(self.x1, k, "cosine")
        knn_index.build()

        indices, distances = knn_index.query(self.x2, k=k)

        # Compute the exact nearest neighbors as a reference
        true_distances = cdist(self.x2, self.x1, metric="cosine")
        true_indices_ = np.argsort(true_distances, axis=1)[:, :k]
        true_distances_ = np.vstack([d[i] for d, i in zip(true_distances, true_indices_)])

        np.testing.assert_array_equal(
            indices, true_indices_, err_msg="Nearest neighbors do not match"
        )
        np.testing.assert_allclose(
            distances, true_distances_, err_msg="Distances do not match"
        )

    def test_cosine_distance_with_sparse_and_dataframe_input(self):
        k = 15
        # Half of the entries are zero
        x1, x2 = np.maximum(self.x1 - 100, 0), np.maximum(self.x2 - 100, 0)
        containers = [sp.csr_matrix]
        if is_package_installed("pandas"):
            import pandas as pd

            containers.append(pd.DataFrame)

        for container in containers:
            with self.subTest(container=container.__name__):
                knn_index = self.knn_index(container(x1), k, "cosine")
                for query, (indices, distances) in (
                    (x1, knn_index.build()),
                    (x2, knn_index.query(container(x2), k=k)),
                ):
                    true_distances = cdist(query, x1, metric="cosine")
                    if query is x1:
                        np.fill_diagonal(true_distances, np.inf)
                    true_indices = np.argsort(true_distances, axis=1)[:, :k]
                    np.testing.assert_array_equal(indices, true_indices)
                    np.testing.assert_allclose(
                        distances,
                        np.take_along_axis(true_distances, true_indices, axis=1),
                    )

    def test_cosine_distance_rejects_rows_of_zeros(self):
        data = np.vstack([np.zeros(50), self.x1])
        with self.assertRaises(ValueError):
            self.knn_index(data, 15, "cosine").build()

    def test_uncompiled_callable_metric_same_result(self):
        k = 15

        knn_index = self.knn_index(self.x1, k, "manhattan", random_state=1)
        knn_index.build()
        true_indices_, true_distances_ = knn_index.query(self.x2, k=k)

        def manhattan(x, y):
            result = 0.0
            for i in range(x.shape[0]):
                result += np.abs(x[i] - y[i])

            return result

        knn_index = self.knn_index(self.x1, k, manhattan, random_state=1)
        knn_index.build()
        indices, distances = knn_index.query(self.x2, k=k)
        np.testing.assert_array_equal(
            indices, true_indices_, err_msg="Nearest neighbors do not match"
        )
        np.testing.assert_allclose(
            distances, true_distances_, err_msg="Distances do not match"
        )

    def test_knn_kwargs(self):
        import sklearn

        with patch(
            "sklearn.neighbors.NearestNeighbors",
            wraps=sklearn.neighbors.NearestNeighbors,
        ) as mock:
            params = dict(algorithm="kd_tree", leaf_size=10)
            knn_index = nearest_neighbors.Sklearn(
                self.x1, 5, knn_kwargs=params
            )
            knn_index.build()
            check_mock_called_with_kwargs(mock, params)


class TestRINND(KNNIndexTestMixin, unittest.TestCase):
    knn_index = nearest_neighbors.RINND

    BINARY_METRICS = {
        "hamming", "jaccard", "dice", "matching", "kulsinski", "rogerstanimoto",
        "russellrao", "sokalsneath", "sokalmichener", "yule",
    }
    PROBABILITY_METRICS = {
        "hellinger", "jensen-shannon", "jensen_shannon", "symmetric-kl",
        "symmetric_kl", "symmetric_kullback_liebler",
    }
    SCIPY_NAMES = {
        "l2": "euclidean", "manhattan": "cityblock", "taxicab": "cityblock",
        "l1": "cityblock", "linfinity": "chebyshev", "linfty": "chebyshev",
        "linf": "chebyshev", "matching": "hamming",
    }

    def _reference_distance(self, metric):
        """A function computing the distances between a point and a set of
        points, from scipy, or from pynndescent for the metrics scipy lacks."""
        name = self.SCIPY_NAMES.get(metric, metric)
        try:
            cdist(np.ones((1, 2)), np.ones((1, 2)), name)
            return lambda x, ys: cdist(x[None, :], ys, name)[0]
        except ValueError:
            pass
        if not is_package_installed("pynndescent"):
            return None
        from pynndescent.distances import named_distances

        dist = named_distances[metric]
        return lambda x, ys: np.array([dist(x, y) for y in ys])

    def test_returns_distances_of_each_metric(self):
        rs = check_random_state(0)
        data = {
            "binary": (rs.uniform(size=(150, 10)) > 0.6).astype(np.float32),
            "probability": rs.dirichlet(np.ones(10), 150).astype(np.float32),
            "positive": np.abs(rs.normal(size=(150, 10))).astype(np.float32) + 0.1,
        }
        for metric in nearest_neighbors.RINND.VALID_METRICS:
            if metric == "dot":
                continue  # One minus the inner product; tested separately
            with self.subTest(metric=metric):
                reference = self._reference_distance(metric)
                if reference is None:
                    self.skipTest(f"no reference implementation of `{metric}`")
                x = data[
                    "binary" if metric in self.BINARY_METRICS
                    else "probability" if metric in self.PROBABILITY_METRICS
                    else "positive"
                ]
                knn_index = nearest_neighbors.RINND(x, 5, metric, random_state=0)
                indices, distances = knn_index.build()

                true_distances = np.vstack(
                    [reference(xi, x[idx]) for xi, idx in zip(x, indices)]
                )
                np.testing.assert_allclose(distances, true_distances, rtol=1e-3, atol=1e-5)

    def test_returns_one_minus_inner_product_for_dot(self):
        # Normalized data, for which one minus the inner product is a distance
        x_train = self.x1 / np.linalg.norm(self.x1, axis=1, keepdims=True)
        x_test = self.x2 / np.linalg.norm(self.x2, axis=1, keepdims=True)

        knn_index = nearest_neighbors.RINND(x_train, 15, "dot", random_state=0)
        indices, distances = knn_index.build()
        query_indices, query_distances = knn_index.query(x_test, 15)

        for x, idx, dist in [
            (x_train, indices, distances),
            (x_test, query_indices, query_distances),
        ]:
            true_distances = np.vstack([1 - x_train[i] @ xi for xi, i in zip(x, idx)])
            np.testing.assert_allclose(dist, true_distances, rtol=1e-4, atol=1e-5)

    def test_finds_most_exact_neighbors(self):
        # Both graph paths: NN descent alone (k <= 15) and a search of the
        # 15-neighbor graph (k > 15)
        x = check_random_state(0).normal(size=(2000, 10))
        for k in [10, 30]:
            with self.subTest(k=k):
                indices, _ = nearest_neighbors.RINND(x, k, random_state=0).build()
                true_indices, _ = nearest_neighbors.Sklearn(x, k).build()
                recall = np.mean([
                    len(np.intersect1d(a, b)) / k
                    for a, b in zip(indices, true_indices)
                ])
                self.assertGreater(recall, 0.95)

    def test_builds_k_neighbors_directly_up_to_15(self):
        import rinnd

        with patch("rinnd.RINND", wraps=rinnd.RINND) as mock:
            nearest_neighbors.RINND(self.x1, 10, random_state=0).build()
        # rinnd does not count a point among its own neighbors
        check_mock_called_with_kwargs(mock, dict(n_neighbors=10))

    def test_searches_15_neighbor_graph_above_15(self):
        import rinnd

        with patch("rinnd.RINND", wraps=rinnd.RINND) as mock:
            knn_index = nearest_neighbors.RINND(self.x1, 30, random_state=0)
            indices, distances = knn_index.build()
        check_mock_called_with_kwargs(mock, dict(n_neighbors=14))
        self.assertEqual(indices.shape, (self.x1.shape[0], 30))

    def test_accepts_float64_and_integer_data(self):
        for x in [self.x1.astype(np.float64), np.round(self.x1).astype(np.int64)]:
            with self.subTest(dtype=x.dtype):
                knn_index = nearest_neighbors.RINND(x, 5, random_state=0)
                indices, distances = knn_index.build()
                self.assertEqual(indices.shape, (x.shape[0], 5))
                indices, distances = knn_index.query(x[:10], 5)
                self.assertEqual(indices.shape, (10, 5))

    def test_rejects_sparse_data(self):
        with self.assertRaisesRegex(TypeError, "does not support sparse"):
            nearest_neighbors.RINND(sp.csr_matrix(self.x1), 5)

    def test_query_before_build_raises(self):
        knn_index = nearest_neighbors.RINND(self.x1, 5)
        with self.assertRaisesRegex(RuntimeError, "must be built"):
            knn_index.query(self.x2, 5)

    def test_pickle_without_built_index(self):
        knn_index = nearest_neighbors.RINND(self.x1, 15, random_state=0)
        loaded = pickle.loads(pickle.dumps(knn_index))

        indices, distances = loaded.build()
        expected_indices, expected_distances = knn_index.build()
        np.testing.assert_array_equal(indices, expected_indices)
        np.testing.assert_array_equal(distances, expected_distances)

    def test_pickle_with_built_index(self):
        knn_index = nearest_neighbors.RINND(self.x1, 15, random_state=0)
        knn_index.build()
        expected_indices, expected_distances = knn_index.query(self.x2, 15)

        # The index itself is not pickled, but rebuilt on the first query
        loaded = pickle.loads(pickle.dumps(knn_index))
        self.assertIsNone(loaded.index)
        indices, distances = loaded.query(self.x2, 15)
        np.testing.assert_array_equal(indices, expected_indices)
        np.testing.assert_array_equal(distances, expected_distances)

    @unittest.skipIf(not is_package_installed("pandas"), "`pandas` is not installed")
    def test_pickle_with_built_index_on_dataframe(self):
        import pandas as pd

        knn_index = nearest_neighbors.RINND(pd.DataFrame(self.x1), 15, random_state=0)
        knn_index.build()
        expected_indices, _ = knn_index.query(self.x2, 15)

        loaded = pickle.loads(pickle.dumps(knn_index))
        indices, _ = loaded.query(self.x2, 15)
        np.testing.assert_array_equal(indices, expected_indices)

    def test_random_state_being_passed_through(self):
        import rinnd

        seeds = []
        for _ in range(2):
            with patch("rinnd.RINND", wraps=rinnd.RINND) as mock:
                nearest_neighbors.RINND(self.x1, 5, random_state=1).build()
            seeds.append(mock.call_args.kwargs["random_state"])
        self.assertIsInstance(seeds[0], int)
        self.assertEqual(seeds[0], seeds[1])

    def test_negative_n_jobs_follows_sklearn_convention(self):
        import rinnd
        from joblib import effective_n_jobs

        with patch("rinnd.RINND", wraps=rinnd.RINND) as mock:
            nearest_neighbors.RINND(self.x1, 5, n_jobs=-2).build()
        check_mock_called_with_kwargs(mock, dict(n_jobs=effective_n_jobs(-2)))

    def test_random_cluster_when_too_few_points(self):
        # With fewer points than neighbors, rinnd pads the graph with -1
        x = self.x1[:8]
        with self.assertWarnsRegex(UserWarning, "`rinnd` failed to find neighbors"):
            indices, distances = nearest_neighbors.RINND(x, 10, random_state=0).build()

        self.assertTrue(np.all((indices >= 0) & (indices < 8)))
        self.assertTrue(np.all(distances > 0))

    def test_knn_kwargs(self):
        import rinnd

        params = dict(n_trees=15, n_iters=3, max_candidates=30, leaf_size=10)
        with patch("rinnd.RINND", wraps=rinnd.RINND) as mock:
            knn_index = nearest_neighbors.RINND(
                self.x1, 5, knn_kwargs=dict(params, epsilon=0.3)
            )
            knn_index.build()
        check_mock_called_with_kwargs(mock, params)
        # `epsilon` is a search parameter, not one of the index
        self.assertNotIn("epsilon", mock.call_args.kwargs)

    def test_epsilon_from_knn_kwargs(self):
        knn_index = nearest_neighbors.RINND(
            self.x1, 30, random_state=0, knn_kwargs=dict(epsilon=0.3)
        )
        knn_index.build()
        # rinnd's index methods cannot be patched, so wrap the whole index
        knn_index.index = MagicMock(wraps=knn_index.index)
        knn_index.query(self.x2, 5)
        check_mock_called_with_kwargs(knn_index.index.query, dict(epsilon=0.3))


@unittest.skipIf(not is_package_installed("rinnd"), "`rinnd` is not installed")
class TestRINNDMissingNeighbors(unittest.TestCase):
    """Neighbors rinnd cannot find. Kept apart from `TestRINND` so that the
    random data `KNNIndexTestMixin` draws for every test stays the same for
    the other test classes."""

    def test_small_disconnected_cluster(self):
        x = two_blobs()
        knn_index = nearest_neighbors.RINND(x, 60, random_state=42, n_jobs=1)
        indices, distances = knn_index.build()
        check_neighbor_lists(self, x, x, indices, distances, exclude_self=True)

        indices, distances = knn_index.query(x[400:], 60)
        check_neighbor_lists(self, x, x[400:], indices, distances, exclude_self=False)


@unittest.skipIf(not is_package_installed("hnswlib"), "`hnswlib`is not installed")
class TestHNSW(KNNIndexTestMixin, unittest.TestCase):
    knn_index = nearest_neighbors.HNSW

    @classmethod
    def setUpClass(cls):
        global hnswlib
        import hnswlib

    def test_pickle_without_built_index(self):
        knn_index = nearest_neighbors.HNSW(self.iris, k=30)
        self.assertIsNone(knn_index.index)

        with tempfile.TemporaryDirectory() as dirname:
            with open(path.join(dirname, "index.pkl"), "wb") as f:
                pickle.dump(knn_index, f)

            with open(path.join(dirname, "index.pkl"), "rb") as f:
                loaded_obj = pickle.load(f)

        self.assertIsNone(loaded_obj.index)

    def test_pickle_without_built_index_cleans_up_fname(self):
        knn_index = nearest_neighbors.HNSW(self.iris, k=30)
        with tempfile.TemporaryDirectory() as dirname:
            with open(path.join(dirname, "index.pkl"), "wb") as f:
                pickle.dump(knn_index, f)

            with open(path.join(dirname, "index.pkl"), "rb") as f:
                loaded_obj = pickle.load(f)

        self.assertIsNone(loaded_obj.index)

    def test_pickle_with_built_index(self):
        knn_index = nearest_neighbors.HNSW(self.iris, k=30)
        knn_index.build()
        self.assertIsNotNone(knn_index.index)

        with tempfile.TemporaryDirectory() as dirname:
            with open(path.join(dirname, "index.pkl"), "wb") as f:
                pickle.dump(knn_index, f)

            with open(path.join(dirname, "index.pkl"), "rb") as f:
                loaded_obj = pickle.load(f)

        load_idx, load_dist = loaded_obj.query(self.iris, 15)
        orig_idx, orig_dist = knn_index.query(self.iris, 15)

        np.testing.assert_array_equal(load_idx, orig_idx)
        np.testing.assert_array_almost_equal(load_dist, orig_dist)

    def test_pickle_with_built_index_preserves_metric(self):
        for metric in nearest_neighbors.HNSW.VALID_METRICS:
            with self.subTest(metric=metric):
                knn_index = nearest_neighbors.HNSW(self.iris, k=30, metric=metric)
                knn_index.build()

                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    loaded_obj = pickle.loads(pickle.dumps(knn_index))
                self.assertEqual(loaded_obj.metric, metric)

                load_idx, load_dist = loaded_obj.query(self.iris, 15)
                orig_idx, orig_dist = knn_index.query(self.iris, 15)

                np.testing.assert_array_equal(load_idx, orig_idx)
                np.testing.assert_array_almost_equal(load_dist, orig_dist)

    @unittest.skipIf(not is_package_installed("pandas"), "`pandas` is not installed")
    def test_pickle_with_built_index_on_dataframe(self):
        import pandas as pd

        knn_index = nearest_neighbors.HNSW(pd.DataFrame(self.iris), k=30)
        knn_index.build()

        loaded_obj = pickle.loads(pickle.dumps(knn_index))

        load_idx, load_dist = loaded_obj.query(self.iris, 15)
        orig_idx, orig_dist = knn_index.query(self.iris, 15)

        np.testing.assert_array_equal(load_idx, orig_idx)
        np.testing.assert_array_almost_equal(load_dist, orig_dist)

    @staticmethod
    def _base64_encoded_state(knn_index):
        """The pickled state written by openTSNE<=1.0.4, which stores the index
        as a base64-encoded hnswlib index file."""
        state = dict(knn_index.__dict__)
        with tempfile.TemporaryDirectory() as dirname:
            fname = path.join(dirname, "index.bin")
            state.pop("index").save_index(fname)
            with open(fname, "rb") as f:
                state["b64_index"] = base64.b64encode(f.read())
        return state

    def _assert_loads_base64_encoded_state(self, data):
        knn_index = nearest_neighbors.HNSW(data, k=30, metric="cosine")
        knn_index.build()

        # Unpickling creates the instance without calling `__init__`
        loaded_obj = nearest_neighbors.HNSW.__new__(nearest_neighbors.HNSW)
        with self.assertWarns(FutureWarning):
            loaded_obj.__setstate__(self._base64_encoded_state(knn_index))
        self.assertIsInstance(loaded_obj.index, hnswlib.Index)
        self.assertEqual(loaded_obj.index.space, "cosine")

        load_idx, load_dist = loaded_obj.query(self.iris, 15)
        orig_idx, orig_dist = knn_index.query(self.iris, 15)

        np.testing.assert_array_equal(load_idx, orig_idx)
        np.testing.assert_array_almost_equal(load_dist, orig_dist)

    def test_unpickle_base64_encoded_index(self):
        self._assert_loads_base64_encoded_state(self.iris)

    @unittest.skipIf(not is_package_installed("pandas"), "`pandas` is not installed")
    def test_unpickle_base64_encoded_index_on_dataframe(self):
        import pandas as pd

        self._assert_loads_base64_encoded_state(pd.DataFrame(self.iris))

    def test_returns_int64_indices_and_float64_distances(self):
        for metric in nearest_neighbors.HNSW.VALID_METRICS:
            with self.subTest(metric=metric):
                knn_index = nearest_neighbors.HNSW(self.x1, 15, metric)
                build_indices, build_distances = knn_index.build()
                query_indices, query_distances = knn_index.query(self.x2, 15)

                self.assertEqual(build_indices.dtype, np.int64)
                self.assertEqual(query_indices.dtype, np.int64)
                self.assertEqual(build_distances.dtype, np.float64)
                self.assertEqual(query_distances.dtype, np.float64)

    def test_same_result_as_exact_search(self):
        # Low-dimensional data, on which HNSW finds the exact neighbors
        random_state = np.random.RandomState(0)
        x_train = random_state.normal(0, 1, (200, 5))
        x_test = random_state.normal(0, 1, (50, 5))

        k = 15
        for metric in ["euclidean", "l2", "cosine"]:
            with self.subTest(metric=metric):
                exact_index = nearest_neighbors.Sklearn(x_train, k, metric)
                true_indices, true_distances = exact_index.build()
                true_query_indices, true_query_distances = exact_index.query(x_test, k)

                knn_index = nearest_neighbors.HNSW(x_train, k, metric, random_state=0)
                indices, distances = knn_index.build()
                query_indices, query_distances = knn_index.query(x_test, k)

                np.testing.assert_array_equal(indices, true_indices)
                np.testing.assert_allclose(distances, true_distances, rtol=1e-4)
                np.testing.assert_array_equal(query_indices, true_query_indices)
                np.testing.assert_allclose(
                    query_distances, true_query_distances, rtol=1e-4
                )

    def test_build_excludes_point_itself_with_inner_product(self):
        for metric in ["ip", "dot"]:
            with self.subTest(metric=metric):
                knn_index = nearest_neighbors.HNSW(self.x1, 15, metric)
                indices, distances = knn_index.build()

                self.assertEqual(indices.shape, (self.x1.shape[0], 15))
                self.assertFalse(
                    np.any(indices == np.arange(self.x1.shape[0])[:, None])
                )

    def test_default_ef(self):
        knn_index = nearest_neighbors.HNSW(self.x1, 5, "euclidean")
        knn_index.build()
        self.assertEqual(knn_index.index.ef, 100)

        knn_index.query(self.x2, 60)
        self.assertEqual(knn_index.index.ef, 120)

        # `ef` cannot exceed the number of indexed points
        knn_index.query(self.x2, 90)
        self.assertEqual(knn_index.index.ef, self.x1.shape[0])

    def test_ef_from_knn_kwargs(self):
        knn_index = nearest_neighbors.HNSW(
            self.x1, 5, "euclidean", knn_kwargs=dict(ef=50)
        )
        knn_index.build()
        self.assertEqual(knn_index.index.ef, 50)

        knn_index.query(self.x2, 15)
        self.assertEqual(knn_index.index.ef, 50)

    def test_negative_n_jobs_follows_sklearn_convention(self):
        import joblib

        n_cores = joblib.cpu_count()
        for n_jobs, num_threads in [(-1, n_cores), (-2, max(n_cores - 1, 1))]:
            with self.subTest(n_jobs=n_jobs):
                knn_index = nearest_neighbors.HNSW(self.x1, 5, n_jobs=n_jobs)
                knn_index.build()
                knn_index.index = MagicMock(wraps=knn_index.index)
                knn_index.query(self.x2, 5)
                check_mock_called_with_kwargs(
                    knn_index.index.knn_query, dict(num_threads=num_threads)
                )

    def test_warns_if_random_state_with_multiple_threads(self):
        knn_index = nearest_neighbors.HNSW(self.x1, 5, n_jobs=2, random_state=1)
        with self.assertWarnsRegex(UserWarning, "not deterministic"):
            knn_index.build()

    def test_no_warning_if_random_state_with_single_thread(self):
        for n_jobs, random_state in [(1, 1), (2, None)]:
            with self.subTest(n_jobs=n_jobs, random_state=random_state):
                knn_index = nearest_neighbors.HNSW(
                    self.x1, 5, n_jobs=n_jobs, random_state=random_state
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    knn_index.build()

    def test_knn_kwargs(self):
        with patch(
            "hnswlib.Index",
            autospec=True,
        ) as mock:
            mock.init_index = MagicMock(wraps=mock.init_index)

            params = dict(ef_construction=100, M=32)
            knn_index = nearest_neighbors.HNSW(
                self.x1, 5, knn_kwargs=params
            )
            try:
                knn_index.build()
            except TypeError:
                pass

            check_mock_called_with_kwargs(mock.return_value.init_index, params)


@unittest.skipIf(not is_package_installed("pynndescent"), "`pynndescent`is not installed")
class TestNNDescent(KNNIndexTestMixin, unittest.TestCase):
    knn_index = nearest_neighbors.NNDescent

    @classmethod
    def setUpClass(cls):
        global pynndescent, njit, CPUDispatcher

        import pynndescent
        from numba import njit
        from numba.core.registry import CPUDispatcher

    def test_random_state_being_passed_through(self):
        random_state = 1
        with patch("pynndescent.NNDescent", wraps=pynndescent.NNDescent) as nndescent:
            knn_index = nearest_neighbors.NNDescent(
                self.x1, 30, "euclidean", random_state=random_state
            )
            knn_index.build()

            nndescent.assert_called_once()
            check_mock_called_with_kwargs(nndescent, {"random_state": random_state})

    def test_check_metric_warns_only_when_metrics_are_removed(self):
        import pynndescent

        knn_index = nearest_neighbors.NNDescent(self.x1, 30, "euclidean")
        named = dict.fromkeys(knn_index.VALID_METRICS)

        # A newer pynndescent with extra metrics: nothing to warn about
        with patch.object(
            pynndescent.distances, "named_distances", {**named, "new_metric": None}
        ), warnings.catch_warnings():
            warnings.simplefilter("error")
            knn_index.check_metric("euclidean")

        # A metric openTSNE accepts is gone from pynndescent
        del named["yule"]
        with patch.object(pynndescent.distances, "named_distances", named):
            with self.assertWarnsRegex(UserWarning, "recently changed"):
                knn_index.check_metric("euclidean")

    def test_uncompiled_callable_is_compiled(self):
        knn_index = nearest_neighbors.NNDescent(self.x1, 30, "manhattan")

        def manhattan(x, y):
            result = 0.0
            for i in range(x.shape[0]):
                result += np.abs(x[i] - y[i])

            return result

        compiled_metric = knn_index.check_metric(manhattan)
        self.assertTrue(isinstance(compiled_metric, CPUDispatcher))

    def test_uncompiled_callable_metric_same_result(self):
        k = 15

        knn_index = self.knn_index(self.x1, k, "manhattan", random_state=1)
        knn_index.build()
        true_indices_, true_distances_ = knn_index.query(self.x2, k=k)

        def manhattan(x, y):
            result = 0.0
            for i in range(x.shape[0]):
                result += np.abs(x[i] - y[i])

            return result

        knn_index = self.knn_index(self.x1, k, manhattan, random_state=1)
        knn_index.build()
        indices, distances = knn_index.query(self.x2, k=k)
        np.testing.assert_array_equal(
            indices, true_indices_, err_msg="Nearest neighbors do not match"
        )
        np.testing.assert_allclose(
            distances, true_distances_, err_msg="Distances do not match"
        )

    def test_numba_compiled_callable_metric_same_result(self):
        k = 15

        knn_index = self.knn_index(self.x1, k, "manhattan", random_state=1)
        knn_index.build()
        true_indices_, true_distances_ = knn_index.query(self.x2, k=k)

        @njit(fastmath=True)
        def manhattan(x, y):
            result = 0.0
            for i in range(x.shape[0]):
                result += np.abs(x[i] - y[i])

            return result

        knn_index = self.knn_index(self.x1, k, manhattan, random_state=1)
        knn_index.build()
        indices, distances = knn_index.query(self.x2, k=k)
        np.testing.assert_array_equal(
            indices, true_indices_, err_msg="Nearest neighbors do not match"
        )
        np.testing.assert_allclose(
            distances, true_distances_, err_msg="Distances do not match"
        )

    def test_building_with_lt15_builds_proper_graph(self):
        with patch("pynndescent.NNDescent", wraps=pynndescent.NNDescent) as nndescent:
            knn_index = nearest_neighbors.NNDescent(self.x1, 10, "euclidean")
            indices, distances = knn_index.build()

            self.assertEqual(indices.shape, (self.x1.shape[0], 10))
            self.assertEqual(distances.shape, (self.x1.shape[0], 10))
            self.assertFalse(np.all(indices[:, 0] == np.arange(self.x1.shape[0])))

        # Should be called with 11 because nearest neighbor in pynndescent is itself
        check_mock_called_with_kwargs(nndescent, dict(n_neighbors=11))

    def test_runs_with_correct_njobs_if_dense_input(self):
        with patch("pynndescent.NNDescent", wraps=pynndescent.NNDescent) as nndescent:
            knn_index = nearest_neighbors.NNDescent(self.x1, 5, "euclidean", n_jobs=2)
            knn_index.build()
            check_mock_called_with_kwargs(nndescent, dict(n_jobs=2))

    def test_runs_with_correct_njobs_if_sparse_input(self):
        with patch("pynndescent.NNDescent", wraps=pynndescent.NNDescent) as nndescent:
            x_sparse = sp.csr_matrix(self.x1)
            knn_index = nearest_neighbors.NNDescent(x_sparse, 5, "euclidean", n_jobs=2)
            knn_index.build()
            check_mock_called_with_kwargs(nndescent, dict(n_jobs=2))

    def test_random_cluster_when_invalid_indices(self):
        class MockIndex:
            def __init__(self, data, n_neighbors, **_):
                n_samples = data.shape[0]

                rs = check_random_state(0)
                indices = rs.randint(0, n_samples, size=(n_samples, n_neighbors))
                distances = rs.exponential(5, (n_samples, n_neighbors))

                # Set some of the points to have invalid indices
                indices[:10] = -1
                distances[:10] = -1

                self.neighbor_graph = indices, distances

        with patch("pynndescent.NNDescent", wraps=MockIndex):
            knn_index = nearest_neighbors.NNDescent(self.x1, 5, "euclidean", n_jobs=2)
            indices, distances = knn_index.build()

            # Check that indices were replaced by something
            self.assertTrue(np.all(indices[:10] != -1))
            # Check that that "something" are all indices of failed points
            self.assertTrue(np.all(indices[:10] < 10))
            # And check that the distances were set to something positive
            self.assertTrue(np.all(distances[:10] > 0))

    def test_knn_kwargs(self):
        with patch("pynndescent.NNDescent", wraps=pynndescent.NNDescent) as mock:
            params = dict(n_trees=15, n_iters=3, max_candidates=30, leaf_size=10)
            knn_index = nearest_neighbors.NNDescent(
                self.x1, 5, knn_kwargs=params
            )
            knn_index.build()
            check_mock_called_with_kwargs(mock, params)


@unittest.skipIf(not is_package_installed("pynndescent"), "`pynndescent`is not installed")
class TestNNDescentMissingNeighbors(unittest.TestCase):
    """Neighbors pynndescent cannot find. Kept apart from `TestNNDescent` so
    that the random data `KNNIndexTestMixin` draws for every test stays the
    same for the other test classes."""

    @staticmethod
    def _exact(query, data, k):
        d = cdist(query, data)
        indices = np.argsort(d, axis=1, kind="stable")[:, :k]
        return indices, np.take_along_axis(d, indices, axis=1)

    def test_missing_neighbors_are_marked(self):
        exact = self._exact

        def corrupt(indices, distances):
            indices, distances = indices.copy(), distances.copy()
            # Slots pynndescent cannot fill come back as copies of one valid
            # index at distance inf, after it reorders its vertices
            indices[:5, -10:] = indices[0, 3]
            indices[5:10, -10:] = -1
            distances[:10, -10:] = np.inf
            # A neighbor listed twice
            indices[10, 15] = indices[10, 5]
            return indices, distances

        class MockIndex:
            def __init__(self, data, n_neighbors, **_):
                self.data = data
                self.neighbor_graph = exact(data, data, n_neighbors)

            def query(self, query, k):
                return corrupt(*exact(query, self.data, k))

        x = check_random_state(0).normal(size=(100, 5))
        expected_indices, expected_distances = exact(x, x, 31)
        expected_indices[:10, -10:] = -1
        expected_distances[:10, -10:] = np.inf
        expected_indices[10] = np.r_[np.delete(expected_indices[10], 15), -1]
        expected_distances[10] = np.r_[np.delete(expected_distances[10], 15), np.inf]

        with patch("pynndescent.NNDescent", wraps=MockIndex):
            knn_index = nearest_neighbors.NNDescent(x, 30)
            indices, distances = knn_index.build()
            query_indices, query_distances = knn_index.query(x, 31)

        np.testing.assert_array_equal(query_indices, expected_indices)
        np.testing.assert_allclose(query_distances, expected_distances, rtol=1e-6)
        # Build drops each point itself, its nearest neighbor
        np.testing.assert_array_equal(indices, expected_indices[:, 1:])
        np.testing.assert_allclose(distances, expected_distances[:, 1:], rtol=1e-6)

    def test_small_disconnected_cluster(self):
        x = two_blobs()
        knn_index = nearest_neighbors.NNDescent(x, 60, "euclidean", random_state=42)
        indices, distances = knn_index.build()
        check_neighbor_lists(self, x, x, indices, distances, exclude_self=True)

        indices, distances = knn_index.query(x[400:], 60)
        check_neighbor_lists(self, x, x[400:], indices, distances, exclude_self=False)


class TestAnnoyMissingNeighbors(unittest.TestCase):
    """Annoy can return fewer neighbors than requested."""

    def test_short_results_are_marked(self):
        from openTSNE.dependencies.annoy import AnnoyIndex

        class ShortAnnoyIndex:
            """Returns five neighbors fewer than requested for the first ten
            points and for every query."""

            def __init__(self, *args):
                self.index = AnnoyIndex(*args)

            def __getattr__(self, name):
                return getattr(self.index, name)

            def get_nns_by_item(self, i, n, include_distances):
                nns, dists = self.index.get_nns_by_item(
                    i, n, include_distances=include_distances
                )
                return (nns[:n - 5], dists[:n - 5]) if i < 10 else (nns, dists)

            def get_nns_by_vector(self, v, n, include_distances):
                nns, dists = self.index.get_nns_by_vector(
                    v, n, include_distances=include_distances
                )
                return nns[:n - 5], dists[:n - 5]

        x = check_random_state(0).normal(size=(200, 5))
        with patch("openTSNE.dependencies.annoy.AnnoyIndex", ShortAnnoyIndex):
            knn_index = nearest_neighbors.Annoy(x, 20, random_state=0)
            indices, distances = knn_index.build()
            query_indices, query_distances = knn_index.query(x[:30], 20)

        check_neighbor_lists(self, x, x, indices, distances, exclude_self=True)
        n_found = np.sum(indices >= 0, axis=1)
        np.testing.assert_array_equal(n_found[:10], 15)
        np.testing.assert_array_equal(n_found[10:], 20)

        check_neighbor_lists(
            self, x, x[:30], query_indices, query_distances, exclude_self=False
        )
        np.testing.assert_array_equal(np.sum(query_indices >= 0, axis=1), 15)


class TestPrecomputedNeighborsMissingNeighbors(unittest.TestCase):
    def test_missing_neighbors_are_marked(self):
        x = check_random_state(0).normal(size=(50, 5))
        d = squareform(pdist(x))
        np.fill_diagonal(d, np.inf)
        neighbors = np.argsort(d, axis=1)[:, :10]
        distances = np.take_along_axis(d, neighbors, axis=1)

        given_neighbors, given_distances = neighbors.copy(), distances.copy()
        # Missing neighbors marked by index, with a finite distance
        given_neighbors[:5, 3] = -1
        given_distances[:5, 3] = 0
        # Missing neighbors marked by distance only
        given_distances[5:10, 6] = np.nan

        knn_index = nearest_neighbors.PrecomputedNeighbors(
            given_neighbors, given_distances
        )
        indices, dists = knn_index.build()

        expected = np.ones_like(neighbors, dtype=bool)
        expected[:5, 3] = expected[5:10, 6] = False
        for i in range(50):
            n_found = np.sum(expected[i])
            np.testing.assert_array_equal(indices[i, :n_found], neighbors[i, expected[i]])
            np.testing.assert_array_equal(dists[i, :n_found], distances[i, expected[i]])
            np.testing.assert_array_equal(indices[i, n_found:], -1)
            np.testing.assert_array_equal(dists[i, n_found:], np.inf)
