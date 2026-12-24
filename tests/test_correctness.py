import os
import unittest
from functools import partial

from scipy.spatial.distance import pdist, squareform

import openTSNE
import openTSNE.affinity
import openTSNE.initialization
import numpy as np
from openTSNE.callbacks import ErrorApproximations, VerifyExaggerationError
from sklearn import datasets
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.manifold import SpectralEmbedding

TSNE = partial(openTSNE.TSNE, neighbors="exact", negative_gradient_method="bh")


class TestTSNECorrectness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tsne = TSNE(early_exaggeration_iter=20, n_iter=100)
        # Set up two modalities, if we want to viually inspect test results
        random_state = np.random.RandomState(0)
        cls.x = np.vstack(
            (random_state.normal(+1, 1, (100, 4)), random_state.normal(-1, 1, (100, 4)))
        )
        cls.x_test = random_state.normal(0, 1, (25, 4))
        cls.iris = datasets.load_iris()

    def test_basic_flow(self):
        """Verify that the basic flow does not crash."""
        embedding = self.tsne.fit(self.x)
        self.assertFalse(np.any(np.isnan(embedding)))

        partial_embedding = embedding.transform(self.x_test, n_iter=20)
        self.assertFalse(np.any(np.isnan(partial_embedding)))

    def test_advanced_flow(self):
        """Verify that the advanced flow does not crash."""
        embedding = self.tsne.prepare_initial(self.x)
        embedding = embedding.optimize(20, exaggeration=12)
        embedding = embedding.optimize(20)  # type: openTSNE.TSNEEmbedding
        self.assertFalse(np.any(np.isnan(embedding)))

        partial_embedding = embedding.prepare_partial(self.x_test)
        partial_embedding = partial_embedding.optimize(20, exaggeration=2)
        partial_embedding = partial_embedding.optimize(20)
        self.assertFalse(np.any(np.isnan(partial_embedding)))

    def test_error_exaggeration_correction(self):
        embedding = self.tsne.prepare_initial(self.x)

        # The callback raises if the KL divergence does not match the true one
        embedding.optimize(
            50,
            exaggeration=5,
            callbacks=[VerifyExaggerationError(embedding)],
            callbacks_every_iters=1,
            inplace=True,
        )

    def test_error_exaggeration_correction_with_learned_dof(self):
        for method in ["bh", "fft", "auto", "h2"]:
            with self.subTest(method=method):
                tsne = openTSNE.TSNE(
                    neighbors="exact", negative_gradient_method=method, dof="auto"
                )
                embedding = tsne.prepare_initial(self.x)
                embedding.optimize(
                    10,
                    exaggeration=5,
                    callbacks=[VerifyExaggerationError(embedding)],
                    callbacks_every_iters=1,
                    inplace=True,
                )
                self.assertNotEqual(embedding.dof_, 1)

    def test_error_approximations_use_the_iteration_dof(self):
        embedding = TSNE(dof=5, early_exaggeration_iter=0, n_iter=20).fit(self.x)
        approximations = ErrorApproximations(embedding.affinities.P)
        states = []
        embedding.optimize(
            3,
            callbacks=[approximations, states.append],
            callbacks_every_iters=1,
            inplace=True,
        )
        np.testing.assert_allclose(
            approximations.bh_errors, [s.error for s in states], rtol=1e-10
        )
        # Below 1,000 points, H2 sums over all pairs
        np.testing.assert_allclose(
            approximations.h2_errors, approximations.exact_errors, rtol=1e-10
        )
        approximations.report()

    def test_error_approximations_of_every_dimension(self):
        for d in (1, 2, 3):
            with self.subTest(d=d):
                tsne = TSNE(n_components=d, early_exaggeration_iter=0, n_iter=5,
                            initialization="random", negative_gradient_method="bh")
                embedding = tsne.fit(self.x)
                approximations = ErrorApproximations(embedding.affinities.P)
                embedding.optimize(2, callbacks=approximations, callbacks_every_iters=1,
                                   inplace=True)
                self.assertEqual(len(approximations.fft_errors), 2 if d < 3 else 0)
                self.assertEqual(len(approximations.h2_errors), 2)
                for errors in (approximations.fft_errors, approximations.h2_errors):
                    if errors:
                        np.testing.assert_allclose(errors, approximations.exact_errors, rtol=0.05)
                approximations.report()

    def test_iris(self):
        x, y = self.iris.data, self.iris.target

        # Evaluate t-SNE optimization using a KNN classifier
        knn = KNeighborsClassifier(n_neighbors=10)
        tsne = TSNE(perplexity=30, initialization="random", random_state=0)

        # Prepare a random initialization
        embedding = tsne.prepare_initial(x)

        # KNN should do poorly on a random initialization
        knn.fit(embedding, y)
        predictions = knn.predict(embedding)
        self.assertLess(accuracy_score(predictions, y), 0.5)

        # Optimize the embedding for a small number of steps so tests run fast
        embedding.optimize(250, inplace=True)

        # Similar points should be grouped together, therefore KNN should do well
        knn.fit(embedding, y)
        predictions = knn.predict(embedding)
        self.assertGreater(accuracy_score(predictions, y), 0.95)

    def test_iris_with_precomputed_distance_matrices(self):
        x, y = self.iris.data, self.iris.target

        distances = squareform(pdist(x))

        # Evaluate t-SNE optimization using a KNN classifier
        knn = KNeighborsClassifier(n_neighbors=10)
        tsne = TSNE(
            perplexity=30, initialization="random", random_state=0, metric="precomputed"
        )

        # Prepare a random initialization
        embedding = tsne.prepare_initial(distances)

        # KNN should do poorly on a random initialization
        knn.fit(embedding, y)
        predictions = knn.predict(embedding)
        self.assertLess(accuracy_score(predictions, y), 0.5)

        # Optimize the embedding for a small number of steps so tests run fast
        embedding.optimize(250, inplace=True)

        # Similar points should be grouped together, therefore KNN should do well
        knn.fit(embedding, y)
        predictions = knn.predict(embedding)
        self.assertGreater(accuracy_score(predictions, y), 0.95)

    def test_iris_bh_transform_equivalency_with_one_by_one(self):
        """Compare one by one embedding vs all at once using BH gradients."""
        x_train, x_test = train_test_split(
            self.iris.data, test_size=0.1, random_state=42
        )

        # Set up the initial embedding
        embedding = openTSNE.TSNE(
            early_exaggeration_iter=0,
            n_iter=50,
            neighbors="exact",
            negative_gradient_method="bh",
        ).fit(x_train)

        params = dict(n_iter=100, perplexity=5)
        # Build up an embedding by adding points one by one
        new_embedding_1 = np.vstack(
            [embedding.transform(np.atleast_2d(point), **params) for point in x_test]
        )
        # Add new points altogether
        new_embedding_2 = embedding.transform(x_test, **params)

        # Verify that the embedding has actually been optimized
        self.assertRaises(
            AssertionError,
            np.testing.assert_almost_equal,
            embedding.prepare_partial(x_test, perplexity=params["perplexity"]),
            new_embedding_1,
        )
        # Check that both methods produced the same embedding
        np.testing.assert_almost_equal(new_embedding_1, new_embedding_2)

    def test_iris_fft_transform_equivalency_with_one_by_one(self):
        """Compare one by one embedding vs all at once using FFT gradients.

        Note that this won't return the exact same embedding both times because
        the grid placed over the embedding will differ when placing points one
        by one vs. when placing them at once. The min/max coords will differ,
        thus changing the overall approximation. They should be quite similar
        though.

        """
        x_train, x_test = train_test_split(
            self.iris.data, test_size=0.1, random_state=42
        )

        # Set up the initial embedding
        embedding = openTSNE.TSNE(
            early_exaggeration_iter=0,
            n_iter=50,
            neighbors="exact",
            negative_gradient_method="fft",
        ).fit(x_train)

        # Changing the gradients using clipping changes how the points move
        # sufficiently so that the interpolation grid is shifted. This test is
        # more reliable when we don't do gradient clipping and reduce the
        # learning rate. We increase the number of iterations so that the points
        # have time to move around
        params = dict(perplexity=5)
        # Build up an embedding by adding points one by one
        new_embedding_1 = np.vstack(
            [embedding.transform(np.atleast_2d(point), **params) for point in x_test]
        )
        # Add new points altogether
        new_embedding_2 = embedding.transform(x_test, **params)

        # Verify that the embedding has actually been optimized
        self.assertRaises(
            AssertionError,
            np.testing.assert_almost_equal,
            embedding.prepare_partial(x_test, perplexity=params["perplexity"]),
            new_embedding_1,
        )

        # Check that both methods produced the same embedding
        np.testing.assert_almost_equal(new_embedding_1, new_embedding_2, decimal=2)

    def test_iris_bh_transform_correctness(self):
        x_train, x_test, y_train, y_test = train_test_split(
            self.iris.data, self.iris.target, test_size=0.33, random_state=42
        )

        # Set up the initial embedding
        embedding = openTSNE.TSNE(
            neighbors="exact",
            negative_gradient_method="bh",
            early_exaggeration_iter=0,
            n_iter=50,
            random_state=0,
        ).fit(x_train)

        # Evaluate t-SNE optimization using a KNN classifier
        knn = KNeighborsClassifier(n_neighbors=10)
        knn.fit(embedding, y_train)

        new_embedding = embedding.transform(x_test, n_iter=100)
        predictions = knn.predict(new_embedding)
        self.assertGreater(accuracy_score(predictions, y_test), 0.95)

    def test_iris_fft_transform_correctness(self):
        x_train, x_test, y_train, y_test = train_test_split(
            self.iris.data, self.iris.target, test_size=0.33, random_state=42
        )

        # Set up the initial embedding
        embedding = openTSNE.TSNE(
            neighbors="exact",
            negative_gradient_method="fft",
            early_exaggeration_iter=0,
            n_iter=50,
            random_state=0,
        ).fit(x_train)

        # Evaluate t-SNE optimization using a KNN classifier
        knn = KNeighborsClassifier(n_neighbors=10)
        knn.fit(embedding, y_train)

        new_embedding = embedding.transform(x_test, n_iter=100)
        predictions = knn.predict(new_embedding)
        self.assertGreater(accuracy_score(predictions, y_test), 0.95)

    def test_bh_transform_with_point_subsets_using_perplexity_nn(self):
        x_train, x_test = train_test_split(
            self.iris.data, test_size=0.33, random_state=42
        )

        # Set up the initial embedding
        init = openTSNE.initialization.pca(x_train)
        affinity = openTSNE.affinity.PerplexityBasedNN(x_train, method="exact")
        embedding = openTSNE.TSNEEmbedding(
            init, affinity, negative_gradient_method="bh", random_state=42
        )
        embedding.optimize(n_iter=50, inplace=True)

        # The test set contains 50 samples, so let's verify on half of those
        transform_params = dict(n_iter=0, early_exaggeration_iter=0)
        new_embedding_1 = embedding.transform(x_test, **transform_params)[:25]
        new_embedding_2 = embedding.transform(x_test[:25], **transform_params)

        np.testing.assert_equal(new_embedding_1, new_embedding_2)

    def test_fft_transform_with_point_subsets_using_perplexity_nn(self):
        x_train, x_test = train_test_split(
            self.iris.data, test_size=0.33, random_state=42
        )

        # Set up the initial embedding
        init = openTSNE.initialization.pca(x_train)
        affinity = openTSNE.affinity.PerplexityBasedNN(x_train, method="exact")
        embedding = openTSNE.TSNEEmbedding(
            init, affinity, negative_gradient_method="fft", random_state=42
        )
        embedding.optimize(n_iter=100, inplace=True)

        # The test set contains 50 samples, so let's verify on half of those
        transform_params = dict(n_iter=0, early_exaggeration_iter=0)
        new_embedding_1 = embedding.transform(x_test, **transform_params)[:25]
        new_embedding_2 = embedding.transform(x_test[:25], **transform_params)

        np.testing.assert_equal(new_embedding_1, new_embedding_2)

    def test_bh_with_n_components_gt_3(self):
        rs = np.random.RandomState(0)
        tsne = openTSNE.TSNE(
            n_components=4,
            negative_gradient_method="bh",
            neighbors="exact",
        )
        x = rs.rand(100, 100)
        with self.assertWarns(FutureWarning):
        # with self.assertRaises(RuntimeError):
            tsne.fit(x)

    def test_fft_with_n_components_gt_2(self):
        rs = np.random.RandomState(0)
        tsne = openTSNE.TSNE(
            n_components=3,
            negative_gradient_method="fft",
            neighbors="exact",
        )
        x = rs.rand(100, 100)
        with self.assertRaises(RuntimeError):
            tsne.fit(x)


class TestPartialEmbeddingError(unittest.TestCase):
    def test_error_is_the_sum_of_the_errors_of_the_new_points(self):
        random_state = np.random.RandomState(0)
        reference = TSNE(early_exaggeration_iter=50, n_iter=50).fit(
            random_state.randn(100, 4)
        )
        new, init = random_state.randn(10, 4), random_state.randn(10, 2)

        def errors(points, method):
            partial = reference.prepare_partial(
                new[points], initialization=init[points], perplexity=5
            )
            callback_errors = []
            result = partial.optimize(
                1,
                learning_rate=0.1,
                exaggeration=1.5,
                negative_gradient_method=method,
                callbacks=lambda state: callback_errors.append(state.error),
                callbacks_every_iters=1,
            )
            return callback_errors + [result.kl_divergence_]

        for method in ("bh", "fft", "h2"):
            with self.subTest(method=method):
                one_by_one = [errors([i], method) for i in range(len(new))]
                np.testing.assert_allclose(
                    errors(slice(None), method), np.sum(one_by_one, axis=0)
                )


class TestTSNECorrectnessUsingNonStandardDof(TestTSNECorrectness):
    @classmethod
    def setUpClass(cls):
        cls.tsne = TSNE(early_exaggeration_iter=20, n_iter=100, dof=0.8)
        # Set up two modalities, if we want to viually inspect test results
        random_state = np.random.RandomState(0)
        cls.x = np.vstack(
            (random_state.normal(+1, 1, (100, 4)), random_state.normal(-1, 1, (100, 4)))
        )
        cls.x_test = random_state.normal(0, 1, (25, 4))
        cls.iris = datasets.load_iris()


class TestTSNECorrectnessUsingPrecomputedDistanceMatrix(unittest.TestCase):
    def test_iris(self):
        rng = np.random.RandomState(0)

        x = datasets.load_iris().data
        x += rng.normal(0, 1e-3, x.shape)  # iris contains duplicate rows

        # We don't run for any iterations, because even though the distances are
        # the *same*, they are only the same up to float64 machine precision,
        # which is 1e-16. If we optimize this, the numeric errors will
        # eventually build up and result in slightly different embeddings
        # (visually indistinguishable).
        # See https://github.com/pavlin-policar/openTSNE/issues/247 to see this
        # problem in action. However, we can also check for correctness if the P
        # matrix is the same (up to machine precision), since this will lead to
        # the same embedding.
        distances = squareform(pdist(x))
        params = dict(
            early_exaggeration_iter=0,
            n_iter=0,
            initialization="random",
            random_state=0,
        )
        embedding1 = TSNE(metric="precomputed", **params).fit(distances)
        embedding2 = TSNE(metric="euclidean", **params).fit(x)

        np.testing.assert_almost_equal(
            embedding1.affinities.P.toarray(),
            embedding2.affinities.P.toarray(),
            decimal=16,
        )


class TestSpectralInitializationCorrectness(unittest.TestCase):
    def test_spectral_agreement_with_sklearn(self):
        # Generate some random data and stretch it, to give it some structure
        np.random.seed(42)
        x = np.random.randn(100, 20)
        x[:, 0] *= 5

        # Perform spectral embedding via sklearn and via openTSNE
        P = openTSNE.affinity.PerplexityBasedNN(x).P
        embedding1 = openTSNE.initialization.spectral(P, tol=0, add_jitter=False)
        embedding2 = SpectralEmbedding(affinity="precomputed").fit_transform(P)

        np.testing.assert_almost_equal(
            np.abs(np.corrcoef(embedding1[:, 0], embedding2[:, 0])[0, 1]), 1
        )
        np.testing.assert_almost_equal(
            np.abs(np.corrcoef(embedding1[:, 1], embedding2[:, 1])[0, 1]), 1
        )


class TestEarlyExaggerationCollapse(unittest.TestCase):
    """In some cases, the BH implementation was producing a collapsed embedding
    for all data points. For more information, see #233, #234."""
    def test_early_exaggeration_does_not_collapse(self):
        n_samples = [100, 150, 200]
        n_dims = [5, 10, 20]

        np.random.seed(42)
        for n in n_samples:
            for d in n_dims:
                x = np.random.randn(n, d)
                embedding = openTSNE.TSNE(random_state=42).fit(x)
                self.assertGreater(np.max(np.abs(embedding)), 1e-8)


class TestDataMatricesWithDuplicatedRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from sklearn.preprocessing import KBinsDiscretizer

        # Load up contrived example where we have a large number of duplicated
        # rows. This is similar to the Titanic data set, which is problematic.
        np.random.seed(0)
        iris = datasets.load_iris()
        x, y = iris.data, iris.target

        discretizer = KBinsDiscretizer(n_bins=2, strategy="uniform")
        x = discretizer.fit_transform(x).toarray()

        idx = np.random.choice(x.shape[0], size=1000, replace=True)
        cls.x, cls.y = x[idx], y[idx]

    def test_works_without_error(self):
        openTSNE.TSNE(
            early_exaggeration=100, negative_gradient_method="bh", random_state=0
        ).fit(self.x)


class TestFFTGradientConcurrentThreads(unittest.TestCase):
    """The FFT gradient reuses buffers between calls. Embeddings optimized at
    the same time in different threads must still each get their own result."""

    def check_concurrent_calls_match_serial(self, n_dims, f, spans):
        from concurrent.futures import ThreadPoolExecutor

        random_state = np.random.RandomState(0)
        # Different spans give different grid sizes, so the threads also
        # disagree on the size of every buffer they ask for. Computing the dof
        # gradient adds a third kernel, and with it a third buffer
        cases = [
            (random_state.normal(0, span, (2000, n_dims)), dof, compute_dof_grad)
            for span in spans
            for dof in (1, 0.7)
            for compute_dof_grad in (False, True)
        ]

        def run(case):
            embedding, dof, compute_dof_grad = case
            gradient = np.zeros_like(embedding)
            if n_dims == 1:
                sum_q, dof_grad = f(
                    embedding.ravel(), gradient.ravel(), dof=dof,
                    compute_dof_grad=compute_dof_grad,
                )
            else:
                sum_q, dof_grad = f(
                    embedding, gradient, dof=dof, compute_dof_grad=compute_dof_grad
                )
            return gradient, sum_q, dof_grad

        expected = [run(case) for case in cases]
        # A dof gradient that is always zero would make its comparison vacuous
        for (_, _, compute_dof_grad), (_, _, dof_grad) in zip(cases, expected):
            self.assertEqual(dof_grad != 0, compute_dof_grad)

        with ThreadPoolExecutor(max_workers=len(cases)) as executor:
            for _ in range(5):
                results = list(executor.map(run, cases))
                for result, exp in zip(results, expected):
                    gradient, sum_q, dof_grad = result
                    exp_gradient, exp_sum_q, exp_dof_grad = exp
                    np.testing.assert_allclose(gradient, exp_gradient, rtol=1e-10)
                    np.testing.assert_allclose(sum_q, exp_sum_q, rtol=1e-10)
                    np.testing.assert_allclose(dof_grad, exp_dof_grad, rtol=1e-10)

    def test_1d(self):
        from openTSNE import _tsne

        self.check_concurrent_calls_match_serial(
            1, _tsne.estimate_negative_gradient_fft_1d, spans=(50, 500, 5000)
        )

    def test_2d(self):
        from openTSNE import _tsne

        self.check_concurrent_calls_match_serial(
            2, _tsne.estimate_negative_gradient_fft_2d, spans=(5, 10, 20)
        )


class TestFFTGradientThreadCounts(unittest.TestCase):
    """The FFT gradient splits its transforms, and the scatter onto and gather
    from the interpolation grid, across threads. How it splits them must not
    change the result."""

    @staticmethod
    def assert_all_match_first(results):
        # FFTW gives identical results for every thread count, but scipy's
        # pocketfft may not (see `test_2d`), so this allows a few ulps relative
        # to the whole array. A race in the scatter or gather produces errors
        # of the array's own size.
        reference = results[0]
        for result in results[1:]:
            for value, expected in zip(result, reference):
                atol = 1e-10 * np.sqrt(np.mean(np.square(expected)))
                np.testing.assert_allclose(value, expected, rtol=1e-10, atol=atol)

    @staticmethod
    def clustered_embedding(random_state, n_dims):
        # Dense clusters pile thousands of points into a few boxes and leave
        # most columns of boxes empty, next to a sparse uniform background
        centers = random_state.uniform(-30, 30, (6, n_dims))
        clusters = [random_state.normal(c, 0.3, (3000, n_dims)) for c in centers]
        background = random_state.uniform(-30, 30, (2000, n_dims))
        return np.ascontiguousarray(np.concatenate(clusters + [background]))

    def test_1d(self):
        from openTSNE import _tsne

        random_state = np.random.RandomState(0)
        embedding = self.clustered_embedding(random_state, 1).ravel()
        for dof in (1, 0.7):
            for n_interpolation_points in (3, 5):
                results = []
                for num_threads in (1, 2, 3, 8):
                    gradient = np.zeros_like(embedding)
                    sum_q, dof_grad = _tsne.estimate_negative_gradient_fft_1d(
                        embedding, gradient,
                        n_interpolation_points=n_interpolation_points,
                        dof=dof, num_threads=num_threads, compute_dof_grad=True,
                    )
                    results.append((gradient, sum_q, dof_grad))
                self.assert_all_match_first(results)

    def test_2d_clustered(self):
        from openTSNE import _tsne

        random_state = np.random.RandomState(0)
        embedding = self.clustered_embedding(random_state, 2)
        for dof in (1, 0.7):
            for n_interpolation_points in (3, 5):
                results = []
                for num_threads in (1, 2, 3, 8):
                    gradient = np.zeros_like(embedding)
                    sum_q, dof_grad = _tsne.estimate_negative_gradient_fft_2d(
                        embedding, gradient,
                        n_interpolation_points=n_interpolation_points,
                        dof=dof, num_threads=num_threads, compute_dof_grad=True,
                    )
                    results.append((gradient, sum_q, dof_grad))
                self.assert_all_match_first(results)

    def test_2d_kernels(self):
        """The kernels at the interpolation nodes are split across threads by
        node row. Every kernel kind is evaluated -- the squared kernel alone
        at dof 1, the plain one too otherwise, and the dof-gradient one -- on a
        grid of 5 * 81 nodes a side, which splits into uneven blocks of rows."""
        from openTSNE import _tsne

        random_state = np.random.RandomState(0)
        embedding = random_state.uniform(0, 81.9, (1500, 2))
        for dof in (1, 0.7, 2.3):
            for compute_dof_grad in (False, True):
                results = []
                for num_threads in (1, 4):
                    gradient = np.zeros_like(embedding)
                    sum_q, dof_grad = _tsne.estimate_negative_gradient_fft_2d(
                        embedding, gradient, n_interpolation_points=5,
                        dof=dof, num_threads=num_threads,
                        compute_dof_grad=compute_dof_grad,
                    )
                    results.append((gradient, sum_q, dof_grad))
                self.assertEqual(results[0][2] != 0, compute_dof_grad)
                self.assert_all_match_first(results)

    def test_interpolation_grid_1d(self):
        from openTSNE import _tsne

        random_state = np.random.RandomState(0)
        reference = self.clustered_embedding(random_state, 1).ravel()
        reference -= (reference.max() + reference.min()) / 2
        new = np.ascontiguousarray(reference[::20] * 1.1)
        for dof in (1, 0.7):
            results = []
            for num_threads in (1, 2, 3, 8):
                y_tilde_values, box_lower_bounds = (
                    _tsne.prepare_negative_gradient_fft_interpolation_grid_1d(
                        reference, dof=dof, padding=0.25, num_threads=num_threads,
                    )
                )
                gradient = np.zeros_like(new)
                sum_q = _tsne.estimate_negative_gradient_fft_1d_with_grid(
                    new, gradient, y_tilde_values, box_lower_bounds, 3, dof,
                    num_threads=num_threads,
                )
                results.append((y_tilde_values, gradient, sum_q))
            self.assert_all_match_first(results)

    def test_interpolation_grid_2d(self):
        from openTSNE import _tsne

        random_state = np.random.RandomState(0)
        reference = self.clustered_embedding(random_state, 2)
        reference -= (reference.max(axis=0) + reference.min(axis=0)) / 2
        new = np.ascontiguousarray(reference[::20] * 1.1)
        for dof in (1, 0.7):
            results = []
            for num_threads in (1, 2, 3, 8):
                y_tilde_values, box_x_lower_bounds, box_y_lower_bounds = (
                    _tsne.prepare_negative_gradient_fft_interpolation_grid_2d(
                        reference, dof=dof, padding=0.25, num_threads=num_threads,
                    )
                )
                gradient = np.zeros_like(new)
                sum_q = _tsne.estimate_negative_gradient_fft_2d_with_grid(
                    new, gradient, y_tilde_values, box_x_lower_bounds,
                    box_y_lower_bounds, 3, dof, num_threads=num_threads,
                )
                results.append((y_tilde_values, gradient, sum_q))
            self.assert_all_match_first(results)

    def test_interpolation_grid_rejects_wrong_number_of_potentials(self):
        from openTSNE import _tsne

        embedding = np.random.RandomState(0).uniform(-5, 5, (100, 2))
        y_tilde_values, box_x_lower_bounds, box_y_lower_bounds = (
            _tsne.prepare_negative_gradient_fft_interpolation_grid_2d(embedding)
        )
        with self.assertRaises(ValueError):
            _tsne.estimate_negative_gradient_fft_2d_with_grid(
                embedding, np.zeros_like(embedding),
                np.ascontiguousarray(y_tilde_values[:, :3]),
                box_x_lower_bounds, box_y_lower_bounds, 3, 1,
            )

        y_tilde_values, box_lower_bounds = (
            _tsne.prepare_negative_gradient_fft_interpolation_grid_1d(
                np.ascontiguousarray(embedding[:, 0])
            )
        )
        with self.assertRaises(ValueError):
            _tsne.estimate_negative_gradient_fft_1d_with_grid(
                np.ascontiguousarray(embedding[:, 0]), np.zeros(100),
                np.ascontiguousarray(y_tilde_values[:, :2]),
                box_lower_bounds, 3, 1,
            )

    def test_2d(self):
        from openTSNE import _tsne

        random_state = np.random.RandomState(0)
        # Extents of 30, 200 and 400 give grids of 180, 1200 and 2400 points a
        # side: too small to split, and large enough to split across every
        # thread count below, into chunks that do not divide evenly
        for extent in (30, 200, 400):
            embedding = random_state.uniform(0, extent, (2000, 2))
            for dof in (1, 0.7):
                results = []
                for num_threads in (1, 2, 3, 8):
                    gradient = np.zeros_like(embedding)
                    sum_q, dof_grad = _tsne.estimate_negative_gradient_fft_2d(
                        embedding, gradient, dof=dof, num_threads=num_threads,
                        compute_dof_grad=True,
                    )
                    results.append((gradient, sum_q, dof_grad))

                # FFTW gives identical results for every thread count. scipy's
                # pocketfft does not: it hands each worker a block of lines,
                # and the lines at the block boundaries come out a few ulps
                # different (deterministically for a given thread count, at
                # least on arm64). That error is relative to the transform,
                # which scales with the whole gradient, so small elements can
                # differ far beyond `rtol`. Errors from splitting the work
                # wrongly are of the gradient's own size.
                reference = results[0][0]
                atol = 1e-10 * np.sqrt(np.mean(reference ** 2))
                for gradient, sum_q, dof_grad in results[1:]:
                    np.testing.assert_allclose(gradient, reference, rtol=1e-10, atol=atol)
                    np.testing.assert_allclose(sum_q, results[0][1], rtol=1e-10)
                    np.testing.assert_allclose(dof_grad, results[0][2], rtol=1e-10)


class TestFFTGradientReusesThreads(unittest.TestCase):
    @unittest.skipUnless(os.path.isdir("/proc/self/task"), "Lists threads in /proc")
    def test_2d(self):
        """libgomp ends threads when a parallel region asks for fewer than the
        one before it, and starts new ones for the next larger region. That
        took longer than the transforms themselves on small grids, so a
        gradient must run on the same threads as the one before it."""
        from openTSNE import _tsne

        # Grids of 300 and 720 points a side, both too small to split for all
        # eight threads
        for extent in (45, 120):
            embedding = np.random.RandomState(0).uniform(0, extent, (1000, 2))
            threads = []
            for _ in range(3):
                _tsne.estimate_negative_gradient_fft_2d(
                    embedding, np.zeros_like(embedding), num_threads=8,
                )
                threads.append(set(os.listdir("/proc/self/task")))
            self.assertEqual(threads[0], threads[1])
            self.assertEqual(threads[1], threads[2])


class TestFFTGradientPointOrder(unittest.TestCase):
    """The grid spans the embedding whichever order the points come in."""

    def test_1d(self):
        from openTSNE import _tsne

        ascending = np.sort(np.random.RandomState(0).normal(0, 10, 300))
        center = (ascending[0] + ascending[-1]) / 2
        half_width = 1.25 * (ascending[-1] - ascending[0]) / 2
        diff = ascending[:, None] - ascending[None]
        q = 1 / (1 + diff ** 2)
        force = -np.sum(q ** 2 * diff, axis=1)
        orders = {
            "ascending": np.arange(300),
            "descending": np.arange(300)[::-1],
            "largest first": np.roll(np.arange(300), 1),
        }
        for name, order in orders.items():
            with self.subTest(name, kind="fit"):
                gradient = np.zeros(300)
                _tsne.estimate_negative_gradient_fft_1d(
                    ascending[order], gradient, ints_in_interval=0.2
                )
                expected = (force / (q.sum() - 300))[order]
                error = np.linalg.norm(gradient - expected)
                self.assertLess(error, 1e-2 * np.linalg.norm(expected))

            with self.subTest(name, kind="grid"):
                _, bounds = _tsne.prepare_negative_gradient_fft_interpolation_grid_1d(
                    ascending[order], padding=0.25
                )
                self.assertAlmostEqual(bounds[0], center - half_width)
                self.assertAlmostEqual(
                    2 * bounds[-1] - bounds[-2], center + half_width
                )

    def test_2d(self):
        from openTSNE import _tsne

        # Read point by point, x before y, the coordinates of the last case
        # only ever decrease
        random = np.random.RandomState(0).normal(0, 10, (300, 2))
        random[0] = [60, 0]
        line = np.linspace(-20, 20, 300)
        line = np.column_stack([line, line - 0.01])
        cases = {
            "largest last": random[::-1],
            "largest first": random,
            "ascending": line,
            "descending": line[::-1],
        }
        for name, embedding in cases.items():
            with self.subTest(name):
                embedding = np.ascontiguousarray(embedding)
                diff = embedding[:, None] - embedding[None]
                q = 1 / (1 + np.sum(diff ** 2, axis=2))
                force = -np.sum((q ** 2)[:, :, None] * diff, axis=1)
                expected = force / (q.sum() - 300)

                gradient = np.zeros((300, 2))
                _tsne.estimate_negative_gradient_fft_2d(
                    embedding, gradient, ints_in_interval=0.25
                )
                error = np.linalg.norm(gradient - expected, axis=1).max()
                self.assertLess(
                    error, 1e-2 * np.linalg.norm(expected, axis=1).max()
                )


class TestInterpolationGridGeometry(unittest.TestCase):
    def test_2d_grid_is_square_and_surrounds_the_embedding(self):
        """The FFT needs equally spaced nodes, and the 2-D grid uses the same
        spacing and number of boxes on both axes, also for embeddings that are
        off-center and longer along one axis."""
        from openTSNE import _tsne

        rs = np.random.RandomState(0)
        for scale, shift in [((5, 5), (0, 0)), ((20, 2), (40, -25)), ((2, 20), (-300, 7))]:
            with self.subTest(scale=scale, shift=shift):
                embedding = rs.normal(0, 1, (300, 2)) * scale + shift
                _, x_bounds, y_bounds = (
                    _tsne.prepare_negative_gradient_fft_interpolation_grid_2d(
                        embedding, padding=0.25
                    )
                )
                n_boxes = int(np.sqrt(len(x_bounds)))
                self.assertEqual(n_boxes ** 2, len(x_bounds))
                self.assertEqual(n_boxes ** 2, len(y_bounds))
                # x varies along the columns and y along the rows
                x_edges = x_bounds.reshape(n_boxes, n_boxes)[0]
                y_edges = y_bounds.reshape(n_boxes, n_boxes)[:, 0]
                np.testing.assert_array_equal(x_bounds, np.tile(x_edges, n_boxes))
                np.testing.assert_array_equal(y_bounds, np.repeat(y_edges, n_boxes))

                center = (embedding.max(axis=0) + embedding.min(axis=0)) / 2
                side = 1.25 * np.ptp(embedding, axis=0).max()
                box_width = side / n_boxes
                np.testing.assert_allclose(np.diff(x_edges), box_width)
                np.testing.assert_allclose(np.diff(y_edges), box_width)
                np.testing.assert_allclose(
                    [x_edges[0], y_edges[0]], center - side / 2
                )


class TestFFTGradientOutsideOfGrid(unittest.TestCase):
    """New points may start out beyond any side of the interpolation grid. By
    symmetry, points on opposite sides are pushed in opposite directions."""

    def test_1d(self):
        from openTSNE import _tsne

        reference = np.random.RandomState(0).normal(0, 5, 200)
        reference = np.concatenate([reference, -reference])
        new = np.array([1.5, -1.5]) * reference.max()
        grid = _tsne.prepare_negative_gradient_fft_interpolation_grid_1d(
            reference, padding=0.25
        )
        gradient = np.zeros(2)
        _tsne.estimate_negative_gradient_fft_1d_with_grid(new, gradient, *grid, 3, 1)
        self.assertNotEqual(gradient[0], 0)
        np.testing.assert_allclose(gradient[1], -gradient[0], rtol=1e-6)

    def test_2d(self):
        from openTSNE import _tsne

        reference = np.random.RandomState(0).normal(0, 5, (200, 2))
        reference = np.concatenate([reference, -reference])
        grid = _tsne.prepare_negative_gradient_fft_interpolation_grid_2d(
            reference, padding=0.25
        )
        # A coordinate of 0 would lie on the edge between two boxes, where the
        # interpolation is not symmetric
        for direction in ([1, 0.01], [0.01, 1], [1, 1]):
            with self.subTest(direction=direction):
                new = np.array([direction, np.negative(direction)], dtype=float)
                new *= 1.5 * reference.max()
                gradient = np.zeros((2, 2))
                _tsne.estimate_negative_gradient_fft_2d_with_grid(
                    new, gradient, *grid, 3, 1
                )
                self.assertTrue(np.any(gradient[0] != 0))
                np.testing.assert_allclose(
                    gradient[1], -gradient[0], rtol=1e-6, atol=1e-10
                )


class TestFFTGradientMaxNumIntervals(unittest.TestCase):
    """The FFT gradient uses grid cells ``ints_in_interval`` wide, but at most
    ``max_num_intervals`` of them per dimension. Past that the cells widen and
    the interpolation, and with it the gradient, loses accuracy."""

    @staticmethod
    def clustered_embedding(random_state, n_dims, span, n_samples=2000):
        # Tight clusters with the two outermost fixed at the ends, so the
        # embedding spans `span` in every dimension
        centers = random_state.uniform(-span / 2, span / 2, (8, n_dims))
        centers[0], centers[1] = -span / 2, span / 2
        clusters = [random_state.normal(c, 3, (n_samples // 8, n_dims)) for c in centers]
        return np.ascontiguousarray(np.concatenate(clusters))

    @staticmethod
    def fft_gradient(embedding, **kwargs):
        from openTSNE import _tsne

        if embedding.shape[1] == 1:
            f = _tsne.estimate_negative_gradient_fft_1d
            embedding = embedding.ravel()
        else:
            f = _tsne.estimate_negative_gradient_fft_2d
        gradient = np.zeros_like(embedding)
        sum_q, _ = f(embedding, gradient, **kwargs)
        return gradient.reshape(-1, 1) if gradient.ndim == 1 else gradient, sum_q

    def test_no_limit_matches_default_on_small_grids(self):
        random_state = np.random.RandomState(0)
        for n_dims in (1, 2):
            embedding = self.clustered_embedding(random_state, n_dims, span=300)
            expected = self.fft_gradient(embedding)
            for max_num_intervals in (None, 1000, 5000):
                gradient, sum_q = self.fft_gradient(
                    embedding, max_num_intervals=max_num_intervals
                )
                np.testing.assert_array_equal(gradient, expected[0])
                self.assertEqual(sum_q, expected[1])

    def test_default_limit(self):
        # 3000 wide, so without a limit it takes more than the default 1000 cells
        embedding = self.clustered_embedding(np.random.RandomState(0), 1, span=3000)
        default, _ = self.fft_gradient(embedding)
        limited, _ = self.fft_gradient(embedding, max_num_intervals=1000)
        unlimited, _ = self.fft_gradient(embedding, max_num_intervals=None)
        np.testing.assert_array_equal(default, limited)
        self.assertFalse(np.allclose(default, unlimited))

    def test_limit_below_needed_number_of_intervals(self):
        # An embedding 300 wide needs 300 cells at `ints_in_interval=1`; limited
        # to 40, the grid is the same as the one `ints_in_interval=span/40.5`
        # gives without a limit
        random_state = np.random.RandomState(0)
        for n_dims in (1, 2):
            embedding = self.clustered_embedding(random_state, n_dims, span=300)
            span = np.max(embedding) - np.min(embedding)
            limited = self.fft_gradient(embedding, max_num_intervals=40)
            expected = self.fft_gradient(embedding, ints_in_interval=span / 40.5)
            np.testing.assert_allclose(limited[0], expected[0], rtol=1e-12, atol=1e-15)
            np.testing.assert_allclose(limited[1], expected[1], rtol=1e-12)
            # Coarser cells than the 300 needed change the result
            default, _ = self.fft_gradient(embedding)
            self.assertFalse(np.allclose(limited[0], default))

    def test_invalid_limit_raises(self):
        embedding = self.clustered_embedding(np.random.RandomState(0), 2, span=50)
        for n_dims in (1, 2):
            for max_num_intervals in (0, -1):
                with self.assertRaises(ValueError):
                    self.fft_gradient(
                        embedding[:, :n_dims].copy(), max_num_intervals=max_num_intervals
                    )
        with self.assertRaises(ValueError):
            openTSNE.TSNE(
                negative_gradient_method="fft", max_num_intervals=0, n_iter=10,
                early_exaggeration_iter=10, random_state=0,
            ).fit(np.random.RandomState(0).normal(size=(100, 4)))

    def test_2d_grid_too_large_for_int_raises(self):
        # 20,000 cells per dimension with 3 interpolation points each make a
        # grid of 60,000^2 points, more than a C int counts
        embedding = np.array([[-10_000.0, -10_000.0], [10_000.0, 10_000.0]])
        with self.assertRaises(ValueError):
            self.fft_gradient(embedding, max_num_intervals=None)
        # A limit keeps the same embedding on a small enough grid
        self.fft_gradient(embedding, max_num_intervals=100)

    def test_kl_divergence_approx_fft_takes_limit(self):
        import scipy.sparse as sp
        from openTSNE.kl_divergence import kl_divergence_approx_fft

        random_state = np.random.RandomState(0)
        embedding = self.clustered_embedding(random_state, 2, span=300, n_samples=200)
        P = sp.random(200, 200, density=0.05, random_state=random_state, format="csr")
        P = (P / P.sum()).tocsr()

        def kl(max_num_intervals):
            return kl_divergence_approx_fft(
                P.indices, P.indptr, P.data, embedding,
                max_num_intervals=max_num_intervals,
            )

        self.assertEqual(kl(None), kl(1000))
        self.assertNotEqual(kl(40), kl(1000))
        with self.assertRaises(ValueError):
            kl(0)

    def test_kl_divergence_approx_fft_matches_exact(self):
        import scipy.sparse as sp
        from openTSNE.kl_divergence import kl_divergence_approx_fft, kl_divergence_exact
        from openTSNE.tsne import kl_divergence_fft

        random_state = np.random.RandomState(0)
        P = sp.random(200, 200, density=0.05, random_state=random_state, format="csr")
        P.setdiag(0)
        P = (P / P.sum()).tocsr()
        params = {"n_interpolation_points": 3, "min_num_intervals": 10, "ints_in_interval": 1}

        for n_dims in (1, 2):
            embedding = random_state.normal(0, 3, (200, n_dims))
            for dof in (1, 2):
                with self.subTest(n_dims=n_dims, dof=dof):
                    approx = kl_divergence_approx_fft(
                        P.indices, P.indptr, P.data, embedding, dof=dof
                    )
                    exact = kl_divergence_exact(P.toarray(), embedding, dof)
                    # Of interpolation, which is off by up to 8e-4 here
                    self.assertLess(abs(approx / exact - 1), 2e-3)
                    objective = kl_divergence_fft(
                        embedding, P, dof, params, should_eval_error=True
                    )
                    self.assertAlmostEqual(approx, objective.error, places=12)


class TestFFTBoxCounts(unittest.TestCase):
    """The FFT gradient rounds its number of boxes per dimension up to the
    next 2^a 3^b 5^c 7^d, the lengths both FFT backends transform fastest."""

    @staticmethod
    def is_7_smooth(n):
        for f in (2, 3, 5, 7):
            while n % f == 0:
                n //= f
        return n == 1

    def test_next_smooth_size(self):
        from openTSNE._tsne import next_smooth_size

        for n in range(1, 5000):
            m = next_smooth_size(n)
            self.assertTrue(self.is_7_smooth(m), (n, m))
            self.assertGreaterEqual(m, n)
            self.assertFalse(any(self.is_7_smooth(k) for k in range(n, m)), (n, m))
        # Factors of 11 and 13 are skipped
        self.assertEqual(next_smooth_size(22), 24)
        self.assertEqual(next_smooth_size(1365), 1372)
