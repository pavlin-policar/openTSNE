"""`n_jobs` is resolved with `joblib.effective_n_jobs` wherever openTSNE hands
a number of threads to a kernel or a library, so every stage of t-SNE follows
the scikit-learn convention: ``-1`` means all processors, ``-2`` all but one,
``None`` one (unless set by `joblib.parallel_config`) and ``0`` is an error."""
import unittest
from unittest.mock import MagicMock, patch

import joblib
import numpy as np

import openTSNE
from openTSNE import _tsne, affinity, nearest_neighbors
from openTSNE.tsne import kl_divergence_bh, kl_divergence_fft
from openTSNE.utils import is_package_installed

N_CORES = joblib.cpu_count()
# Pairs of the requested `n_jobs` and the number of threads it stands for
NEGATIVE_N_JOBS = [(-1, N_CORES), (-2, max(N_CORES - 1, 1))]


def thread_counts(mock, kwarg="num_threads"):
    """The values of `kwarg` in every call of `mock`."""
    assert mock.call_count > 0, "Mock never called"
    return {call.kwargs[kwarg] for call in mock.call_args_list}


class TestTSNE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.RandomState(0)
        cls.x = rng.randn(100, 4)
        cls.x_new = rng.randn(20, 4)

    def _fit(self, n_jobs, method):
        return openTSNE.TSNE(
            perplexity=10,
            neighbors="exact",
            negative_gradient_method=method,
            early_exaggeration_iter=2,
            n_iter=2,
            n_jobs=n_jobs,
            random_state=0,
        ).fit(self.x)

    def test_negative_n_jobs_reaches_every_stage_resolved(self):
        for method in ("bh", "fft"):
            for n_jobs, n_threads in NEGATIVE_N_JOBS:
                with self.subTest(method=method, n_jobs=n_jobs), patch(
                    "sklearn.neighbors.NearestNeighbors",
                    wraps=nearest_neighbors.neighbors.NearestNeighbors,
                ) as knn, patch(
                    "openTSNE._tsne.compute_gaussian_perplexity",
                    wraps=_tsne.compute_gaussian_perplexity,
                ) as perplexity, patch(
                    "openTSNE._tsne.estimate_positive_gradient_nn",
                    wraps=_tsne.estimate_positive_gradient_nn,
                ) as positive_gradient:
                    self._fit(n_jobs, method)

                    self.assertEqual(thread_counts(knn, "n_jobs"), {n_threads})
                    self.assertEqual(thread_counts(perplexity), {n_threads})
                    self.assertEqual(thread_counts(positive_gradient), {n_threads})

    def test_negative_n_jobs_reaches_transform_resolved(self):
        for n_jobs, n_threads in NEGATIVE_N_JOBS:
            with self.subTest(n_jobs=n_jobs):
                embedding = self._fit(n_jobs, "fft")
                with patch(
                    "openTSNE._tsne.compute_gaussian_perplexity",
                    wraps=_tsne.compute_gaussian_perplexity,
                ) as perplexity, patch(
                    "openTSNE._tsne.estimate_positive_gradient_nn",
                    wraps=_tsne.estimate_positive_gradient_nn,
                ) as positive_gradient:
                    embedding.transform(
                        self.x_new, early_exaggeration_iter=2, n_iter=2
                    )

                    self.assertEqual(thread_counts(perplexity), {n_threads})
                    self.assertEqual(thread_counts(positive_gradient), {n_threads})

    def test_none_n_jobs_runs_on_one_thread(self):
        with patch(
            "openTSNE._tsne.compute_gaussian_perplexity",
            wraps=_tsne.compute_gaussian_perplexity,
        ) as perplexity, patch(
            "openTSNE._tsne.estimate_positive_gradient_nn",
            wraps=_tsne.estimate_positive_gradient_nn,
        ) as positive_gradient:
            self._fit(None, "fft")

            self.assertEqual(thread_counts(perplexity), {1})
            self.assertEqual(thread_counts(positive_gradient), {1})

    def test_zero_n_jobs_raises(self):
        with self.assertRaisesRegex(ValueError, "n_jobs == 0"):
            self._fit(0, "fft")

    def test_optimizer_passes_resolved_n_jobs_to_objective_function(self):
        embedding = self._fit(1, "fft")
        for n_jobs, n_threads in NEGATIVE_N_JOBS:
            with self.subTest(n_jobs=n_jobs):
                objective = MagicMock(wraps=kl_divergence_fft)
                embedding.optimize(
                    n_iter=2, negative_gradient_method=objective, n_jobs=n_jobs
                )
                self.assertEqual(thread_counts(objective, "n_jobs"), {n_threads})


class TestObjectiveFunctions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x = np.random.RandomState(0).randn(100, 4)
        cls.P = affinity.PerplexityBasedNN(x, perplexity=10, method="exact").P
        cls.embedding = np.random.RandomState(0).randn(x.shape[0], 2) * 1e-4

    def test_kl_divergence_resolves_negative_n_jobs(self):
        params = dict(
            bh_params={"theta": 0.5},
            fft_params={
                "n_interpolation_points": 3,
                "min_num_intervals": 10,
                "ints_in_interval": 1,
            },
        )
        for objective in (kl_divergence_bh, kl_divergence_fft):
            for n_jobs, n_threads in NEGATIVE_N_JOBS:
                with self.subTest(objective=objective.__name__, n_jobs=n_jobs), patch(
                    "openTSNE._tsne.estimate_positive_gradient_nn",
                    wraps=_tsne.estimate_positive_gradient_nn,
                ) as positive_gradient:
                    objective(
                        self.embedding.copy(), self.P, dof=1, n_jobs=n_jobs, **params
                    )
                    self.assertEqual(thread_counts(positive_gradient), {n_threads})


class TestAffinities(unittest.TestCase):
    def test_joint_probabilities_nn_resolves_negative_n_jobs(self):
        rng = np.random.RandomState(0)
        distances = np.sort(rng.exponential(size=(50, 30)), axis=1)
        neighbors = rng.randint(0, 50, size=(50, 30))
        for n_jobs, n_threads in NEGATIVE_N_JOBS:
            with self.subTest(n_jobs=n_jobs), patch(
                "openTSNE._tsne.compute_gaussian_perplexity",
                wraps=_tsne.compute_gaussian_perplexity,
            ) as perplexity:
                affinity.joint_probabilities_nn(
                    neighbors, distances, [10], n_jobs=n_jobs
                )
                self.assertEqual(thread_counts(perplexity), {n_threads})


class TestKNNIndices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.RandomState(0)
        cls.x = rng.randn(100, 5)
        cls.x_new = rng.randn(20, 5)

    def test_annoy(self):
        from openTSNE.dependencies.annoy import AnnoyIndex

        for n_jobs, n_threads in NEGATIVE_N_JOBS:
            with self.subTest(n_jobs=n_jobs), patch(
                "openTSNE.dependencies.annoy.AnnoyIndex",
                side_effect=lambda *args: MagicMock(wraps=AnnoyIndex(*args)),
            ), patch("joblib.Parallel", wraps=joblib.Parallel) as parallel:
                knn_index = nearest_neighbors.Annoy(self.x, 5, n_jobs=n_jobs)
                knn_index.build()
                self.assertEqual(
                    thread_counts(knn_index.index.build, "n_jobs"), {n_threads}
                )

                knn_index.query(self.x_new, 5)
                if n_threads == 1:
                    parallel.assert_not_called()
                else:
                    self.assertEqual(thread_counts(parallel, "n_jobs"), {n_threads})

    def test_sklearn(self):
        for n_jobs, n_threads in NEGATIVE_N_JOBS:
            with self.subTest(n_jobs=n_jobs), patch(
                "sklearn.neighbors.NearestNeighbors",
                wraps=nearest_neighbors.neighbors.NearestNeighbors,
            ) as knn:
                nearest_neighbors.Sklearn(self.x, 5, n_jobs=n_jobs).build()
                self.assertEqual(thread_counts(knn, "n_jobs"), {n_threads})

    @unittest.skipIf(
        not is_package_installed("pynndescent"), "`pynndescent`is not installed"
    )
    def test_nndescent(self):
        import pynndescent

        for n_jobs, n_threads in NEGATIVE_N_JOBS:
            with self.subTest(n_jobs=n_jobs), patch(
                "pynndescent.NNDescent", wraps=pynndescent.NNDescent
            ) as nndescent:
                nearest_neighbors.NNDescent(self.x, 5, n_jobs=n_jobs).build()
                self.assertEqual(thread_counts(nndescent, "n_jobs"), {n_threads})
