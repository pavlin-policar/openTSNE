"""Normalizations that are tiny, as with distant points at high dof, or underflow."""
import unittest
import warnings

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import logsumexp

from openTSNE import _tsne
from openTSNE.kl_divergence import (
    kl_divergence_approx_bh, kl_divergence_approx_fft, kl_divergence_exact,
)
from openTSNE.tsne import kl_divergence_bh, kl_divergence_fft

FFT_PARAMS = {"n_interpolation_points": 3, "min_num_intervals": 50, "ints_in_interval": 1}
FFT_FLOOR = np.finfo(np.float64).eps


def exact(P, y, dof, reference=None):
    """The gradient and KL divergence over all pairs, with q_ij in logarithms.

    New points have a normalization each in the gradient, and share one in the
    KL divergence."""
    diff = y[:, None] - (y if reference is None else reference)
    log_w = -np.log1p((diff ** 2).sum(-1) / dof)
    log_q = dof * log_w
    if reference is None:
        np.fill_diagonal(log_q, -np.inf)
    log_z = logsumexp(log_q)
    log_zi = log_z if reference is None else logsumexp(log_q, axis=1, keepdims=True)
    gradient = np.einsum("ij,ijk->ik", (P - np.exp(log_q - log_zi)) * np.exp(log_w), diff)
    i, j = np.nonzero(P)
    kl = np.sum(P[i, j] * (np.log(P[i, j]) - log_q[i, j] + log_z))
    return gradient, kl


def attraction(P, y, dof, reference):
    diff = y[:, None] - reference
    return np.einsum("ij,ijk->ik", P / (1 + (diff ** 2).sum(-1) / dof), diff)


def bh(y, P, dof, **kwargs):
    with warnings.catch_warnings():
        # More than three dimensions are discouraged, but have code of their own
        warnings.simplefilter("ignore", FutureWarning)
        return kl_divergence_bh(
            y, csr_matrix(P), dof, {"theta": 0}, should_eval_error=True, **kwargs
        )


class TestTinyNormalizationsBH(unittest.TestCase):
    def test_new_point(self):
        # The only affinity is with the closer point, which also has all of q
        reference = np.array([[0.0, 0.0], [30.0, 0.0]])
        y, P = np.array([[10.0, 0.0]]), np.array([[1.0, 0.0]])
        result = bh(y, P, 100, reference_embedding=reference)
        np.testing.assert_allclose(result.gradient, 0, atol=1e-10)
        np.testing.assert_allclose(result.error, 0, atol=1e-10)

    def test_two_points(self):
        # Both P and Q have half of their mass on each of the two pairs, so both
        # gradients are zero, too
        P = np.array([[0, 0.5], [0.5, 0]])
        for n_dims in (1, 2, 3, 4):
            for dof in (10, 100):
                with self.subTest(n_dims=n_dims, dof=dof):
                    y = np.zeros((2, n_dims))
                    y[1, 0] = 30
                    result = bh(y, P, dof, compute_dof_grad=True)
                    np.testing.assert_allclose(result.error, 0, atol=1e-10)
                    np.testing.assert_allclose(result.gradient, 0, atol=1e-10)
                    np.testing.assert_allclose(result.dof_grad, 0, atol=1e-10)

                    csr = csr_matrix(P)
                    approx = kl_divergence_approx_bh(csr.indices, csr.indptr, csr.data, y, 0, dof)
                    np.testing.assert_allclose(approx, 0, atol=1e-10)
                    np.testing.assert_allclose(kl_divergence_exact(P, y, dof), 0, atol=1e-10)

    def test_matches_all_pairs(self):
        rng = np.random.default_rng(0)
        for n_dims in (1, 2, 3, 4):
            # On a line, in steps of about 25, for a Z below 1e-60 at dof 100
            y = rng.normal(size=(30, n_dims))
            y[:, 0] += rng.permutation(30) * 25
            P = rng.random((30, 30)) * (rng.random((30, 30)) < 0.3)
            np.fill_diagonal(P, 0)
            P /= P.sum()
            new, P_new = y[:5] + 10, P[5:10] / P[5:10].sum()
            for dof in (1, 10, 100):
                with self.subTest(n_dims=n_dims, dof=dof):
                    gradient, kl = exact(P, y, dof)
                    result = bh(y, P, dof)
                    np.testing.assert_allclose(result.gradient, gradient, atol=1e-10)
                    np.testing.assert_allclose(result.error, kl, rtol=1e-10)
                    np.testing.assert_allclose(kl_divergence_exact(P, y, dof), kl, rtol=1e-10)

                    gradient, kl = exact(P_new, new, dof, y)
                    result = bh(new, P_new, dof, reference_embedding=y)
                    np.testing.assert_allclose(result.gradient, gradient, atol=1e-10)
                    np.testing.assert_allclose(result.error, kl, rtol=1e-10)

    def test_stored_zeros_in_P(self):
        y = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
        P = np.array([[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]])
        stored = csr_matrix(np.ones((3, 3)))
        stored.data[:] = P.ravel()
        for dof in (1, 2):
            with self.subTest(dof=dof):
                result = kl_divergence_bh(y, stored, dof, {"theta": 0}, should_eval_error=True)
                np.testing.assert_allclose(result.error, exact(P, y, dof)[1], rtol=1e-12)

    def test_underflow(self):
        # (1 + distance ** 2 / 100) ** -100 is 0 at the first distance, and
        # about 1e-310, a subnormal number, at the second
        P = np.array([[0, 0.5], [0.5, 0]])
        for distance in (1e5, 354.67):
            with self.subTest(distance=distance):
                y = np.array([[0.0, 0.0], [distance, 0.0]])
                result = bh(y, P, 100, compute_dof_grad=True)
                np.testing.assert_allclose(result.gradient, attraction(P, y, 100, y), rtol=1e-12)
                self.assertTrue(np.isfinite(result.dof_grad))
                # The true KL divergence is 0, and this an upper bound
                self.assertTrue(np.isfinite(result.error))
                self.assertGreater(result.error, 0)
                self.assertEqual(kl_divergence_exact(P, y, 100), result.error)

                new, P_new = y[1:], np.array([[1.0]])
                result = bh(new, P_new, 100, reference_embedding=y[:1])
                expected = attraction(P_new, new, 100, y[:1])
                np.testing.assert_allclose(result.gradient, expected, rtol=1e-12)
                self.assertTrue(np.isfinite(result.error))

    def test_nan_is_not_hidden(self):
        self.assertTrue(np.isnan(_tsne.log_normalization(np.nan)))


class TestTinyNormalizationsFFT(unittest.TestCase):
    """The interpolated sums have no digits below the floor: no repulsion then."""

    def test_negative_sum(self):
        # In boxes this wide, a point's interpolated interaction with itself is
        # below 1 a third of the way in, and that of the corners above. The
        # points are too far apart for any other interactions
        inner = np.arange(200) * 4 + 100 + 1 / 3
        y = np.concatenate([[0], inner, [1000]]) * 100
        n = len(y)
        P = np.zeros((n, n))
        P[np.arange(n - 1), np.arange(1, n)] = 1 / (n - 1)
        csr = csr_matrix(P)
        for y in (y[:, None], np.stack([y, y], axis=1)):
            with self.subTest(n_dims=y.shape[1]):
                result = kl_divergence_fft(
                    y, csr, 100, FFT_PARAMS, should_eval_error=True, compute_dof_grad=True
                )
                np.testing.assert_allclose(result.gradient, attraction(P, y, 100, y), rtol=1e-12)
                self.assertTrue(np.isfinite(result.error))
                self.assertTrue(np.isfinite(result.dof_grad))
                approx = kl_divergence_approx_fft(csr.indices, csr.indptr, csr.data, y, 100)
                self.assertTrue(np.isfinite(approx))

    def test_new_points(self):
        # Constant potentials over the grid, which interpolation reproduces: a
        # force of `force` and a normalization of `z` at every point
        bounds = np.arange(10.0)
        force = 1e-3
        for n_dims in (1, 2):
            y = np.full((1, n_dims), 4.5)
            grid = np.zeros((30 ** n_dims, n_dims + 2))
            grid[:, 1] = -force
            for z, divided in [
                (0, False), (FFT_FLOOR / 4, False), (-FFT_FLOOR / 4, False),
                (-FFT_FLOOR * 4, True), (FFT_FLOOR * 4, True), (-1e-6, True), (1e-6, True),
            ]:
                with self.subTest(n_dims=n_dims, z=z):
                    grid[:, -1] = z
                    gradient = np.ones_like(y)
                    if n_dims == 1:
                        sum_q = _tsne.estimate_negative_gradient_fft_1d_with_grid(
                            y.ravel(), gradient.ravel(), grid, bounds, 3, 100
                        )
                    else:
                        sum_q = _tsne.estimate_negative_gradient_fft_2d_with_grid(
                            y, gradient, grid, bounds, bounds, 3, 100
                        )
                    expected = 1 - force / z if divided else 1
                    np.testing.assert_allclose(gradient[0, 0], expected, rtol=1e-6)
                    np.testing.assert_allclose(sum_q, max(z, FFT_FLOOR), rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
