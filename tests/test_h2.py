"""Independent checks of the optional H2 gradient and the optimizer boundary."""
from concurrent.futures import ThreadPoolExecutor
import copy
import gc
from importlib.util import find_spec
import os
import pickle
import subprocess
import sys
import unittest
from unittest import mock
import warnings

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.datasets import load_digits

from openTSNE import TSNE, TSNEEmbedding, affinity
from openTSNE.callbacks import VerifyExaggerationError
from openTSNE.tsne import kl_divergence_bh, kl_divergence_h2


has_h2 = find_spec("openTSNE._h2") is not None
if has_h2:
    from openTSNE import _h2


def exact(y, dof=1):
    """Sum pair differences directly, without the H2 normalization identity."""
    z = 0.0
    force = np.empty_like(y)
    for i in range(0, len(y), 128):
        rows = np.arange(i, min(i + 128, len(y)))
        diff = y[rows, None, :] - y[None, :, :]
        base = 1 + np.einsum('ijk,ijk->ij', diff, diff) / dof
        q = base ** -dof
        q[rows - i, rows] = 0
        z += q.sum()
        force[rows] = np.einsum('ij,ijk->ik', q / base, diff)
    return force / z, z


def exact_dof_term(y, dof=1):
    """The repulsive term of the dof gradient: (1/Z) sum_ij q_ij g(r_ij² / dof) with
    g(x) = log(1 + x) - x / (1 + x), summed over all pairs."""
    z = total = 0.0
    for i in range(0, len(y), 128):
        rows = np.arange(i, min(i + 128, len(y)))
        diff = y[rows, None, :] - y[None, :, :]
        x = np.einsum('ijk,ijk->ij', diff, diff) / dof
        q = (1 + x) ** -dof
        q[rows - i, rows] = 0
        z += q.sum()
        total += (q * (np.log1p(x) - x / (1 + x))).sum()
    return total / z


def embedding(n=80, d=2):
    rng = np.random.default_rng(42)
    p = rng.random((n, n))
    np.fill_diagonal(p, 0)
    return TSNEEmbedding(rng.normal(size=(n, d)), affinity.PrecomputedAffinities(
        csr_matrix(p + p.T)), negative_gradient_method="h2")


class TestSelection(unittest.TestCase):
    def test_explicit_selection(self):
        y = embedding()
        if has_h2:
            self.assertTrue(np.isfinite(y.optimize(2)).all())
        else:
            with self.assertRaisesRegex(RuntimeError, "lacks H2"):
                y.optimize(2)
        self.assertTrue(np.isfinite(y.optimize(2, negative_gradient_method="auto")).all())

    @unittest.skipIf(has_h2, "requires a build without H2")
    def test_transform_without_h2_does_not_recenter_reference(self):
        x = np.random.default_rng(42).normal(size=(120, 4))
        y = TSNE(neighbors="exact", negative_gradient_method="h2").prepare_initial(x)
        y += 1
        before = np.array(y)
        with self.assertRaisesRegex(RuntimeError, "lacks H2"):
            y.transform(x[:1], n_iter=1)
        np.testing.assert_array_equal(y, before)


@unittest.skipUnless(has_h2, "openTSNE built without H2")
class TestH2(unittest.TestCase):
    def test_direct_and_compressed_forces(self):
        # On these normal layouts, relative force and Z errors were below
        # 0.0006. Leave room for different proxy selections across platforms.
        for d, dof in [(2, 1), (3, 1), (2, 0.8), (3, 2)]:
            evaluator = _h2.H2Repulsion(d, dof)
            for n in (1999, 2100):
                with self.subTest(d=d, dof=dof, n=n):
                    y = np.random.default_rng(42).normal(size=(n, d))
                    expected, z = exact(y, dof)
                    force, actual_z, _, compressed = evaluator.repulsion(y)
                    self.assertEqual(compressed, n >= 2000)
                    limit = 0.005 if compressed else 1e-11
                    self.assertLess(abs(actual_z / z - 1), limit)
                    self.assertLess(np.linalg.norm(force - expected) / np.linalg.norm(expected), limit)

    def test_spread_out_and_shifted_layouts(self):
        # Neither the self term of a point, which dwarfs the rest of its row once the
        # points are far apart, nor the distance from the origin may cost accuracy
        y = np.random.default_rng(42).normal(size=(2100, 2))
        evaluator = _h2.H2Repulsion(2)
        for scale, shift in [(1e3, 0), (1e6, 0), (1e12, 0), (16, 1e6), (16, -1e9)]:
            with self.subTest(scale=scale, shift=shift):
                coords = y * scale + shift
                expected, z = exact(coords)
                force, actual_z, s, compressed = evaluator.repulsion(coords)
                self.assertTrue(compressed)
                self.assertGreater(s.min(), 0)
                self.assertLess(abs(actual_z / z - 1), 0.02)
                self.assertLess(np.linalg.norm(force - expected) / np.linalg.norm(expected), 0.02)

    def test_kernel_values_that_underflow_when_squared(self):
        # At high dof the far field of a wide layout is below 1e-162, whose square is 0
        y = np.random.default_rng(42).normal(size=(2100, 2)) * 60
        for dof in (30, 100, 300):
            with self.subTest(dof=dof):
                expected, z = exact(y, dof)
                force, actual_z, _, compressed = _h2.H2Repulsion(2).repulsion(y, dof=dof)
                self.assertTrue(compressed)
                self.assertLess(abs(actual_z / z - 1), 0.005)
                self.assertLess(np.linalg.norm(force - expected) / np.linalg.norm(expected), 0.005)

        # A query whose kernel values all underflow has no force, rather than no result
        for ref in (y[:100], y):
            gradient = np.ones((1, 2))
            self.assertEqual(_h2.H2Reference(ref, 100).subtract(np.full((1, 2), 1e5), gradient), 0)
            np.testing.assert_array_equal(gradient, 1)

    def test_rounding_loss_raises(self):
        # Two tight groups a billion apart: the differences behind the force and Z
        # have no digits left, and a wrong result must not pass for a right one
        y = np.random.default_rng(42).normal(size=(2100, 2))
        y[:1050] += 1e9
        with self.assertRaisesRegex(RuntimeError, "rounding"):
            _h2.H2Repulsion(2).repulsion(y)

    def test_sums_over_all_pairs_warn(self):
        y = np.random.default_rng(42).normal(size=(4200, 2))
        y[:2048] = 0
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            self.assertTrue(_h2.H2Repulsion(2).repulsion(y)[3])
        y[:2049] = 0
        expected, z = exact(y)
        with self.assertWarnsRegex(RuntimeWarning, "all pairs"):
            force, actual_z, _, compressed = _h2.H2Repulsion(2).repulsion(y)
        self.assertFalse(compressed)
        self.assertLess(abs(actual_z / z - 1), 1e-11)
        self.assertLess(np.linalg.norm(force - expected) / np.linalg.norm(expected), 1e-11)

    def test_gradient_and_kl_at_fixed_coordinates(self):
        y = embedding()
        a = np.asarray(y)
        p = y.affinities.P.toarray()
        diff = a[:, None] - a[None, :]
        for dof in (1, 0.8):
            base = 1 + (diff**2).sum(axis=-1) / dof
            force, z = exact(a, dof)
            grad = np.einsum('ij,ijk->ik', p / base, diff) - force
            mask = p > 0
            kl = np.sum(p[mask] * np.log(p[mask] * z * base[mask]**dof))
            results = []
            y.optimize(1, dof=dof, negative_gradient_method="H2", callbacks_every_iters=1,
                       callbacks=lambda state: results.append(state))
            self.assertEqual(len(results), 1)
            np.testing.assert_allclose(results[0].gradient, grad, rtol=1e-11, atol=1e-15)
            self.assertAlmostEqual(results[0].error, kl, places=11)

    def test_invalid_inputs(self):
        for d in (1, 4):
            with self.assertRaisesRegex(ValueError, "2-D or 3-D"):
                embedding(d=d).optimize(1)
        for dof in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                _h2.H2Repulsion(2, dof)
        for n in (8, 2000):
            y = np.zeros((n, 2))
            y[0, 0] = np.nan
            with self.assertRaisesRegex(ValueError, "finite"):
                _h2.H2Repulsion(2).repulsion(y)
        for dof in (0, -1, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "degrees of freedom"):
                _h2.H2Repulsion(2, 1).repulsion(np.zeros((8, 2)), dof=dof)
            with self.assertRaisesRegex(ValueError, "degrees of freedom"):
                _h2.estimate_negative_gradient_h2(np.zeros((8, 2)), np.zeros((8, 2)), dof)
        with self.assertRaisesRegex(ValueError, "shape"):
            _h2.estimate_negative_gradient_h2(np.zeros((8, 2)), np.zeros((7, 2)))
        y = embedding()
        with self.assertRaisesRegex(ValueError, "reference"):
            kl_divergence_h2(np.asarray(y), y.affinities.P, 1, {"tolerance": 1e-3},
                             reference_embedding=y, compute_dof_grad=True)

    def test_partial_gradient_and_normalization(self):
        rng = np.random.default_rng(42)
        for n in (120, 3100):
            for d, dof in [(2, 1), (2, 0.6), (3, 1.5)]:
                with self.subTest(n=n, d=d, dof=dof):
                    ref = rng.normal(size=(n, d)) * 3
                    query = rng.normal(size=(17, d)) * 3
                    # Matching row numbers and coincident coordinates are not self pairs.
                    query[0] = ref[0]
                    ref[1] = ref[0]
                    query[-1] *= 10
                    p = rng.random((len(query), n))
                    p /= p.sum(axis=1, keepdims=True)
                    diff = query[:, None] - ref[None, :]
                    base = 1 + (diff**2).sum(axis=2) / dof
                    q = base ** -dof
                    force = np.einsum('ij,ijk->ik', q / base, diff) / q.sum(axis=1)[:, None]
                    positive = np.einsum('ij,ijk->ik', p / base, diff)
                    result = kl_divergence_h2(
                        query, csr_matrix(p), dof, {"tolerance": 1e-3},
                        reference_embedding=ref, should_eval_error=True, n_jobs=2,
                    )
                    # Like BH and FFT, use row sums for the gradient and the total for KL.
                    expected_kl = np.sum(p * np.log(p * q.sum() / q))
                    limit = 1e-11 if n < 2000 else 0.005
                    self.assertLess(abs(result.error - expected_kl) / len(query), limit)
                    self.assertLess(np.linalg.norm(positive - result.gradient - force)
                                    / np.linalg.norm(force), limit)
                    # A distant query has little weight in the total but still
                    # needs the right normalization when transformed on its own.
                    tree = _h2.H2Reference(ref, dof)
                    masses = [tree.subtract(row[None], np.zeros((1, d))) for row in query]
                    np.testing.assert_allclose(masses, q.sum(axis=1), rtol=limit)

    def test_transform_with_many_coincident_reference_points(self):
        # A product needs a dense block per leaf and gives up on these; queries do not
        rng = np.random.default_rng(42)
        ref = rng.normal(size=(6000, 2)) * 3
        ref[:3000] = ref[0]
        query = np.vstack([ref[:1], rng.normal(size=(20, 2)) * 3])
        diff = query[:, None] - ref[None, :]
        q = 1 / (1 + (diff**2).sum(axis=2))
        expected = -np.einsum('ij,ijk->ik', q**2, diff) / q.sum(axis=1)[:, None]
        reference = _h2.H2Reference(ref, 1)
        self.assertTrue(reference.compressed)
        gradient = np.zeros_like(query)
        reference.subtract(query, gradient)
        self.assertLess(np.linalg.norm(gradient - expected) / np.linalg.norm(expected), 0.005)

    def test_transform_far_field_expansions(self):
        # Queries take the distant part of the reference from polynomials over the boxes of
        # the tree. The forces must keep to the tolerance and not depend on the batch
        rng = np.random.default_rng(42)
        normal = rng.normal(size=(6000, 2)) * 20
        solid = rng.normal(size=(6000, 3)) * 15
        # No reference points where the queries are, so that no leaf holds them
        corner = rng.uniform(-60, 60, size=(9000, 2))
        corner = corner[(corner < 0).any(axis=1)]
        for name, ref, query, dof, tolerance, expanded in [
            ("normal", normal, normal[:150] + 0.3, 1, 1e-3, True),
            ("low dof", normal, normal[:150] + 0.3, 0.3, 1e-3, True),
            ("strict", normal, normal[:150] + 0.3, 1, 1e-5, True),
            ("3-D", solid, solid[:150] + 0.3, 0.8, 1e-3, True),
            ("empty corner", corner, rng.uniform(1, 59, size=(150, 2)), 1, 1e-3, True),
            ("outside", normal, normal[:150] + 300, 1, 1e-3, True),
            # The kernel falls too fast across a box for a polynomial
            ("high dof", normal, normal[:150] + 0.3, 10, 1e-3, False),
        ]:
            with self.subTest(name):
                diff = query[:, None] - ref[None, :]
                q = (1 + (diff**2).sum(axis=2) / dof) ** -dof
                expected = -np.einsum("ij,ijk->ik", q ** (1 + 1 / dof), diff) / q.sum(axis=1)[:, None]
                reference = _h2.H2Reference(ref, dof, tolerance)
                self.assertEqual(reference.order > 0, expanded)
                batch = np.zeros_like(query)
                mass = reference.subtract(query, batch, 2)
                self.assertLess(abs(mass / q.sum() - 1), 10 * tolerance)
                self.assertLess(np.linalg.norm(batch - expected) / np.linalg.norm(expected),
                                10 * tolerance)
                single = np.zeros_like(query[:5])
                for i in range(5):
                    reference.subtract(query[i:i + 1], single[i:i + 1])
                np.testing.assert_array_equal(single, batch[:5])

    def test_partial_tolerance_controls_compression(self):
        rng = np.random.default_rng(42)
        ref = rng.normal(size=(3100, 2)) * 3
        query = rng.normal(size=(17, 2)) * 3
        diff = query[:, None] - ref[None, :]
        q = 1 / (1 + (diff**2).sum(axis=2))
        expected = np.einsum('ij,ijk->ik', q**2, diff) / q.sum(axis=1)[:, None]
        errors = []
        for tolerance in (1e-2, 1e-4):
            result = kl_divergence_h2(
                query, csr_matrix(q.shape), 1, {"tolerance": tolerance},
                reference_embedding=ref,
            )
            errors.append(np.linalg.norm(result.gradient + expected))
        self.assertLess(errors[1], errors[0])

    def test_transform_independent_of_batch(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(2110, 6))
        for n, d in [(100, 3), (2100, 2)]:
            with self.subTest(n=n, d=d):
                y = TSNE(n_components=d, negative_gradient_method="h2", dof=0.8,
                         neighbors="exact", random_state=42).prepare_initial(x[:n])
                y[:] = rng.normal(size=y.shape)
                points = x[-4:]
                params = dict(n_iter=5, early_exaggeration_iter=2, perplexity=5)
                batch = y.transform(points, **params)
                single = np.vstack([y.transform(row[None], **params) for row in points])
                reversed_batch = y.transform(points[::-1], **params)
                self.assertEqual(batch.dof_, y.dof_)
                self.assertTrue(np.isfinite(batch.kl_divergence_))
                np.testing.assert_allclose(batch, single, rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(batch, reversed_batch[::-1], rtol=1e-10, atol=1e-12)
                self.assertFalse(np.allclose(batch, y.prepare_partial(points, perplexity=5)))

    def test_transforms_reuse_the_reference_tree(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(2110, 6))
        for n in (100, 2100):
            with self.subTest(n=n):
                y = TSNE(negative_gradient_method="h2", neighbors="exact",
                         random_state=42).prepare_initial(x[:n])
                y[:] = rng.normal(size=y.shape) * 5
                params = dict(n_iter=3, early_exaggeration_iter=2)
                with mock.patch.object(_h2, "H2Reference", wraps=_h2.H2Reference) as build:
                    first = y.transform(x[-4:], **params)
                    self.assertEqual(build.call_count, 1)
                    np.testing.assert_array_equal(y.transform(x[-4:], **params), first)
                    copy.deepcopy(y).transform(x[-4:], **params)
                    y.copy().transform(x[-4:], **params)
                    self.assertEqual(build.call_count, 1)

                    # Anything the tree depends on builds it again, and the result is
                    # that of an embedding that never had one
                    def move(y):
                        y[0] += 0.5

                    def tighten(y):
                        y.gradient_descent_params["h2_tol"] = 1e-4

                    for count, change, kwargs in (
                        (2, move, {}), (3, tighten, {}), (4, lambda y: None, {"dof": 0.7}),
                    ):
                        change(y)
                        result = y.transform(x[-4:], **params, **kwargs)
                        self.assertEqual(build.call_count, count)
                        restored = pickle.loads(pickle.dumps(y))
                        self.assertIsNone(restored._h2_reference)
                        with mock.patch.object(_h2, "H2Reference", _h2.H2Reference._mock_wraps):
                            np.testing.assert_array_equal(
                                restored.transform(x[-4:], **params, **kwargs), result)

    def test_dof_gradient_term(self):
        # Direct below 2,000 points, from the blocks of the H2 product from there on
        for d, dof in [(2, 1), (3, 1), (2, 0.8), (3, 2)]:
            evaluator = _h2.H2Repulsion(d, dof)
            for n in (1999, 2100):
                with self.subTest(d=d, dof=dof, n=n):
                    y = np.random.default_rng(42).normal(size=(n, d)) * 5
                    expected = exact_dof_term(y, dof)
                    limit = 0.005 if n >= 2000 else 1e-11
                    self.assertLess(abs(evaluator.dof_gradient(y) / expected - 1), limit)

    def test_dof_term_leaves_the_repulsion_alone(self):
        # The product that also sums the dof term evaluates K in its own routine
        for d, dof in [(2, 1), (2, 0.8), (3, 2)]:
            with self.subTest(d=d, dof=dof):
                y = np.random.default_rng(42).normal(size=(2100, d)) * 5
                self.assertTrue(_h2.H2Repulsion(d, dof).repulsion(y)[3])
                no_attraction = csr_matrix((2100, 2100))
                params = {"tolerance": 1e-3}
                alone = kl_divergence_h2(y, no_attraction, dof, params).gradient
                together = kl_divergence_h2(y, no_attraction, dof, params,
                                            compute_dof_grad=True).gradient
                self.assertGreater(np.abs(alone).max(), 0)
                np.testing.assert_allclose(together, alone, rtol=1e-9, atol=1e-18)

    def test_dof_gradient_matches_barnes_hut(self):
        # Barnes-Hut at theta 0 sums over all pairs. The shared evaluator follows the
        # dof that each call asks for
        y = embedding()
        a, p = np.asarray(y), y.affinities.P
        params = {"tolerance": 1e-3}
        for dof in (1, 0.8, 2.5):
            expected = kl_divergence_bh(a, p, dof, {"theta": 0}, compute_dof_grad=True,
                                        should_eval_error=True)
            actual = kl_divergence_h2(a, p, dof, params, compute_dof_grad=True,
                                      should_eval_error=True)
            self.assertEqual(_h2._shared_repulsion(2, 1e-3).dof, dof)
            np.testing.assert_allclose(actual.dof_grad, expected.dof_grad, rtol=1e-9)
            np.testing.assert_allclose(actual.gradient, expected.gradient, rtol=1e-9, atol=1e-15)
            np.testing.assert_allclose(actual.error, expected.error, rtol=1e-9)
            self.assertEqual(kl_divergence_h2(a, p, dof, params).dof_grad, 0)

    def test_evaluations_do_not_depend_on_earlier_dof(self):
        # An evaluator that has been at other dof evaluates as one that never moved
        y = np.random.default_rng(42).normal(size=(2100, 2)) * 5
        moved = _h2.H2Repulsion(2, 1)
        first = moved.repulsion(y), moved.dof_gradient(y)
        for dof in (0.9, 0.5, 1):
            fresh = _h2.H2Repulsion(2, dof)
            for actual, expected in zip(moved.repulsion(y, dof=dof), fresh.repulsion(y)):
                np.testing.assert_array_equal(actual, expected)
            self.assertEqual(moved.dof, dof)
            self.assertEqual(moved.dof_gradient(y), fresh.dof_gradient(y))
        for actual, expected in zip(moved.repulsion(y), first[0]):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(moved.dof_gradient(y), first[1])

    def test_h2_tol_reaches_the_evaluator(self):
        from openTSNE.tsne import _handle_nice_params
        y = embedding()
        params = dict(negative_gradient_method="h2")
        _handle_nice_params(y, params)
        self.assertIs(params["objective_function"], kl_divergence_h2)
        estimate = _h2.estimate_negative_gradient_h2
        for given, expected in [({}, 1e-3), ({"h2_tol": 1e-5}, 1e-5)]:
            with mock.patch.object(_h2, "estimate_negative_gradient_h2", wraps=estimate) as spy:
                y.optimize(1, **given)
            self.assertEqual(spy.call_args.kwargs["tolerance"], expected)
        tsne = TSNE(negative_gradient_method="h2", h2_tol=1e-4, neighbors="exact")
        initial = tsne.prepare_initial(np.random.default_rng(42).normal(size=(100, 5)))
        self.assertEqual(initial.gradient_descent_params["h2_tol"], 1e-4)
        for h2_tol in (0, 1, -1e-3):
            with self.assertRaisesRegex(ValueError, "tolerance"):
                y.optimize(1, h2_tol=h2_tol)

    def test_evaluators_remove_their_proxy_files(self):
        y = np.random.default_rng(42).normal(size=(2000, 2))
        evaluator = _h2.H2Repulsion(2)
        evaluator.repulsion(y)
        _h2.estimate_negative_gradient_h2(y, np.zeros_like(y), tolerance=0.5)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            del evaluator
            # As at exit
            _h2._shared_repulsion.cache_clear()
            gc.collect()
        self.assertEqual([str(w.message) for w in caught], [])

    def test_exaggeration_correction_of_the_error(self):
        # 3,000 points, so that the repulsion comes from an H2 matrix. The callback
        # raises if the corrected KL divergence differs from the one recomputed
        rng = np.random.RandomState(0)
        x = np.vstack((rng.normal(+1, 1, (1500, 4)), rng.normal(-1, 1, (1500, 4))))
        for dof in (1, "auto"):
            with self.subTest(dof=dof):
                y = TSNE(neighbors="exact", negative_gradient_method="h2", dof=dof,
                         n_jobs=2).prepare_initial(x)
                y.optimize(10, exaggeration=5, inplace=True, callbacks_every_iters=1,
                           callbacks=[VerifyExaggerationError(y)])

    def test_guarded_layouts_in_subprocess(self):
        # Keep a regression in the native partitioner from taking down pytest.
        subprocess.run([sys.executable, "-c", """
import numpy as np
from openTSNE import _h2
from tests.test_h2 import exact

h = _h2.H2Repulsion(2)
rng = np.random.default_rng(42)
rng.normal(size=(2000, 6))
y = rng.normal(size=(2000, 2))
dup = y.copy()
dup[:101] = 0
for coords in (dup, y * 1e-12 / np.ptp(y, axis=0).max(), np.zeros_like(y), y * 1e-11):
    expected, z = exact(coords)
    for i in range(3):
        f, actual, *_ = h.repulsion(coords)
        np.testing.assert_allclose(actual, z, rtol=0.02)
        if np.linalg.norm(f - expected) > 0.02 * np.linalg.norm(expected):
            raise AssertionError('bad force on guarded layout')
        np.testing.assert_equal(np.isfinite(f).all(), True)
"""], check=True, timeout=90)

    def test_threaded_repeated_evaluations(self):
        h = _h2.H2Repulsion(2)
        y = np.random.default_rng(42).normal(size=(2100, 2))
        cases = [y, y * 2048, y, y * 1e-4]
        serial = [h.repulsion(a)[:2] for a in cases]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(h.repulsion, a, 2) for a in cases]
            for future, (expected, z) in zip(futures, serial):
                f, actual, *_ = future.result(timeout=60)
                self.assertLess(np.linalg.norm(f - expected) / np.linalg.norm(expected), 1e-8)
                self.assertLess(abs(actual / z - 1), 1e-8)

    def test_threaded_evaluations_repeat_exactly(self):
        # Rounding depends on the order in which the blocks of the matrix are added
        # up, which must not depend on how the threads happen to be scheduled
        evaluator = _h2.H2Repulsion(2)
        y = np.random.default_rng(42).normal(size=(20000, 2)) * 20
        for n_jobs in (2, 4):
            force, z, s, _ = evaluator.repulsion(y, n_jobs)
            for _ in range(4):
                again = evaluator.repulsion(y, n_jobs)
                self.assertEqual(again[1], z)
                np.testing.assert_array_equal(again[0], force)
                np.testing.assert_array_equal(again[2], s)

    def test_fewer_threads_than_requested(self):
        # The OpenMP runtime may grant fewer threads than n_jobs asks for
        for variable in ("OMP_THREAD_LIMIT", "OMP_DYNAMIC"):
            subprocess.run([sys.executable, "-c", """
import numpy as np
from openTSNE import _h2
from tests.test_h2 import exact

y = np.random.default_rng(42).normal(size=(4000, 2)) * 10
expected, z = exact(y)
force, actual, *_ = _h2.H2Repulsion(2).repulsion(y, 8)
np.testing.assert_allclose(actual, z, rtol=0.02)
if np.linalg.norm(force - expected) > 0.02 * np.linalg.norm(expected):
    raise AssertionError('bad force with fewer threads than requested')
"""], check=True, timeout=90, env=dict(
                os.environ, **{variable: "2" if variable == "OMP_THREAD_LIMIT" else "true"}))

    def test_fit_learns_dof_as_barnes_hut_does(self):
        # 2,097 points, so that the dof gradient comes from an H2 matrix. Measured:
        # 1.6389 against 1.6364
        x = load_digits().data
        x = np.concatenate([x, x[:300]])
        learned = {}
        for method, params in (("h2", {}), ("bh", {"theta": 0.1})):
            y = TSNE(negative_gradient_method=method, dof="auto", n_jobs=2, neighbors="exact",
                     early_exaggeration_iter=20, n_iter=40, random_state=42, **params).fit(x)
            self.assertTrue(np.isfinite(y).all())
            learned[method] = y.dof_
            added = y.transform(x[:3], n_iter=2)
            self.assertEqual(added.dof_, learned[method])
            self.assertTrue(np.isfinite(added).all())
        self.assertGreater(abs(learned["h2"] - 1), 0.1)
        self.assertLess(abs(learned["h2"] / learned["bh"] - 1), 0.02)

    def test_fit_and_partial_optimization(self):
        x = load_digits().data
        x = np.concatenate([x, x[:300]])
        y = TSNE(negative_gradient_method="H2", n_jobs=2, neighbors="exact",
                 early_exaggeration_iter=3, n_iter=3, random_state=42).fit(x)
        self.assertTrue(np.isfinite(y.kl_divergence_))
        self.assertTrue(np.isfinite(y).all())
        partial = y.prepare_partial(x[:5])
        before = np.array(y)
        result = partial.optimize(3, dof=0.7)
        self.assertTrue(np.isfinite(result).all())
        self.assertEqual(result.dof_, 0.7)
        np.testing.assert_array_equal(y, before)
        with self.assertRaisesRegex(ValueError, "auto"):
            partial.optimize(1, dof="auto")
        self.assertTrue(np.isfinite(partial.optimize(1, negative_gradient_method="bh")).all())
