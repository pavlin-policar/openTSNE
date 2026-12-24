"""Independent checks of the H2 gradient and the optimizer boundary."""
from concurrent.futures import ThreadPoolExecutor
import copy
from itertools import product
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
import unittest
from unittest import mock
import warnings

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.datasets import load_digits

import openTSNE.sklearn
from openTSNE import PartialTSNEEmbedding, TSNE, TSNEEmbedding, _h2, affinity
from openTSNE.callbacks import VerifyExaggerationError
from openTSNE.schedules import linear_schedule
from openTSNE.tsne import kl_divergence_bh, kl_divergence_h2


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
        self.assertTrue(np.isfinite(y.optimize(2)).all())
        self.assertTrue(np.isfinite(y.optimize(2, negative_gradient_method="auto")).all())

    def test_custom_objectives_get_no_h2_parameters(self):
        def objective(embedding, P, dof, bh_params, fft_params, reference_embedding,
                      n_jobs, should_eval_error, compute_dof_grad):
            return kl_divergence_bh(embedding, P, dof, bh_params, reference_embedding,
                                    should_eval_error, n_jobs)

        y = embedding()
        actual = y.optimize(3, negative_gradient_method=objective)
        expected = y.optimize(3, negative_gradient_method="bh")
        np.testing.assert_array_equal(actual, expected)

    def test_wrapped_objectives(self):
        def forward(*args, **kwargs):
            return kl_divergence_h2(*args, **kwargs)

        def by_name(embedding, P, dof, h2_params, **kwargs):
            seen.append(h2_params)
            return kl_divergence_h2(embedding, P, dof, h2_params, **kwargs)

        seen = []
        y = embedding(n=1200)
        P = csr_matrix(np.random.default_rng(2).random((20, 1200)))
        P /= P.sum()
        new = PartialTSNEEmbedding(np.random.default_rng(1).normal(size=(20, 2)), y, P)
        for start, params in ((y, {}), (new, {"learning_rate": 0.1})):
            params["h2_tol"] = 1e-4
            expected = start.optimize(3, negative_gradient_method="h2", **params)
            for objective in (forward, by_name):
                actual = start.optimize(3, negative_gradient_method=objective, **params)
                np.testing.assert_array_equal(actual, expected)
        self.assertEqual(seen[0], {"tolerance": 1e-4})

    def test_error_where_an_optimization_continues(self):
        for d in (1, 2, 3):
            with self.subTest(d=d):
                y = embedding(n=1200, d=d).optimize(3, dof="auto")
                states = []
                y.optimize(1, dof="auto", callbacks=[states.append], callbacks_every_iters=1)
                self.assertEqual(states[0].error, y.kl_divergence_)

    def test_copies_of_a_reference(self):
        reference = _h2.H2Reference(np.random.default_rng(0).normal(size=(50, 2)), 1.0)
        for copied in (copy.copy(reference), copy.deepcopy(reference)):
            self.assertIs(copied, reference)

    def test_estimators_pickled_before_h2(self):
        for cls in (TSNE, openTSNE.sklearn.TSNE):
            with self.subTest(cls=cls):
                old = cls(negative_gradient_method="bh", neighbors="exact")
                del old.h2_tol
                restored = pickle.loads(pickle.dumps(old))
                self.assertEqual(restored.get_params()["h2_tol"], 1e-3)
                restored.prepare_initial(np.random.default_rng(42).normal(size=(100, 5)))


class TestLicenses(unittest.TestCase):
    rust = Path(__file__).parent.parent / "rust"

    @unittest.skipUnless(rust.is_dir(), "requires the source tree")
    def test_linked_crates_have_their_notices(self):
        # These run while the extension is compiled, and are not part of it
        tools = {"autocfg", "heck", "proc-macro2", "pyo3-build-config", "pyo3-macros",
                 "pyo3-macros-backend", "quote", "syn", "target-lexicon", "unicode-ident"}
        lock = (self.rust / "Cargo.lock").read_text(encoding="utf-8")
        crates = re.findall(r'name = "(.+)"\nversion = "(.+)"\nsource', lock)
        self.assertIn("numpy", dict(crates))
        notices = self.rust / "bindings" / "THIRD-PARTY-LICENSES"
        notices = notices.read_text(encoding="utf-8").splitlines()
        for name, version in crates:
            if name not in tools:
                self.assertIn(f"{name} {version}", notices)


class TestH2(unittest.TestCase):
    def test_direct_and_compressed_forces(self):
        # On these normal layouts, relative force and Z errors were below 0.0006.
        # Leave room for the different rounding of other platforms.
        for d, dof in [(1, 1), (2, 1), (3, 1), (1, 0.8), (2, 0.8), (3, 2)]:
            for n in (999, 4000):
                with self.subTest(d=d, dof=dof, n=n):
                    # Wide enough for boxes that lie apart
                    y = np.random.default_rng(42).normal(size=(n, d)) * 3
                    expected, z = exact(y, dof)
                    force, actual_z, _, compressed = _h2.repulsion(y, dof)
                    self.assertEqual(compressed, n >= 1000)
                    limit = 0.005 if compressed else 1e-11
                    self.assertLess(abs(actual_z / z - 1), limit)
                    self.assertLess(np.linalg.norm(force - expected) / np.linalg.norm(expected), limit)

    def test_strict_tolerances_next_to_sparse_boxes(self):
        # Points of large boxes at the edge of a layout see others through their skeletons.
        # These were off by up to 1e-5 at any tolerance, from too few points to select them with
        for n, d, dof, tolerances in [(1500, 2, 12, (1e-5, 1e-6, 1e-7)),
                                      (1500, 2, 30, (1e-5, 1e-6, 1e-7)),
                                      (8000, 3, 1.7, (1e-7,))]:
            y = np.random.default_rng(8003).normal(size=(n, d)) * 3
            expected, z = exact(y, dof)
            for tolerance in tolerances:
                with self.subTest(d=d, dof=dof, tolerance=tolerance):
                    force, actual_z, _, compressed = _h2.repulsion(y, dof, tolerance)
                    self.assertTrue(compressed)
                    self.assertLess(abs(actual_z / z - 1), tolerance)
                    self.assertLess(np.linalg.norm(force - expected) / np.linalg.norm(expected),
                                    1.5 * tolerance)

    def test_dense_lines(self):
        # Points of a smooth 1-D layout have about as many others on either side, so that less than
        # a tenth of the forces is left, and all of their errors
        y = np.random.default_rng(0).normal(size=(6000, 1))
        for scale, dof in [(10, 1), (30, 1), (30, 3), (100, 0.5)]:
            expected, _ = exact(y * scale, dof)
            for tolerance in (1e-2, 1e-3, 1e-5):
                with self.subTest(scale=scale, dof=dof, tolerance=tolerance):
                    force = _h2.repulsion(y * scale, dof, tolerance)[0]
                    self.assertLess(np.linalg.norm(force - expected) / np.linalg.norm(expected),
                                    0.5 * tolerance)

    def test_new_points_on_dense_lines(self):
        # As for the points of the layout, little is left of the forces. At a high dof, new points take
        # them from skeletons
        rng = np.random.default_rng(0)
        centers = np.random.default_rng(1).normal(size=(30, 1))
        ref, query = (40 * (centers[rng.integers(30, size=n)] + 0.2 * rng.normal(size=(n, 1)))
                      for n in (100_000, 300))
        for dof in (1, 3, 5, 30):
            shift = query - ref.T
            q = (1 + shift ** 2 / dof) ** -dof
            expected = (q / (1 + shift ** 2 / dof) * shift).sum(1, keepdims=True) / q.sum(1, keepdims=True)
            for tolerance in (1e-3, 1e-5):
                with self.subTest(dof=dof, tolerance=tolerance):
                    gradient = np.zeros_like(query)
                    _h2.H2Reference(ref, dof, tolerance).subtract(query, gradient)
                    self.assertLess(np.linalg.norm(gradient + expected) / np.linalg.norm(expected),
                                    0.5 * tolerance)

    def test_spread_out_and_shifted_layouts(self):
        # Neither the self term of a point, which dwarfs the rest of its row once the
        # points are far apart, nor the distance from the origin may cost accuracy
        y = np.random.default_rng(42).normal(size=(2100, 2))
        for scale, shift in [(1e3, 0), (1e6, 0), (1e12, 0), (16, 1e6), (16, -1e9)]:
            with self.subTest(scale=scale, shift=shift):
                coords = y * scale + shift
                expected, z = exact(coords)
                force, actual_z, _, compressed = _h2.repulsion(coords)
                self.assertTrue(compressed)
                self.assertLess(abs(actual_z / z - 1), 0.02)
                self.assertLess(np.linalg.norm(force - expected) / np.linalg.norm(expected), 0.02)

    def test_kernel_values_that_underflow_when_squared(self):
        # At high dof the far field of a wide layout is below 1e-162, whose square is 0
        y = np.random.default_rng(42).normal(size=(2100, 2)) * 60
        for dof in (30, 100, 300):
            with self.subTest(dof=dof):
                expected, z = exact(y, dof)
                force, actual_z, *_ = _h2.repulsion(y, dof)
                self.assertLess(abs(actual_z / z - 1), 0.005)
                self.assertLess(np.linalg.norm(force - expected) / np.linalg.norm(expected), 0.005)

        # A query whose kernel values all underflow has no force, rather than no result
        for ref in (y[:100], y):
            gradient = np.ones((1, 2))
            self.assertEqual(_h2.H2Reference(ref, 100).subtract(np.full((1, 2), 1e5), gradient), 0)
            np.testing.assert_array_equal(gradient, 1)

    def test_tight_groups_far_apart(self):
        # Differences within a group are far below the rounding of its distance from the
        # other one. The forces in each have to be right on their own
        for scale, distance in [(1, 1e9), (1e-2, 1e3), (1e-4, 10)]:
            with self.subTest(scale=scale, distance=distance):
                y = np.random.default_rng(42).normal(size=(2100, 2))
                y[:1050] = y[:1050] * scale + distance
                expected, z = exact(y)
                force, actual_z, _, compressed = _h2.repulsion(y)
                self.assertTrue(compressed)
                self.assertLess(abs(actual_z / z - 1), 0.005)
                for group in (slice(0, 1050), slice(1050, None)):
                    error = np.linalg.norm(force[group] - expected[group])
                    self.assertLess(error / np.linalg.norm(expected[group]), 0.005)

    def test_close_points_in_a_large_leaf(self):
        # Single precision has no digits for the distance of the last two points
        # relative to the box around them, and most of the force is between them
        grid = np.stack(np.meshgrid(np.arange(33), np.arange(33)), -1).reshape(-1, 2)
        for far in (1e3, 1e5):
            y = np.vstack([grid[:998] * 30.0, [[far, far], [far + 0.001, far]]])
            expected, z = exact(y)
            for tolerance in (1e-3, 1e-5):
                with self.subTest(far=far, tolerance=tolerance):
                    force, actual_z, *_ = _h2.repulsion(y, tolerance=tolerance)
                    self.assertLess(abs(actual_z / z - 1), tolerance)
                    error = np.linalg.norm(force - expected)
                    self.assertLess(error / np.linalg.norm(expected), 2 * tolerance)

        # Nor has double precision, in coordinates relative to the center
        grid = np.stack(np.meshgrid(np.arange(46), np.arange(46)), -1).reshape(-1, 2)
        y = np.vstack([grid[:2098] * 30.0 + 1e9, [[0, 0], [1e-8, 0]]])
        for spacing in (1.0, 1e3):
            coords = np.vstack([(y[:-2] - 1e9) * spacing + 1e9, y[-2:]])
            expected, z = exact(coords)
            for dof_grad in (False, True):
                force, actual_z, *_ = _h2.repulsion(coords, compute_dof_grad=dof_grad)
                self.assertLess(abs(actual_z / z - 1), 1e-3)
                self.assertLess(np.linalg.norm(force - expected) / np.linalg.norm(expected), 1e-3)

    def test_many_points_in_one_place(self):
        # These take neither a sum over all pairs nor a warning
        for n, spread in [(2049, 0), (4000, 0), (4200, 0), (4000, 1e-9)]:
            with self.subTest(n=n, spread=spread):
                rng = np.random.default_rng(42)
                y = rng.normal(size=(4200, 2))
                y[:n] = rng.normal(size=(n, 2)) * spread
                expected, z = exact(y)
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    force, actual_z, _, compressed = _h2.repulsion(y)
                # Without points elsewhere, there is one box
                self.assertEqual(compressed, n < 4200)
                self.assertLess(abs(actual_z / z - 1), 0.005)
                self.assertLess(np.linalg.norm(force - expected), 0.005 * np.linalg.norm(expected) + 1e-12)

    def test_dof_term_of_compact_layouts(self):
        # Its kernel is tiny next to that of the force where points are close
        for d in (1, 2, 3):
            for scale in (1e-2, 1, 10):
                for dof in (0.5, 1, 5):
                    with self.subTest(d=d, scale=scale, dof=dof):
                        y = np.random.default_rng(42).normal(size=(2100, d)) * scale
                        actual = _h2.repulsion(y, dof, compute_dof_grad=True)[2]
                        self.assertLess(abs(actual / exact_dof_term(y, dof) - 1), 0.005)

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
        with self.assertRaisesRegex(ValueError, "1-D, 2-D or 3-D"):
            embedding(d=4).optimize(1)
        for dof in (0, -1, np.nan, np.inf, 1e-315, 1e-11, 1e16, 1e308):
            for n in (8, 1000):
                with self.assertRaisesRegex(ValueError, "degrees of freedom"):
                    _h2.repulsion(np.zeros((n, 2)), dof)
        for tolerance in (0, -1, 1, np.nan, 1e-15, 1e-320):
            with self.assertRaisesRegex(ValueError, "tolerance"):
                _h2.repulsion(np.zeros((1000, 2)), tolerance=tolerance)
        for dof in (1e-10, 1e15):
            _h2.repulsion(np.zeros((1000, 2)), dof)
        # Before the optimization starts
        started = []
        y = embedding()
        with self.assertRaisesRegex(ValueError, "degrees of freedom"):
            y.optimize(1, exaggeration=12, dof=0, callbacks=[started.append],
                       callbacks_every_iters=1)
        self.assertFalse(started)
        self.assertAlmostEqual(y.affinities.P.sum(), 1)
        for n in (8, 2000):
            y = np.zeros((n, 2))
            y[0, 0] = np.nan
            with self.assertRaisesRegex(ValueError, "finite"):
                _h2.repulsion(y)
        for dof in (0, -1, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "degrees of freedom"):
                _h2.H2Reference(np.zeros((8, 2)), dof)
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
            for d, dof in [(1, 1), (2, 1), (2, 0.6), (3, 1.5)]:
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
                    # Like BH and FFT, use row sums for the gradient and for the KL.
                    expected_kl = np.sum(p * np.log(p * q.sum(axis=1)[:, None] / q))
                    limit = 1e-11 if n < 2000 else 0.005
                    self.assertLess(abs(result.error - expected_kl) / len(query), limit)
                    self.assertLess(np.linalg.norm(positive - result.gradient - force)
                                    / np.linalg.norm(force), limit)
                    # A distant query has little weight in the total but still
                    # needs the right normalization when transformed on its own.
                    tree = _h2.H2Reference(ref, dof)
                    masses = [tree.subtract(row[None], np.zeros((1, d))) for row in query]
                    np.testing.assert_allclose(masses, q.sum(axis=1), rtol=limit)

    def test_partial_gradient_with_a_tiny_normalization(self):
        # The only affinity is with the closer point, which also has all of q
        reference = np.array([[0.0, 0.0], [30.0, 0.0]])
        P = csr_matrix([[1.0, 0.0]])
        result = kl_divergence_h2(np.array([[10.0, 0.0]]), P, 100, {"tolerance": 1e-3},
                                  reference_embedding=reference)
        np.testing.assert_allclose(result.gradient, 0, atol=1e-10)

    def test_kl_divergence_with_a_tiny_normalization(self):
        p = csr_matrix([[0, 0.5], [0.5, 0]])
        y = np.array([[0.0, 0], [30, 0]])
        actual = kl_divergence_h2(y, p, 100, {"tolerance": 1e-3}, should_eval_error=True)
        self.assertAlmostEqual(actual.error, 0, places=12)
        # The kernel of a new point may underflow for all of the reference, which leaves the
        # attraction
        args = np.array([[1e5, 0]]), csr_matrix([[0.5, 0.5]]), 100
        kwargs = {"reference_embedding": y, "should_eval_error": True}
        actual = kl_divergence_h2(*args, {"tolerance": 1e-3}, **kwargs)
        expected = kl_divergence_bh(*args, {"theta": 0}, **kwargs)
        self.assertTrue(np.isfinite(actual.error))
        self.assertAlmostEqual(actual.error, expected.error)
        np.testing.assert_allclose(actual.gradient, expected.gradient)

    def test_normalizations_close_to_underflow(self):
        # The kernel of the forces underflows, or loses digits, before the normalization does
        rng = np.random.default_rng(42)
        clusters = rng.normal(size=(3000, 2))
        clusters[1500:, 0] += 700
        pair = np.array([[0.0, 0.0], [700.0, 0.0]])
        references = {
            "pair": (pair, 100, 340), "copies": (np.repeat(pair, 1000, axis=0), 100, 340),
            "clusters": (clusters, 100, np.linspace(270, 338, 20)),
            "normal": (clusters * [0.08, 1], 1e9, np.linspace(22, 26, 20)),
            "far": (pair * 1e80, 1, 3e80), "farther": (pair * 1e138, 1, 3e145),
            # Here, only the forces themselves are too small before they are normalized
            "wide": (np.array([[0.0, 0.0], [4.24e8, 0.0]]), 20, 2.11788e8),
            "wider": (np.array([[0.0, 0.0], [3e9, 0.0]]), 18, 1.4999e9),
        }
        for name, (reference, dof, x) in references.items():
            with self.subTest(name):
                y = np.column_stack([np.atleast_1d(x), np.zeros(np.size(x))])
                difference = y[:, None] - reference
                log = np.log1p((difference ** 2).sum(-1) / dof)
                largest = (-dof * log).max(1)
                q = np.exp(-dof * log - largest[:, None])
                expected = np.einsum("ij,ijk->ik", q * np.exp(-log), difference) / q.sum(1)[:, None]
                z = np.exp(largest) * q.sum(1)
                self.assertTrue((z > np.finfo(float).tiny).all())
                self.assertLess(z.min(), 1e-140)
                gradient = np.zeros_like(y)
                tree = _h2.H2Reference(reference, dof)
                np.testing.assert_allclose(tree.subtract(y, gradient), z.sum(), rtol=1e-3)
                np.testing.assert_allclose(-gradient, expected, rtol=1e-3, atol=1e-3 * abs(expected).max())
                for y, z in zip(y, z):
                    np.testing.assert_allclose(tree.subtract(y[None], np.zeros((1, 2))), z, rtol=1e-3)

        # The same for points that repel each other
        y = np.array([[0.0, 0], [340, 0], [700, 0]])
        P = csr_matrix((1 - np.eye(3)) / 6)
        kwargs = dict(should_eval_error=True, compute_dof_grad=True)
        actual = kl_divergence_h2(y, P, 100, {"tolerance": 1e-3}, **kwargs)
        expected = kl_divergence_bh(y, P, 100, {"theta": 0}, **kwargs)
        np.testing.assert_allclose(actual.gradient, expected.gradient)
        self.assertAlmostEqual(actual.error, expected.error)
        self.assertAlmostEqual(actual.dof_grad, expected.dof_grad)
        self.assertEqual(_h2.repulsion(y, 100)[2], 0)
        self.assertGreater(_h2.repulsion(y, 100, compute_dof_grad=True)[2], 0)
        y = np.array([[0.0, 0], [2.11788e8, 0], [4.24e8, 0]])
        x = (y[1:2] - y[[0, 2]])[:, 0]
        # The normalization is twice the sum over the three pairs, of which the last adds nothing
        q = (1 + x ** 2 / 20) ** -20.0
        np.testing.assert_allclose(_h2.repulsion(y, 20)[0][1, 0],
                                   (q / q.max() / (1 + x ** 2 / 20) * x).sum() / (2 * (q / q.max()).sum()),
                                   rtol=1e-6)

    def test_transform_between_distant_clusters_at_high_dof(self):
        rng = np.random.default_rng(42)
        reference = rng.normal(size=(3000, 2))
        reference[1500:] += 30
        y = rng.uniform(-10, 40, size=(500, 2))
        for dof in (3, 10, 100):
            with self.subTest(dof=dof):
                d = y[:, None] - reference
                log = np.log1p((d ** 2).sum(-1) / dof)
                q = np.exp(-dof * log)
                expected = np.einsum("ij,ijk->ik", q * np.exp(-log), d) / q.sum(1)[:, None]
                gradient = np.zeros_like(y)
                _h2.H2Reference(reference, dof).subtract(y, gradient)
                error = np.linalg.norm(gradient + expected, axis=1)
                self.assertLess((error / np.linalg.norm(expected, axis=1)).max(), 0.02)

    def test_objective_of_a_partial_run_in_callbacks(self):
        # Kept by a callback, it follows the reference and takes any dof
        for method in ("h2", "bh", "fft"):
            with self.subTest(method=method):
                reference = embedding(n=1200)
                P = csr_matrix(np.random.default_rng(2).random((20, 1200)))
                P /= P.sum()
                partial = PartialTSNEEmbedding(
                    np.random.default_rng(1).normal(size=(20, 2)), reference, P,
                    negative_gradient_method=method,
                )
                states = []
                partial.optimize(2, learning_rate=0.1, callbacks=[states.append],
                                 callbacks_every_iters=1)
                state = states[-1]

                def compare(dof):
                    actual = state.objective(state.embedding, P, dof=dof, should_eval_error=True)
                    fresh = kl_divergence_bh(np.asarray(state.embedding), P, dof, {"theta": 0},
                                             reference_embedding=np.asarray(reference),
                                             should_eval_error=True)
                    self.assertLess(abs(actual.error - fresh.error), 0.05 * abs(fresh.error))
                    self.assertLess(np.linalg.norm(actual.gradient - fresh.gradient),
                                    0.05 * np.linalg.norm(fresh.gradient))

                compare(1)
                self.assertIs(copy.copy(state).objective, state.objective)
                self.assertIsNone(pickle.loads(pickle.dumps(state)).objective)
                if method == "fft":
                    with self.assertRaisesRegex(ValueError, "grid"):
                        compare(2)
                    reference += 3
                    with self.assertRaisesRegex(ValueError, "grid"):
                        compare(1)
                else:
                    compare(2)
                    reference += 3
                    compare(1)

    def test_changes_of_the_reference_in_callbacks(self):
        # Both forces of the next iteration have to be those of the reference as it is then
        def move(reference):
            reference += 1

        def use_otherwise(reference):
            reference.prepare_interpolation_grid(dof=2, n_interpolation_points=5)
            PartialTSNEEmbedding(np.zeros((20, 2)), reference, P, negative_gradient_method="h2",
                                 dof=2).optimize(1, inplace=True)

        P = csr_matrix(np.random.default_rng(2).random((20, 1200)))
        P /= P.sum()
        for method, change, at_start in product(("h2", "bh", "fft"), (move, use_otherwise), (False, True)):
            with self.subTest(method=method, change=change.__name__, at_start=at_start):
                reference = embedding(n=1200)
                states = []

                class Callback:
                    def optimization_about_to_start(self):
                        if at_start:
                            change(reference)

                    def __call__(self, state):
                        states.append(state)
                        if len(states) == 1 and not at_start:
                            change(reference)

                PartialTSNEEmbedding(
                    np.random.default_rng(1).normal(size=(20, 2)), reference, P,
                    negative_gradient_method=method, theta=0,
                ).optimize(1 if at_start else 2, learning_rate=0.1, callbacks=[Callback()],
                           callbacks_every_iters=1)
                state = states[-1]
                expected = kl_divergence_bh(
                    np.asarray(state.embedding), P, 1, {"theta": 0}, should_eval_error=True,
                    reference_embedding=np.asarray(reference))
                self.assertAlmostEqual(state.error, expected.error, places=3)
                np.testing.assert_allclose(state.gradient, expected.gradient, atol=1e-3)

    def test_objectives_do_not_read_grids_of_other_parameters(self):
        P = csr_matrix(np.full((20, 80), 1 / 1600))
        for d in (1, 2):
            for own, other in ((3, 5), (5, 3)):
                with self.subTest(d=d, own=own, other=other):
                    reference = embedding(d=d)
                    states = []
                    PartialTSNEEmbedding(
                        np.random.default_rng(1).normal(size=(20, d)), reference, P,
                        negative_gradient_method="fft", n_interpolation_points=own,
                    ).optimize(1, callbacks=[states.append], callbacks_every_iters=1)
                    state = states[-1]
                    before = state.objective(state.embedding, P, dof=1)
                    reference.prepare_interpolation_grid(dof=1, n_interpolation_points=other)
                    with self.assertRaisesRegex(ValueError, "grid"):
                        state.objective(state.embedding, P, dof=1)
                    reference.prepare_interpolation_grid(dof=1, n_interpolation_points=own)
                    after = state.objective(state.embedding, P, dof=1)
                    np.testing.assert_array_equal(before.gradient, after.gradient)

    def test_affinities_of_another_shape(self):
        # The indices of these would be read beyond the end of the coordinates
        for method in ("h2", "bh", "fft"):
            for shape in ((10, 10), (80, 81), (81, 80)):
                with self.subTest(method=method, shape=shape):
                    states = []
                    y = embedding()
                    y.optimize(1, negative_gradient_method=method, callbacks=[states.append],
                               callbacks_every_iters=1, inplace=True)
                    P = csr_matrix(np.full(shape, 1 / np.prod(shape)))
                    with self.assertRaisesRegex(ValueError, "shape"):
                        states[0].objective(states[0].embedding, P, dof=1)
            # The number of rows is checked when this is made
            partial = PartialTSNEEmbedding(np.zeros((80, 2)), y, csr_matrix(np.ones((80, 81))),
                                           negative_gradient_method=method)
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "shape"):
                partial.optimize(1)

    def test_transform_with_many_coincident_reference_points(self):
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
        line = rng.normal(size=(6000, 1)) * 100
        # No reference points where the queries are, so that no leaf holds them
        corner = rng.uniform(-60, 60, size=(9000, 2))
        corner = corner[(corner < 0).any(axis=1)]
        for name, ref, query, dof, tolerance, expanded in [
            ("normal", normal, normal[:150] + 0.3, 1, 1e-3, True),
            ("low dof", normal, normal[:150] + 0.3, 0.3, 1e-3, True),
            ("strict", normal, normal[:150] + 0.3, 1, 1e-5, True),
            ("1-D", line, line[:150] + 0.3, 0.8, 1e-3, True),
            ("1-D, strict", line, line[:150] + 0.3, 1, 1e-6, True),
            ("3-D", solid, solid[:150] + 0.3, 0.8, 1e-3, True),
            ("empty corner", corner, rng.uniform(1, 59, size=(150, 2)), 1, 1e-3, True),
            # On the ball that new points are limited to, partly outside of the root box
            ("edge", normal, normal.mean(axis=0) + 1.2 * np.abs(normal).max() * np.stack(
                [np.cos(np.arange(150.0)), np.sin(np.arange(150.0))], axis=1), 0.6, 1e-3, True),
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
        # Direct below 1,000 points. From there on from a tree, in 1-D and 2-D with an H2 matrix
        for d, dof in [(1, 1), (1, 0.8), (2, 1), (3, 1), (2, 0.8), (3, 2)]:
            for n in (999, 2100):
                with self.subTest(d=d, dof=dof, n=n):
                    y = np.random.default_rng(42).normal(size=(n, d)) * 5
                    expected = exact_dof_term(y, dof)
                    limit = 0.005 if n >= 1000 else 1e-11
                    self.assertLess(abs(_h2.repulsion(y, dof, compute_dof_grad=True)[2] / expected - 1), limit)

    def test_dof_term_leaves_the_repulsion_within_the_tolerance(self):
        # With the dof term, matrices have bases that hold for its kernel as well
        for d, dof in [(1, 0.8), (2, 1), (2, 0.8), (3, 2)]:
            with self.subTest(d=d, dof=dof):
                y = np.random.default_rng(42).normal(size=(2100, d)) * 5
                self.assertTrue(_h2.repulsion(y, dof)[3])
                no_attraction = csr_matrix((2100, 2100))
                params = {"tolerance": 1e-3}
                alone = kl_divergence_h2(y, no_attraction, dof, params).gradient
                together = kl_divergence_h2(y, no_attraction, dof, params,
                                            compute_dof_grad=True).gradient
                self.assertGreater(np.abs(alone).max(), 0)
                self.assertLess(np.linalg.norm(together - alone) / np.linalg.norm(alone), 1e-3)

    def test_dof_gradient_matches_barnes_hut(self):
        # Barnes-Hut at theta 0 sums over all pairs
        params = {"tolerance": 1e-3}
        for d, dof in [(1, 0.8), (2, 1), (2, 0.8), (2, 2.5)]:
            y = embedding(d=d)
            a, p = np.asarray(y), y.affinities.P
            expected = kl_divergence_bh(a, p, dof, {"theta": 0}, compute_dof_grad=True,
                                        should_eval_error=True)
            actual = kl_divergence_h2(a, p, dof, params, compute_dof_grad=True,
                                      should_eval_error=True)
            np.testing.assert_allclose(actual.dof_grad, expected.dof_grad, rtol=1e-9)
            np.testing.assert_allclose(actual.gradient, expected.gradient, rtol=1e-9, atol=1e-15)
            np.testing.assert_allclose(actual.error, expected.error, rtol=1e-9)
            self.assertEqual(kl_divergence_h2(a, p, dof, params).dof_grad, 0)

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

    def test_exaggeration_correction_of_the_error(self):
        # 3,000 points, so that the repulsion comes from an H2 matrix. The callback
        # raises if the corrected KL divergence differs from the one recomputed
        rng = np.random.RandomState(0)
        x = np.vstack((rng.normal(+1, 1, (1500, 4)), rng.normal(-1, 1, (1500, 4))))
        cases = [(1, 2, 5), (1, 2, linear_schedule(12, 1, 10)), (0.6, 3, 5), ("auto", 2, 5), ("auto", 1, 5)]
        for dof, n_components, exaggeration in cases:
            with self.subTest(dof=dof, exaggeration=exaggeration):
                y = TSNE(neighbors="exact", negative_gradient_method="h2", dof=dof,
                         n_components=n_components, n_jobs=2).prepare_initial(x)
                y.optimize(10, exaggeration=exaggeration, inplace=True, callbacks_every_iters=1,
                           callbacks=[VerifyExaggerationError(y)])
                added = y.transform(x[:5] + 0.1, n_iter=3, exaggeration=linear_schedule(2, 1, 3))
                self.assertTrue(np.isfinite(added).all())
                states = []
                added.optimize(1, callbacks=states.append, callbacks_every_iters=1)
                self.assertEqual(pickle.loads(pickle.dumps(states[0])).error, states[0].error)

    def test_exaggeration_correction_with_other_settings(self):
        # The callback has to evaluate the error with the settings of the run, not
        # with those that the embedding was made with
        rng = np.random.default_rng(42)
        y = TSNE(neighbors="exact", negative_gradient_method="h2").prepare_initial(
            rng.normal(size=(1500, 4)))
        y[:] = rng.normal(size=y.shape) * 5
        for params in ({"h2_tol": 1e-5}, {"h2_tol": 1e-2},
                       {"negative_gradient_method": "bh", "theta": 0.9}):
            with self.subTest(**params):
                y.optimize(2, exaggeration=4, callbacks_every_iters=1,
                           callbacks=[VerifyExaggerationError(y)], **params)

    def test_guarded_layouts_in_subprocess(self):
        # Keep a regression in the native partitioner from taking down pytest.
        subprocess.run([sys.executable, "-c", """
import numpy as np
from openTSNE import _h2
from tests.test_h2 import exact

rng = np.random.default_rng(42)
rng.normal(size=(2000, 6))
y = rng.normal(size=(2000, 2))
dup = y.copy()
dup[:101] = 0
for coords in (dup, y * 1e-12 / np.ptp(y, axis=0).max(), np.zeros_like(y), y * 1e-11):
    expected, z = exact(coords)
    for i in range(3):
        f, actual, *_ = _h2.repulsion(coords)
        np.testing.assert_allclose(actual, z, rtol=0.02)
        if np.linalg.norm(f - expected) > 0.02 * np.linalg.norm(expected):
            raise AssertionError('bad force on guarded layout')
        np.testing.assert_equal(np.isfinite(f).all(), True)
"""], check=True, timeout=90)

    def test_threaded_repeated_evaluations(self):
        y = np.random.default_rng(42).normal(size=(2100, 2))
        cases = [y, y * 2048, y, y * 1e-4]
        serial = [_h2.repulsion(a)[:2] for a in cases]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(_h2.repulsion, a, num_threads=2) for a in cases]
            for future, (expected, z) in zip(futures, serial):
                f, actual, *_ = future.result(timeout=60)
                self.assertLess(np.linalg.norm(f - expected) / np.linalg.norm(expected), 1e-8)
                self.assertLess(abs(actual / z - 1), 1e-8)

    def test_results_do_not_depend_on_n_jobs(self):
        # Rounding depends on the order in which the blocks of the matrix are added
        # up, which must depend neither on n_jobs nor on how threads are scheduled
        y = np.random.default_rng(42).normal(size=(20000, 2)) * 20
        for dof_grad in (False, True):
            force, *rest = _h2.repulsion(y, 0.8, compute_dof_grad=dof_grad)
            for n_jobs in (1, 2, 4, 7, 4):
                again, *rest_again = _h2.repulsion(y, 0.8, 1e-3, n_jobs, dof_grad)
                self.assertEqual(rest_again, rest)
                np.testing.assert_array_equal(again, force)

    @unittest.skipUnless(hasattr(os, "fork"), "requires fork")
    def test_evaluations_in_a_forked_process(self):
        # A fork has none of the threads that its parent has started
        subprocess.run([sys.executable, "-c", """
import os
import numpy as np
from openTSNE import _h2

y = np.random.default_rng(42).normal(size=(3000, 2))
expected = _h2.repulsion(y, num_threads=2)[1]
child = os.fork()
if child == 0:
    os._exit(_h2.repulsion(y, num_threads=2)[1] != expected)
if os.waitpid(child, 0)[1] != 0:
    raise AssertionError("the child failed")
"""], check=True, timeout=60)

    @unittest.skipUnless(os.path.isdir("/proc/self/task"), "counts threads as Linux does")
    def test_threads_of_other_sizes_end(self):
        subprocess.run([sys.executable, "-c", """
import os
import time
import numpy as np
from openTSNE import _h2

y = np.random.default_rng(42).normal(size=(3000, 2))
before = len(os.listdir("/proc/self/task"))
for n in (2, 3, 4, 5, 6, 2):
    _h2.repulsion(y, num_threads=n)
# They end on their own time
end = time.monotonic() + 30
while len(os.listdir("/proc/self/task")) > before + 2:
    if time.monotonic() > end:
        raise AssertionError("threads of earlier evaluations are left")
    time.sleep(0.01)
"""], check=True, timeout=60)

    def test_arrays_that_are_not_contiguous_doubles(self):
        y = np.random.default_rng(42).normal(size=(50, 4))
        with self.assertRaisesRegex(ValueError, "contiguous"):
            _h2.repulsion(y[:, :2])
        with self.assertRaises(TypeError):
            _h2.repulsion(y[:, :2].astype(np.float32))

    def test_arrays_in_fortran_order(self):
        # These are contiguous, too, but have the coordinates of a point apart
        y = np.random.default_rng(42).normal(size=(50, 2))
        fortran = np.asfortranarray(y)
        reference = _h2.H2Reference(y, 1)
        for name, call in [
            ("repulsion", lambda: _h2.repulsion(fortran)),
            ("embedding", lambda: _h2.estimate_negative_gradient_h2(fortran, np.zeros_like(y))),
            ("gradient", lambda: _h2.estimate_negative_gradient_h2(y, np.zeros_like(fortran))),
            ("reference", lambda: _h2.H2Reference(fortran, 1)),
            ("matches", lambda: reference.matches(fortran, 1, 1e-3)),
            ("queries", lambda: reference.subtract(fortran, np.zeros_like(y))),
            ("their gradient", lambda: reference.subtract(y, np.zeros_like(fortran))),
        ]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, "contiguous"):
                call()

    def test_rejected_initial_dof_leaves_the_optimizer_as_it_was(self):
        started = []

        class Callback:
            def optimization_about_to_start(self):
                started.append(self)

            def __call__(self, state):
                pass

        y = embedding().optimize(3, dof="auto")
        control = y.copy()
        for dof in (1e-11, 1e16):
            with self.assertRaisesRegex(ValueError, "degrees of freedom"):
                y.optimize(1, dof="auto", initial_dof=dof, inplace=True, callbacks=[Callback()])
        self.assertFalse(started)
        y.optimize(2, dof="auto", inplace=True)
        control.optimize(2, dof="auto", inplace=True)
        self.assertEqual(y.dof_, control.dof_)
        np.testing.assert_array_equal(y, control)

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
