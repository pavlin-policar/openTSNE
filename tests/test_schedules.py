import unittest
import warnings
from functools import partial

import numpy as np

import openTSNE
from openTSNE.callbacks import VerifyExaggerationError
from openTSNE.schedules import cosine_schedule, linear_schedule

TSNE = partial(
    openTSNE.TSNE, neighbors="exact", negative_gradient_method="bh", random_state=0
)


class RecordState:
    def __init__(self, stop_at=None):
        self.states = []
        self.stop_at = stop_at

    def __call__(self, state):
        self.states.append(state)
        return self.stop_at is not None and state.iteration == self.stop_at


class TestScheduleHelpers(unittest.TestCase):
    def test_endpoints_and_length(self):
        for schedule in (cosine_schedule, linear_schedule):
            with self.subTest(schedule=schedule.__name__):
                values = schedule(12, 1, 250)
                self.assertEqual(values.shape, (250,))
                self.assertEqual(values[0], 12)
                self.assertEqual(values[-1], 1)
                self.assertTrue(np.all(np.diff(values) < 0))

    def test_degenerate_lengths(self):
        for schedule in (cosine_schedule, linear_schedule):
            with self.subTest(schedule=schedule.__name__):
                np.testing.assert_array_equal(schedule(12, 1, 1), [12])
                self.assertEqual(schedule(12, 1, 0).shape, (0,))

    def test_invalid_n_iter(self):
        for schedule in (cosine_schedule, linear_schedule):
            for n_iter in (-1, 2.5):
                with self.subTest(schedule=schedule.__name__, n_iter=n_iter):
                    with self.assertRaises(ValueError):
                        schedule(12, 1, n_iter)


class TestExaggerationSchedule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        random_state = np.random.RandomState(0)
        cls.x = np.vstack(
            (random_state.normal(+1, 1, (100, 4)), random_state.normal(-1, 1, (100, 4)))
        )
        cls.x_test = random_state.normal(0, 1, (25, 4))

    def setUp(self):
        self.embedding = TSNE().prepare_initial(self.x)
        self.P0 = self.embedding.affinities.P.copy()

    def assert_P_restored(self):
        P = self.embedding.affinities.P
        np.testing.assert_array_equal(P.indices, self.P0.indices)
        np.testing.assert_allclose(P.data, self.P0.data, rtol=1e-12, atol=0)

    def test_constant_schedule_matches_scalar(self):
        def run(exaggeration):
            # Un-exaggerating P after a run may change its last bits, so each
            # run starts from the same affinities
            self.embedding.affinities.P.data[:] = self.P0.data
            return self.embedding.optimize(30, exaggeration=exaggeration)

        scalar = run(12)
        np.testing.assert_array_equal(scalar, run(np.full(30, 12)))
        np.testing.assert_array_equal(scalar, run([12] * 30))

    def test_callbacks_see_per_iteration_values(self):
        n = self.x.shape[0]
        schedule = cosine_schedule(12, 1, 20)
        recorder = RecordState()
        self.embedding.optimize(
            20,
            exaggeration=schedule,
            momentum=0.7,
            callbacks=[recorder],
            callbacks_every_iters=1,
        )
        self.assertEqual(len(recorder.states), 20)
        np.testing.assert_array_equal(
            [s.exaggeration for s in recorder.states], schedule
        )
        np.testing.assert_allclose(
            [s.learning_rate for s in recorder.states], n / schedule
        )
        self.assertTrue(all(s.momentum == 0.7 for s in recorder.states))

    def test_explicit_learning_rate_is_not_rescaled(self):
        recorder = RecordState()
        self.embedding.optimize(
            10,
            exaggeration=cosine_schedule(12, 1, 10),
            learning_rate=50,
            callbacks=[recorder],
            callbacks_every_iters=1,
        )
        self.assertTrue(all(s.learning_rate == 50 for s in recorder.states))

    def test_learning_rate_schedule(self):
        rates = linear_schedule(200, 100, 10)
        recorder = RecordState()
        self.embedding.optimize(
            10, learning_rate=rates, callbacks=[recorder], callbacks_every_iters=1
        )
        np.testing.assert_array_equal([s.learning_rate for s in recorder.states], rates)

    def test_affinities_restored_after_schedule(self):
        self.embedding.optimize(250, exaggeration=cosine_schedule(12, 1, 250))
        self.assert_P_restored()
        self.embedding.optimize(50, exaggeration=linear_schedule(1, 4, 50))
        self.assert_P_restored()

    def test_affinities_restored_after_interrupt(self):
        with self.assertRaises(openTSNE.OptimizationInterrupt):
            self.embedding.optimize(
                50,
                exaggeration=cosine_schedule(12, 2, 50),
                callbacks=[RecordState(stop_at=17)],
                callbacks_every_iters=1,
                propagate_exception=True,
            )
        self.assert_P_restored()

    def test_affinities_restored_after_any_exception(self):
        # Ctrl-C raises a `KeyboardInterrupt`
        for exception in (KeyboardInterrupt, RuntimeError):
            with self.subTest(exception=exception.__name__):

                def fail(state):
                    raise exception

                with self.assertRaises(exception):
                    self.embedding.optimize(
                        10, exaggeration=12, callbacks=fail, callbacks_every_iters=5
                    )
                self.assert_P_restored()

    def test_error_is_corrected_for_current_exaggeration(self):
        # The callback raises if the KL divergence does not match the true one
        self.embedding.optimize(
            30,
            exaggeration=cosine_schedule(12, 1, 30),
            callbacks=[VerifyExaggerationError(self.embedding)],
            callbacks_every_iters=1,
        )

    def test_wrong_length_raises_and_leaves_affinities_intact(self):
        for exaggeration in ([12] * 19, [12] * 21, np.full((20, 1), 12), []):
            with self.subTest(length=np.shape(exaggeration)):
                with self.assertRaises(ValueError):
                    self.embedding.optimize(20, exaggeration=exaggeration)
                np.testing.assert_array_equal(
                    self.embedding.affinities.P.data, self.P0.data
                )

    def test_non_positive_exaggeration_raises(self):
        for exaggeration in (0, -1, [12, 0, 1]):
            with self.subTest(exaggeration=exaggeration):
                with self.assertRaises(ValueError):
                    self.embedding.optimize(
                        np.size(exaggeration), exaggeration=exaggeration
                    )
                np.testing.assert_array_equal(
                    self.embedding.affinities.P.data, self.P0.data
                )

    def test_learned_dof_warns_only_if_schedule_exaggerates(self):
        embedding = TSNE(dof="auto").prepare_initial(self.x)
        with self.assertWarns(UserWarning):
            embedding.optimize(5, exaggeration=linear_schedule(2, 1, 5))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            embedding.optimize(5, exaggeration=np.ones(5))

    def test_tsne_fit_with_early_exaggeration_schedule(self):
        tsne = TSNE(
            early_exaggeration_iter=50,
            early_exaggeration=cosine_schedule(12, 1, 50),
            n_iter=50,
            exaggeration=1,
        )
        embedding = tsne.fit(self.x)
        self.assertFalse(np.any(np.isnan(embedding)))
        np.testing.assert_allclose(
            embedding.affinities.P.data, self.P0.data, rtol=1e-12, atol=0
        )

    def test_tsne_auto_early_exaggeration_uses_schedule_maximum(self):
        tsne = TSNE(n_iter=10, exaggeration=linear_schedule(20, 1, 10))
        self.assertEqual(tsne.early_exaggeration, 20)
        tsne = TSNE(n_iter=10, exaggeration=linear_schedule(4, 1, 10))
        self.assertEqual(tsne.early_exaggeration, 12)

    def test_tsne_rejects_wrong_schedule_length(self):
        with self.assertRaises(ValueError):
            TSNE(early_exaggeration_iter=250, early_exaggeration=cosine_schedule(12, 1, 200))
        with self.assertRaises(ValueError):
            TSNE(n_iter=500, exaggeration=cosine_schedule(4, 1, 250))

    def test_transform_with_schedule(self):
        embedding = TSNE(early_exaggeration_iter=20, n_iter=20).fit(self.x)
        partial_embedding = embedding.transform(
            self.x_test,
            early_exaggeration_iter=10,
            early_exaggeration=linear_schedule(4, 1.5, 10),
            n_iter=10,
        )
        self.assertFalse(np.any(np.isnan(partial_embedding)))
