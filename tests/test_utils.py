import unittest
import numpy as np

from openTSNE.utils import clip_point_to_disc


class TestClipping(unittest.TestCase):
    def test_clip_preserves_interior_points(self):
        x = np.array([[1.0, 0.0], [0.0, 0.0], [3.0, 4.0]])
        clipped, mask = clip_point_to_disc(x, 2)
        np.testing.assert_array_equal(clipped[:2], x[:2])
        np.testing.assert_allclose(clipped[2], [1.2, 1.6])
        np.testing.assert_array_equal(mask, [False, False, True])
        np.testing.assert_array_equal(x[2], [3.0, 4.0])

    def test_clip_is_idempotent(self):
        rng = np.random.RandomState(0)
        for dtype in (np.float32, np.float64):
            x = rng.uniform(-10, 10, (1000, 2)).astype(dtype)
            clipped, _ = clip_point_to_disc(x, 2)
            self.assertTrue(np.all(np.hypot(clipped[:, 0], clipped[:, 1]) <= 2))
            again, mask = clip_point_to_disc(clipped, 2)
            np.testing.assert_array_equal(again, clipped)
            self.assertFalse(mask.any())

    def test_clip_infinite_coordinates(self):
        x = np.array([[np.inf, 1.0], [-np.inf, np.inf]])
        clipped, mask = clip_point_to_disc(x, 2)
        np.testing.assert_allclose(
            clipped, [[2, 0], [-np.sqrt(2), np.sqrt(2)]], atol=1e-14
        )
        self.assertTrue(mask.all())

    def test_circular_clip_do_nothing(self):
        x = np.array([[0, 1], [1, 0], [0.05, 0.05]], dtype=np.float64)
        x_clipped, mask = clip_point_to_disc(x, 1)
        np.testing.assert_almost_equal(x, x_clipped)
        np.testing.assert_almost_equal(mask, [0, 0, 0])

    def test_circular_clip_do_clipping1(self):
        x = np.array([[0, 1], [5, 0], [0.05, 0.05]], dtype=np.float64)
        x_clipped, mask = clip_point_to_disc(x, 1)
        np.testing.assert_almost_equal([[0, 1], [1, 0], [0.05, 0.05]], x_clipped)
        np.testing.assert_almost_equal(mask, [0, 1, 0])

    def test_circular_clip_do_clipping2(self):
        x = np.array([[0, 1], [1, 0], [1, 1]], dtype=np.float64)
        x_clipped, mask = clip_point_to_disc(x, 1)
        v = np.cos(np.radians(45))
        np.testing.assert_almost_equal([[0, 1], [1, 0], [v, v]], x_clipped)
        np.testing.assert_almost_equal(mask, [0, 0, 1])
