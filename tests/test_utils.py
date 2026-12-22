import unittest
import numpy as np

from openTSNE.utils import clip_points_to_ball


class TestClipping(unittest.TestCase):
    def test_circular_clip_do_nothing(self):
        x = np.array([[0, 1], [1, 0], [0.05, 0.05]], dtype=np.float64)
        x_clipped, mask = clip_points_to_ball(x, 1)
        np.testing.assert_almost_equal(x, x_clipped)
        np.testing.assert_almost_equal(mask, [0, 0, 0])

    def test_circular_clip_do_clipping1(self):
        x = np.array([[0, 1], [5, 0], [0.05, 0.05]], dtype=np.float64)
        x_clipped, mask = clip_points_to_ball(x, 1)
        np.testing.assert_almost_equal([[0, 1], [1, 0], [0.05, 0.05]], x_clipped)
        np.testing.assert_almost_equal(mask, [0, 1, 0])

    def test_circular_clip_do_clipping2(self):
        x = np.array([[0, 1], [1, 0], [1, 1]], dtype=np.float64)
        x_clipped, mask = clip_points_to_ball(x, 1)
        v = np.cos(np.radians(45))
        np.testing.assert_almost_equal([[0, 1], [1, 0], [v, v]], x_clipped)
        np.testing.assert_almost_equal(mask, [0, 0, 1])

    def test_circular_clip_around_center(self):
        x = np.array([[10.3, -5.1], [15, -5], [10, -9]], dtype=np.float64)
        x_clipped, mask = clip_points_to_ball(x, 1, center=(10, -5))
        np.testing.assert_array_equal(x_clipped[0], x[0])
        np.testing.assert_almost_equal([[11, -5], [10, -6]], x_clipped[1:])
        np.testing.assert_almost_equal(mask, [0, 1, 1])

    def test_clip_in_other_dimensions(self):
        interval = np.array([[-7], [2.5], [9]], dtype=np.float64)
        x_clipped, mask = clip_points_to_ball(interval, 2, center=3)
        np.testing.assert_almost_equal([[1], [2.5], [5]], x_clipped)
        np.testing.assert_array_equal(mask, [True, False, True])

        ball = np.array([[1, 2, 13], [1, 2, 4], [4, 2, 7]], dtype=np.float64)
        x_clipped, mask = clip_points_to_ball(ball, 2, center=(1, 2, 3))
        v = np.array([3, 0, 4]) / 5 * 2
        np.testing.assert_almost_equal(
            [[1, 2, 5], [1, 2, 4], [1 + v[0], 2, 3 + v[2]]], x_clipped
        )
        np.testing.assert_array_equal(mask, [True, False, True])

    def test_clip_inplace(self):
        for inplace in (False, True):
            with self.subTest(inplace=inplace):
                x = np.array([[5.0, 0.0]])
                x_clipped, _ = clip_points_to_ball(x, 1, inplace=inplace)
                self.assertEqual(x_clipped is x, inplace)
                np.testing.assert_almost_equal(x_clipped, [[1, 0]])
                np.testing.assert_almost_equal(x, [[1 if inplace else 5, 0]])
