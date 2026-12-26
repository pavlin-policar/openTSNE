import numpy as np

from openTSNE.initialization import jitter, rescale


def test_integer_initialization():
    x = np.array([[1, 2], [3, 4]])
    np.testing.assert_allclose(rescale(x), rescale(x.astype(float)))
    expected = jitter(x.astype(float), random_state=1)
    np.testing.assert_allclose(jitter(x, random_state=1), expected)
    np.testing.assert_array_equal(x, [[1, 2], [3, 4]])
