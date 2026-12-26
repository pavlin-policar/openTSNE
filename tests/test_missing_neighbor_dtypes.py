import numpy as np

from openTSNE.nearest_neighbors import _mark_missing_neighbors


def test_missing_neighbor_dtypes():
    indices = np.array([[1, 1, 2]], dtype=np.uint32)
    distances = np.array([[1, 1, 3]], dtype=int)
    ids, dists = _mark_missing_neighbors(indices, distances, 3, "test")
    np.testing.assert_array_equal(ids, [[1, 2, -1]])
    np.testing.assert_array_equal(dists, [[1, 3, np.inf]])
    np.testing.assert_array_equal(indices, [[1, 1, 2]])
    np.testing.assert_array_equal(distances, [[1, 1, 3]])
