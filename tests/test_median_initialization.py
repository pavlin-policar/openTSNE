import numpy as np

from openTSNE.initialization import median


def test_median_complete_and_missing_neighbors():
    embedding = np.array([[7, 2], [1, 3], [9, 5], [2, 0]], dtype=float)
    original = embedding.copy()
    for neighbors in (
        np.array([[0, 1, 2], [3, 0, 1]]),
        np.array([[3, 0], [1, 2]]),
        np.array([[0, -1], [1, 2]]),
    ):
        positions = embedding[neighbors]
        positions[neighbors < 0] = np.nan
        result = median(embedding, neighbors)
        np.testing.assert_array_equal(result, np.nanmedian(positions, axis=1))
        assert result.flags.c_contiguous
        np.testing.assert_array_equal(embedding, original)

    embedding[0, 0] = np.nan
    np.testing.assert_array_equal(median(embedding, np.array([[0, 1]])), [[1, 2.5]])
