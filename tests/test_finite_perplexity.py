import numpy as np

from openTSNE.affinity import MultiscaleMixture, PerplexityBasedNN


def test_finite_perplexity():
    for value in (np.nan, np.inf, -np.inf):
        with np.testing.assert_raises(ValueError):
            PerplexityBasedNN.check_perplexity(value, 30)
        with np.testing.assert_raises(ValueError):
            MultiscaleMixture.check_perplexities(None, [2, value], 30)
