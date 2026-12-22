"""Per-iteration parameter schedules.

Each function returns a 1-D array with one value per iteration, which can be
passed wherever openTSNE accepts a per-iteration value, e.g. as
``exaggeration`` or ``early_exaggeration``. The array's length must match the
number of iterations of the phase it is used in.

Examples
--------
Decay the exaggeration smoothly from 12 to 1 over the early exaggeration
phase instead of switching abruptly:

>>> from openTSNE import TSNE
>>> from openTSNE.schedules import cosine_schedule
>>> tsne = TSNE(
...     early_exaggeration_iter=250,
...     early_exaggeration=cosine_schedule(12, 1, 250),
...     exaggeration=1,
... )

"""
import numpy as np


def _check_n_iter(n_iter):
    if not isinstance(n_iter, (int, np.integer)) or n_iter < 0:
        raise ValueError(
            "`n_iter` must be a non-negative integer. Got `%r`." % (n_iter,)
        )


def linear_schedule(start, end, n_iter):
    """Interpolate linearly from ``start`` to ``end``.

    Parameters
    ----------
    start: float
        The value at the first iteration.
    end: float
        The value at the last iteration.
    n_iter: int
        The number of iterations. A single iteration takes the value ``start``.

    Returns
    -------
    np.ndarray
        An array of length ``n_iter``, starting at ``start`` and ending at
        ``end``.

    """
    _check_n_iter(n_iter)
    t = np.linspace(0, 1, n_iter)
    return start + (end - start) * t


def cosine_schedule(start, end, n_iter):
    """Interpolate from ``start`` to ``end`` along half a cosine period.

    The values change slowly near both ends and fastest in the middle.

    Parameters
    ----------
    start: float
        The value at the first iteration.
    end: float
        The value at the last iteration.
    n_iter: int
        The number of iterations. A single iteration takes the value ``start``.

    Returns
    -------
    np.ndarray
        An array of length ``n_iter``, starting at ``start`` and ending at
        ``end``.

    """
    _check_n_iter(n_iter)
    t = np.linspace(0, 1, n_iter)
    return end + (start - end) * (1 + np.cos(np.pi * t)) / 2
