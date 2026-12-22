from functools import wraps
from time import time
import warnings
import numpy as np


class Timer:
    def __init__(self, message, verbose=False):
        self.message = message
        self.start_time = time()
        self.verbose = verbose

    def __enter__(self):
        if self.verbose:
            print("===>", self.message)

    def __exit__(self, *args):
        end_time = time()
        if self.verbose:
            print("   --> Time elapsed: %.2f seconds" % (end_time - self.start_time))


def deprecate_parameter(parameter):
    def wrapper(f):
        @wraps(f)
        def func(*args, **kwargs):
            if parameter in kwargs:
                warnings.warn(
                    f"The parameter `{parameter}` has been deprecated and will be "
                    f"removed in future versions",
                    category=FutureWarning,
                )
            return f(*args, **kwargs)
        return func
    return wrapper


def is_package_installed(libname):
    """Check whether a python package is installed."""
    import importlib

    try:
        importlib.import_module(libname)
        return True
    except ImportError:
        return False


def clip_points_to_ball(points, radius, inplace=False, center=0):
    """Move points outside of a ball to the closest point on its boundary.

    The ball has as many dimensions as the points: an interval in 1-D, a disc in
    2-D. Points inside of it are left as they are.

    Parameters
    ----------
    points: np.ndarray
        An array of shape (n_points, n_dims).
    radius: float
    inplace: bool
    center: Union[float, np.ndarray]
        One coordinate for each dimension, or a single one for all of them.

    Returns
    -------
    np.ndarray
        The clipped points.
    np.ndarray
        A boolean mask of shape (n_points,), marking the points that were moved.

    """
    if not inplace:
        points = points.copy()

    offsets = np.asarray(points) - center
    r = np.linalg.norm(offsets, axis=1)
    mask = r > radius
    points[mask] = center + offsets[mask] * (radius / r[mask])[:, None]

    return points, mask
