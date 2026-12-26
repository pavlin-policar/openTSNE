import logging
import warnings

import numpy as np
from scipy.spatial.distance import cdist
from sklearn import neighbors
from sklearn.utils import check_random_state

from openTSNE import utils

log = logging.getLogger(__name__)


def _exclude_self(indices, distances):
    """Remove each point from its own list of ``k + 1`` nearest neighbors.

    Row ``i`` of ``indices`` and ``distances`` holds the neighbors of point
    ``i``. The point itself need not be the first result: duplicate points
    are at distance zero, and under the inner product a point need not be its
    own nearest neighbor. Rows that do not contain the point itself drop their
    furthest result.

    Exactly one entry is removed from each row. Approximate indices can list
    the same neighbor more than once (e.g. pynndescent under a non-metric
    distance), in which case only the first occurrence of the point is removed.

    Returns
    -------
    indices: np.ndarray
    distances: np.ndarray
        Both of shape ``(n_samples, k)``.

    """
    n_samples, k = indices.shape[0], indices.shape[1] - 1
    is_self = indices == np.arange(n_samples)[:, None]
    drop = np.where(is_self.any(axis=1), is_self.argmax(axis=1), k)
    keep = np.ones_like(is_self)
    keep[np.arange(n_samples), drop] = False
    return indices[keep].reshape(n_samples, k), distances[keep].reshape(n_samples, k)


def _replace_failed_neighbors(indices, distances, failed, random_state, verbose, library):
    """Let the points an approximate index found too few neighbors for group
    together.

    NN-descent indices mark missing neighbors with ``-1``. The rows selected by
    the boolean mask ``failed`` get random neighbors drawn from the failed
    points themselves, at distance one, so that these points form a cluster in
    the embedding. ``indices`` and ``distances`` are modified in place.

    """
    n_failed = np.sum(failed)
    if n_failed == 0:
        return

    message = (
        f"`{library}` failed to find neighbors for some of the points. As a "
        f"workaround, openTSNE considers all such points similar to each other, "
        f"so they will likely form a cluster in the embedding."
    )
    if verbose:
        opt = np.get_printoptions()
        np.set_printoptions(threshold=np.inf)
        warnings.warn(
            f"{message} The indices of the failed points are:\n{np.where(failed)[0]}"
        )
        np.set_printoptions(**opt)
    else:
        warnings.warn(
            f"{message} Run with verbose=True, to see indices of the failed points."
        )

    distances[failed] = 1
    rs = check_random_state(random_state)
    fake_indices = rs.choice(n_failed, size=n_failed * indices.shape[1], replace=True)
    fake_indices = np.where(failed)[0][fake_indices]
    indices[failed] = np.reshape(fake_indices, (n_failed, indices.shape[1]))


def _mark_missing_neighbors(indices, distances, n_samples, library, skip=None):
    """Mark the neighbors a nearest neighbor search did not find.

    Entries with an index outside the data or a non-finite distance, and
    repeats of an index listed earlier in the row, are treated as missing.
    Repeats come from NN-descent searches. Such a search cannot leave the
    component of the search graph it starts in, so it finds fewer than ``k``
    neighbors for points in components of fewer than ``k`` points. The slots
    it cannot fill have an infinite distance. rinnd leaves their index at
    ``-1``; pynndescent maps it through its vertex order, which turns it into
    a copy of a valid index.

    Missing neighbors get index ``-1`` and distance ``inf`` and are moved
    after the neighbors that were found, which keep their order. The rows of
    the boolean mask ``skip`` are not counted in the logged summary.

    """
    indices, distances = np.asarray(indices), np.asarray(distances)
    missing = (indices < 0) | (indices >= n_samples) | ~np.isfinite(distances)
    ordered = np.sort(indices, axis=1)
    repeated = np.any(ordered[:, 1:] == ordered[:, :-1], axis=1)
    incomplete = np.any(missing, axis=1) | repeated
    if not incomplete.any():
        return indices, distances

    # The missing-neighbor sentinels require signed indices and floating distances.
    if np.issubdtype(indices.dtype, np.unsignedinteger):
        indices = indices.astype(np.int64)
    else:
        indices = indices.copy()
    if np.issubdtype(distances.dtype, np.integer):
        distances = distances.astype(float)
    else:
        distances = distances.copy()
    for i in np.flatnonzero(incomplete):
        row_missing = missing[i]
        found = np.flatnonzero(~row_missing)
        _, first = np.unique(indices[i, found], return_index=True)
        row_missing[np.delete(found, first)] = True
        order = np.argsort(row_missing, kind="stable")
        row_missing = row_missing[order]
        indices[i] = np.where(row_missing, -1, indices[i, order])
        distances[i] = np.where(row_missing, np.inf, distances[i, order])

    n_incomplete = np.sum(incomplete if skip is None else incomplete & ~skip)
    if n_incomplete > 0:
        log.info(
            f"`{library}` found fewer neighbors than requested for {n_incomplete} "
            f"points; their missing neighbors are marked with index -1."
        )

    return indices, distances


class KNNIndex:
    VALID_METRICS = []
    supports_callable = False

    def __init__(
        self,
        data,
        k,
        metric="euclidean",
        metric_params=None,
        n_jobs=1,
        random_state=None,
        verbose=False,
        knn_kwargs=None,
    ):
        self.data = data
        self.n_samples = data.shape[0]
        self.k = k
        self.metric = self.check_metric(metric)
        self.metric_params = metric_params
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose
        self.knn_kwargs = knn_kwargs

        self.index = None

    def build(self):
        """Build the nearest neighbor index on the training data.

        Builds an index on the training data and computes the nearest neighbors
        on the training data.

        Returns
        -------
        indices: np.ndarray
        distances: np.ndarray
            Approximate indices can find fewer than ``k`` neighbors for some
            points; the missing ones are at the end of the row, with index
            ``-1`` and distance ``inf``.

        """

    def query(self, query, k):
        """Query the index with new points.

        Finds k nearest neighbors from the training data to each row of the
        query data.

        Parameters
        ----------
        query: array_like
        k: int

        Returns
        -------
        indices: np.ndarray
        distances: np.ndarray
            Missing neighbors are marked as in :meth:`build`.

        """

    def check_metric(self, metric):
        """Check that the metric is supported by the KNNIndex instance."""
        if callable(metric):
            if not self.supports_callable:
                raise ValueError(
                    f"`{self.__class__.__name__}` does not support callable "
                    f"metrics. Please choose one of the supported metrics: "
                    f"{', '.join(self.VALID_METRICS)} or use one of the KNN "
                    f"methods that supports callable metrics: `exact` and "
                    f"`pynndescent`. You may first need to install pynndescent "
                    f"(pip install pynndescent)."
                )
        elif metric not in self.VALID_METRICS:
            raise ValueError(
                f"`{self.__class__.__name__}` does not support the `{metric}` "
                f"metric. Please choose one of the supported metrics: "
                f"{', '.join(self.VALID_METRICS)}."
            )

        return metric


class Sklearn(KNNIndex):
    VALID_METRICS = [
        "braycurtis",
        "canberra",
        "chebyshev",
        "cityblock",
        "dice",
        "euclidean",
        "hamming",
        "haversine",
        "infinity",
        "jaccard",
        "kulsinski",
        "l1",
        "l2",
        "mahalanobis",
        "manhattan",
        "matching",
        "minkowski",
        "p",
        "pyfunc",
        "rogerstanimoto",
        "russellrao",
        "seuclidean",
        "sokalmichener",
        "sokalsneath",
        "wminkowski",
    ] + ["cosine"]  # our own workaround implementation
    supports_callable = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__data = None

    def build(self):
        data, k = self.data, self.k

        timer = utils.Timer(
            f"Finding {k} nearest neighbors using exact search using "
            f"{self.metric} distance...",
            verbose=self.verbose,
        )
        timer.__enter__()

        if self.metric == "cosine":
            # The nearest neighbor ranking for cosine distance is the same as
            # for euclidean distance on normalized data
            effective_metric = "euclidean"
            effective_data = data.copy()
            effective_data = (
                effective_data / np.linalg.norm(effective_data, axis=1)[:, None]
            )
            # In order to properly compute cosine distances when querying the
            # index, we need to store the original data
            self.__data = data
        else:
            effective_metric = self.metric
            effective_data = data

        knn_kwargs_ = dict(algorithm="auto")
        if self.knn_kwargs is not None:
            knn_kwargs_.update(self.knn_kwargs)

        self.index = neighbors.NearestNeighbors(
            metric=effective_metric,
            metric_params=self.metric_params,
            n_jobs=self.n_jobs,
            **knn_kwargs_,
        )
        self.index.fit(effective_data)

        # Return the nearest neighbors in the training set
        distances, indices = self.index.kneighbors(n_neighbors=k)

        # If using cosine distance, the computed distances will be wrong and
        # need to be recomputed
        if self.metric == "cosine":
            distances = np.vstack(
                [
                    cdist(np.atleast_2d(x), data[idx], metric="cosine")
                    for x, idx in zip(data, indices)
                ]
            )

        timer.__exit__()

        return indices, distances

    def query(self, query, k):
        timer = utils.Timer(
            f"Finding {k} nearest neighbors in existing embedding using exact search...",
            self.verbose,
        )
        timer.__enter__()

        # The nearest neighbor ranking for cosine distance is the same as for
        # euclidean distance on normalized data
        if self.metric == "cosine":
            effective_data = query.copy()
            effective_data = (
                effective_data / np.linalg.norm(effective_data, axis=1)[:, None]
            )
        else:
            effective_data = query

        distances, indices = self.index.kneighbors(effective_data, n_neighbors=k)

        # If using cosine distance, the computed distances will be wrong and
        # need to be recomputed
        if self.metric == "cosine":
            if self.__data is None:
                raise RuntimeError(
                    "The original data was unavailable when querying cosine "
                    "distance. Did you change the distance metric after "
                    "building the index? Please rebuild the index using cosine "
                    "similarity."
                )
            distances = np.vstack(
                [
                    cdist(np.atleast_2d(x), self.__data[idx], metric="cosine")
                    for x, idx in zip(query, indices)
                ]
            )

        timer.__exit__()

        return indices, distances


class Annoy(KNNIndex):
    VALID_METRICS = [
        "cosine",
        "euclidean",
        "manhattan",
        "hamming",
        "dot",
        "l1",
        "l2",
        "taxicab",
    ]

    def build(self):
        data, k = self.data, self.k

        timer = utils.Timer(
            f"Finding {k} nearest neighbors using Annoy approximate search using "
            f"{self.metric} distance...",
            verbose=self.verbose,
        )
        timer.__enter__()

        from openTSNE.dependencies.annoy import AnnoyIndex

        N = data.shape[0]

        annoy_metric = self.metric
        annoy_aliases = {
            "cosine": "angular",
            "l1": "manhattan",
            "l2": "euclidean",
            "taxicab": "manhattan",
        }
        if annoy_metric in annoy_aliases:
            annoy_metric = annoy_aliases[annoy_metric]

        self.index = AnnoyIndex(data.shape[1], annoy_metric)

        random_state = check_random_state(self.random_state)
        self.index.set_seed(random_state.randint(np.iinfo(np.int32).max))

        for i in range(N):
            self.index.add_item(i, data[i])

        # Number of trees. FIt-SNE uses 50 by default.
        knn_kwargs_ = {"n_trees": 50}
        if self.knn_kwargs is not None:
            knn_kwargs_.update(self.knn_kwargs)

        self.index.build(n_jobs=self.n_jobs, **knn_kwargs_)

        # Return the nearest neighbors in the training set, which include the
        # query points themselves
        # Annoy can return fewer neighbors than requested; the slots it does
        # not fill stay missing
        distances = np.full((N, k + 1), np.inf)
        indices = np.full((N, k + 1), -1)

        def getnns(i):
            nns, dists = self.index.get_nns_by_item(i, k + 1, include_distances=True)
            indices[i, :len(nns)] = nns
            distances[i, :len(nns)] = self._convert_distances(np.asarray(dists))

        if self.n_jobs == 1:
            for i in range(N):
                getnns(i)
        else:
            from joblib import Parallel, delayed

            Parallel(n_jobs=self.n_jobs, require="sharedmem")(
                delayed(getnns)(i) for i in range(N)
            )

        timer.__exit__()

        indices, distances = _exclude_self(indices, distances)
        return _mark_missing_neighbors(indices, distances, N, "annoy")

    def query(self, query, k):
        timer = utils.Timer(
            f"Finding {k} nearest neighbors in existing embedding using Annoy "
            f"approximate search...",
            self.verbose,
        )
        timer.__enter__()

        N = query.shape[0]
        distances = np.full((N, k), np.inf)
        indices = np.full((N, k), -1)

        def getnns(i):
            nns, dists = self.index.get_nns_by_vector(
                query[i], k, include_distances=True
            )
            indices[i, :len(nns)] = nns
            distances[i, :len(nns)] = self._convert_distances(np.asarray(dists))

        if self.n_jobs == 1:
            for i in range(N):
                getnns(i)
        else:
            from joblib import Parallel, delayed

            Parallel(n_jobs=self.n_jobs, require="sharedmem")(
                delayed(getnns)(i) for i in range(N)
            )

        timer.__exit__()

        return _mark_missing_neighbors(indices, distances, self.n_samples, "annoy")

    def _convert_distances(self, distances):
        """Convert distances reported by Annoy to the scale of the metric."""
        if self.metric == "cosine":
            # Annoy's angular distance is the euclidean distance between the
            # normalized vectors, sqrt(2 - 2 cos)
            return distances ** 2 / 2
        if self.metric == "dot":
            # Annoy ranks by the largest inner product and reports the inner
            # product itself, a similarity. One minus the inner product is a
            # distance for normalized data, matching HNSW and pynndescent.
            return 1 - distances
        return distances

    def __getstate__(self):
        import base64

        d = dict(self.__dict__)
        # If the index is not None, we want to save the encoded index. We
        # serialize it in memory rather than through `AnnoyIndex.save`, which
        # leaves the index memory-mapped onto the file it wrote. A temporary
        # file that is still mapped can't be deleted on Windows or NFS (#210).
        if self.index is not None:
            d["b64_index"] = base64.b64encode(self.index.serialize())
            del d["index"]

        return d

    def __setstate__(self, state):
        import base64

        from openTSNE.dependencies.annoy import AnnoyIndex

        # If a base64 index is given, we have to load the index
        if "b64_index" in state:
            assert "index" not in state
            b64_index = state["b64_index"]
            del state["b64_index"]

            annoy_metric = state["metric"]
            annoy_aliases = {
                "cosine": "angular",
                "l1": "manhattan",
                "l2": "euclidean",
                "taxicab": "manhattan",
            }
            if annoy_metric in annoy_aliases:
                annoy_metric = annoy_aliases[annoy_metric]

            # `b64_index` holds the bytes of an Annoy index file, which is what
            # `deserialize` reads. Unlike `AnnoyIndex.load`, it copies them
            # into memory instead of mapping a file that we'd have to delete.
            self.index = AnnoyIndex(state["data"].shape[1], annoy_metric)
            self.index.deserialize(base64.b64decode(b64_index))

        self.__dict__.update(state)


class NNDescent(KNNIndex):
    VALID_METRICS = [
        "euclidean",
        "l2",
        "sqeuclidean",
        "manhattan",
        "taxicab",
        "l1",
        "chebyshev",
        "linfinity",
        "linfty",
        "linf",
        "minkowski",
        "seuclidean",
        "standardised_euclidean",
        "wminkowski",
        "weighted_minkowski",
        "mahalanobis",
        "canberra",
        "cosine",
        "dot",
        "correlation",
        "haversine",
        "braycurtis",
        "spearmanr",
        "tsss",
        "true_angular",
        "hellinger",
        "kantorovich",
        "wasserstein",
        "wasserstein_1d",
        "wasserstein-1d",
        "kantorovich-1d",
        "kantorovich_1d",
        "circular_kantorovich",
        "circular_wasserstein",
        "sinkhorn",
        "jensen-shannon",
        "jensen_shannon",
        "symmetric-kl",
        "symmetric_kl",
        "symmetric_kullback_liebler",
        "hamming",
        "jaccard",
        "dice",
        "matching",
        "kulsinski",
        "rogerstanimoto",
        "russellrao",
        "sokalsneath",
        "sokalmichener",
        "yule",
        "bit_hamming",
        "bit_jaccard",
    ]
    supports_callable = True

    def __init__(self, *args, **kwargs):
        try:
            import pynndescent  # pylint: disable=unused-import,unused-variable
        except ImportError:
            raise ImportError(
                "Please install pynndescent: `conda install -c conda-forge "
                "pynndescent` or `pip install pynndescent`."
            )
        super().__init__(*args, **kwargs)

    def check_metric(self, metric):
        import pynndescent

        # Metrics that newer pynndescent releases add (e.g. ``direct_cosine`` and
        # ``inner_product`` in 0.7) are not offered here and need no warning; only
        # warn if pynndescent no longer provides a metric that openTSNE accepts.
        if not set(self.VALID_METRICS) <= set(pynndescent.distances.named_distances):
            warnings.warn(
                "`pynndescent` has recently changed which distance metrics are supported, "
                "and `openTSNE.nearest_neighbors` has not been updated. Please notify the "
                "developers of this change."
            )

        if callable(metric):
            from numba.core.registry import CPUDispatcher

            if not isinstance(metric, CPUDispatcher):
                warnings.warn(
                    f"`pynndescent` requires callable metrics to be "
                    f"compiled with `numba`, but `{metric.__name__}` is not compiled. "
                    f"`openTSNE.nearest_neighbors.NNDescent` "
                    f"will attempt to compile the function. "
                    f"If this results in an error, then the function may not be "
                    f"compatible with `numba.njit` and should be rewritten. "
                    f"Otherwise, set `neighbors`='exact' to use `scikit-learn` "
                    f"for calculating nearest neighbors."
                )
                from numba import njit

                metric = njit(fastmath=True)(metric)

        return super().check_metric(metric)

    def build(self):
        data, k = self.data, self.k

        timer = utils.Timer(
            f"Finding {k} nearest neighbors using NN descent approximate search using "
            f"{self.metric} distance...",
            verbose=self.verbose,
        )
        timer.__enter__()

        # Numba takes a while to load up, so there's little point in loading it
        # unless we're actually going to use it
        import pynndescent

        # Will use query() only for k>15
        if k <= 15:
            n_neighbors_build = k + 1
        else:
            n_neighbors_build = 15

        knn_kwargs_ = {
            "n_trees": 5 + int(round((self.data.shape[0]) ** 0.5 / 20)),
            "n_iters": max(5, int(round(np.log2(self.data.shape[0])))),
            "max_candidates": 60,
        }
        if self.knn_kwargs is not None:
            knn_kwargs_.update(self.knn_kwargs)

        self.index = pynndescent.NNDescent(
            data,
            n_neighbors=n_neighbors_build,
            metric=self.metric,
            metric_kwds=self.metric_params,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=self.verbose > 1,
            **knn_kwargs_,
        )

        # -1 in indices means that pynndescent failed
        indices, distances = self.index.neighbor_graph
        mask = np.sum(indices == -1, axis=1) > 0

        if k > n_neighbors_build:
            indices, distances = self.index.query(data, k=k + 1)

        indices, distances = _mark_missing_neighbors(
            indices, distances, data.shape[0], "pynndescent", skip=mask
        )
        _replace_failed_neighbors(
            indices, distances, mask, self.random_state, self.verbose, "pynndescent"
        )

        timer.__exit__()

        # pynndescent returns float32 distances; the other indices return float64
        return _exclude_self(indices, distances.astype(np.float64))

    def query(self, query, k):
        timer = utils.Timer(
            f"Finding {k} nearest neighbors in existing embedding using NN Descent "
            f"approxmimate search...",
            self.verbose,
        )
        timer.__enter__()

        indices, distances = self.index.query(query, k=k)
        indices, distances = _mark_missing_neighbors(
            indices, distances, self.data.shape[0], "pynndescent"
        )

        timer.__exit__()

        return indices, distances.astype(np.float64)


class RINND(KNNIndex):
    """Approximate nearest neighbor search using nearest neighbor descent, as
    implemented in rinnd, a Rust implementation of the method in pynndescent.

    rinnd works on dense float32 data, so the data and queries are converted
    to float32 and sparse input is not supported. Distances are returned on
    the scale of the metric, as by pynndescent; ``dot`` gives one minus the
    inner product.

    The graph is built as by :class:`NNDescent`, with the same ``n_trees``,
    ``n_iters`` and ``max_candidates``: for ``k <= 15`` NN descent finds the
    ``k`` neighbors directly; for larger ``k`` it builds a 15-neighbor graph
    (counting each point itself), which is then searched for ``k`` neighbors of
    every point. A search cannot leave the component of the search graph it
    starts in, so it finds fewer than ``k`` neighbors for points in components
    of fewer than ``k`` points; the missing neighbors are marked as described
    in :meth:`KNNIndex.build`. Entries of ``knn_kwargs`` are passed to
    ``rinnd.RINND``, except ``epsilon``, the search expansion factor of these
    searches and of :meth:`query` (default 0.1; larger values are slower and
    more accurate).

    The graph depends on the number of threads, so results are reproducible
    with a fixed ``random_state`` only for a fixed ``n_jobs``. rinnd indices
    cannot be pickled: a pickled ``RINND`` keeps the data and rebuilds the
    index the first time it is queried.

    """
    # The rinnd metrics whose distances agree with scipy (or with pynndescent,
    # for the metrics scipy does not have); rinnd's ``true_angular`` and
    # ``tsss`` are on a different scale and are not offered.
    VALID_METRICS = [
        "euclidean",
        "l2",
        "sqeuclidean",
        "manhattan",
        "taxicab",
        "l1",
        "chebyshev",
        "linfinity",
        "linfty",
        "linf",
        "canberra",
        "braycurtis",
        "cosine",
        "dot",
        "correlation",
        "hellinger",
        "jensen-shannon",
        "jensen_shannon",
        "symmetric-kl",
        "symmetric_kl",
        "symmetric_kullback_liebler",
        "hamming",
        "jaccard",
        "dice",
        "matching",
        "kulsinski",
        "rogerstanimoto",
        "russellrao",
        "sokalsneath",
        "sokalmichener",
        "yule",
    ]

    def __init__(self, data, *args, **kwargs):
        import scipy.sparse as sp

        if sp.issparse(data):
            raise TypeError(
                "`RINND` does not support sparse data. Please use the "
                "`pynndescent` or `exact` nearest neighbor method instead."
            )
        super().__init__(data, *args, **kwargs)

    def build(self):
        k = self.k

        timer = utils.Timer(
            f"Finding {k} nearest neighbors using NN descent approximate search "
            f"(rinnd) using {self.metric} distance...",
            verbose=self.verbose,
        )
        timer.__enter__()

        n_samples = self.data.shape[0]
        # rinnd excludes each point from its own neighbors; openTSNE's NNDescent
        # builds a 15-neighbor graph including the point itself before querying
        n_neighbors_build = k if k <= 15 else 14
        params = {
            "n_trees": 5 + int(round(n_samples ** 0.5 / 20)),
            "n_iters": max(5, int(round(np.log2(n_samples)))),
            "max_candidates": 60,
        }
        params.update(self._index_kwargs())
        self._build_params = dict(
            params,
            metric=self.metric,
            n_neighbors=n_neighbors_build,
            random_state=check_random_state(self.random_state).randint(
                np.iinfo(np.int32).max
            ),
            n_jobs=self._num_threads(),
            verbose=self.verbose > 1,
        )
        data = self._float32_data()
        self.index = self._make_index(data)

        # -1 in the NN-descent graph means that rinnd failed
        indices, distances = self.index.neighbor_graph
        failed = np.any(indices == -1, axis=1)

        if k > n_neighbors_build:
            indices, distances = self._search(data, k + 1)
        else:
            # Put each point back in front of its neighbors, as in the query
            # results, so that `_exclude_self` removes it
            indices = np.hstack(
                [np.arange(n_samples, dtype=indices.dtype)[:, None], indices]
            )
            distances = np.hstack(
                [np.zeros((n_samples, 1), dtype=distances.dtype), distances]
            )

        indices, distances = _mark_missing_neighbors(
            indices, distances, n_samples, "rinnd", skip=failed
        )
        _replace_failed_neighbors(
            indices, distances, failed, self.random_state, self.verbose, "rinnd"
        )

        timer.__exit__()

        return _exclude_self(indices, distances.astype(np.float64))

    def query(self, query, k):
        timer = utils.Timer(
            f"Finding {k} nearest neighbors in existing embedding using NN descent "
            f"approximate search (rinnd)...",
            self.verbose,
        )
        timer.__enter__()

        if self.index is None:
            if getattr(self, "_build_params", None) is None:
                raise RuntimeError("The index must be built before it can be queried.")
            # Indices are not pickled; rebuild it as it was built
            self.index = self._make_index(self._float32_data())
        indices, distances = self._search(np.asarray(query, dtype=np.float32), k)
        indices, distances = _mark_missing_neighbors(
            indices, distances, self.data.shape[0], "rinnd"
        )

        timer.__exit__()

        return indices, distances.astype(np.float64)

    def _index_kwargs(self):
        kwargs = dict(self.knn_kwargs or {})
        kwargs.pop("epsilon", None)
        return kwargs

    def _make_index(self, data):
        from rinnd import RINND as RINNDIndex

        return RINNDIndex(data, **self._build_params)

    def _search(self, query, k):
        epsilon = (self.knn_kwargs or {}).get("epsilon", 0.1)
        return self.index.query(query, k=k, epsilon=epsilon)

    def _float32_data(self):
        return np.asarray(self.data, dtype=np.float32)

    def _num_threads(self):
        """Resolve `n_jobs` following the scikit-learn convention, ``-1``
        meaning all processors, ``-2`` all but one, etc.; rinnd itself takes
        only ``-1`` or a positive number of threads."""
        from joblib import effective_n_jobs

        return effective_n_jobs(self.n_jobs)

    def __getstate__(self):
        d = dict(self.__dict__)
        # rinnd indices cannot be pickled; `query` rebuilds the index
        d["index"] = None
        return d


class HNSW(KNNIndex):
    """Approximate nearest neighbor search using hierarchical navigable small
    world graphs, as implemented in hnswlib.

    Distances are returned on the scale of the metric: ``euclidean`` and
    ``l2`` give euclidean distances, ``cosine`` gives one minus the cosine
    similarity, and ``ip`` and ``dot`` give one minus the inner product. The
    inner-product distances are negative whenever the inner product exceeds
    one, so they are only meaningful as t-SNE input for normalized data.

    The ``M`` and ``ef_construction`` entries of ``knn_kwargs`` are passed to
    ``hnswlib.Index.init_index``. ``ef`` sets the size of the candidate list
    searched for each query point, trading speed for recall; it defaults to
    ``max(2 * k, 100)``. Building the index with more than one thread is not
    deterministic, so results are reproducible with a fixed ``random_state``
    only when ``n_jobs=1``.

    """
    VALID_METRICS = [
        "cosine",
        "euclidean",
        "dot",
        "l2",
        "ip",
    ]
    HNSW_SPACES = {
        "cosine": "cosine",
        "dot": "ip",
        "euclidean": "l2",
        "ip": "ip",
        "l2": "l2",
    }

    def __init__(self, *args, **kwargs):
        try:
            from hnswlib import Index  # pylint: disable=unused-import,unused-variable
        except ImportError:
            raise ImportError(
                "Please install hnswlib: `conda install -c conda-forge "
                "hnswlib` or `pip install hnswlib`."
            )
        super().__init__(*args, **kwargs)

    def build(self):
        data, k = self.data, self.k

        timer = utils.Timer(
            f"Finding {k} nearest neighbors using HNSWlib approximate search using "
            f"{self.metric} distance...",
            verbose=self.verbose,
        )
        timer.__enter__()

        from hnswlib import Index

        hnsw_space = self.HNSW_SPACES[self.metric]

        random_state = check_random_state(self.random_state)
        random_seed = random_state.randint(np.iinfo(np.int32).max)

        self.index = Index(space=hnsw_space, dim=data.shape[1])

        knn_kwargs_ = dict(ef_construction=200, M=16)
        if self.knn_kwargs is not None:
            knn_kwargs_.update(self.knn_kwargs)
        # `ef` is a search-time parameter, set in `_set_ef`
        knn_kwargs_.pop("ef", None)

        # Initialize HNSW Index
        self.index.init_index(
            max_elements=data.shape[0],
            random_seed=random_seed,
            **knn_kwargs_,
        )

        num_threads = self._num_threads()
        if self.random_state is not None and num_threads > 1:
            warnings.warn(
                "Building an HNSW index with multiple threads is not "
                "deterministic, so the nearest neighbors may differ between "
                "runs even with a fixed `random_state`. Set `n_jobs=1` for "
                "reproducible results."
            )

        # Build index tree from data
        self.index.add_items(data, num_threads=num_threads)

        self._set_ef(k)

        # Query for kNN
        indices, distances = self.index.knn_query(data, k=k + 1, num_threads=num_threads)

        # Stop timer
        timer.__exit__()

        return _exclude_self(*self._convert_output(indices, distances))

    def query(self, query, k):
        timer = utils.Timer(
            f"Finding {k} nearest neighbors in existing embedding using HNSWlib "
            f"approximate search...",
            self.verbose,
        )
        timer.__enter__()

        self._set_ef(k)

        # Query for kNN
        indices, distances = self.index.knn_query(
            query, k=k, num_threads=self._num_threads()
        )

        # Stop timer
        timer.__exit__()

        # return indices and distances
        return self._convert_output(indices, distances)

    def _num_threads(self):
        """Resolve `n_jobs` following the scikit-learn convention, ``-1``
        meaning all processors, ``-2`` all but one, etc. hnswlib itself treats
        every non-positive value as all processors."""
        from joblib import effective_n_jobs

        return effective_n_jobs(self.n_jobs)

    def _set_ef(self, k):
        """Set the size of the candidate list searched for each query point.

        Larger values give higher recall at the cost of slower queries. The
        default, ``max(2 * k, 100)``, can be overridden through the ``ef`` key
        of ``knn_kwargs``. The lower bound keeps recall high for small ``k``,
        where a candidate list of ``2 * k`` misses many true neighbors.
        """
        ef = None
        if self.knn_kwargs is not None:
            ef = self.knn_kwargs.get("ef")
        if ef is None:
            ef = max(2 * k, 100)
        self.index.set_ef(min(ef, self.index.get_current_count()))

    def _convert_output(self, indices, distances):
        """Convert hnswlib results to the conventions of the other indices:
        int64 indices and float64 distances on the scale of the metric."""
        indices = indices.astype(np.int64)
        distances = distances.astype(np.float64)
        # The hnswlib `l2` space returns squared euclidean distances
        if self.HNSW_SPACES[self.metric] == "l2":
            np.sqrt(distances, out=distances)
        return indices, distances

    def __setstate__(self, state):
        # `hnswlib.Index` pickles natively, so `index` is part of the state.
        # Pickles written by openTSNE<=1.0.4 instead store the index as a
        # base64-encoded hnswlib index file under `b64_index`; loading these
        # is deprecated.
        if "b64_index" in state:
            warnings.warn(
                "This HNSW index was pickled with openTSNE<=1.0.4. Loading this "
                "format is deprecated and will be removed in a future version. "
                "Please re-save the object to store it in the current format.",
                category=FutureWarning,
            )

            import tempfile
            import base64
            from os import path

            from hnswlib import Index

            assert "index" not in state
            state = dict(state)
            b64_index = state.pop("b64_index")

            index = Index(
                space=self.HNSW_SPACES[state["metric"]],
                dim=state["data"].shape[1],
            )
            with tempfile.TemporaryDirectory() as dirname:
                with open(path.join(dirname, "tmp.bin"), "wb") as f:
                    f.write(base64.b64decode(b64_index))
                index.load_index(path.join(dirname, "tmp.bin"))
            state["index"] = index

        self.__dict__.update(state)


class PrecomputedDistanceMatrix(KNNIndex):
    """Use a precomputed distance matrix to construct the KNNG.

    Parameters
    ----------
    distance_matrix: np.ndarray
        A square, symmetric, and contain only poistive values.

    """
    def __init__(self, distance_matrix, k):
        nn = neighbors.NearestNeighbors(metric="precomputed")
        nn.fit(distance_matrix)
        self.distances, self.indices = nn.kneighbors(n_neighbors=k)
        self.n_samples = distance_matrix.shape[0]
        self.k = k

    def build(self):
        return self.indices, self.distances

    def query(self, query, k):
        """Use a precomputed distance matrix to determine the KNNG for the
        transformed samples.

        Parameters
        ----------
        query: array_like
            An M x N distance matrix where M is the number of query points and
            N is the number of samples in the existing embedding.
        k: int

        Returns
        -------
        indices: np.ndarray
        distances: np.ndarray

        """
        indices = np.argsort(query, axis=1)[:, :k]
        distances = np.take_along_axis(query, indices, axis=1)
        return indices, distances


class PrecomputedNeighbors(KNNIndex):
    """Use a precomputed distance matrix to construct the KNNG.

    Parameters
    ----------
    neighbors: np.ndarray
        A N x K matrix containing the indices of point i's k nearest neighbors.

    distances: np.ndarray
        A N x K matrix containing the distances to from data point i to its k
        nearest neighbors.

    A neighbor that was not found can be given index ``-1`` or a non-finite
    distance. It is then marked with both, index ``-1`` and distance ``inf``,
    and moved to the end of its row, as in :meth:`KNNIndex.build`.

    """
    def __init__(self, neighbors, distances):
        self.n_samples = neighbors.shape[0]
        self.indices, self.distances = _mark_missing_neighbors(
            neighbors, distances, self.n_samples, "PrecomputedNeighbors"
        )
        self.k = neighbors.shape[1]

    def build(self):
        return self.indices, self.distances

    def query(self, *args, **kwargs):
        raise RuntimeError("Precomputed distance matrices cannot be queried")
