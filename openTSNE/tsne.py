import copy
import hashlib
import inspect
import logging
import multiprocessing
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import partial
from time import time
from types import SimpleNamespace
from typing import Callable, Optional

import numpy as np
from sklearn.base import BaseEstimator

from openTSNE import _h2, _tsne, utils
from openTSNE import initialization as initialization_scheme
from openTSNE.affinity import Affinities, MultiscaleMixture
from openTSNE.optimizer import (
    DeltaBarDeltaOptimizer,
    clip_gradient_norm,
    clip_step_norm,
)
from openTSNE.quad_tree import QuadTree


log = logging.getLogger(__name__)


@dataclass
class GradientResult:
    """Result of a single objective-function evaluation."""

    error: float
    gradient: np.ndarray
    dof_grad: float = 0.0


@dataclass
class IterationState:
    """Per-iteration snapshot passed to optimization callbacks.

    Constructed only when a callback fires, and contains copies of the
    embedding and gradient so callbacks can safely retain the state.

    Attributes
    ----------
    iteration: int
        The 1-based index of the current iteration *within the active*
        :func:`optimize` *call*. It always runs from 1 to ``n_iter`` and
        resets at the start of each new :func:`optimize` call. Use this
        when you want a per-call milestone (e.g. ``state.iteration == n_iter``
        to detect the last iteration of a phase). For a global counter that
        accumulates across consecutive :func:`optimize` calls, read
        ``state.embedding.optimization_iters_`` instead — that is the right
        choice when plotting trajectories across an early-exaggeration phase
        and the main optimization phase, or across any chained
        :func:`optimize` calls.

    exaggeration: float
        The exaggeration factor in effect for this iteration. With an
        exaggeration schedule, this is the schedule's value for this
        iteration.

    embedding: TSNEEmbedding or PartialTSNEEmbedding
        A snapshot of the embedding at the current iteration. The embedding
        carries its current ``dof_`` and ``optimization_iters_`` attributes,
        along with the affinities, parameters, and optimizer state, so it can
        be optimized further or pickled. Retaining the snapshot after the
        callback returns is safe — it is a copy, not the live optimizer state;
        only the affinities are shared with the running optimization. The
        snapshot's ``optimization_iters_`` is the cumulative 1-based index of
        this iteration, whose update is applied after the callbacks return; if
        a callback interrupts the optimization, the update is skipped and the
        returned embedding does not count it.

    gradient: np.ndarray
        The raw gradient produced by the objective function this iteration,
        before any in-place gradient clipping the optimizer may apply.

    error: float
        The KL divergence at this iteration. Computed only on iterations
        where the callback fires (and additionally on logging iterations
        when ``verbose=True``); on other iterations this field is stale.

    dof: float
        The degrees-of-freedom value used by the kernel this iteration.
        Equal to the fixed ``dof`` parameter for fixed-dof runs, and to the
        currently-learned value when ``dof="auto"``.

    dof_grad: float
        The gradient of the loss with respect to ``dof``. Zero for
        fixed-dof runs.

    learning_rate: Optional[float]
        The learning rate of this iteration's update. With
        ``learning_rate="auto"`` and an exaggeration schedule, it follows the
        schedule as ``N / exaggeration``.

    momentum: Optional[float]
        The momentum of this iteration's update.

    objective: Optional[Callable[..., GradientResult]]
        The objective function with the parameters of this run, which may
        differ from those the embedding was created with. Call it as
        ``state.objective(state.embedding, P, dof=state.dof)``, with
        ``should_eval_error=True`` for the KL divergence. When adding new
        points, it evaluates against the reference embedding as it is at the
        time of the call. The FFT method raises a ``ValueError`` there if the
        reference has moved or if ``dof`` is not that of the run. Pickles and
        deep copies of the state leave the objective out.
    """

    iteration: int
    exaggeration: float
    embedding: np.ndarray
    gradient: np.ndarray
    error: float
    dof: float
    dof_grad: float
    learning_rate: Optional[float] = None
    momentum: Optional[float] = None
    objective: Optional[Callable[..., GradientResult]] = None

    def __getstate__(self):
        # Not every objective can be pickled
        return {**self.__dict__, "objective": None}

    def __copy__(self):
        return replace(self)


def _snapshot_embedding(embedding, dof, optimization_iters):
    """Copy an embedding together with its metadata for a callback.

    The copy can be retained, re-optimized, or pickled. Affinities and the
    reference embedding are shared with the original; the optimizer state and
    the parameter dict are copied, since the running optimization mutates them.
    """
    snapshot = embedding.copy()
    snapshot.dof_ = dof
    snapshot.optimization_iters_ = optimization_iters
    return snapshot


def _adapt_callback(c):
    """Wrap a user callback so the optimizer can always invoke it as `c(state)`.

    Old-style 3-arg callbacks `c(iteration, error, embedding)` are still
    accepted but emit a FutureWarning at registration time. A callback that
    has at least three positional parameters and can be called with three
    arguments is treated as old-style, since that is how it was called before
    `IterationState` existed; one that can be called with a single argument
    is new-style.
    """
    try:
        sig = inspect.signature(c)
    except (TypeError, ValueError):
        # Builtins or C-extensions without introspectable signatures: assume new style.
        return c

    positional = [
        p for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                      inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    n_positional = len(positional)
    n_required = sum(p.default is inspect.Parameter.empty for p in positional)
    accepts_var_positional = any(
        p.kind is inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
    )

    if n_required <= 1 and (n_positional in (1, 2) or (
        n_positional == 0 and accepts_var_positional
    )):
        return c
    if n_required <= 3 <= n_positional or (
        2 <= n_required <= 3 and accepts_var_positional
    ):
        warnings.warn(
            "Callbacks taking (iteration, error, embedding) are deprecated and "
            "will be removed in a future release. Switch to a single-argument "
            "callback `callback(state: IterationState)` to access the full "
            "per-iteration state (including dof, gradient, exaggeration, etc.).",
            FutureWarning,
            stacklevel=3,
        )

        def wrapped(state, _c=c):
            return _c(state.iteration, state.error, state.embedding)

        # Preserve the optimization_about_to_start hook (used by class-based
        # callbacks subclassing `Callback`) so it still fires through the wrapper.
        if hasattr(c, "optimization_about_to_start"):
            wrapped.optimization_about_to_start = c.optimization_about_to_start
        return wrapped
    raise TypeError(
        "Callback must accept either a single IterationState argument or the "
        "deprecated (iteration, error, embedding) signature; got a callable "
        f"requiring {n_required} positional arguments."
    )


def _check_initial_dof(initial_dof):
    try:
        valid = bool(np.isfinite(initial_dof) and initial_dof > 0)
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError(
            f"`initial_dof` must be a positive, finite number; got {initial_dof!r}."
        )


def _check_callbacks(callbacks):
    if callbacks is not None:
        # If list was passed, make sure all of them are actually callable
        if isinstance(callbacks, Iterable):
            if any(not callable(c) for c in callbacks):
                raise ValueError("`callbacks` must contain callable objects!")
        # The gradient descent method deals with lists
        elif callable(callbacks):
            callbacks = [callbacks]
        else:
            raise ValueError("`callbacks` must be a callable object!")

        callbacks = [_adapt_callback(c) for c in callbacks]

    return callbacks


def _per_iteration(value, n_iter, name):
    """Expand a scalar or a per-iteration sequence into an array with one
    float per iteration."""
    values = np.asarray(value, dtype=float)
    if values.ndim == 0:
        return np.full(n_iter, float(values))
    if values.ndim != 1 or values.shape[0] != n_iter:
        raise ValueError(
            "`%s` must be a scalar or a 1-D sequence with one value per "
            "iteration (%d); got shape %s." % (name, n_iter, values.shape)
        )
    return values


def _format_schedule(value):
    """Format a scalar as is, and a per-iteration sequence as first->last."""
    if np.ndim(value) == 0:
        return "%.2f" % value
    return "->".join("%.2f" % v for v in [*value[:1], *value[-1:]])


def _handle_nice_params(embedding: np.ndarray, optim_params: dict) -> None:
    """Convert the user-friendly params into something the optimizer can
    understand."""
    n_samples = embedding.shape[0]
    # Handle callbacks
    optim_params["callbacks"] = _check_callbacks(optim_params.get("callbacks"))
    optim_params["use_callbacks"] = optim_params["callbacks"] is not None

    # Handle negative gradient method
    negative_gradient_method = optim_params.pop("negative_gradient_method", "auto")
    if isinstance(negative_gradient_method, str) and negative_gradient_method == "auto":
        if n_samples < 10_000:
            negative_gradient_method = "bh"
        else:
            negative_gradient_method = "fft"
        log.info(
            f"Automatically determined negative gradient method `{negative_gradient_method}`"
        )

    if callable(negative_gradient_method):
        negative_gradient_method = negative_gradient_method
    elif negative_gradient_method in {"bh", "BH", "barnes-hut"}:
        negative_gradient_method = kl_divergence_bh
    elif negative_gradient_method in {"fft", "FFT", "interpolation"}:
        negative_gradient_method = kl_divergence_fft
    elif negative_gradient_method in {"h2", "H2"}:
        # Raise for invalid settings before the optimization starts
        dof = optim_params.get("dof", 1)
        _h2.check_settings(
            embedding.shape[1],
            optim_params.get("h2_tol", 1e-3),
            None if isinstance(dof, str) else dof,
        )
        negative_gradient_method = kl_divergence_h2
    else:
        raise ValueError(
            "Unrecognized gradient method. Please choose one of "
            "the supported methods or provide a valid callback."
        )
    # `gradient_descent` uses the more informative name `objective_function`
    optim_params["objective_function"] = negative_gradient_method

    # Handle number of jobs
    n_jobs = optim_params.get("n_jobs", 1)
    if n_jobs < 0:
        n_cores = multiprocessing.cpu_count()
        # Add negative number of n_jobs to the number of cores, but increment by
        # one because -1 indicates using all cores, -2 all except one, and so on
        n_jobs = n_cores + n_jobs + 1

    # If the number of jobs, after this correction is still <= 0, then the user
    # probably thought they had more cores, so we'll default to 1
    if n_jobs <= 0:
        log.warning(
            "`n_jobs` receieved value %d but only %d cores are available. "
            "Defaulting to single job." % (optim_params["n_jobs"], n_cores)
        )
        n_jobs = 1

    optim_params["n_jobs"] = n_jobs

    # Determine learning rate if requested
    # With an exaggeration schedule, the automatic learning rate follows it,
    # one value per iteration
    learning_rate = optim_params.get("learning_rate", "auto")
    if isinstance(learning_rate, str) and learning_rate == "auto":
        exaggeration = optim_params.get("exaggeration", None)
        if exaggeration is None:
            exaggeration = 1
        # Non-positive exaggeration is rejected by `gradient_descent`
        with np.errstate(divide="ignore"):
            learning_rate = n_samples / np.asarray(exaggeration, dtype=float)
        if learning_rate.ndim == 0:
            learning_rate = float(learning_rate)
    optim_params["learning_rate"] = learning_rate


def __check_init_num_samples(num_samples, required_num_samples):
    if num_samples != required_num_samples:
        raise ValueError(
            "The provided initialization contains a different number "
            "of points (%d) than the data provided (%d)."
            % (num_samples, required_num_samples)
        )


def __check_init_num_dimensions(num_dimensions, required_num_dimensions):
    if num_dimensions != required_num_dimensions:
        raise ValueError(
            "The provided initialization contains a different number "
            "of components (%d) than the embedding (%d)."
            % (num_dimensions, required_num_dimensions)
        )


init_checks = SimpleNamespace(
    num_samples=__check_init_num_samples,
    num_dimensions=__check_init_num_dimensions,
)


class OptimizationInterrupt(InterruptedError):
    """Optimization was interrupted by a callback.

    Parameters
    ----------
    error: float
        The KL divergence of the embedding.

    final_embedding: Union[TSNEEmbedding, PartialTSNEEmbedding]
        Is either a partial or full embedding, depending on where the error was
        raised.

    """

    def __init__(self, error, final_embedding):
        super().__init__()
        self.error = error
        self.final_embedding = final_embedding


class _EmbeddingArray(np.ndarray):
    """An array whose explicit copies keep their instance attributes.

    numpy copies the buffer and the type of an ``ndarray`` subclass, but not
    its instance attributes. :meth:`copy`, ``copy.copy`` and ``copy.deepcopy``
    carry them over. Views, slices and arithmetic results are left to numpy
    and hold no attributes, since they no longer contain the points that the
    attributes describe.
    """

    def copy(self, order="C"):
        """Return a copy that can be optimized independently of the original.

        The positions, the optimizer state and the parameter dict are copied.
        All other attributes, such as the affinities, are shared with the
        original. Use ``copy.deepcopy`` to duplicate those as well.

        Parameters
        ----------
        order: str
            The memory layout of the copy, as in :meth:`numpy.ndarray.copy`.

        """
        result = super().copy(order)
        attributes = dict(self.__dict__)
        if "optimizer" in attributes:
            attributes["optimizer"] = attributes["optimizer"].copy()
        if "gradient_descent_params" in attributes:
            attributes["gradient_descent_params"] = dict(
                attributes["gradient_descent_params"]
            )
        result.__dict__.update(attributes)
        return result

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        result = super().copy()
        memo[id(self)] = result
        result.__dict__.update(copy.deepcopy(self.__dict__, memo))
        return result


class PartialTSNEEmbedding(_EmbeddingArray):
    """A partial t-SNE embedding.

    A partial embedding is created when we take an existing
    :class:`TSNEEmbedding` and embed new samples into the embedding space. It
    differs from the typical embedding in that it is not possible to add new
    samples to a partial embedding and would generally be a bad idea.

    Please see the :ref:`parameter-guide` for more information.

    Parameters
    ----------
    embedding: np.ndarray
        Initial positions for each data point.

    reference_embedding: TSNEEmbedding
        The embedding into which the new samples are to be added.

    P : array_like
        An :math:`N \\times M` affinity matrix containing the affinities from
        each new data point :math:`n` to each data point in the existing
        embedding :math:`m`.

    learning_rate: Union[str, float]
        The learning rate for t-SNE optimization. When ``learning_rate="auto"``
        the appropriate learning rate is selected according to N / exaggeration
        as determined in Belkina et al. (2019), Nature Communications. Note that
        this will result in a different learning rate during the early
        exaggeration phase and afterwards. This should *not* be used when
        adding samples into existing embeddings, where the learning rate often
        needs to be much lower to obtain convergence.

    exaggeration: float
        The exaggeration factor is used to increase the attractive forces of
        nearby points, producing more compact clusters.

    momentum: float
        Momentum accounts for gradient directions from previous iterations,
        resulting in faster convergence.

    negative_gradient_method: str
        Specifies the negative gradient approximation method to use. For smaller
        data sets, the Barnes-Hut approximation is appropriate and can be set
        using one of the following aliases: ``bh``, ``BH`` or ``barnes-hut``.
        For larger data sets, the FFT accelerated interpolation method is more
        appropriate and can be set using one of the following aliases: ``fft``,
        ``FFT`` or ``interpolation``. ``auto`` chooses between these methods.
        ``h2`` or ``H2`` uses a hierarchy built on the reference embedding
        in 1-D, 2-D or 3-D.

    theta: float
        This is the trade-off parameter between speed and accuracy of the tree
        approximation method. Typical values range from 0.2 to 0.8. The value 0
        indicates that no approximation is to be made and produces exact results
        also producing longer runtime.

    h2_tol: float
        Only used when ``negative_gradient_method="h2"``. The relative accuracy
        to which the hierarchical matrix is compressed, between 0 and 1. Lower
        values provide more accurate gradient estimations at the cost of
        longer runtime. It is not a bound on the error. At the default 0.001,
        repulsive forces are typically within 0.1% as a whole. The gradient is
        what is left of them next to the attractive forces, so its relative error
        grows where the two nearly cancel.

    n_interpolation_points: int
        Only used when ``negative_gradient_method="fft"`` or its other aliases.
        The number of interpolation points to use within each grid cell for
        interpolation based t-SNE. It is highly recommended leaving this value
        at the default 3.

    min_num_intervals: int
        Only used when ``negative_gradient_method="fft"`` or its other aliases.
        The minimum number of grid cells to use, regardless of the
        ``ints_in_interval`` parameter. Higher values provide more accurate
        gradient estimations.

    random_state: Union[int, RandomState]
        The random state parameter follows the convention used in scikit-learn.
        If the value is an int, random_state is the seed used by the random
        number generator. If the value is a RandomState instance, then it will
        be used as the random number generator. If the value is None, the random
        number generator is the RandomState instance used by `np.random`.

    n_jobs: int
        The number of threads to use while running t-SNE. This follows the
        scikit-learn convention, ``-1`` meaning all processors, ``-2`` meaning
        all but one, etc.

    callbacks: Callable[[IterationState], bool]
        Callbacks, which will be run every ``callbacks_every_iters`` iterations.
        Each callback receives an :class:`IterationState` snapshot — see that
        class for the available fields and the distinction between the
        per-call ``state.iteration`` counter and the cumulative
        ``state.embedding.optimization_iters_`` counter. Returning ``True``
        from any callback will interrupt the optimization. The legacy
        three-argument signature ``callback(iteration, error, embedding)`` is
        still accepted but emits a ``FutureWarning`` and will be removed in a
        future release.

    callbacks_every_iters: int
        How many iterations should pass between each time the callbacks are
        invoked.

    optimizer: gradient_descent
        Optionally, an existing optimizer can be used for optimization. This is
        useful for keeping momentum gains between different calls to
        :func:`optimize`.

    Attributes
    ----------
    kl_divergence_: float
        The KL divergence or error of the embedding.

    dof_: float
        The degrees of freedom the new points are optimized with: the
        reference embedding's ``dof_`` unless a fixed ``dof`` was given to
        :meth:`TSNEEmbedding.prepare_partial` or
        :meth:`TSNEEmbedding.transform`.

    optimization_iters_: int
        The total number of optimization iterations this embedding has
        been through, accumulated across consecutive :func:`optimize`
        calls. See :class:`IterationState` for details.

    sigmas_: np.ndarray
        The Gaussian bandwidth of every new point, fit over its neighbors
        among the reference samples, as returned by the affinities'
        ``to_new``. Shape ``(N,)``, or ``(N, n_perplexities)`` for the
        multiscale affinities. None if the affinities have no Gaussian
        kernel.

    bandwidth_converged_: np.ndarray
        Boolean, the same shape as :attr:`sigmas_`. False where the bandwidth
        search stopped before matching the perplexity. None if the affinities
        do not search for a bandwidth.

    Notes
    -----
    The attribute ``kl_divergence`` (without trailing underscore) is
    deprecated and will be removed in a future release. Use
    ``kl_divergence_`` instead.

    """

    def __new__(
        cls,
        embedding,
        reference_embedding,
        P,
        optimizer=None,
        **gradient_descent_params,
    ):
        init_checks.num_samples(embedding.shape[0], P.shape[0])

        obj = np.array(embedding, dtype=np.float64, order="C").view(
            PartialTSNEEmbedding
        )

        obj.reference_embedding = reference_embedding
        obj.P = P
        obj.gradient_descent_params = gradient_descent_params

        if optimizer is None:
            optimizer = gradient_descent()
        elif not isinstance(optimizer, gradient_descent):
            raise TypeError(
                "`optimizer` must be an instance of `%s`, but got `%s`."
                % (gradient_descent.__class__.__name__, type(optimizer))
            )
        obj.optimizer = optimizer

        obj.kl_divergence_ = None
        obj.dof_ = gradient_descent_params.get("dof", 1)
        obj.optimization_iters_ = 0
        # Set by `TSNEEmbedding.prepare_partial` when the affinities fit them
        obj.sigmas_ = None
        obj.bandwidth_converged_ = None

        return obj

    def optimize(
        self,
        n_iter,
        inplace=False,
        propagate_exception=False,
        **gradient_descent_params,
    ):
        """Run optmization on the embedding for a given number of steps.

        Parameters
        ----------
        n_iter: int
            The number of optimization iterations.

        learning_rate: Union[str, float, array_like]
            The learning rate for t-SNE optimization. When
            ``learning_rate="auto"`` the appropriate learning rate is selected
            according to N / exaggeration as determined in Belkina et al.
            (2019), Nature Communications. Note that this will result in a
            different learning rate during the early exaggeration phase and
            afterwards, and that with an exaggeration schedule the learning
            rate follows the schedule, iteration by iteration. This should
            *not* be used when adding samples into existing embeddings, where
            the learning rate often needs to be much lower to obtain
            convergence. A 1-D sequence with one value per iteration (length
            ``n_iter``) sets the learning rate of each iteration.

        exaggeration: Union[float, array_like]
            The exaggeration factor is used to increase the attractive forces of
            nearby points, producing more compact clusters. A 1-D sequence with
            one positive value per iteration (length ``n_iter``) sets the
            exaggeration of each iteration, e.g.
            ``exaggeration=cosine_schedule(12, 1, n_iter)`` from
            :mod:`openTSNE.schedules`.

        momentum: float
            Momentum accounts for gradient directions from previous iterations,
            resulting in faster convergence.

        negative_gradient_method: str
            Specifies the negative gradient approximation method to use. For
            smaller data sets, the Barnes-Hut approximation is appropriate and
            can be set using one of the following aliases: ``bh``, ``BH`` or
            ``barnes-hut``. For larger data sets, the FFT accelerated
            interpolation method is more appropriate and can be set using one of
            the following aliases: ``fft``, ``FFT`` or ``interpolation``.
            ``auto`` chooses between these methods. ``h2`` or ``H2`` uses
            a hierarchy built on the reference embedding in 1-D, 2-D or 3-D.

        theta: float
            This is the trade-off parameter between speed and accuracy of the
            tree approximation method. Typical values range from 0.2 to 0.8. The
            value 0 indicates that no approximation is to be made and produces
            exact results also producing longer runtime.

        h2_tol: float
            Only used when ``negative_gradient_method="h2"``. The relative accuracy
            to which the hierarchical matrix is compressed, between 0 and 1. Lower
            values provide more accurate gradient estimations at the cost of
            longer runtime. It is not a bound on the error. At the default 0.001,
            repulsive forces are typically within 0.1% as a whole. The gradient is
            what is left of them next to the attractive forces, so its relative error
            grows where the two nearly cancel.

        n_interpolation_points: int
            Only used when ``negative_gradient_method="fft"`` or its other
            aliases. The number of interpolation points to use within each grid
            cell for interpolation based t-SNE. It is highly recommended leaving
            this value at the default 3.

        min_num_intervals: int
            Only used when ``negative_gradient_method="fft"`` or its other
            aliases. The minimum number of grid cells to use, regardless of the
            ``ints_in_interval`` parameter. Higher values provide more accurate
            gradient estimations.

        inplace: bool
            Whether or not to create a copy of the embedding or to perform
            updates inplace.

        propagate_exception: bool
            The optimization process can be interrupted using callbacks. This
            flag indicates whether we should propagate that exception or to
            simply stop optimization and return the resulting embedding.

        n_jobs: int
            The number of threads to use while running t-SNE. This follows the
            scikit-learn convention, ``-1`` meaning all processors, ``-2``
            meaning all but one, etc.

        callbacks: Callable[[IterationState], bool]
            Callbacks, which will be run every ``callbacks_every_iters``
            iterations. Each callback receives an :class:`IterationState`
            snapshot — see that class for the available fields and the
            distinction between the per-call ``state.iteration`` counter and
            the cumulative ``state.embedding.optimization_iters_`` counter.
            Returning ``True`` from any callback will interrupt the
            optimization. The legacy three-argument signature
            ``callback(iteration, error, embedding)`` is still accepted but
            emits a ``FutureWarning`` and will be removed in a future release.

        callbacks_every_iters: int
            How many iterations should pass between each time the callbacks are
            invoked.

        Returns
        -------
        PartialTSNEEmbedding
            An optimized partial t-SNE embedding.

        Raises
        ------
        OptimizationInterrupt
            If a callback stops the optimization and the ``propagate_exception``
            flag is set, then an exception is raised.

        """
        # Typically we want to return a new embedding and keep the old one intact
        if inplace:
            embedding = self
        else:
            embedding = PartialTSNEEmbedding(
                np.copy(self),
                self.reference_embedding,
                self.P,
                optimizer=self.optimizer.copy(),
                **self.gradient_descent_params,
            )
            embedding.dof_ = self.dof_
            embedding.optimization_iters_ = self.optimization_iters_
            embedding.sigmas_ = self.sigmas_
            embedding.bandwidth_converged_ = self.bandwidth_converged_

        # If optimization parameters were passed to this funciton, prefer those
        # over the defaults specified in the TSNE object
        optim_params = dict(self.gradient_descent_params)
        optim_params.update(gradient_descent_params)
        optim_params["n_iter"] = n_iter
        _handle_nice_params(embedding, optim_params)

        try:
            # Run gradient descent with the embedding optimizer so gains are
            # properly updated and kept
            error, embedding = embedding.optimizer(
                embedding=embedding,
                reference_embedding=self.reference_embedding,
                P=self.P,
                **optim_params,
            )

        except OptimizationInterrupt as ex:
            log.info("Optimization was interrupted with callback.")
            if propagate_exception:
                raise ex
            error, embedding = ex.error, ex.final_embedding

        embedding.kl_divergence_ = error

        return embedding

    # The numpy ndarray pickle state is a tuple of opaque values, so the
    # instance attributes are appended to it as a single tagged dict.
    _PICKLE_SENTINEL = "__openTSNE_PartialTSNEEmbedding__"
    _PICKLE_VERSION = 1

    def __reduce__(self):
        state = super().__reduce__()
        payload = {
            "_sentinel": self._PICKLE_SENTINEL,
            "_version": self._PICKLE_VERSION,
            "attributes": dict(self.__dict__),
        }
        return state[0], state[1], state[2] + (payload,)

    def __setstate__(self, state):
        if (
            isinstance(state[-1], dict)
            and state[-1].get("_sentinel") == self._PICKLE_SENTINEL
        ):
            payload = state[-1]
            version = payload.get("_version")
            if version != 1:
                raise ValueError(
                    f"Unsupported PartialTSNEEmbedding pickle version: "
                    f"{version!r}. This pickle was produced by a newer openTSNE."
                )
            self.__dict__.update(payload["attributes"])
            # Pickles written before the bandwidths were stored lack them
            self.__dict__.setdefault("sigmas_", None)
            self.__dict__.setdefault("bandwidth_converged_", None)
            super().__setstate__(state[:-1])
            return

        # Pickles written before the attributes were stored hold the array
        # state alone
        super().__setstate__(state)

    @property
    def kl_divergence(self):
        warnings.warn(
            "The `kl_divergence` attribute is deprecated and will be removed "
            "in a future release. Use `kl_divergence_` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.kl_divergence_


class TSNEEmbedding(_EmbeddingArray):
    """A t-SNE embedding.

    Please see the :ref:`parameter-guide` for more information.

    Parameters
    ----------
    embedding: np.ndarray
        Initial positions for each data point.

    affinities: Affinities
        An affinity index which can be used to compute the affinities of new
        points to the points in the existing embedding. The affinity index also
        contains the affinity matrix :math:`P` used during optimization.

    learning_rate: Union[str, float]
        The learning rate for t-SNE optimization. When ``learning_rate="auto"``
        the appropriate learning rate is selected according to N / exaggeration
        as determined in Belkina et al. (2019), Nature Communications. Note that
        this will result in a different learning rate during the early
        exaggeration phase and afterwards. This should *not* be used when
        adding samples into existing embeddings, where the learning rate often
        needs to be much lower to obtain convergence.

    exaggeration: float
        The exaggeration factor is used to increase the attractive forces of
        nearby points, producing more compact clusters.

    dof: Union[float, str]
        Degrees of freedom as described in Kobak et al. "Heavy-tailed kernels
        reveal a finer cluster structure in t-SNE visualisations", 2019.
        If ``dof="auto"``, the degrees of freedom are learned during
        optimization, with either the Barnes-Hut or the FFT negative gradient
        method. Each :func:`optimize` call resumes from the embedding's
        current ``dof_`` and writes the learned value back to it. Learning is
        only well defined without exaggeration; :func:`optimize` warns when
        ``dof="auto"`` is combined with ``exaggeration != 1``.

    initial_dof: Optional[float]
        Value of ``dof_`` that learning starts from when ``dof="auto"``,
        1 by default. Ignored otherwise (and a warning is emitted if given
        alongside a fixed ``dof``).

    momentum: float
        Momentum accounts for gradient directions from previous iterations,
        resulting in faster convergence.

    negative_gradient_method: str
        Specifies the negative gradient approximation method to use. For smaller
        data sets, the Barnes-Hut approximation is appropriate and can be set
        using one of the following aliases: ``bh``, ``BH`` or ``barnes-hut``.
        For larger data sets, the FFT accelerated interpolation method is more
        appropriate and can be set using one of the following aliases: ``fft``,
        ``FFT`` or ``interpolation``. ``auto`` chooses between these methods.
        ``h2`` or ``H2`` selects the hierarchical matrix approximation
        for 1-D, 2-D or 3-D embeddings, including ``transform``.

    theta: float
        This is the trade-off parameter between speed and accuracy of the tree
        approximation method. Typical values range from 0.2 to 0.8. The value 0
        indicates that no approximation is to be made and produces exact results
        also producing longer runtime.

    h2_tol: float
        Only used when ``negative_gradient_method="h2"``. The relative accuracy
        to which the hierarchical matrix is compressed, between 0 and 1. Lower
        values provide more accurate gradient estimations at the cost of
        longer runtime. It is not a bound on the error. At the default 0.001,
        repulsive forces are typically within 0.1% as a whole. The gradient is
        what is left of them next to the attractive forces, so its relative error
        grows where the two nearly cancel.

    n_interpolation_points: int
        Only used when ``negative_gradient_method="fft"`` or its other aliases.
        The number of interpolation points to use within each grid cell for
        interpolation based t-SNE. It is highly recommended leaving this value
        at the default 3.

    min_num_intervals: int
        Only used when ``negative_gradient_method="fft"`` or its other aliases.
        The minimum number of grid cells to use, regardless of the
        ``ints_in_interval`` parameter. Higher values provide more accurate
        gradient estimations.

    max_num_intervals: Optional[int]
        Only used when ``negative_gradient_method="fft"`` or its other aliases.
        The largest number of grid cells per dimension. Once the embedding
        spans more than this many ``ints_in_interval``-wide cells, the cells
        widen and the gradient estimate loses accuracy. ``None`` removes the
        limit, at a memory and time cost that grows with the square of the
        embedding's extent in 2-D.

    knn_kwargs: Optional[None, dict]
        Optional keyword arguments that will be passed to the ``knn_index``.

    random_state: Union[int, RandomState]
        The random state parameter follows the convention used in scikit-learn.
        If the value is an int, random_state is the seed used by the random
        number generator. If the value is a RandomState instance, then it will
        be used as the random number generator. If the value is None, the random
        number generator is the RandomState instance used by `np.random`.

    n_jobs: int
        The number of threads to use while running t-SNE. This follows the
        scikit-learn convention, ``-1`` meaning all processors, ``-2`` meaning
        all but one, etc.

    callbacks: Callable[[IterationState], bool]
        Callbacks, which will be run every ``callbacks_every_iters`` iterations.
        Each callback receives an :class:`IterationState` snapshot — see that
        class for the available fields and the distinction between the
        per-call ``state.iteration`` counter and the cumulative
        ``state.embedding.optimization_iters_`` counter. Returning ``True``
        from any callback will interrupt the optimization. The legacy
        three-argument signature ``callback(iteration, error, embedding)`` is
        still accepted but emits a ``FutureWarning`` and will be removed in a
        future release.

    callbacks_every_iters: int
        How many iterations should pass between each time the callbacks are
        invoked.

    optimizer: gradient_descent
        Optionally, an existing optimizer can be used for optimization. This is
        useful for keeping momentum gains between different calls to
        :func:`optimize`.

    Attributes
    ----------
    kl_divergence_: float
        The KL divergence or error of the embedding.

    dof_: float
        The degrees of freedom the embedding was last optimized with. Before
        the first optimization, this is the fixed ``dof`` or, for
        ``dof="auto"``, ``initial_dof`` (1 by default).

    optimization_iters_: int
        The total number of optimization iterations this embedding has
        been through, accumulated across consecutive :func:`optimize`
        calls. See :class:`IterationState` for details.

    sigmas_: np.ndarray
        The Gaussian bandwidths of the affinities, ``affinities.sigmas_``, or
        None if the affinities have no Gaussian kernel. Read-only; it follows
        the affinities, e.g. after ``affinities.set_perplexity``.

    bandwidth_converged_: np.ndarray
        ``affinities.bandwidth_converged_``, or None if the affinities do not
        search for a bandwidth. Read-only.

    Notes
    -----
    The attribute ``kl_divergence`` (without trailing underscore) is
    deprecated and will be removed in a future release. Use
    ``kl_divergence_`` instead.

    """

    def __new__(
        cls,
        embedding,
        affinities,
        dof=1,
        initial_dof=None,
        n_interpolation_points=3,
        min_num_intervals=50,
        ints_in_interval=1,
        max_num_intervals=1000,
        negative_gradient_method="auto",
        random_state=None,
        optimizer=None,
        **gradient_descent_params,
    ):
        init_checks.num_samples(embedding.shape[0], affinities.P.shape[0])
        if dof == "auto":
            if initial_dof is not None:
                _check_initial_dof(initial_dof)
        elif initial_dof is not None:
            warnings.warn(
                "`initial_dof=%s` is ignored because `dof=%s` is fixed; "
                "`initial_dof` only applies when `dof='auto'`."
                % (initial_dof, dof),
                stacklevel=2,
            )

        obj = np.array(embedding, dtype=np.float64, order="C").view(TSNEEmbedding)

        obj.affinities = affinities  # type: Affinities
        obj.gradient_descent_params = gradient_descent_params  # type: dict
        obj.gradient_descent_params.update(
            {
                "negative_gradient_method": negative_gradient_method,
                "n_interpolation_points": n_interpolation_points,
                "min_num_intervals": min_num_intervals,
                "ints_in_interval": ints_in_interval,
                "max_num_intervals": max_num_intervals,
                "dof": dof,
            }
        )
        obj.random_state = random_state

        if optimizer is None:
            optimizer = gradient_descent()
        elif not isinstance(optimizer, gradient_descent):
            raise TypeError(
                "`optimizer` must be an instance of `%s`, but got `%s`."
                % (gradient_descent.__class__.__name__, type(optimizer))
            )
        obj.optimizer = optimizer

        obj.kl_divergence_ = None
        # `dof_` holds the value the next optimization starts from: the fixed
        # dof, or for `dof="auto"`, `initial_dof` (1 by default). It is not
        # stored as a parameter, so later `optimize` calls resume from `dof_`
        if dof == "auto":
            obj.dof_ = float(initial_dof) if initial_dof is not None else 1.0
        else:
            obj.dof_ = dof
        obj.optimization_iters_ = 0

        obj._drop_interpolation_grid()

        return obj

    # The H2 tree that new points are optimized against, see `_get_h2_reference`.
    # Pickles leave it out, and the class attribute stands in for it.
    _h2_reference = None

    # The gradient descent parameters that determine the interpolation grid
    _INTERP_PARAMS = ("n_interpolation_points", "min_num_intervals", "ints_in_interval")

    def _drop_interpolation_grid(self):
        """Forget the grid, so that the next FFT optimization of new points
        builds one from the current positions."""
        self.interp_coeffs = None
        self.interp_dof = None
        self.interp_positions_hash = None
        self.interp_params = None
        self.box_x_lower_bounds = None
        self.box_y_lower_bounds = None

    def _positions_hash(self):
        return hashlib.blake2b(np.ascontiguousarray(self)).digest()

    def _drop_outdated_interpolation_grid(self):
        """Drop the grid if the points have moved since it was built, whether by
        in-place optimization or by hand."""
        if (
            self.interp_coeffs is not None
            and self.interp_positions_hash != self._positions_hash()
        ):
            self._drop_interpolation_grid()

    def optimize(
        self,
        n_iter,
        inplace=False,
        propagate_exception=False,
        **gradient_descent_params,
    ):
        """Run optmization on the embedding for a given number of steps.

        Please see the :ref:`parameter-guide` for more information.

        Parameters
        ----------
        n_iter: int
            The number of optimization iterations.

        learning_rate: Union[str, float, array_like]
            The learning rate for t-SNE optimization. When
            ``learning_rate="auto"`` the appropriate learning rate is selected
            according to N / exaggeration as determined in Belkina et al.
            (2019), Nature Communications. Note that this will result in a
            different learning rate during the early exaggeration phase and
            afterwards, and that with an exaggeration schedule the learning
            rate follows the schedule, iteration by iteration. This should
            *not* be used when adding samples into existing embeddings, where
            the learning rate often needs to be much lower to obtain
            convergence. A 1-D sequence with one value per iteration (length
            ``n_iter``) sets the learning rate of each iteration.

        exaggeration: Union[float, array_like]
            The exaggeration factor is used to increase the attractive forces of
            nearby points, producing more compact clusters. A 1-D sequence with
            one positive value per iteration (length ``n_iter``) sets the
            exaggeration of each iteration, e.g.
            ``exaggeration=cosine_schedule(12, 1, n_iter)`` from
            :mod:`openTSNE.schedules`.

        dof: Union[float, str]
            Degrees of freedom as described in Kobak et al. "Heavy-tailed
            kernels reveal a finer cluster structure in t-SNE visualisations",
            2019. Defaults to the mode the embedding was created with, so an
            embedding created with ``dof="auto"`` keeps learning unless a
            fixed value is passed for this call (e.g. ``dof=embedding.dof_``
            to freeze the current value). If ``dof="auto"``, learning resumes
            from the embedding's current ``dof_`` and the learned value is
            written back to it. Combining ``dof="auto"`` with
            ``exaggeration != 1`` emits a warning, since the dof gradient is
            then not the gradient of the KL divergence.

        initial_dof: Optional[float]
            Restart dof learning from this value instead of the current
            ``dof_`` when ``dof="auto"``. Applies only to this call. Ignored
            otherwise (and a warning is emitted if given alongside a fixed
            ``dof``).

        momentum: float
            Momentum accounts for gradient directions from previous iterations,
            resulting in faster convergence.

        negative_gradient_method: str
            ``h2`` or ``H2`` selects the hierarchical matrix approximation
            for 1-D, 2-D or 3-D embeddings. ``auto`` never selects H2. It
            chooses between Barnes-Hut (``bh``, ``BH``,
            ``barnes-hut``) for smaller data sets and interpolation (``fft``,
            ``FFT``, ``interpolation``) for larger ones.

        theta: float
            This is the trade-off parameter between speed and accuracy of the
            tree approximation method. Typical values range from 0.2 to 0.8. The
            value 0 indicates that no approximation is to be made and produces
            exact results also producing longer runtime.

        h2_tol: float
            Only used when ``negative_gradient_method="h2"``. The relative accuracy
            to which the hierarchical matrix is compressed, between 0 and 1. Lower
            values provide more accurate gradient estimations at the cost of
            longer runtime. It is not a bound on the error. At the default 0.001,
            repulsive forces are typically within 0.1% as a whole. The gradient is
            what is left of them next to the attractive forces, so its relative error
            grows where the two nearly cancel.

        n_interpolation_points: int
            Only used when ``negative_gradient_method="fft"`` or its other
            aliases. The number of interpolation points to use within each grid
            cell for interpolation based t-SNE. It is highly recommended leaving
            this value at the default 3.

        min_num_intervals: int
            Only used when ``negative_gradient_method="fft"`` or its other
            aliases. The minimum number of grid cells to use, regardless of the
            ``ints_in_interval`` parameter. Higher values provide more accurate
            gradient estimations.

        inplace: bool
            Whether or not to create a copy of the embedding or to perform
            updates inplace.

        propagate_exception: bool
            The optimization process can be interrupted using callbacks. This
            flag indicates whether we should propagate that exception or to
            simply stop optimization and return the resulting embedding.

        max_grad_norm: float
            Maximum gradient norm. If the norm exceeds this value, it will be
            clipped. This is most beneficial when adding points into an existing
            embedding and the new points overlap with the reference points,
            leading to large gradients. This can make points "shoot off" from
            the embedding, causing the interpolation method to compute a very
            large grid, and leads to worse results.

        max_step_norm: float
            Maximum update norm. If the norm exceeds this value, it will be
            clipped. This prevents points from "shooting off" from
            the embedding.

        n_jobs: int
            The number of threads to use while running t-SNE. This follows the
            scikit-learn convention, ``-1`` meaning all processors, ``-2``
            meaning all but one, etc.

        callbacks: Callable[[IterationState], bool]
            Callbacks, which will be run every ``callbacks_every_iters``
            iterations. Each callback receives an :class:`IterationState`
            snapshot — see that class for the available fields and the
            distinction between the per-call ``state.iteration`` counter and
            the cumulative ``state.embedding.optimization_iters_`` counter.
            Returning ``True`` from any callback will interrupt the
            optimization. The legacy three-argument signature
            ``callback(iteration, error, embedding)`` is still accepted but
            emits a ``FutureWarning`` and will be removed in a future release.

        callbacks_every_iters: int
            How many iterations should pass between each time the callbacks are
            invoked.

        Returns
        -------
        TSNEEmbedding
            An optimized t-SNE embedding.

        Raises
        ------
        OptimizationInterrupt
            If a callback stops the optimization and the ``propagate_exception``
            flag is set, then an exception is raised.

        """
        # Typically we want to return a new embedding and keep the old one intact
        if inplace:
            embedding = self
        else:
            embedding = TSNEEmbedding(
                np.copy(self),
                self.affinities,
                random_state=self.random_state,
                optimizer=self.optimizer.copy(),
                **self.gradient_descent_params,
            )
            embedding.dof_ = self.dof_
            embedding.optimization_iters_ = self.optimization_iters_

        # If optimization parameters were passed to this funciton, prefer those
        # over the defaults specified in the TSNE object
        optim_params = dict(self.gradient_descent_params)
        optim_params.update(gradient_descent_params)
        optim_params["n_iter"] = n_iter
        _handle_nice_params(embedding, optim_params)

        try:
            # Run gradient descent with the embedding optimizer so gains are
            # properly updated and kept
            error, embedding = embedding.optimizer(
                embedding=embedding, P=self.affinities.P, **optim_params
            )

        except OptimizationInterrupt as ex:
            log.info("Optimization was interrupted with callback.")
            if propagate_exception:
                raise ex
            error, embedding = ex.error, ex.final_embedding

        embedding.kl_divergence_ = error

        return embedding

    def transform(
        self,
        X,
        perplexity=5,
        initialization="median",
        k=25,
        learning_rate=0.1,
        early_exaggeration=4,
        early_exaggeration_iter=0,
        exaggeration=1.5,
        n_iter=250,
        initial_momentum=0.8,
        final_momentum=0.8,
        max_grad_norm=0.25,
        max_step_norm=None,
        dof=None,
    ):
        """Embed new points into the existing embedding.

        This procedure optimizes each point only with respect to the existing
        embedding i.e. it ignores any interactions between the points in ``X``
        among themselves.

        Please see the :ref:`parameter-guide` for more information.

        Parameters
        ----------
        X: np.ndarray
            The new samples, with shape ``(n_new, n_features)`` and the same
            feature order as the reference data. If the reference embedding was
            built with ``metric="precomputed"``, pass a distance matrix of shape
            ``(n_new, n_reference)``. Rows correspond to new samples and columns
            correspond to reference samples in the order used to fit the
            embedding.

        perplexity: float
            Perplexity can be thought of as the continuous :math:`k` number of
            nearest neighbors, for which t-SNE will attempt to preserve
            distances. However, when transforming, we only consider neighbors in
            the existing embedding i.e. each data point is placed into the
            embedding, independently of other new data points.

        initialization: Union[np.ndarray, str]
            The initial point positions to be used in the embedding space. Can
            be a precomputed numpy array, ``median``, ``weighted`` or
            ``random``. In all cases, ``median`` of ``weighted`` should be
            preferred.

        k: int
            The number of nearest neighbors to consider when initially placing
            the point onto the embedding. This is different from ``perpelxity``
            because perplexity affects optimization while this only affects the
            initial point positions.

        learning_rate: Union[str, float]
            The learning rate for t-SNE optimization. When
            ``learning_rate="auto"`` the appropriate learning rate is selected
            according to N / exaggeration as determined in Belkina et al.
            (2019), Nature Communications. Note that this will result in a
            different learning rate during the early exaggeration phase and
            afterwards. This should *not* be used when adding samples into
            existing embeddings, where the learning rate often needs to be much
            lower to obtain convergence.

        early_exaggeration_iter: int
            The number of iterations to run in the *early exaggeration* phase.

        early_exaggeration: Union[float, array_like]
            The exaggeration factor to use during the *early exaggeration* phase.
            Typical values range from 4 to 32. A 1-D sequence with one value
            per iteration (length ``early_exaggeration_iter``) sets the
            exaggeration of each iteration.

        n_iter: int
            The number of iterations to run in the normal optimization regime.

        exaggeration: Union[float, array_like]
            The exaggeration factor to use during the normal optimization phase.
            This can be used to form more densely packed clusters and is useful
            for large data sets. A 1-D sequence with one value per iteration
            (length ``n_iter``) sets the exaggeration of each iteration.

        initial_momentum: float
            The momentum to use during the *early exaggeration* phase.

        final_momentum: float
            The momentum to use during the normal optimization phase.

        max_grad_norm: float
            Maximum gradient norm. If the norm exceeds this value, it will be
            clipped. This is most beneficial when adding points into an existing
            embedding and the new points overlap with the reference points,
            leading to large gradients. This can make points "shoot off" from
            the embedding, causing the interpolation method to compute a very
            large grid, and leads to worse results.

        max_step_norm: float
            Maximum update norm. If the norm exceeds this value, it will be
            clipped. This prevents points from "shooting off" from
            the embedding.

        dof: Optional[float]
            Degrees of freedom for the new points, held fixed during their
            optimization. Defaults to the embedding's ``dof_``. dof cannot be
            learned for new points: against a fixed reference embedding the
            objective has no interior optimum in dof, so ``dof="auto"`` raises a
            ``ValueError``.

        Returns
        -------
        PartialTSNEEmbedding
            The positions of the new points in the embedding space.

        """

        # Since the standard usage of t-SNE uses perplexities, check if the
        # currently used affinity class supports either the `perplexity` or
        # `perplexities` parameters.
        affinity_signature = inspect.signature(self.affinities.to_new)
        if "perplexity" in affinity_signature.parameters:
            affinity_params = {"perplexity": perplexity}
        elif "perplexities" in affinity_signature.parameters:
            affinity_params = {"perplexities": perplexity}
        else:
            raise TypeError(
                f"`transform` currently does not support "
                f"{self.affinities.__class__.__name__} affinities. Please use "
                f"`prepare_partial` and `optimize` to add points to the embedding."
            )

        embedding = self.prepare_partial(
            X,
            initialization=initialization,
            k=k,
            dof=dof,
            **affinity_params,
        )

        try:
            embedding.optimize(
                n_iter=early_exaggeration_iter,
                learning_rate=learning_rate,
                exaggeration=early_exaggeration,
                momentum=initial_momentum,
                inplace=True,
                propagate_exception=True,
                max_grad_norm=max_grad_norm,
                max_step_norm=max_step_norm,
            )
            embedding.optimize(
                n_iter=n_iter,
                learning_rate=learning_rate,
                exaggeration=exaggeration,
                momentum=final_momentum,
                inplace=True,
                propagate_exception=True,
                max_grad_norm=max_grad_norm,
                max_step_norm=max_step_norm,
            )

        except OptimizationInterrupt as ex:
            log.info("Optimization was interrupted with callback.")
            embedding = ex.final_embedding

        return embedding

    def prepare_partial(
        self,
        X,
        initialization="median",
        k=25,
        dof=None,
        **affinity_params,
    ):
        """Prepare a partial embedding which can be optimized.

        Parameters
        ----------
        X: np.ndarray
            The data matrix to be added to the existing embedding.

        initialization: Union[np.ndarray, str]
            The initial point positions to be used in the embedding space. Can
            be a precomputed numpy array, ``median``, ``weighted`` or
            ``random``. In all cases, ``median`` of ``weighted`` should be
            preferred.

        k: int
            The number of nearest neighbors to consider when initially placing
            the point onto the embedding. This is different from ``perpelxity``
            because perplexity affects optimization while this only affects the
            initial point positions.

        dof: Optional[float]
            Degrees of freedom for the new points, held fixed during their
            optimization. Defaults to the embedding's ``dof_``. dof cannot be
            learned for new points: against a fixed reference embedding the
            objective has no interior optimum in dof, so ``dof="auto"`` raises a
            ``ValueError``.

        **affinity_params: dict
            Additional params to be passed to the ``Affinities.to_new`` method.
            Please see individual :class:`~openTSNE.affinity.Affinities`
            implementations as the parameters differ between implementations.

        Returns
        -------
        PartialTSNEEmbedding
            An unoptimized :class:`PartialTSNEEmbedding` object, prepared for
            optimization.

        """
        if dof is None:
            dof = self.dof_
        elif dof == "auto":
            raise ValueError(
                "`dof='auto'` is not supported when embedding new points into an "
                "existing embedding: against a fixed reference embedding the "
                "objective has no interior optimum in dof. Pass a fixed `dof`, or "
                "leave it unset to use the embedding's `dof_`."
            )

        # To maintain perfect backwards compatibility and to handle the very
        # specific case when the user wants to pass in `perplexity` to the
        # multiscale affinity object (multiscale accepts `perplexities`), rename
        # this parameter so everything works
        affinity_signature = inspect.signature(self.affinities.to_new)
        if (
            "perplexities" in affinity_signature.parameters
            and "perplexities" in affinity_signature.parameters
            and "perplexity" in affinity_params
            and "perplexities" not in affinity_params
        ):
            affinity_params["perplexities"] = affinity_params.pop("perplexity")

        # Only affinities with a Gaussian kernel report bandwidths
        if "return_bandwidths" in affinity_signature.parameters:
            affinity_params["return_bandwidths"] = True
        P, neighbors, distances, *bandwidths = self.affinities.to_new(
            X, return_distances=True, **affinity_params
        )
        # FixedSigmaNN reports bandwidths but does not search for them
        bandwidths += [None] * (2 - len(bandwidths))

        # If initial positions are given in an array, use a copy of that
        if isinstance(initialization, np.ndarray):
            init_checks.num_samples(initialization.shape[0], X.shape[0])
            init_checks.num_dimensions(initialization.shape[1], self.shape[1])

            embedding = np.array(initialization)
        # Random initialization with isotropic normal distribution
        elif initialization == "random":
            embedding = initialization_scheme.random(
                X, self.shape[1], self.random_state
            )
        elif initialization == "weighted":
            embedding = initialization_scheme.weighted_mean(
                X, self, neighbors[:, :k], distances[:, :k]
            )
        elif initialization == "median":
            embedding = initialization_scheme.median(self, neighbors[:, :k])
        else:
            raise ValueError(f"Unrecognized initialization scheme `{initialization}`.")

        gd_params = dict(self.gradient_descent_params, dof=dof)
        partial_embedding = PartialTSNEEmbedding(embedding, self, P=P, **gd_params)
        partial_embedding.sigmas_, partial_embedding.bandwidth_converged_ = bandwidths
        return partial_embedding

    def prepare_interpolation_grid(self, padding=0.25, dof=None, **grid_params):
        """Evaluate and save the interpolation grid coefficients.

        Parameters
        ----------
        padding: float
            During standard optimization, the grid hugs the embedding points as
            closely as possible, but this is not what we want when performing
            transform. This paraemter specifies how much empty space should be
            appended in each dimension. The values are given in percentages.

        dof: Optional[float]
            The degrees of freedom of the kernel the grid encodes, i.e. the dof
            the new points are optimized with. Defaults to the embedding's
            ``dof_``.

        grid_params
            Any of ``n_interpolation_points``, ``min_num_intervals`` and
            ``ints_in_interval``. The new points must be optimized with the same
            values. Default to the embedding's own parameters.

        """
        if dof is None:
            dof = self.dof_

        unknown = set(grid_params) - set(self._INTERP_PARAMS)
        if unknown:
            raise TypeError(f"Unknown interpolation grid parameters: {sorted(unknown)}")
        grid_params = {
            name: grid_params.get(name, self.gradient_descent_params[name])
            for name in self._INTERP_PARAMS
        }

        if self.shape[1] == 1:
            f = _tsne.prepare_negative_gradient_fft_interpolation_grid_1d
        elif self.shape[1] == 2:
            f = _tsne.prepare_negative_gradient_fft_interpolation_grid_2d
        else:
            raise RuntimeError("Cannot prepare interpolation grid for >2d embeddings")

        result = f(
            self.ravel() if self.shape[1] == 1 else self,
            **grid_params,
            dof=dof,
            padding=padding,
        )
        self.interp_dof = dof
        self.interp_positions_hash = self._positions_hash()
        self.interp_params = grid_params

        if len(result) == 2:  # 1d case
            self.interp_coeffs, self.box_x_lower_bounds = result
        elif len(result) == 3:  # 2d case
            self.interp_coeffs, self.box_x_lower_bounds, self.box_y_lower_bounds = (
                result
            )
        else:
            raise RuntimeError(
                "Prepare interpolation grid function returned >3 values!"
            )

    def _interpolation_grid_ball(self):
        """The center and radius of the largest ball inside the interpolation grid:
        the whole grid in 1-D, a disc in 2-D."""
        bounds = [self.box_x_lower_bounds, self.box_y_lower_bounds][:self.shape[1]]
        lower = np.array([b[0] for b in bounds])
        # The grid is equally wide along each dimension
        box_width = bounds[0][1] - bounds[0][0]
        radius = (bounds[0][-1] + box_width - lower[0]) / 2
        return lower + radius, radius

    def _padded_ball(self, padding=0.25):
        """The center and radius of the ball that `_interpolation_grid_ball` finds in a
        grid with this padding, for methods without a grid."""
        lower, upper = np.min(self, axis=0), np.max(self, axis=0)
        center = np.asarray((lower + upper) / 2)
        return center, np.max(upper - lower) / 2 * (1 + padding)

    # Sentinel marking the start of openTSNE-specific pickle state. The
    # numpy ndarray pickle state is a tuple of opaque values, so we append a
    # single tagged dict as the last element. This lets us evolve the schema
    # by bumping `_PICKLE_VERSION` without relying on the tuple length.
    _PICKLE_SENTINEL = "__openTSNE_TSNEEmbedding__"
    _PICKLE_VERSION = 2

    def __reduce__(self):
        state = super().__reduce__()
        payload = {
            "_sentinel": self._PICKLE_SENTINEL,
            "_version": self._PICKLE_VERSION,
            "optimizer": self.optimizer,
            "affinities": self.affinities,
            "gradient_descent_params": self.gradient_descent_params,
            "random_state": self.random_state,
            "kl_divergence_": self.kl_divergence_,
            "interp_coeffs": self.interp_coeffs,
            "interp_dof": self.interp_dof,
            "interp_positions_hash": self.interp_positions_hash,
            "interp_params": self.interp_params,
            "box_x_lower_bounds": self.box_x_lower_bounds,
            "box_y_lower_bounds": self.box_y_lower_bounds,
            "dof_": self.dof_,
            "optimization_iters_": self.optimization_iters_,
        }
        new_state = state[2] + (payload,)
        return state[0], state[1], new_state

    def __setstate__(self, state):
        if (
            isinstance(state[-1], dict)
            and state[-1].get("_sentinel") == self._PICKLE_SENTINEL
        ):
            payload = state[-1]
            version = payload.get("_version")
            if version == 2:
                self._restore_v2(payload)
                super().__setstate__(state[:-1])
                return
            raise ValueError(
                f"Unsupported TSNEEmbedding pickle version: {version!r}. "
                "This pickle was produced by a newer openTSNE."
            )

        # Legacy (pre-versioning) tuple layouts. Kept for backwards
        # compatibility with pickles produced before the sentinel was added.
        self._restore_legacy(state)

    def _restore_v2(self, payload):
        self.optimizer = payload["optimizer"]
        self.affinities = payload["affinities"]
        self.gradient_descent_params = payload["gradient_descent_params"]
        self.random_state = payload["random_state"]
        self.kl_divergence_ = payload["kl_divergence_"]
        self.interp_coeffs = payload["interp_coeffs"]
        self.interp_dof = payload["interp_dof"]
        # Without a hash, a stored grid may be outdated, and without its parameters,
        # it may be misread. It is rebuilt when used if either is missing
        self.interp_positions_hash = payload.get("interp_positions_hash")
        self.interp_params = payload.get("interp_params")
        self.box_x_lower_bounds = payload["box_x_lower_bounds"]
        self.box_y_lower_bounds = payload["box_y_lower_bounds"]
        self.dof_ = payload["dof_"]
        self.optimization_iters_ = payload["optimization_iters_"]

    def _restore_legacy(self, state):
        # Pre-sentinel layouts (oldest → newest):
        #   12 elems: no optimizer (early bug — `gradient_descent` was missing
        #             from the pickle).
        #   13 elems: with optimizer (added later).
        # Neither layout stored `dof_` or `optimization_iters_`. Only fixed dof
        # existed then, so `dof_` is recovered from the stored parameters.
        self.optimization_iters_ = 0

        self.box_y_lower_bounds = state[-1]
        self.box_x_lower_bounds = state[-2]
        self.interp_coeffs = state[-3]
        self.kl_divergence_ = state[-4]
        self.random_state = state[-5]
        self.gradient_descent_params = state[-6]
        self.affinities = state[-7]

        dof = self.gradient_descent_params.get("dof")
        self.dof_ = dof if isinstance(dof, (int, float)) else None
        # A stored grid was built with the embedding's own, fixed dof
        self.interp_dof = self.dof_
        # Without a hash, a stored grid may be outdated, and without its parameters,
        # it may be misread. It is rebuilt when used if either is missing
        self.interp_positions_hash = None
        self.interp_params = None

        if len(state) == 12:
            self.optimizer = gradient_descent()
            super().__setstate__(state[:-7])
        elif len(state) == 13:
            self.optimizer = state[-8]
            super().__setstate__(state[:-8])
        else:
            raise ValueError(
                f"Unrecognized legacy TSNEEmbedding pickle layout "
                f"(length={len(state)})."
            )

    @property
    def kl_divergence(self):
        warnings.warn(
            "The `kl_divergence` attribute is deprecated and will be removed "
            "in a future release. Use `kl_divergence_` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.kl_divergence_

    @property
    def sigmas_(self):
        return getattr(self.affinities, "sigmas_", None)

    @property
    def bandwidth_converged_(self):
        return getattr(self.affinities, "bandwidth_converged_", None)


class TSNE(BaseEstimator):
    """t-Distributed Stochastic Neighbor Embedding.

    Please see the :ref:`parameter-guide` for more information.

    Parameters
    ----------
    n_components: int
        The dimension of the embedding space. This deafults to 2 for easy
        visualization, but sometimes 1 is used for t-SNE heatmaps. t-SNE is
        not designed to embed into higher dimension and please note that
        acceleration schemes break down and are not fully implemented.

    perplexity: float
        Perplexity can be thought of as the continuous :math:`k` number of
        nearest neighbors, for which t-SNE will attempt to preserve distances.

    learning_rate: Union[str, float]
        The learning rate for t-SNE optimization. When ``learning_rate="auto"``
        the appropriate learning rate is selected according to N / exaggeration
        as determined in Belkina et al. (2019), Nature Communications. Note that
        this will result in a different learning rate during the early
        exaggeration phase and afterwards, and that with an exaggeration
        schedule the learning rate follows the schedule, iteration by
        iteration. This should *not* be used when adding samples into existing
        embeddings, where the learning rate often needs to be much lower to
        obtain convergence.

    early_exaggeration_iter: int
        The number of iterations to run in the *early exaggeration* phase.

    early_exaggeration: Union[str, float, array_like]
        The exaggeration factor to use during the *early exaggeration* phase.
        Typical values range from 4 to 32. When ``early_exaggeration="auto"``
        early exaggeration factor defaults to 12, unless desired subsequent
        exaggeration is higher, i.e.: ``early_exaggeration = max(12,
        exaggeration)``, taking the largest value of an exaggeration schedule.
        A 1-D sequence with one value per iteration (length
        ``early_exaggeration_iter``) sets the exaggeration of each iteration,
        e.g. ``early_exaggeration=cosine_schedule(12, 1, 250)`` from
        :mod:`openTSNE.schedules` decays it smoothly instead of switching
        abruptly to ``exaggeration``.

    n_iter: int
        The number of iterations to run in the normal optimization regime.

    exaggeration: Union[float, array_like]
        The exaggeration factor to use during the normal optimization phase.
        This can be used to form more densely packed clusters and is useful
        for large data sets. A 1-D sequence with one value per iteration
        (length ``n_iter``) sets the exaggeration of each iteration.

    dof: Union[float, str]
        Degrees of freedom as described in Kobak et al. "Heavy-tailed kernels
        reveal a finer cluster structure in t-SNE visualisations", 2019. If
        ``dof="auto"``, the degrees of freedom are learned jointly with the
        embedding, with either the Barnes-Hut or the FFT negative gradient
        method. dof is held at 1 during the early exaggeration phase and
        learned only in the normal optimization phase. If ``exaggeration`` is
        set to a value other than 1, learning emits a warning, since the dof
        gradient is then not the gradient of the KL divergence. The learned
        value is written to ``embedding.dof_``, and further ``optimize()``
        calls continue learning from it. dof cannot be learned for new points
        added with ``transform``; they use the embedding's ``dof_`` or a fixed
        value.

    initial_dof: Optional[float]
        Value that dof learning starts from at the beginning of the normal
        optimization phase when ``dof="auto"``. If unset, learning starts at
        1. Ignored when ``dof`` is a fixed float (a warning is emitted in that
        case).

    theta: float
        Only used when ``negative_gradient_method="bh"`` or its other aliases.
        This is the trade-off parameter between speed and accuracy of the tree
        approximation method. Typical values range from 0.2 to 0.8. The value 0
        indicates that no approximation is to be made and produces exact results
        also producing longer runtime. Default is 0.5.

    h2_tol: float
        Only used when ``negative_gradient_method="h2"``. The relative accuracy
        to which the hierarchical matrix is compressed, between 0 and 1. Lower
        values provide more accurate gradient estimations at the cost of
        longer runtime. It is not a bound on the error. At the default 0.001,
        repulsive forces are typically within 0.1% as a whole. The gradient is
        what is left of them next to the attractive forces, so its relative error
        grows where the two nearly cancel.

    n_interpolation_points: int
        Only used when ``negative_gradient_method="fft"`` or its other aliases.
        The number of interpolation points to use within each grid cell for
        interpolation based t-SNE. It is highly recommended leaving this value
        at the default 3.

    min_num_intervals: int
        Only used when ``negative_gradient_method="fft"`` or its other aliases.
        The minimum number of grid cells to use, regardless of the
        ``ints_in_interval`` parameter. Higher values provide more accurate
        gradient estimations.

    max_num_intervals: Optional[int]
        Only used when ``negative_gradient_method="fft"`` or its other aliases.
        The largest number of grid cells per dimension. Once the embedding
        spans more than this many ``ints_in_interval``-wide cells, the cells
        widen and the gradient estimate loses accuracy. ``None`` removes the
        limit, at a memory and time cost that grows with the square of the
        embedding's extent in 2-D.

    ints_in_interval: float
        Only used when ``negative_gradient_method="fft"`` or its other aliases.
        Indicates how large a grid cell should be e.g. a value of 3 indicates a
        grid side length of 3. Lower values provide more accurate gradient
        estimations.

    initialization: Union[np.ndarray, str]
        The initial point positions to be used in the embedding space. Can be a
        precomputed numpy array, ``pca``, ``spectral`` or ``random``. Please
        note that when passing in a precomputed positions, it is highly
        recommended that the point positions have small variance
        (std(Y) < 0.0001), otherwise you may get poor embeddings.

    metric: Union[str, Callable]
        The metric to be used to compute affinities between points in the
        original space.

    metric_params: dict
        Additional keyword arguments for the metric function.

    initial_momentum: float
        The momentum to use during the *early exaggeration* phase.

    final_momentum: float
        The momentum to use during the normal optimization phase.

    max_grad_norm: float
        Maximum gradient norm. If the norm exceeds this value, it will be
        clipped. This is most beneficial when adding points into an existing
        embedding and the new points overlap with the reference points,
        leading to large gradients. This can make points "shoot off" from
        the embedding, causing the interpolation method to compute a very
        large grid, and leads to worse results.

    max_step_norm: float
        Maximum update norm. If the norm exceeds this value, it will be
        clipped. This prevents points from "shooting off" from
        the embedding.

    n_jobs: int
        The number of threads to use while running t-SNE. This follows the
        scikit-learn convention, ``-1`` meaning all processors, ``-2`` meaning
        all but one, etc.

    neighbors: str
        Specifies the nearest neighbor method to use. Can be ``exact``, ``rinnd``,
        ``annoy``, ``pynndescent``, ``hnsw``, ``approx``, or ``auto`` (default).
        ``approx`` uses rinnd if the input data matrix is not a sparse object and
        if rinnd supports the given metric. Otherwise it uses Pynndescent.
        ``auto`` uses exact nearest neighbors for N<1000 and the same heuristic as
        ``approx`` for N>=1000.
        ``hnsw`` uses hnswlib, which must be installed separately
        (``pip install hnswlib``) and supports the ``euclidean``, ``l2``,
        ``cosine``, ``dot``, and ``ip`` metrics.

    knn_kwargs: Optional[None, dict]
        Optional keyword arguments that will be passed to the ``knn_index``.

    negative_gradient_method: str
        Specifies the negative gradient approximation method to use. For smaller
        data sets, the Barnes-Hut approximation is appropriate and can be set
        using one of the following aliases: ``bh``, ``BH`` or ``barnes-hut``.
        For larger data sets, the FFT accelerated interpolation method is more
        appropriate and can be set using one of the following aliases: ``fft``,
        ``FFT`` or ``interpolation``. Alternatively, you can use ``auto`` to
        approximately select the faster method.

        ``h2`` or ``H2`` selects the hierarchical matrix approximation for 1-D,
        2-D or 3-D embeddings. ``auto`` never selects H2. During ``transform``, the
        hierarchy is built only on the fitted points.

    callbacks: Union[Callable, List[Callable]]
        Callbacks, which will be run every ``callbacks_every_iters`` iterations.

    callbacks_every_iters: int
        How many iterations should pass between each time the callbacks are
        invoked.

    random_state: Union[int, RandomState]
        If the value is an int, random_state is the seed used by the random
        number generator. If the value is a RandomState instance, then it will
        be used as the random number generator. If the value is None, the random
        number generator is the RandomState instance used by `np.random`.

    verbose: bool

    """

    def __init__(
        self,
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        early_exaggeration_iter=250,
        early_exaggeration="auto",
        n_iter=500,
        exaggeration=None,
        dof=1,
        initial_dof=None,
        theta=0.5,
        n_interpolation_points=3,
        min_num_intervals=50,
        ints_in_interval=1,
        max_num_intervals=1000,
        initialization="pca",
        metric="euclidean",
        metric_params=None,
        initial_momentum=0.8,
        final_momentum=0.8,
        max_grad_norm=None,
        max_step_norm=5,
        n_jobs=1,
        neighbors="auto",
        knn_kwargs=None,
        negative_gradient_method="auto",
        callbacks=None,
        callbacks_every_iters=50,
        random_state=None,
        verbose=False,
        h2_tol=1e-3,
    ):
        self.n_components = n_components
        self.perplexity = perplexity
        self.learning_rate = learning_rate
        if isinstance(early_exaggeration, str) and early_exaggeration == "auto":
            if exaggeration is None:
                self.early_exaggeration = 12
            else:
                self.early_exaggeration = max(12, float(np.max(exaggeration)))
        else:
            self.early_exaggeration = early_exaggeration
        self.early_exaggeration_iter = early_exaggeration_iter
        self.n_iter = n_iter
        self.exaggeration = exaggeration
        # Check schedule lengths here, before `fit` spends time on affinities
        _per_iteration(
            self.early_exaggeration, early_exaggeration_iter, "early_exaggeration"
        )
        if exaggeration is not None:
            _per_iteration(exaggeration, n_iter, "exaggeration")
        self.dof = dof
        self.initial_dof = initial_dof
        self.theta = theta
        self.n_interpolation_points = n_interpolation_points
        self.min_num_intervals = min_num_intervals
        self.ints_in_interval = ints_in_interval
        self.max_num_intervals = max_num_intervals
        self.h2_tol = h2_tol

        # Check if the number of components match the initialization dimension
        if isinstance(initialization, np.ndarray):
            init_checks.num_dimensions(initialization.shape[1], n_components)
        self.initialization = initialization

        self.metric = metric
        self.metric_params = metric_params
        self.initial_momentum = initial_momentum
        self.final_momentum = final_momentum
        self.max_grad_norm = max_grad_norm
        self.max_step_norm = max_step_norm
        self.n_jobs = n_jobs

        self.neighbors = neighbors
        self.knn_kwargs = knn_kwargs
        self.negative_gradient_method = negative_gradient_method

        self.callbacks = callbacks
        self.callbacks_every_iters = callbacks_every_iters

        self.random_state = random_state
        self.verbose = verbose

    def __setstate__(self, state):
        # Pickles from before H2 was added have no tolerance
        super().__setstate__({"h2_tol": 1e-3, **state})

    def fit(self, X=None, affinities=None, initialization=None):
        """Fit a t-SNE embedding for a given data set.

        Runs the standard t-SNE optimization, consisting of the early
        exaggeration phase and a normal optimization phase.

        This function call be called in two ways.

        1.  We can call it in the standard way using a ``np.array``. This will
            compute the affinity matrix and initialization, and run the optimization
            as usual.
        2.  We can also pass in a precomputed ``affinity`` object, which will
            override the affinity-related paramters specified in the constructor.
            This is useful when you wish to use custom affinity objects.

        Please note that some initialization schemes require ``X`` to be specified,
        e.g. PCA. If the initilization is not able to be computed, we default to
        using spectral initilization calculated from the affinity matrix.

        Parameters
        ----------
        X: Optional[np.ndarray]
            The data matrix to be embedded.

        affinities: Optional[openTSNE.affinity.Affinities]
            A precomputed affinity object. If specified, other affinity-related
            parameters are ignored e.g. `perplexity` and anything nearest-neighbor
            search related.

        initialization: Optional[np.ndarray]
            The initial point positions to be used in the embedding space. Can be
            a precomputed numpy array, ``pca``, ``spectral`` or ``random``. Please
            note that when passing in a precomputed positions, it is highly
            recommended that the point positions have small variance
            (std(Y) < 0.0001), otherwise you may get poor embeddings.

        Returns
        -------
        TSNEEmbedding
            A fully optimized t-SNE embedding.

        """
        if self.verbose:
            # Abbreviate per-iteration schedules
            with np.printoptions(threshold=10):
                print("-" * 80, repr(self), "-" * 80, sep="\n")

        embedding = self.prepare_initial(X, affinities, initialization)

        # With `dof="auto"`, dof is held at 1 during early exaggeration, where
        # its gradient is not that of the KL divergence, and is learned only
        # in the normal phase, starting from `initial_dof`
        early_dof_params, dof_params = {}, {}
        if self.dof == "auto":
            early_dof_params = {"dof": 1}
            dof_params = {"initial_dof": self.initial_dof}

        try:
            # Early exaggeration with lower momentum to allow points to find more
            # easily move around and find their neighbors
            embedding.optimize(
                n_iter=self.early_exaggeration_iter,
                exaggeration=self.early_exaggeration,
                momentum=self.initial_momentum,
                inplace=True,
                propagate_exception=True,
                **early_dof_params,
            )

            # Restore actual affinity probabilities and increase momentum to get
            # final, optimized embedding
            embedding.optimize(
                n_iter=self.n_iter,
                exaggeration=self.exaggeration,
                momentum=self.final_momentum,
                inplace=True,
                propagate_exception=True,
                **dof_params,
            )

        except OptimizationInterrupt as ex:
            log.info("Optimization was interrupted with callback.")
            embedding = ex.final_embedding

        return embedding

    def prepare_initial(self, X=None, affinities=None, initialization=None):
        """Prepare the initial embedding which can be optimized as needed.

        This function call be called in two ways.

        1.  We can call it in the standard way using a ``np.array``. This will
            compute the affinity matrix and initialization as usual.
        2.  We can also pass in a precomputed ``affinity`` object, which will
            override the affinity-related paramters specified in the constructor.
            This is useful when you wish to use custom affinity objects.

        Please note that some initialization schemes require ``X`` to be specified,
        e.g. PCA. If the initilization is not able to be computed, we default to
        using spectral initilization calculated from the affinity matrix.

        Parameters
        ----------
        X: Optional[np.ndarray]
            The data matrix to be embedded.

        affinities: Optional[openTSNE.affinity.Affinities]
            A precomputed affinity object. If specified, other affinity-related
            parameters are ignored e.g. `perplexity` and anything nearest-neighbor
            search related.

        initialization: Optional[np.ndarray]
            The initial point positions to be used in the embedding space. Can be
            a precomputed numpy array, ``pca``, ``spectral`` or ``random``. Please
            note that when passing in a precomputed positions, it is highly
            recommended that the point positions have small variance
            (std(Y) < 0.0001), otherwise you may get poor embeddings.

        Returns
        -------
        TSNEEmbedding
            An unoptimized :class:`TSNEEmbedding` object, prepared for
            optimization.

        """

        # Either `X` or `affinities` must be specified
        if X is None and affinities is None and initialization is None:
            raise ValueError(
                "At least one of the parameters `X` or `affinities` must be specified!"
            )

        # If precomputed affinites are given, use those, otherwise proceed with
        # standard perpelxity-based affinites
        if affinities is None:
            affinities = MultiscaleMixture(
                X,
                self.perplexity,
                method=self.neighbors,
                metric=self.metric,
                metric_params=self.metric_params,
                n_jobs=self.n_jobs,
                random_state=self.random_state,
                verbose=self.verbose,
                knn_kwargs=self.knn_kwargs,
            )
        else:
            if not isinstance(affinities, Affinities):
                raise ValueError(
                    "`affinities` must be an instance of `openTSNE.affinity.Affinities`"
                )
            log.info(
                "Precomputed affinities provided. Ignoring perplexity-related parameters."
            )

        # If a precomputed initialization was specified, use that, otherwise
        # use the parameters specified in the constructor
        if initialization is None:
            initialization = self.initialization
            log.info(
                "Precomputed initialization provided. Ignoring initalization-related "
                "parameters."
            )

        # If only the affinites have been specified, and the initialization depends
        # on `X`, switch to spectral initalization
        if X is None and isinstance(initialization, str) and initialization == "pca":
            log.warning(
                "Attempting to use `pca` initalization, but no `X` matrix specified! "
                "Using `spectral` initilization instead, which doesn't need access "
                "to the data matrix"
            )
            initialization = "spectral"

        # Same spiel for precomputed distance matrices
        if (
            self.metric == "precomputed"
            and isinstance(initialization, str)
            and initialization == "pca"
        ):
            log.warning(
                "Attempting to use `pca` initalization, but using precomputed "
                "distance matrix! Using `spectral` initilization instead, which "
                "doesn't need access to the data matrix."
            )
            initialization = "spectral"

        # Determine the number of samples in the input data set
        if X is not None:
            n_samples = X.shape[0]
        else:
            n_samples = affinities.P.shape[0]

        # If initial positions are given in an array, use a copy of that
        if isinstance(initialization, np.ndarray):
            init_checks.num_samples(initialization.shape[0], n_samples)
            init_checks.num_dimensions(initialization.shape[1], self.n_components)

            embedding = np.array(initialization)

            stddev = np.std(embedding, axis=0)
            if any(stddev > 1e-2):
                log.warning(
                    "Standard deviation of embedding is greater than 0.0001. Initial "
                    "embeddings with high variance may have display poor convergence."
                )

        elif initialization == "pca":
            embedding = initialization_scheme.pca(
                X,
                self.n_components,
                random_state=self.random_state,
                verbose=self.verbose,
            )
        elif initialization == "random":
            embedding = initialization_scheme.random(
                n_samples,
                self.n_components,
                random_state=self.random_state,
                verbose=self.verbose,
            )
        elif initialization == "spectral":
            embedding = initialization_scheme.spectral(
                affinities.P,
                self.n_components,
                random_state=self.random_state,
                verbose=self.verbose,
            )
        else:
            raise ValueError(f"Unrecognized initialization scheme `{initialization}`.")

        gradient_descent_params = {
            "dof": self.dof,
            "negative_gradient_method": self.negative_gradient_method,
            "learning_rate": self.learning_rate,
            # By default, use the momentum used in unexaggerated phase
            "momentum": self.final_momentum,
            # Barnes-Hut params
            "theta": self.theta,
            # Interpolation params
            "n_interpolation_points": self.n_interpolation_points,
            "min_num_intervals": self.min_num_intervals,
            "ints_in_interval": self.ints_in_interval,
            "max_num_intervals": self.max_num_intervals,
            # H2 params
            "h2_tol": self.h2_tol,
            "max_grad_norm": self.max_grad_norm,
            "max_step_norm": self.max_step_norm,
            "n_jobs": self.n_jobs,
            "verbose": self.verbose,
            # Callback params
            "callbacks": self.callbacks,
            "callbacks_every_iters": self.callbacks_every_iters,
            "initial_dof": self.initial_dof,
        }

        return TSNEEmbedding(
            embedding,
            affinities=affinities,
            random_state=self.random_state,
            **gradient_descent_params,
        )


def _log_normalization_term(P, sum_P, sum_Q, sum_Qi):
    """The part of the KL divergence that comes from normalizing q_ij, either
    by one sum over all pairs or, given ``sum_Qi``, by one sum per row."""
    if sum_Qi is None:
        return sum_P * _tsne.log_normalization(sum_Q)
    return np.asarray(P.sum(axis=1)).ravel() @ np.log(
        np.maximum(sum_Qi, np.finfo(np.float64).tiny)
    )


def _check_dof_grad(reference_embedding, compute_dof_grad):
    if reference_embedding is not None and compute_dof_grad:
        raise ValueError(
            "The dof gradient is only defined when optimizing an embedding "
            "with respect to itself, not against a reference embedding."
        )


def _add_attraction(
    gradient,
    sum_Q,
    alpha_grad_neg,
    embedding,
    P,
    dof,
    reference_embedding,
    should_eval_error,
    n_jobs,
    compute_dof_grad,
    sum_Qi=None,
):
    """Complete an objective whose repulsion is known.

    ``gradient`` holds the negative gradient, and the positive one is added to
    it in place. ``sum_Q`` is the normalization, and ``alpha_grad_neg`` the
    repulsive term of the dof gradient. New points do not share a
    normalization, so for them ``sum_Qi`` holds the one of each point, which
    the KL divergence needs."""
    if reference_embedding is None:
        reference_embedding = embedding

    # The compiled code below trusts the indices of `P`
    if P.shape != (len(embedding), len(reference_embedding)):
        raise ValueError(
            "Expected affinities of shape %s, one for each pair of a point and a "
            "reference point, but got %s."
            % ((len(embedding), len(reference_embedding)), P.shape)
        )

    sum_P, kl_divergence_, alpha_grad_pos = _tsne.estimate_positive_gradient_nn(
        P.indices,
        P.indptr,
        P.data,
        embedding,
        reference_embedding,
        gradient,
        dof,
        num_threads=n_jobs,
        should_eval_error=should_eval_error,
        compute_dof_grad=compute_dof_grad,
    )

    # Computing positive gradients summed up only unnormalized q_ijs, so we
    # have to include the normalization term separately
    if should_eval_error:
        kl_divergence_ += _log_normalization_term(P, sum_P, sum_Q, sum_Qi)

    dof_grad = alpha_grad_pos - alpha_grad_neg if compute_dof_grad else 0.0
    return GradientResult(
        error=kl_divergence_,
        gradient=gradient,
        dof_grad=dof_grad,
    )


def kl_divergence_bh(
    embedding,
    P,
    dof,
    bh_params,
    reference_embedding=None,
    should_eval_error=False,
    n_jobs=1,
    compute_dof_grad=False,
    **_,
):
    if embedding.ndim != 1 and embedding.shape[1] > 3:
        warnings.warn(
            "BH t-SNE for >3 dimensions can lead to segfaults and is generally "
            "a bad idea. In the future, calling BH with >3 dimensions will "
            "raise a RuntimeError",
            category=FutureWarning,
        )
        # raise RuntimeError(
        #     "BH t-SNE for >3 dimensions is currently unsupported (and "
        #     "generally a bad idea)"
        # )

    _check_dof_grad(reference_embedding, compute_dof_grad)
    gradient = np.zeros_like(embedding, dtype=np.float64, order="C")

    # In the event that we wish to embed new points into an existing embedding
    # using simple optimization, we compute optimize the new embedding points
    # w.r.t. the existing embedding. Otherwise, we want to optimize the
    # embedding w.r.t. itself. We've also got to make sure that the points'
    # interactions don't interfere with each other
    pairwise_normalization = reference_embedding is None
    if reference_embedding is None:
        reference_embedding = embedding

    # New points do not interact, so each one has its own normalization, which
    # the error needs as much as the gradient does
    sum_Qi = None
    if should_eval_error and not pairwise_normalization:
        sum_Qi = np.empty(len(embedding))

    # Compute negative gradient
    tree = QuadTree(reference_embedding)
    sum_Q, alpha_grad_neg = _tsne.estimate_negative_gradient_bh(
        tree,
        embedding,
        gradient,
        **bh_params,
        dof=dof,
        num_threads=n_jobs,
        pairwise_normalization=pairwise_normalization,
        compute_dof_grad=compute_dof_grad,
        sum_Qi=sum_Qi,
    )
    del tree

    return _add_attraction(
        gradient,
        sum_Q,
        alpha_grad_neg,
        embedding,
        P,
        dof,
        reference_embedding,
        should_eval_error=should_eval_error,
        n_jobs=n_jobs,
        compute_dof_grad=compute_dof_grad,
        sum_Qi=sum_Qi,
    )


def _check_interpolation_grid(reference_embedding, dof, fft_params):
    """Raise unless the grid of a reference is one for this dof and these parameters.
    Read with another number of interpolation points, it gives wrong forces, or is read
    beyond its end."""
    grid_params = reference_embedding.interp_params
    if (
        grid_params is None
        or reference_embedding.interp_dof != dof
        or any(fft_params.get(name, value) != value for name, value in grid_params.items())
    ):
        raise ValueError(
            "The interpolation grid of the reference embedding was built for another "
            "`dof` or other parameters, or is missing."
        )


def kl_divergence_fft(
    embedding,
    P,
    dof,
    fft_params,
    reference_embedding=None,
    should_eval_error=False,
    n_jobs=1,
    compute_dof_grad=False,
    **_,
):
    _check_dof_grad(reference_embedding, compute_dof_grad)
    if reference_embedding is not None:
        _check_interpolation_grid(reference_embedding, dof, fft_params)
    gradient = np.zeros_like(embedding, dtype=np.float64, order="C")
    alpha_grad_neg = 0.0

    # As in `kl_divergence_bh`, new points are normalized one by one
    sum_Qi = None
    if should_eval_error and reference_embedding is not None:
        sum_Qi = np.empty(len(embedding))

    # Compute negative gradient.
    if embedding.ndim == 1 or embedding.shape[1] == 1:
        if reference_embedding is not None:
            sum_Q = _tsne.estimate_negative_gradient_fft_1d_with_grid(
                embedding.ravel(),
                gradient.ravel(),
                reference_embedding.interp_coeffs,
                reference_embedding.box_x_lower_bounds,
                fft_params["n_interpolation_points"],
                dof=dof,
                num_threads=n_jobs,
                sum_Qi=sum_Qi,
            )
        else:
            sum_Q, alpha_grad_neg = _tsne.estimate_negative_gradient_fft_1d(
                embedding.ravel(),
                gradient.ravel(),
                **fft_params,
                dof=dof,
                num_threads=n_jobs,
                compute_dof_grad=compute_dof_grad,
            )
    elif embedding.shape[1] == 2:
        if reference_embedding is not None:
            sum_Q = _tsne.estimate_negative_gradient_fft_2d_with_grid(
                embedding,
                gradient,
                reference_embedding.interp_coeffs,
                reference_embedding.box_x_lower_bounds,
                reference_embedding.box_y_lower_bounds,
                fft_params["n_interpolation_points"],
                dof=dof,
                num_threads=n_jobs,
                sum_Qi=sum_Qi,
            )
        else:
            sum_Q, alpha_grad_neg = _tsne.estimate_negative_gradient_fft_2d(
                embedding,
                gradient,
                **fft_params,
                dof=dof,
                num_threads=n_jobs,
                compute_dof_grad=compute_dof_grad,
            )
    else:
        raise RuntimeError(
            "Interpolation based t-SNE for >2 dimensions is currently "
            "unsupported (and generally a bad idea)"
        )

    # The interpolated sum of a single point can be negative at high dof
    if sum_Qi is not None:
        np.maximum(sum_Qi, np.finfo(np.float64).eps, out=sum_Qi)

    return _add_attraction(
        gradient,
        sum_Q,
        alpha_grad_neg,
        embedding,
        P,
        dof,
        reference_embedding,
        should_eval_error=should_eval_error,
        n_jobs=n_jobs,
        compute_dof_grad=compute_dof_grad,
        sum_Qi=sum_Qi,
    )


def _kl_divergence_fft_of_run(embedding, P, dof, reference_embedding, **kwargs):
    """``kl_divergence_fft`` for the callbacks of a run that adds new points. They may
    keep it until the grid of the reference is no longer that of its coordinates."""
    if reference_embedding.interp_positions_hash != reference_embedding._positions_hash():
        raise ValueError(
            "The interpolation grid of the reference embedding was built for other "
            "coordinates."
        )
    return kl_divergence_fft(
        embedding, P, dof, reference_embedding=reference_embedding, **kwargs
    )


def _accepts_h2_params(objective_function):
    """Whether a custom objective takes ``h2_params``, by name or among any others."""
    if objective_function in (kl_divergence_bh, kl_divergence_fft):
        return False
    try:
        parameters = inspect.signature(objective_function).parameters
    except (TypeError, ValueError):
        return False
    return "h2_params" in parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    )


def _get_h2_reference(reference_embedding, dof, tolerance, n_jobs):
    """The H2 tree of a reference embedding, kept on the embedding and built
    again only if its coordinates, the dof or the tolerance have changed."""
    reference = getattr(reference_embedding, "_h2_reference", None)
    if reference is None or not reference.matches(reference_embedding, dof, tolerance):
        reference = _h2.H2Reference(
            reference_embedding, dof, tolerance=tolerance, num_threads=n_jobs
        )
        # A plain array cannot hold attributes
        if isinstance(reference_embedding, TSNEEmbedding):
            reference_embedding._h2_reference = reference
    return reference


def kl_divergence_h2(
    embedding,
    P,
    dof,
    h2_params,
    reference_embedding=None,
    should_eval_error=False,
    n_jobs=1,
    compute_dof_grad=False,
    **_,
):
    _check_dof_grad(reference_embedding, compute_dof_grad)
    gradient = np.zeros_like(embedding, dtype=np.float64, order="C")

    # As in `kl_divergence_bh`, new points are normalized one by one
    sum_Qi = None
    if reference_embedding is None:
        sum_Q, alpha_grad_neg = _h2.estimate_negative_gradient_h2(
            embedding,
            gradient,
            dof=dof,
            **h2_params,
            num_threads=n_jobs,
            compute_dof_grad=compute_dof_grad,
        )
    else:
        # An optimization brings its own, which it has checked once. Otherwise, the
        # coordinates and the dof have to be those of the attraction below
        reference = h2_params.get("reference")
        if reference is None:
            reference = _get_h2_reference(
                reference_embedding, dof, h2_params["tolerance"], n_jobs
            )
        if should_eval_error:
            sum_Qi = np.empty(len(embedding))
        sum_Q = reference.subtract(embedding, gradient, n_jobs, sum_Qi)
        alpha_grad_neg = 0.0

    return _add_attraction(
        gradient,
        sum_Q,
        alpha_grad_neg,
        embedding,
        P,
        dof,
        reference_embedding,
        should_eval_error=should_eval_error,
        n_jobs=n_jobs,
        compute_dof_grad=compute_dof_grad,
        sum_Qi=sum_Qi,
    )


class gradient_descent:
    def __init__(self):
        # One optimizer per learnable parameter. Additional entries (e.g.
        # "dof") are added lazily in `__call__` as needed.
        self.optimizers = {"embedding": DeltaBarDeltaOptimizer()}

    def copy(self):
        optimizer = self.__class__()
        optimizer.optimizers = {
            name: opt.copy() for name, opt in self.optimizers.items()
        }
        return optimizer

    def __setstate__(self, state):
        # Backwards compat for pickles produced before the optimizer was
        # extracted into DeltaBarDeltaOptimizer. Old pickles stored the
        # embedding state flat on `gradient_descent` as `gains`/`update`.
        if "optimizers" in state:
            self.__dict__.update(state)
            return

        emb = DeltaBarDeltaOptimizer()
        emb.gains = state.get("gains")
        emb.update = state.get("update")
        self.optimizers = {"embedding": emb}

    def __call__(
        self,
        embedding,
        P,
        n_iter,
        objective_function,
        learning_rate="auto",
        momentum=0.8,
        exaggeration=None,
        dof=1,
        initial_dof=None,
        dof_lr=0.1,
        min_gain=0.01,
        max_grad_norm=None,
        max_step_norm=5,
        theta=0.5,
        n_interpolation_points=3,
        min_num_intervals=50,
        ints_in_interval=1,
        max_num_intervals=1000,
        reference_embedding=None,
        n_jobs=1,
        use_callbacks=False,
        callbacks=None,
        callbacks_every_iters=50,
        eval_error_every_iter=50,
        verbose=False,
        h2_tol=1e-3,
    ):
        """Perform batch gradient descent with momentum and gains.

        Parameters
        ----------
        embedding: np.ndarray
            The embedding :math:`Y`.

        P: array_like
            Joint probability matrix :math:`P`.

        n_iter: int
            The number of iterations to run for.

        objective_function: Callable[..., GradientResult]
            A callable that evaluates the error and gradient for the current
            embedding, and the dof gradient when ``compute_dof_grad`` is set.

        learning_rate: Union[float, array_like]
            The learning rate for t-SNE optimization: a single value, or a 1-D
            sequence with one value per iteration (length ``n_iter``). The
            ``"auto"`` setting of the higher-level ``optimize`` methods is
            resolved before this is called.

        momentum: float
            Momentum accounts for gradient directions from previous iterations,
            resulting in faster convergence.

        exaggeration: Union[float, array_like]
            The exaggeration factor is used to increase the attractive forces of
            nearby points, producing more compact clusters. Either a single
            value, or a 1-D sequence with one positive value per iteration
            (length ``n_iter``), e.g. from :mod:`openTSNE.schedules`.

        dof: Union[float, str]
            Degrees of freedom of the Student's t-distribution. If
            ``dof="auto"``, the degrees of freedom are learned during
            optimization, starting from ``initial_dof`` if given, otherwise
            from ``embedding.dof_``. Learning is not supported against a
            ``reference_embedding`` and raises a ``ValueError``; with any
            exaggeration other than 1 it emits a warning, since the dof
            gradient is then not the gradient of the KL divergence.

        initial_dof: Optional[float]
            Value to restart dof learning from when ``dof="auto"``; it
            replaces ``embedding.dof_`` and resets the dof optimizer state.
            Ignored otherwise (and a warning is emitted if given alongside a
            fixed ``dof``).

        dof_lr: float
            Base learning rate for the learnable degrees of freedom when
            ``dof="auto"``. dof is learned in log space, and the update is
            applied with an effective rate of ``dof_lr / exaggeration``, using
            the current iteration's exaggeration -- the same ``1/exaggeration``
            factor the embedding's ``N / exaggeration`` rate uses, which
            cancels the exaggeration-induced inflation of the dof gradient.

        min_gain: float
            Minimum individual gain for each parameter.

        max_grad_norm: float
            Maximum gradient norm. If the norm exceeds this value, it will be
            clipped. This is most beneficial when adding points into an existing
            embedding and the new points overlap with the reference points,
            leading to large gradients. This can make points "shoot off" from
            the embedding, causing the interpolation method to compute a very
            large grid, and leads to worse results.

        max_step_norm: float
            Maximum update norm. If the norm exceeds this value, it will be
            clipped. This prevents points from "shooting off" from
            the embedding.

        theta: float
            This is the trade-off parameter between speed and accuracy of the
            tree approximation method. Typical values range from 0.2 to 0.8. The
            value 0 indicates that no approximation is to be made and produces
            exact results also producing longer runtime.

        h2_tol: float
            Only used when ``negative_gradient_method="h2"``. The relative accuracy
            to which the hierarchical matrix is compressed, between 0 and 1. Lower
            values provide more accurate gradient estimations at the cost of
            longer runtime. It is not a bound on the error. At the default 0.001,
            repulsive forces are typically within 0.1% as a whole. The gradient is
            what is left of them next to the attractive forces, so its relative error
            grows where the two nearly cancel.

        n_interpolation_points: int
            Only used when ``negative_gradient_method="fft"`` or its other
            aliases. The number of interpolation points to use within each grid
            cell for interpolation based t-SNE. It is highly recommended leaving
            this value at the default 3.

        min_num_intervals: int
            Only used when ``negative_gradient_method="fft"`` or its other
            aliases. The minimum number of grid cells to use, regardless of the
            ``ints_in_interval`` parameter. Higher values provide more accurate
            gradient estimations.

        max_num_intervals: Optional[int]
            Only used when ``negative_gradient_method="fft"`` or its other aliases.
            The largest number of grid cells per dimension. Once the embedding
            spans more than this many ``ints_in_interval``-wide cells, the cells
            widen and the gradient estimate loses accuracy. ``None`` removes the
            limit, at a memory and time cost that grows with the square of the
            embedding's extent in 2-D.

        ints_in_interval: float
            Only used when ``negative_gradient_method="fft"`` or its other
            aliases. Indicates how large a grid cell should be e.g. a value of 3
            indicates a grid side length of 3. Lower values provide more
            accurate gradient estimations.

        reference_embedding: np.ndarray
            If we are adding points to an existing embedding, we have to compute
            the gradients and errors w.r.t. the existing embedding.

        n_jobs: int
            The number of threads to use while running t-SNE. This follows the
            scikit-learn convention, ``-1`` meaning all processors, ``-2``
            meaning all but one, etc.

        use_callbacks: bool

        callbacks: Callable[[IterationState], bool]
            Callbacks, which will be run every ``callbacks_every_iters``
            iterations. Each callback receives an :class:`IterationState`
            snapshot — see that class for the available fields and the
            distinction between the per-call ``state.iteration`` counter and
            the cumulative ``state.embedding.optimization_iters_`` counter.
            Returning ``True`` from any callback will interrupt the
            optimization. The legacy three-argument signature
            ``callback(iteration, error, embedding)`` is still accepted but
            emits a ``FutureWarning`` and will be removed in a future release.

        callbacks_every_iters: int
            How many iterations should pass between each time the callbacks are
            invoked.
        eval_error_every_iter: int
            How often should the error be evaluated, by default 50

        Returns
        -------
        float
            The KL divergence of the optimized embedding.
        np.ndarray
            The optimized embedding Y.

        Raises
        ------
        OptimizationInterrupt
            If the provided callback interrupts the optimization, this is raised.

        """
        assert isinstance(embedding, np.ndarray), (
            "`embedding` must be an instance of `np.ndarray`. Got `%s` instead"
            % type(embedding)
        )

        if reference_embedding is not None:
            assert isinstance(reference_embedding, np.ndarray), (
                "`reference_embedding` must be an instance of `np.ndarray`. Got "
                "`%s` instead" % type(reference_embedding)
            )

        if exaggeration is None:
            exaggeration = 1
        exaggeration_schedule = _per_iteration(exaggeration, n_iter, "exaggeration")
        learning_rate_schedule = _per_iteration(learning_rate, n_iter, "learning_rate")
        if np.any(np.asarray(exaggeration) <= 0):
            raise ValueError("`exaggeration` must be positive.")

        # Validate the dof arguments before `P` is exaggerated in place, so a
        # rejected call leaves the affinities intact
        if dof == "auto":
            if reference_embedding is not None:
                raise ValueError(
                    "`dof='auto'` is not supported when embedding new points "
                    "into an existing embedding: against a fixed reference "
                    "embedding the objective has no interior optimum in dof."
                )
            # An explicit `initial_dof` restarts learning from that value with
            # fresh optimizer state; otherwise learning resumes from the
            # embedding's current `dof_`
            if initial_dof is not None:
                _check_initial_dof(initial_dof)
                dof_ = float(initial_dof)
            else:
                dof_ = embedding.dof_ if embedding.dof_ is not None else 1.0
            if np.any(np.asarray(exaggeration) != 1):
                warnings.warn(
                    "Learning the degrees of freedom (`dof='auto'`) with "
                    "exaggeration other than 1 is not well defined: it rescales "
                    "the attractive term of the dof gradient but not the "
                    "repulsive one, so the learned value does not minimize the "
                    "KL divergence. Learn dof with `exaggeration=1`, or pass a "
                    "fixed `dof` for exaggerated phases.",
                    stacklevel=2,
                )
        elif initial_dof is not None:
            warnings.warn(
                "`initial_dof=%s` is ignored because `dof=%s` is fixed; "
                "`initial_dof` only applies when `dof='auto'`."
                % (initial_dof, dof),
                stacklevel=2,
            )
        if dof != "auto":
            dof_ = dof

        is_fft = objective_function is kl_divergence_fft
        is_h2 = objective_function is kl_divergence_h2
        if is_h2:
            # Not every dof to start from is one that H2 supports. Raise before the
            # callbacks or the state of the optimizers know of this run
            _h2.check_settings(embedding.shape[1], h2_tol, dof_)

        bh_params = {"theta": theta}
        fft_params = {
            "n_interpolation_points": n_interpolation_points,
            "min_num_intervals": min_num_intervals,
            "ints_in_interval": ints_in_interval,
            "max_num_intervals": max_num_intervals,
        }
        h2_params = {"tolerance": h2_tol}

        def prepare_reference():
            """Build what the objective needs of the reference embedding, unless it is
            there and still up to date. Returns the center and the radius of the range
            to limit the new points to, or None."""
            reference_embedding._drop_outdated_interpolation_grid()

            # The interpolation grid encodes the kernel the new points are optimized
            # with, and is read with their grid parameters, so it is rebuilt whenever
            # they use a different dof or different parameters
            if is_fft:
                grid_params = {
                    name: fft_params[name] for name in reference_embedding._INTERP_PARAMS
                }
                if (
                    reference_embedding.interp_coeffs is None
                    or reference_embedding.interp_dof != dof
                    or reference_embedding.interp_params != grid_params
                ):
                    reference_embedding.prepare_interpolation_grid(
                        dof=dof, **grid_params
                    )

            # If we're running transform and using the interpolation scheme, then we
            # should limit the range where new points can go to. H2 has the same limit:
            # its tree sums the forces on distant points one reference point at a time
            if is_h2:
                h2_params["reference"] = _get_h2_reference(
                    reference_embedding, dof, h2_tol, n_jobs
                )
                center, radius = reference_embedding._padded_ball()
                # A reference without extent gives no scale to limit the range by
                return (center, radius) if radius > 0 else None
            if reference_embedding.box_x_lower_bounds is not None:
                return reference_embedding._interpolation_grid_ball()
            return None

        # The callbacks may keep theirs, and call it after the reference has changed
        # or with another dof
        callback_objective = objective_function
        if is_h2:
            callback_objective = partial(
                objective_function, h2_params={"tolerance": h2_tol}
            )
            objective_function = partial(objective_function, h2_params=h2_params)
        elif _accepts_h2_params(objective_function):
            # Around the H2 objective, perhaps. Other custom objectives may not accept
            # any parameters than those below
            objective_function = partial(
                objective_function, h2_params={"tolerance": h2_tol}
            )
            callback_objective = objective_function
        elif is_fft and reference_embedding is not None:
            callback_objective = _kl_divergence_fft_of_run

        # Lie about the P values for bigger attraction forces: during the loop,
        # `P` holds the affinities multiplied by `current_exaggeration`. It is
        # rescaled in place only when the factor changes, and divided back
        # before returning.
        current_exaggeration = 1.0
        # 1 for an embedding, the number of points for a partial embedding
        P_sum = P.sum()

        # Notify the callbacks that the optimization is about to start
        if isinstance(callbacks, Iterable):
            for callback in callbacks:
                # Only call function if present on object
                getattr(callback, "optimization_about_to_start", lambda: ...)()

        # Only now, since they may have changed the reference
        limits = prepare_reference() if reference_embedding is not None else None

        timer = utils.Timer(
            "Running optimization with exaggeration=%s, lr=%s for %d iterations..."
            % (
                _format_schedule(exaggeration),
                _format_schedule(learning_rate),
                n_iter,
            ),
            verbose=verbose,
        )
        timer.__enter__()

        if verbose:
            start_time = time()

        if dof == "auto":
            if initial_dof is not None:
                self.optimizers.pop("dof", None)
            if "dof" not in self.optimizers:
                # Cap the gain at 1 to prevent runaway, unrecoverable dof during
                # exaggerated phases of the optimization
                self.optimizers["dof"] = DeltaBarDeltaOptimizer(max_gain=1)
            compute_dof_grad = True
        else:
            compute_dof_grad = False

        objective = partial(
            callback_objective,
            bh_params=bh_params,
            fft_params=fft_params,
            reference_embedding=reference_embedding,
            n_jobs=n_jobs,
            should_eval_error=False,
            compute_dof_grad=compute_dof_grad,
        )

        initial_iter = getattr(embedding, "optimization_iters_", 0) or 0

        # New points may start anywhere, but the interpolation is only valid on the
        # grid, so limit them before the first gradient as well
        if limits is not None:
            clip_center, clip_radius = limits
            _, clipped = utils.clip_to_ball(
                embedding, clip_radius, inplace=True, center=clip_center
            )
            self.optimizers["embedding"].reset_momentum(clipped)

        try:
            for iteration in range(n_iter):
                should_call_callback = (
                    use_callbacks and (iteration + 1) % callbacks_every_iters == 0
                )

                should_eval_error = should_call_callback or (
                    verbose and (iteration + 1) % eval_error_every_iter == 0
                )

                if exaggeration_schedule[iteration] != current_exaggeration:
                    P *= exaggeration_schedule[iteration] / current_exaggeration
                    current_exaggeration = float(exaggeration_schedule[iteration])

                result = objective_function(
                    embedding,
                    P,
                    dof=dof_,
                    bh_params=bh_params,
                    fft_params=fft_params,
                    reference_embedding=reference_embedding,
                    n_jobs=n_jobs,
                    should_eval_error=should_eval_error,
                    compute_dof_grad=compute_dof_grad,
                )
                error = result.error
                gradient = result.gradient
                dof_grad = result.dof_grad

                # Snapshot the raw gradient before any in-place modification so the
                # callback sees what the objective actually returned.
                gradient_snapshot = np.array(gradient) if should_call_callback else None

                # Clip gradients to avoid points shooting off. This can be an issue
                # when applying transform and points are initialized so that the new
                # points overlap with the reference points, leading to large
                # gradients
                if max_grad_norm is not None:
                    clip_gradient_norm(gradient, max_grad_norm, inplace=True)

                # Correct the KL divergence w.r.t. the exaggeration if needed
                if should_eval_error and current_exaggeration != 1:
                    error = error / current_exaggeration - P_sum * np.log(
                        current_exaggeration
                    )

                if should_call_callback:
                    state = IterationState(
                        iteration=iteration + 1,
                        exaggeration=current_exaggeration,
                        embedding=_snapshot_embedding(
                            embedding, dof_, initial_iter + iteration + 1
                        ),
                        gradient=gradient_snapshot,
                        error=error,
                        dof=dof_,
                        dof_grad=dof_grad,
                        learning_rate=float(learning_rate_schedule[iteration]),
                        momentum=momentum,
                        objective=objective,
                    )
                    # Continue only if all the callbacks say so
                    should_stop = any(bool(c(state)) for c in callbacks)
                    if should_stop:
                        embedding.dof_ = dof_
                        # Callbacks run before this iteration's update, which is
                        # skipped, so it is not counted
                        embedding.optimization_iters_ = initial_iter + iteration
                        raise OptimizationInterrupt(
                            error=error, final_embedding=embedding
                        )
                    # They may have moved the reference, or used it with another dof or
                    # other parameters
                    if reference_embedding is not None:
                        limits = prepare_reference()

                if dof == "auto":
                    # Take one gradient-descent step on log_dof = log(dof), then map
                    # back. Log space keeps dof > 0 with no clamps and makes the update
                    # multiplicative/scale-free. The rate carries the same
                    # 1/exaggeration factor as the embedding's N/exaggeration, which
                    # cancels the exaggeration-induced inflation of the gradient's
                    # attractive term.
                    dof_learning_rate = dof_lr / current_exaggeration
                    log_dof = np.log(dof_)
                    # Chain rule: dC/d(log_dof) = dC/d(dof) * dof = dof_grad * dof.
                    log_dof_grad = np.atleast_1d(dof_grad * dof_)
                    log_dof_step = self.optimizers["dof"].step(
                        log_dof_grad, dof_learning_rate, momentum, min_gain=min_gain,
                    )[0]
                    log_dof += float(log_dof_step)
                    dof_ = float(np.exp(log_dof))

                step = self.optimizers["embedding"].step(
                    gradient.view(np.ndarray),
                    learning_rate_schedule[iteration],
                    momentum,
                    min_gain=min_gain,
                )
                if max_step_norm is not None:
                    clip_step_norm(step, max_step_norm, inplace=True)
                embedding += step

                # Zero-mean the embedding only if we're not adding new data points,
                # otherwise this will reset point positions
                if reference_embedding is None:
                    embedding -= np.mean(embedding, axis=0)

                # Limit any new points to the range around the reference, and zero
                # out the momentum terms for the points that hit the boundary
                if limits is not None:
                    clip_center, clip_radius = limits
                    _, clipped = utils.clip_to_ball(
                        embedding, clip_radius, inplace=True, center=clip_center
                    )
                    self.optimizers["embedding"].reset_momentum(clipped)

                if verbose and (iteration + 1) % 50 == 0:
                    stop_time = time()
                    print(
                        "Iteration %4d, KL divergence %6.4f, 50 iterations in %.4f sec"
                        % (iteration + 1, error, stop_time - start_time)
                    )
                    start_time = time()
        finally:
            # Make sure to un-exaggerate P so it's not corrupted in future runs,
            # also if the loop is interrupted, e.g. by Ctrl-C or a failing callback
            if current_exaggeration != 1:
                P /= current_exaggeration

        timer.__exit__()

        embedding.dof_ = dof_
        embedding.optimization_iters_ = initial_iter + n_iter

        # The error from the loop is the one for the previous, non-updated
        # embedding. We need to return the error for the actual final embedding, so
        # compute that at the end before returning
        result = objective_function(
            embedding,
            P,
            dof=dof_,
            bh_params=bh_params,
            fft_params=fft_params,
            reference_embedding=reference_embedding,
            n_jobs=n_jobs,
            should_eval_error=True,
            # As in the loop: H2 sums in another way with it, within its tolerance, and
            # the error should not jump where an optimization is continued
            compute_dof_grad=compute_dof_grad,
        )

        return result.error, embedding
