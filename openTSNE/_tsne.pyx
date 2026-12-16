# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: initializedcheck=False
# cython: warn.undeclared=True
# cython: language_level=3
cimport numpy as cnp
cnp.import_array()
import numpy as np
import threading
from cython.parallel import prange, parallel
from cpython.mem cimport PyMem_Malloc, PyMem_Free
from libc.stdlib cimport malloc, free

from .quad_tree cimport QuadTree, Node, is_close
from ._matrix_mul.matrix_mul cimport matrix_multiply_fft_1d, matrix_multiply_fft_2d


cdef double EPSILON = np.finfo(np.float64).eps


cpdef int next_smooth_size(int n):
    """The smallest integer >= ``n`` of the form 2^a 3^b 5^c 7^d.

    The FFT handles these lengths with its fast small-radix passes, while
    larger prime factors make it up to twice as slow. Factors of 11 and 13
    are left out: FFTW, planned with ``FFTW_ESTIMATE``, often transforms such
    grids more slowly than the next larger 2^a 3^b 5^c 7^d grid, and scipy's
    FFT is no faster on them.
    """
    cdef int m, f
    while True:
        m = n
        for f in (2, 3, 5, 7):
            while m % f == 0:
                m //= f
        if m == 1:
            return n
        n += 1


cdef Py_ssize_t _box_limit(object max_num_intervals) except -1:
    """The limit on boxes per dimension, or 0 for none (``None``)."""
    if max_num_intervals is None:
        return 0
    if max_num_intervals < 1:
        raise ValueError(
            "`max_num_intervals` must be a positive integer or None; got "
            f"{max_num_intervals!r}."
        )
    return max_num_intervals


cdef extern from "math.h":
    double sqrt(double x) nogil
    double log(double x) nogil
    double pow(double x, double y) nogil
    double exp(double x) nogil
    double fabs(double x) nogil
    double fmax(double x, double y) nogil
    double isinf(long double) nogil
    double INFINITY


cpdef tuple compute_gaussian_perplexity(
    double[:, :] distances,
    double[:] desired_perplexities,
    double perplexity_tol=1e-8,
    Py_ssize_t max_iter=200,
    Py_ssize_t num_threads=1,
):
    """Fit a Gaussian precision to every point and scale, and return the
    row-normalized mixture kernel.

    For point i and scale h, the kernel is
    ``sqrt(tau[i, h]) * exp(-tau[i, h] * d_ij ** 2 / 2)``, where the precision
    ``tau[i, h]`` is found by bisection so that the kernel's perplexity over
    the k neighbors matches ``desired_perplexities[h]``.

    Returns
    -------
    P: double[:, ::1]
        ``n_samples x k_neighbors`` conditional probabilities; each row is the
        sum of the per-scale kernels, normalized to sum to 1.
    tau: double[:, ::1]
        ``n_samples x n_scales`` precisions that produced ``P``.
    converged: unsigned char[:, ::1]
        ``n_samples x n_scales``; 1 where the bisection reached
        ``perplexity_tol`` within ``max_iter`` iterations, 0 otherwise.

    """
    cdef:
        Py_ssize_t n_samples = distances.shape[0]
        Py_ssize_t n_scales = desired_perplexities.shape[0]
        Py_ssize_t k_neighbors = distances.shape[1]
        double[:, ::1] P = np.zeros_like(distances, dtype=float, order="C")
        double[:, :, ::1] multiscale_P = np.zeros((n_samples, n_scales, k_neighbors))
        double[:, ::1] tau = np.ones((n_samples, n_scales))
        unsigned char[:, ::1] converged = np.zeros((n_samples, n_scales), dtype=np.uint8)

        Py_ssize_t i, j, h, iteration
        double[:] desired_entropies = np.log(desired_perplexities)

        double min_tau, max_tau, sum_Pi, sum_PiDj, entropy, entropy_diff, sqrt_tau

    if num_threads < 1:
        num_threads = 1

    for i in prange(n_samples, nogil=True, schedule="guided", num_threads=num_threads):
        # For every scale find a precision tau that fits the perplexity
        for h in range(n_scales):
            min_tau, max_tau = -INFINITY, INFINITY
            for iteration in range(max_iter):
                sum_Pi, sum_PiDj = 0, 0
                sqrt_tau = sqrt(tau[i, h])

                for j in range(k_neighbors):
                    multiscale_P[i, h, j] = sqrt_tau * exp(-distances[i, j] ** 2 * tau[i, h] * 0.5)
                    sum_Pi = sum_Pi + multiscale_P[i, h, j]
                sum_Pi = sum_Pi + EPSILON

                for j in range(k_neighbors):
                    sum_PiDj = sum_PiDj + multiscale_P[i, h, j] / sum_Pi * distances[i, j] ** 2

                entropy = tau[i, h] * 0.5 * sum_PiDj + log(sum_Pi) - log(tau[i, h]) * 0.5
                entropy_diff = entropy - desired_entropies[h]

                if fabs(entropy_diff) <= perplexity_tol:
                    converged[i, h] = 1
                    break

                # Out of iterations: keep the tau that produced this kernel
                if iteration == max_iter - 1:
                    break

                if entropy_diff > 0:
                    min_tau = tau[i, h]
                    if isinf(max_tau):
                        tau[i, h] *= 2
                    else:
                        tau[i, h] = (tau[i, h] + max_tau) * 0.5
                else:
                    max_tau = tau[i, h]
                    if isinf(min_tau):
                        tau[i, h] /= 2
                    else:
                        tau[i, h] = (tau[i, h] + min_tau) * 0.5

        # Get the probability of the mixture of Gaussians with different precisions
        sum_Pi = 0
        for j in range(k_neighbors):
            for h in range(n_scales):
                P[i, j] = P[i, j] + multiscale_P[i, h, j]
                sum_Pi = sum_Pi + multiscale_P[i, h, j]

        # Perform row-normalization
        for j in range(k_neighbors):
            P[i, j] /= sum_Pi

    return P, tau, converged


# The attractive forces. `estimate_positive_gradient_nn` dispatches to one of
# the functions below, each of which adds sum_j p_ij q_ij (y_i - y_j) to every
# point's gradient with q_ij left unnormalized; the caller normalizes once
# sum_Q is known.
#
# One, two and three dimensional embeddings account for all but a handful of
# uses, so each has its own function, where the per-point accumulators stay in
# registers and the coordinate loop has a compile-time trip count. Higher
# dimensionalities, which only Barnes-Hut supports, take the general one.
#
# Almost every iteration needs the gradient alone. A few also need the KL
# divergence or the positive dof gradient, and evaluating each costs a log
# per neighbour. Each function is therefore compiled once per combination:
# `_Plain` (gradient only), `_DofGrad`, `_Error` and `_Both`. The checks on
# `_positive_gradient_mode` are resolved by Cython, so each variant contains
# only the terms it needs, not even a branch around the others.
# Every variant but `_Plain` writes each point's sum_P, KL and dof-gradient
# terms (zero where not computed) to its own row of `row_terms` rather than
# reducing them across threads: the guided schedule hands rows to threads in
# a different order on every call, so a reduction would round differently
# from run to run, and the dof is learned from that sum.
cdef struct _Plain:
    char unused

cdef struct _DofGrad:
    char unused

cdef struct _Error:
    char unused

cdef struct _Both:
    char unused

ctypedef fused _positive_gradient_mode:
    _Plain
    _DofGrad
    _Error
    _Both


cdef void _positive_gradient_1d(
    _positive_gradient_mode mode,
    sparse_index_type[:] indices,
    sparse_index_type[:] indptr,
    double[:] P_data,
    double[:, ::1] embedding,
    double[:, ::1] reference_embedding,
    double[:, ::1] gradient,
    double dof,
    Py_ssize_t num_threads,
    double * row_terms,
) noexcept nogil:
    cdef:
        Py_ssize_t i, j, k
        double y_i0, diff_0, d_ij, p_ij, q_ij, pq_ij, grad_0, log_s, frac
        double sum_P_i, kl_divergence_i, alpha_grad_pos_i
        double * emb = &embedding[0, 0]
        double * ref = &reference_embedding[0, 0]
        double * grad = &gradient[0, 0]

    for i in prange(gradient.shape[0], schedule="guided", num_threads=num_threads):
        y_i0 = emb[i]
        grad_0 = 0
        if _positive_gradient_mode is not _Plain:
            sum_P_i = 0
            kl_divergence_i = 0
            alpha_grad_pos_i = 0

        for k in range(indptr[i], indptr[i + 1]):
            j = indices[k]
            p_ij = P_data[k]
            diff_0 = y_i0 - ref[j]
            d_ij = diff_0 * diff_0

            # No need exp by dof here because the terms cancel out
            if dof != 1:
                q_ij = 1 / (1 + d_ij / dof)
            else:
                q_ij = 1 / (1 + d_ij)

            pq_ij = q_ij * p_ij
            grad_0 = grad_0 + pq_ij * diff_0

            if _positive_gradient_mode is _DofGrad or _positive_gradient_mode is _Both:
                log_s = log(1.0 + d_ij / dof)
                frac = d_ij / (dof + d_ij)
                alpha_grad_pos_i = alpha_grad_pos_i + p_ij * (log_s - frac)

            if _positive_gradient_mode is _Error or _positive_gradient_mode is _Both:
                sum_P_i = sum_P_i + p_ij
                if dof != 1:
                    # Now we need to do the exp by dof
                    kl_divergence_i = kl_divergence_i + p_ij * log((p_ij / (pow(q_ij, dof) + EPSILON)) + EPSILON)
                else:
                    kl_divergence_i = kl_divergence_i + p_ij * log((p_ij / (q_ij + EPSILON)) + EPSILON)

        grad[i] += grad_0
        if _positive_gradient_mode is not _Plain:
            row_terms[3 * i] = sum_P_i
            row_terms[3 * i + 1] = kl_divergence_i
            row_terms[3 * i + 2] = alpha_grad_pos_i


cdef void _positive_gradient_2d(
    _positive_gradient_mode mode,
    sparse_index_type[:] indices,
    sparse_index_type[:] indptr,
    double[:] P_data,
    double[:, ::1] embedding,
    double[:, ::1] reference_embedding,
    double[:, ::1] gradient,
    double dof,
    Py_ssize_t num_threads,
    double * row_terms,
) noexcept nogil:
    cdef:
        Py_ssize_t i, j, k
        double y_i0, y_i1, diff_0, diff_1, d_ij, p_ij, q_ij, pq_ij
        double grad_0, grad_1, log_s, frac
        double sum_P_i, kl_divergence_i, alpha_grad_pos_i
        double * emb = &embedding[0, 0]
        double * ref = &reference_embedding[0, 0]
        double * grad = &gradient[0, 0]

    for i in prange(gradient.shape[0], schedule="guided", num_threads=num_threads):
        y_i0 = emb[2 * i]
        y_i1 = emb[2 * i + 1]
        grad_0 = 0
        grad_1 = 0
        if _positive_gradient_mode is not _Plain:
            sum_P_i = 0
            kl_divergence_i = 0
            alpha_grad_pos_i = 0

        for k in range(indptr[i], indptr[i + 1]):
            j = indices[k]
            p_ij = P_data[k]
            diff_0 = y_i0 - ref[2 * j]
            diff_1 = y_i1 - ref[2 * j + 1]
            d_ij = diff_0 * diff_0 + diff_1 * diff_1

            # No need exp by dof here because the terms cancel out
            if dof != 1:
                q_ij = 1 / (1 + d_ij / dof)
            else:
                q_ij = 1 / (1 + d_ij)

            pq_ij = q_ij * p_ij
            grad_0 = grad_0 + pq_ij * diff_0
            grad_1 = grad_1 + pq_ij * diff_1

            if _positive_gradient_mode is _DofGrad or _positive_gradient_mode is _Both:
                log_s = log(1.0 + d_ij / dof)
                frac = d_ij / (dof + d_ij)
                alpha_grad_pos_i = alpha_grad_pos_i + p_ij * (log_s - frac)

            if _positive_gradient_mode is _Error or _positive_gradient_mode is _Both:
                sum_P_i = sum_P_i + p_ij
                if dof != 1:
                    # Now we need to do the exp by dof
                    kl_divergence_i = kl_divergence_i + p_ij * log((p_ij / (pow(q_ij, dof) + EPSILON)) + EPSILON)
                else:
                    kl_divergence_i = kl_divergence_i + p_ij * log((p_ij / (q_ij + EPSILON)) + EPSILON)

        grad[2 * i] += grad_0
        grad[2 * i + 1] += grad_1
        if _positive_gradient_mode is not _Plain:
            row_terms[3 * i] = sum_P_i
            row_terms[3 * i + 1] = kl_divergence_i
            row_terms[3 * i + 2] = alpha_grad_pos_i


cdef void _positive_gradient_3d(
    _positive_gradient_mode mode,
    sparse_index_type[:] indices,
    sparse_index_type[:] indptr,
    double[:] P_data,
    double[:, ::1] embedding,
    double[:, ::1] reference_embedding,
    double[:, ::1] gradient,
    double dof,
    Py_ssize_t num_threads,
    double * row_terms,
) noexcept nogil:
    cdef:
        Py_ssize_t i, j, k
        double y_i0, y_i1, y_i2, diff_0, diff_1, diff_2, d_ij, p_ij, q_ij, pq_ij
        double grad_0, grad_1, grad_2, log_s, frac
        double sum_P_i, kl_divergence_i, alpha_grad_pos_i
        double * emb = &embedding[0, 0]
        double * ref = &reference_embedding[0, 0]
        double * grad = &gradient[0, 0]

    for i in prange(gradient.shape[0], schedule="guided", num_threads=num_threads):
        y_i0 = emb[3 * i]
        y_i1 = emb[3 * i + 1]
        y_i2 = emb[3 * i + 2]
        grad_0 = 0
        grad_1 = 0
        grad_2 = 0
        if _positive_gradient_mode is not _Plain:
            sum_P_i = 0
            kl_divergence_i = 0
            alpha_grad_pos_i = 0

        for k in range(indptr[i], indptr[i + 1]):
            j = indices[k]
            p_ij = P_data[k]
            diff_0 = y_i0 - ref[3 * j]
            diff_1 = y_i1 - ref[3 * j + 1]
            diff_2 = y_i2 - ref[3 * j + 2]
            d_ij = diff_0 * diff_0 + diff_1 * diff_1 + diff_2 * diff_2

            # No need exp by dof here because the terms cancel out
            if dof != 1:
                q_ij = 1 / (1 + d_ij / dof)
            else:
                q_ij = 1 / (1 + d_ij)

            pq_ij = q_ij * p_ij
            grad_0 = grad_0 + pq_ij * diff_0
            grad_1 = grad_1 + pq_ij * diff_1
            grad_2 = grad_2 + pq_ij * diff_2

            if _positive_gradient_mode is _DofGrad or _positive_gradient_mode is _Both:
                log_s = log(1.0 + d_ij / dof)
                frac = d_ij / (dof + d_ij)
                alpha_grad_pos_i = alpha_grad_pos_i + p_ij * (log_s - frac)

            if _positive_gradient_mode is _Error or _positive_gradient_mode is _Both:
                sum_P_i = sum_P_i + p_ij
                if dof != 1:
                    # Now we need to do the exp by dof
                    kl_divergence_i = kl_divergence_i + p_ij * log((p_ij / (pow(q_ij, dof) + EPSILON)) + EPSILON)
                else:
                    kl_divergence_i = kl_divergence_i + p_ij * log((p_ij / (q_ij + EPSILON)) + EPSILON)

        grad[3 * i] += grad_0
        grad[3 * i + 1] += grad_1
        grad[3 * i + 2] += grad_2
        if _positive_gradient_mode is not _Plain:
            row_terms[3 * i] = sum_P_i
            row_terms[3 * i + 1] = kl_divergence_i
            row_terms[3 * i + 2] = alpha_grad_pos_i


cdef int _positive_gradient_nd(
    _positive_gradient_mode mode,
    sparse_index_type[:] indices,
    sparse_index_type[:] indptr,
    double[:] P_data,
    double[:, ::1] embedding,
    double[:, ::1] reference_embedding,
    double[:, ::1] gradient,
    double dof,
    Py_ssize_t num_threads,
    double * row_terms,
) except -1 nogil:
    cdef:
        Py_ssize_t n_dims = gradient.shape[1]
        Py_ssize_t i, j, k, d
        double * diff
        double d_ij, p_ij, q_ij, pq_ij, log_s, frac
        double sum_P_i, kl_divergence_i, alpha_grad_pos_i
        double * emb = &embedding[0, 0]
        double * ref = &reference_embedding[0, 0]
        double * grad = &gradient[0, 0]

    with parallel(num_threads=num_threads):
        # Use `malloc` here instead of `PyMem_Malloc` because we're in a
        # `nogil` clause and we won't be allocating much memory
        diff = <double *>malloc(n_dims * sizeof(double))
        if not diff:
            with gil:
                raise MemoryError()

        for i in prange(gradient.shape[0], schedule="guided"):
            if _positive_gradient_mode is not _Plain:
                sum_P_i = 0
                kl_divergence_i = 0
                alpha_grad_pos_i = 0
            # Iterate over all the neighbors `j` and sum up their contribution
            for k in range(indptr[i], indptr[i + 1]):
                j = indices[k]
                p_ij = P_data[k]
                # Compute the direction of the points attraction and the
                # squared euclidean distance between the points
                d_ij = 0
                for d in range(n_dims):
                    diff[d] = emb[i * n_dims + d] - ref[j * n_dims + d]
                    d_ij = d_ij + diff[d] * diff[d]

                # No need exp by dof here because the terms cancel out
                if dof != 1:
                    q_ij = 1 / (1 + d_ij / dof)
                else:
                    q_ij = 1 / (1 + d_ij)

                # Compute F_{attr} of point `j` on point `i`
                pq_ij = q_ij * p_ij
                for d in range(n_dims):
                    grad[i * n_dims + d] += pq_ij * diff[d]

                if _positive_gradient_mode is _DofGrad or _positive_gradient_mode is _Both:
                    log_s = log(1.0 + d_ij / dof)
                    frac = d_ij / (dof + d_ij)
                    alpha_grad_pos_i = alpha_grad_pos_i + p_ij * (log_s - frac)

                if _positive_gradient_mode is _Error or _positive_gradient_mode is _Both:
                    sum_P_i = sum_P_i + p_ij
                    if dof != 1:
                        # Now we need to do the exp by dof
                        kl_divergence_i = kl_divergence_i + p_ij * log((p_ij / (pow(q_ij, dof) + EPSILON)) + EPSILON)
                    else:
                        kl_divergence_i = kl_divergence_i + p_ij * log((p_ij / (q_ij + EPSILON)) + EPSILON)

            if _positive_gradient_mode is not _Plain:
                row_terms[3 * i] = sum_P_i
                row_terms[3 * i + 1] = kl_divergence_i
                row_terms[3 * i + 2] = alpha_grad_pos_i

        free(diff)

    return 0


cdef int _positive_gradient(
    _positive_gradient_mode mode,
    sparse_index_type[:] indices,
    sparse_index_type[:] indptr,
    double[:] P_data,
    double[:, ::1] embedding,
    double[:, ::1] reference_embedding,
    double[:, ::1] gradient,
    double dof,
    Py_ssize_t num_threads,
    double * row_terms,
) except -1 nogil:
    cdef Py_ssize_t n_dims = gradient.shape[1]

    if n_dims == 1:
        _positive_gradient_1d(
            mode, indices, indptr, P_data, embedding, reference_embedding,
            gradient, dof, num_threads, row_terms,
        )
    elif n_dims == 2:
        _positive_gradient_2d(
            mode, indices, indptr, P_data, embedding, reference_embedding,
            gradient, dof, num_threads, row_terms,
        )
    elif n_dims == 3:
        _positive_gradient_3d(
            mode, indices, indptr, P_data, embedding, reference_embedding,
            gradient, dof, num_threads, row_terms,
        )
    else:
        _positive_gradient_nd(
            mode, indices, indptr, P_data, embedding, reference_embedding,
            gradient, dof, num_threads, row_terms,
        )
    return 0


cpdef tuple estimate_positive_gradient_nn(
    sparse_index_type[:] indices,
    sparse_index_type[:] indptr,
    double[:] P_data,
    double[:, ::1] embedding,
    double[:, ::1] reference_embedding,
    double[:, ::1] gradient,
    double dof=1,
    Py_ssize_t num_threads=1,
    bint should_eval_error=False,
    bint compute_dof_grad=False,
):
    cdef:
        Py_ssize_t i, n_samples = gradient.shape[0]
        double kl_divergence = 0, sum_P = 0, alpha_grad_pos = 0
        double[:, ::1] row_terms
        _Plain plain = _Plain(unused=0)
        _DofGrad dof_grad = _DofGrad(unused=0)
        _Error error = _Error(unused=0)
        _Both both = _Both(unused=0)

    if num_threads < 1:
        num_threads = 1

    if n_samples == 0:
        return sum_P, kl_divergence, alpha_grad_pos

    # Degrees of freedom cannot be negative
    if dof <= 0:
        dof = 1e-8

    if not (should_eval_error or compute_dof_grad):
        with nogil:
            _positive_gradient(
                plain, indices, indptr, P_data, embedding,
                reference_embedding, gradient, dof, num_threads, NULL,
            )
        return sum_P, kl_divergence, alpha_grad_pos

    # Each point's sum_P, KL and dof-gradient terms, added up below in point
    # order, so the totals do not depend on how the rows were split across
    # threads
    row_terms = np.zeros((n_samples, 3), dtype=float)
    with nogil:
        if should_eval_error and compute_dof_grad:
            _positive_gradient(
                both, indices, indptr, P_data, embedding,
                reference_embedding, gradient, dof, num_threads,
                &row_terms[0, 0],
            )
        elif compute_dof_grad:
            _positive_gradient(
                dof_grad, indices, indptr, P_data, embedding,
                reference_embedding, gradient, dof, num_threads,
                &row_terms[0, 0],
            )
        else:
            _positive_gradient(
                error, indices, indptr, P_data, embedding,
                reference_embedding, gradient, dof, num_threads,
                &row_terms[0, 0],
            )
        for i in range(n_samples):
            sum_P += row_terms[i, 0]
            kl_divergence += row_terms[i, 1]
            alpha_grad_pos += row_terms[i, 2]

    return sum_P, kl_divergence, alpha_grad_pos


cpdef tuple estimate_negative_gradient_bh(
    QuadTree tree,
    double[:, ::1] embedding,
    double[:, ::1] gradient,
    double theta=0.5,
    double dof=1,
    Py_ssize_t num_threads=1,
    bint pairwise_normalization=True,
    bint compute_dof_grad=False,
):
    """Estimate the negative t-SNE gradient using the Barnes-Hut approximation.

    Returns
    -------
    sum_Q : double
        The sum of all q_{ij} values.
    alpha_grad_neg : double
        The negative term of the gradient with respect to alpha. Zero unless
        ``compute_dof_grad`` is set.

    Notes
    -----
    Changes the gradient inplace to avoid needless memory allocation. As
    such, this must be run before estimating the positive gradients, since
    the negative gradient must be normalized at the end with the sum of
    q_{ij}s.
    """
    cdef:
        Py_ssize_t i, j, num_points = embedding.shape[0]
        double sum_Q = 0.0
        double alpha_grad_neg = 0.0
        double[::1] sum_Qi = np.zeros(num_points, dtype=float)
        double[::1] alpha_grad_neg_i = np.zeros(num_points, dtype=float)

    if num_threads < 1:
        num_threads = 1

    # In order to run gradient estimation in parallel, we need to pass each
    # worker its own memory slot to write sum_Qs
    for i in prange(num_points, nogil=True, num_threads=num_threads, schedule="guided"):
        _estimate_negative_gradient_single(
            &tree.root,
            &embedding[i, 0],
            &gradient[i, 0],
            &sum_Qi[i],
            theta,
            dof,
            &alpha_grad_neg_i[i],
            compute_dof_grad,
        )

    # Aggregate sum_Q from all points
    for i in range(num_points):
        sum_Q += sum_Qi[i]

    # Normalize q_{ij}s
    for i in range(gradient.shape[0]):
        for j in range(gradient.shape[1]):
            if pairwise_normalization:
                gradient[i, j] /= sum_Q + EPSILON
            else:
                gradient[i, j] /= sum_Qi[i] + EPSILON

    # The dof gradient is only computed for self-embeddings, whose q_{ij}s
    # share the single normalization sum_Q
    if compute_dof_grad:
        for i in range(num_points):
            alpha_grad_neg += alpha_grad_neg_i[i]
        alpha_grad_neg /= sum_Q + EPSILON
    return sum_Q, alpha_grad_neg


cdef void _estimate_negative_gradient_single(
    Node *node,
    double *point,
    double *gradient,
    double *sum_Q,
    double theta,
    double dof,
    double *alpha_grad_neg,
    bint compute_dof_grad,
) noexcept nogil:
    # Make sure that we spend no time on empty nodes or simple self-interactions
    if node.num_points == 0 or node.is_leaf and is_close(node, point, EPSILON):
        return

    cdef:
        double distance = EPSILON
        double q_ij, qij_term, tmp
        double grad_coeff
        double log_s, frac
        Py_ssize_t d

    # Compute the squared euclidean distance in the embedding space from the
    # new point to the center of mass
    for d in range(node.n_dims):
        tmp = node.center_of_mass[d] - point[d]
        distance += tmp * tmp

    # Degrees of freedom cannot be negative
    if dof <= 0:
        dof = 1e-8

    # Check if the node can be used as a summary (Barnes-Hut criterion)
    if node.is_leaf or node.length / sqrt(distance) < theta:
        if dof != 1:
            q_ij = 1 / pow(1.0 + distance / dof, dof)
        else:
            q_ij = 1 / (1 + distance)

        qij_term = q_ij * node.num_points

        sum_Q[0] += qij_term

        # Compute the gradient contribution
        if dof != 1:
            grad_coeff = qij_term * pow(q_ij, 1.0 / dof)
        else:
            grad_coeff = qij_term * q_ij

        for d in range(node.n_dims):
            gradient[d] -= grad_coeff * (point[d] - node.center_of_mass[d])

        # Compute the negative alpha gradient contribution (only when needed
        # for dof learning — this adds a log + divide per visited node).
        if compute_dof_grad:
            log_s = log(1.0 + distance / dof)
            frac = distance / (dof + distance)
            alpha_grad_neg[0] += qij_term * (log_s - frac)

        return

    # Recurse into child nodes
    for d in range(1 << node.n_dims):
        _estimate_negative_gradient_single(
            &node.children[d],
            point,
            gradient,
            sum_Q,
            theta,
            dof,
            alpha_grad_neg,
            compute_dof_grad,
        )


# The kernel matrix is rebuilt every iteration because the grid follows the
# embedding's extent, and at 45k points it is a 1134x1134 array. Reusing the
# allocation avoids both the allocation and the page faults that come with
# touching fresh memory. One buffer per kernel kind, since every kernel an
# iteration needs is live at once: the plain and squared kernels when dof != 1,
# and the dof-gradient kernel too while dof is learned. Each thread keeps its
# own: the transforms release the GIL while they read a kernel, so embeddings
# optimized concurrently in different threads must not share one.
cdef object _kernel_buffers_local = threading.local()


# The kernels the FFT interpolation convolves against. With the plain Cauchy
# kernel k(d) = (1 + d/dof)^-dof, the squared one is (1 + d/dof)^-(dof + 1) and
# the dof-gradient kernel is M(d) = k(d) g(d), the per-pair factor of the
# negative dof gradient (see `dof_grad_g`). M(0) = 0, so the spurious
# self-interaction terms picked up by the grid contribute nothing and need no
# correction.
cdef enum KernelKind:
    KERNEL_CAUCHY
    KERNEL_CAUCHY_SQUARED
    KERNEL_DOF_GRAD


cdef dict _kernel_buffers():
    cdef object buffers = getattr(_kernel_buffers_local, "buffers", None)
    if buffers is None:
        buffers = _kernel_buffers_local.buffers = {}
    return buffers


cdef double[:, ::1] _kernel_buffer_2d(Py_ssize_t size, KernelKind kind):
    cdef dict buffers = _kernel_buffers()
    cdef object buf = buffers.get(kind)
    if buf is None or buf.shape[0] != size:
        buf = np.zeros((size, size), dtype=float)
        buffers[kind] = buf
    return buf


cdef double[::1] _kernel_buffer_1d(Py_ssize_t size, KernelKind kind):
    cdef dict buffers = _kernel_buffers()
    cdef object buf = buffers.get(("1d", kind))
    if buf is None or buf.shape[0] != size:
        buf = np.zeros(size, dtype=float)
        buffers[("1d", kind)] = buf
    return buf


cdef inline double dof_grad_g(double sq_dist, double dof) noexcept nogil:
    # g(x) = log(1 + x) - x / (1 + x) with x = d / dof, the per-pair factor of
    # the dof gradient (d/d(dof) log k = -g). The closed form subtracts two
    # O(x) quantities to produce an O(x^2) result, so for small x it is
    # evaluated via the series g(x) = x^2/2 - 2x^3/3 + 3x^4/4 - 4x^5/5 + O(x^6)
    # to avoid catastrophic cancellation.
    cdef double x = sq_dist / dof
    if x < 1e-3:
        return x * x * (0.5 - x * (2.0 / 3.0 - x * (0.75 - x * 0.8)))
    return log(1.0 + x) - x / (1.0 + x)


cdef inline void _interpolate_point(
    double y,
    const double * y_tilde,
    const double * denominator,
    Py_ssize_t n_interpolation_points,
    double * out,
) noexcept nogil:
    cdef Py_ssize_t j, k
    cdef double value
    for j in range(n_interpolation_points):
        value = 1
        for k in range(n_interpolation_points):
            if j != k:
                value = value * (y - y_tilde[k])
        out[j] = value / denominator[j]


cdef double[:, ::1] interpolate(
    double[::1] y_in_box, double[::1] y_tilde, Py_ssize_t num_threads
):
    """Lagrangian polynomial interpolation."""
    cdef Py_ssize_t N = y_in_box.shape[0]
    cdef Py_ssize_t n_interpolation_points = y_tilde.shape[0]

    cdef double[:, ::1] interpolated_values = np.empty((N, n_interpolation_points), dtype=float)
    cdef double[::1] denominator = np.empty(n_interpolation_points, dtype=float)
    cdef Py_ssize_t i, j

    for i in range(n_interpolation_points):
        denominator[i] = 1
        for j in range(n_interpolation_points):
            if i != j:
                denominator[i] *= y_tilde[i] - y_tilde[j]

    if N == 0:
        return interpolated_values

    cdef:
        const double * y_tilde_ptr = &y_tilde[0]
        const double * denominator_ptr = &denominator[0]
        double * out = &interpolated_values[0, 0]

    # The single-threaded loop is kept outside OpenMP: inside a parallel region
    # the compiler optimizes the same body measurably worse
    if num_threads <= 1:
        for i in range(N):
            _interpolate_point(
                y_in_box[i], y_tilde_ptr, denominator_ptr,
                n_interpolation_points, out + i * n_interpolation_points,
            )
    else:
        for i in prange(N, nogil=True, schedule="static", num_threads=num_threads):
            _interpolate_point(
                y_in_box[i], y_tilde_ptr, denominator_ptr,
                n_interpolation_points, out + i * n_interpolation_points,
            )

    return interpolated_values


# The scatter and gather below are shared by every FFT gradient function. Both
# produce the same bits for any thread count: the scatter because each grid
# node still sums its points in input order, the gather because each point
# writes only its own row, and the dof-gradient sum because it is collected per
# point and added up in point order. The single-threaded paths run the same
# per-point functions outside OpenMP, where the compiler optimizes them better.


# How many potentials each point carries through the transforms. With all of
# them, one dimension carries 1, y and a third potential for the normalization
# (y^2 when dof = 1, or 1 again for the plain kernel); two dimensions carry 1,
# x, y and x^2 + y^2 (or 1). The gradient with dof = 1 recovers the
# normalization from the zeroth potential (see
# `estimate_negative_gradient_fft_2d`), so it carries one fewer; the grid for
# embedding new points always carries all of them. As compile-time constants
# the innermost loops over them unroll, which a runtime count does not allow.
cdef enum:
    N_TERMS_1D = 3
    N_TERMS_2D = 4


# The scatter and gather are compiled once per count through a fused marker
# type. `_n_terms_1d` and `_n_terms_2d` return a literal in each variant, so
# the count stays a compile-time constant inside the OpenMP regions too.
cdef struct _WithNormTerm:
    char unused

cdef struct _WithoutNormTerm:
    char unused

ctypedef fused _term_count:
    _WithNormTerm
    _WithoutNormTerm


cdef inline Py_ssize_t _n_terms_1d(_term_count terms) noexcept nogil:
    if _term_count is _WithoutNormTerm:
        return N_TERMS_1D - 1
    else:
        return N_TERMS_1D


cdef inline Py_ssize_t _n_terms_2d(_term_count terms) noexcept nogil:
    if _term_count is _WithoutNormTerm:
        return N_TERMS_2D - 1
    else:
        return N_TERMS_2D


cdef void _group_points(
    int * point_box_idx,
    Py_ssize_t n_samples,
    Py_ssize_t n_groups,
    Py_ssize_t[::1] group_start,
    Py_ssize_t[::1] sorted_idx,
) noexcept nogil:
    """Stable counting sort of point indices by `point_box_idx % n_groups`.

    Fills `group_start` (length `n_groups + 1`) with each group's offset into
    `sorted_idx`. Stability keeps the points of a group in input order.
    """
    cdef Py_ssize_t i, g

    for g in range(n_groups + 1):
        group_start[g] = 0
    for i in range(n_samples):
        group_start[point_box_idx[i] % n_groups + 1] += 1
    for g in range(n_groups):
        group_start[g + 1] += group_start[g]

    # Advance each group's start as its points are placed, then shift the
    # starts back into place, which saves a separate cursor array
    for i in range(n_samples):
        g = point_box_idx[i] % n_groups
        sorted_idx[group_start[g]] = i
        group_start[g] += 1
    for g in range(n_groups, 0, -1):
        group_start[g] = group_start[g - 1]
    group_start[0] = 0


cdef inline void _scatter_point_1d(
    double * w,
    Py_ssize_t node,
    const double * weights,
    const double * q,
    Py_ssize_t n_interpolation_points,
    Py_ssize_t n_terms,
) noexcept nogil:
    cdef Py_ssize_t j, d
    for j in range(n_interpolation_points):
        for d in range(n_terms):
            w[(node + j) * n_terms + d] = w[(node + j) * n_terms + d] + weights[j] * q[d]


cdef void _scatter_1d(
    _term_count terms,
    double[:, ::1] w_coefficients,
    double[:, ::1] interpolated_values,
    double[:, ::1] q_j,
    int * point_box_idx,
    Py_ssize_t n_samples,
    Py_ssize_t n_boxes,
    Py_ssize_t n_interpolation_points,
    Py_ssize_t num_threads,
):
    """Accumulate the w coefficients, one box per thread.

    A box owns the `n_interpolation_points` nodes inside it and no other box
    writes to them, so with the points grouped by box the accumulation has no
    write conflicts.
    """
    if n_samples == 0:
        return

    cdef:
        Py_ssize_t g, k, i
        double * w = &w_coefficients[0, 0]
        const double * weights = &interpolated_values[0, 0]
        const double * q = &q_j[0, 0]
        Py_ssize_t[::1] group_start
        Py_ssize_t[::1] sorted_idx

    if num_threads <= 1:
        for i in range(n_samples):
            _scatter_point_1d(
                w, point_box_idx[i] * n_interpolation_points,
                weights + i * n_interpolation_points, q + i * _n_terms_1d(terms),
                n_interpolation_points, _n_terms_1d(terms),
            )
        return

    group_start = np.empty(n_boxes + 1, dtype=np.intp)
    sorted_idx = np.empty(n_samples, dtype=np.intp)
    with nogil:
        _group_points(point_box_idx, n_samples, n_boxes, group_start, sorted_idx)
        for g in prange(n_boxes, schedule="guided", num_threads=num_threads):
            for k in range(group_start[g], group_start[g + 1]):
                i = sorted_idx[k]
                _scatter_point_1d(
                    w, g * n_interpolation_points,
                    weights + i * n_interpolation_points, q + i * _n_terms_1d(terms),
                    n_interpolation_points, _n_terms_1d(terms),
                )


cdef inline double _gather_point_1d(
    double * phi_row,
    const double * values,
    const double * dof_values,
    bint gather_dof,
    Py_ssize_t node,
    const double * weights,
    Py_ssize_t n_interpolation_points,
    Py_ssize_t n_terms,
) noexcept nogil:
    cdef Py_ssize_t j, d
    cdef double contribution = 0
    for j in range(n_interpolation_points):
        for d in range(n_terms):
            phi_row[d] = phi_row[d] + weights[j] * values[(node + j) * n_terms + d]
        if gather_dof:
            contribution = contribution + weights[j] * dof_values[node + j]
    return contribution


cdef double _gather_1d(
    _term_count terms,
    double[:, ::1] phi,
    double[:, ::1] interpolated_values,
    double[:, ::1] y_tilde_values,
    double[:, ::1] dof_y_tilde_values,
    int * point_box_idx,
    Py_ssize_t n_samples,
    Py_ssize_t n_interpolation_points,
    bint gather_dof,
    Py_ssize_t num_threads,
):
    """Interpolate the potentials at the nodes back to the points, into `phi`.

    With `gather_dof`, also interpolates `dof_y_tilde_values` (one column) and
    returns its sum over all points; otherwise returns 0.
    """
    if n_samples == 0:
        return 0

    cdef:
        Py_ssize_t i
        double contribution, total = 0
        double * phi_ptr = &phi[0, 0]
        const double * weights = &interpolated_values[0, 0]
        const double * values = &y_tilde_values[0, 0]
        const double * dof_values = &dof_y_tilde_values[0, 0]
        double[::1] dof_per_point

    if num_threads <= 1:
        for i in range(n_samples):
            contribution = _gather_point_1d(
                phi_ptr + i * _n_terms_1d(terms), values, dof_values, gather_dof,
                point_box_idx[i] * n_interpolation_points,
                weights + i * n_interpolation_points,
                n_interpolation_points, _n_terms_1d(terms),
            )
            total += contribution
        return total if gather_dof else 0

    dof_per_point = np.zeros(n_samples, dtype=float)
    cdef double * dof_per_point_ptr = &dof_per_point[0]
    for i in prange(n_samples, nogil=True, schedule="static", num_threads=num_threads):
        dof_per_point_ptr[i] = _gather_point_1d(
            phi_ptr + i * _n_terms_1d(terms), values, dof_values, gather_dof,
            point_box_idx[i] * n_interpolation_points,
            weights + i * n_interpolation_points,
            n_interpolation_points, _n_terms_1d(terms),
        )
    if not gather_dof:
        return 0
    for i in range(n_samples):
        total += dof_per_point_ptr[i]
    return total


cdef inline void _scatter_point_2d(
    double * w,
    Py_ssize_t box_i,
    Py_ssize_t box_j,
    Py_ssize_t grid_1d,
    const double * x_weights,
    const double * y_weights,
    const double * q,
    Py_ssize_t n_interpolation_points,
    Py_ssize_t n_terms,
) noexcept nogil:
    cdef Py_ssize_t interp_i, interp_j, idx, d
    cdef double wxy
    for interp_i in range(n_interpolation_points):
        for interp_j in range(n_interpolation_points):
            idx = (box_i * n_interpolation_points + interp_i) * grid_1d + \
                  box_j * n_interpolation_points + interp_j
            wxy = x_weights[interp_i] * y_weights[interp_j]
            for d in range(n_terms):
                w[idx * n_terms + d] = w[idx * n_terms + d] + wxy * q[d]


cdef void _scatter_2d(
    _term_count terms,
    double[:, ::1] w_coefficients,
    double[:, ::1] x_interpolated_values,
    double[:, ::1] y_interpolated_values,
    double[:, ::1] q_j,
    int * point_box_idx,
    Py_ssize_t n_samples,
    Py_ssize_t n_boxes_1d,
    Py_ssize_t n_interpolation_points,
    Py_ssize_t num_threads,
):
    """Accumulate the w coefficients, one column of boxes per thread.

    A box at `box_idx` writes only to the grid rows `box_i *
    n_interpolation_points` up to the next column's, where `box_i = box_idx %
    n_boxes_1d`, so grouping the points by `box_i` gives each group rows no
    other group touches. That is fewer, larger groups than one per box, which
    stay worth handing out once the embedding has spread out to more boxes than
    points, and each thread writes one contiguous block of rows.
    """
    if n_samples == 0:
        return

    cdef:
        Py_ssize_t grid_1d = n_boxes_1d * n_interpolation_points
        Py_ssize_t g, k, i
        double * w = &w_coefficients[0, 0]
        const double * x_weights = &x_interpolated_values[0, 0]
        const double * y_weights = &y_interpolated_values[0, 0]
        const double * q = &q_j[0, 0]
        Py_ssize_t[::1] group_start
        Py_ssize_t[::1] sorted_idx

    if num_threads <= 1:
        for i in range(n_samples):
            _scatter_point_2d(
                w, point_box_idx[i] % n_boxes_1d, point_box_idx[i] // n_boxes_1d,
                grid_1d, x_weights + i * n_interpolation_points,
                y_weights + i * n_interpolation_points, q + i * _n_terms_2d(terms),
                n_interpolation_points, _n_terms_2d(terms),
            )
        return

    group_start = np.empty(n_boxes_1d + 1, dtype=np.intp)
    sorted_idx = np.empty(n_samples, dtype=np.intp)
    with nogil:
        _group_points(point_box_idx, n_samples, n_boxes_1d, group_start, sorted_idx)
        for g in prange(n_boxes_1d, schedule="guided", num_threads=num_threads):
            for k in range(group_start[g], group_start[g + 1]):
                i = sorted_idx[k]
                _scatter_point_2d(
                    w, g, point_box_idx[i] // n_boxes_1d, grid_1d,
                    x_weights + i * n_interpolation_points,
                    y_weights + i * n_interpolation_points, q + i * _n_terms_2d(terms),
                    n_interpolation_points, _n_terms_2d(terms),
                )


cdef inline double _gather_point_2d(
    double * phi_row,
    const double * values,
    const double * dof_values,
    bint gather_dof,
    Py_ssize_t box_i,
    Py_ssize_t box_j,
    Py_ssize_t grid_1d,
    const double * x_weights,
    const double * y_weights,
    Py_ssize_t n_interpolation_points,
    Py_ssize_t n_terms,
) noexcept nogil:
    cdef Py_ssize_t interp_i, interp_j, idx, d
    cdef double wxy, contribution = 0
    for interp_i in range(n_interpolation_points):
        for interp_j in range(n_interpolation_points):
            idx = (box_i * n_interpolation_points + interp_i) * grid_1d + \
                  box_j * n_interpolation_points + interp_j
            wxy = x_weights[interp_i] * y_weights[interp_j]
            for d in range(n_terms):
                phi_row[d] = phi_row[d] + wxy * values[idx * n_terms + d]
            if gather_dof:
                contribution = contribution + wxy * dof_values[idx]
    return contribution


cdef double _gather_2d(
    _term_count terms,
    double[:, ::1] phi,
    double[:, ::1] x_interpolated_values,
    double[:, ::1] y_interpolated_values,
    double[:, ::1] y_tilde_values,
    double[:, ::1] dof_y_tilde_values,
    int * point_box_idx,
    Py_ssize_t n_samples,
    Py_ssize_t n_boxes_1d,
    Py_ssize_t n_interpolation_points,
    bint gather_dof,
    Py_ssize_t num_threads,
):
    """Interpolate the potentials at the nodes back to the points, into `phi`.

    With `gather_dof`, also interpolates `dof_y_tilde_values` (one column) and
    returns its sum over all points; otherwise returns 0.
    """
    if n_samples == 0:
        return 0

    cdef:
        Py_ssize_t grid_1d = n_boxes_1d * n_interpolation_points
        Py_ssize_t i
        double contribution, total = 0
        double * phi_ptr = &phi[0, 0]
        const double * x_weights = &x_interpolated_values[0, 0]
        const double * y_weights = &y_interpolated_values[0, 0]
        const double * values = &y_tilde_values[0, 0]
        const double * dof_values = &dof_y_tilde_values[0, 0]
        double[::1] dof_per_point

    if num_threads <= 1:
        for i in range(n_samples):
            contribution = _gather_point_2d(
                phi_ptr + i * _n_terms_2d(terms), values, dof_values, gather_dof,
                point_box_idx[i] % n_boxes_1d, point_box_idx[i] // n_boxes_1d,
                grid_1d, x_weights + i * n_interpolation_points,
                y_weights + i * n_interpolation_points,
                n_interpolation_points, _n_terms_2d(terms),
            )
            total += contribution
        return total if gather_dof else 0

    dof_per_point = np.zeros(n_samples, dtype=float)
    cdef double * dof_per_point_ptr = &dof_per_point[0]
    for i in prange(n_samples, nogil=True, schedule="static", num_threads=num_threads):
        dof_per_point_ptr[i] = _gather_point_2d(
            phi_ptr + i * _n_terms_2d(terms), values, dof_values, gather_dof,
            point_box_idx[i] % n_boxes_1d, point_box_idx[i] // n_boxes_1d,
            grid_1d, x_weights + i * n_interpolation_points,
            y_weights + i * n_interpolation_points,
            n_interpolation_points, _n_terms_2d(terms),
        )
    if not gather_dof:
        return 0
    for i in range(n_samples):
        total += dof_per_point_ptr[i]
    return total


cdef double[::1] compute_kernel_tilde_1d(
    KernelKind kind,
    Py_ssize_t n_interpolation_points_1d,
    double coord_min,
    double coord_spacing,
    double dof,
):
    cdef:
        double[::1] y_tilde = np.empty(n_interpolation_points_1d, dtype=float)

        Py_ssize_t embedded_size = 2 * n_interpolation_points_1d
        double[::1] kernel_tilde = _kernel_buffer_1d(embedded_size, kind)

        Py_ssize_t i
        double y_diff, sq_dist, tmp, exponent
        bint dof_is_one = dof == 1

    y_tilde[0] = coord_spacing / 2 + coord_min
    for i in range(1, n_interpolation_points_1d):
        y_tilde[i] = y_tilde[i - 1] + coord_spacing

    if kind == KERNEL_CAUCHY_SQUARED:
        exponent = -(dof + 1)
    else:
        exponent = -dof

    # Evaluate the kernel at the interpolation nodes and form the embedded
    # generating kernel vector for a circulant matrix. Every entry but the
    # first is written, so a reused buffer needs no clearing
    for i in range(n_interpolation_points_1d):
        y_diff = y_tilde[0] - y_tilde[i]

        if kind == KERNEL_DOF_GRAD:
            sq_dist = y_diff * y_diff
            tmp = pow(1 + sq_dist / dof, exponent) * dof_grad_g(sq_dist, dof)
        elif dof_is_one:
            tmp = 1 + y_diff * y_diff
            if kind == KERNEL_CAUCHY_SQUARED:
                tmp = 1 / (tmp * tmp)
            else:
                tmp = 1 / tmp
        else:
            tmp = (1 + (y_diff * y_diff) / dof) ** exponent

        kernel_tilde[n_interpolation_points_1d + i] = tmp
        kernel_tilde[n_interpolation_points_1d - i] = tmp

    return kernel_tilde


cpdef tuple estimate_negative_gradient_fft_1d(
    double[::1] embedding,
    double[::1] gradient,
    Py_ssize_t n_interpolation_points=3,
    Py_ssize_t min_num_intervals=10,
    double ints_in_interval=1,
    double dof=1,
    Py_ssize_t num_threads=1,
    bint compute_dof_grad=False,
    max_num_intervals=1000,
):
    """Estimate the negative t-SNE gradient using the FFT interpolation scheme.

    Returns
    -------
    sum_Q : double
        The sum of all q_{ij} values.
    alpha_grad_neg : double
        The negative term of the gradient with respect to alpha, i.e.
        (1/Z) sum_ij k(d_ij) g(d_ij). Zero unless ``compute_dof_grad`` is set.
    """
    cdef Py_ssize_t i, j, d, box_idx, n_samples = embedding.shape[0]
    cdef double y_max = -INFINITY, y_min = INFINITY
    if num_threads < 1:
        num_threads = 1

    # Determine the min/max values of the embedding
    for i in range(n_samples):
        if embedding[i] < y_min:
            y_min = embedding[i]
        elif embedding[i] > y_max:
            y_max = embedding[i]

    cdef int n_boxes = <int>fmax(min_num_intervals, (y_max - y_min) / ints_in_interval)
    # At least 20 boxes, rounded up to a count the FFT handles well
    n_boxes = next_smooth_size(max(n_boxes, 20))
    # At most `max_num_intervals` boxes per dimension; None sets no limit.
    cdef Py_ssize_t box_limit = _box_limit(max_num_intervals)
    if 0 < box_limit < n_boxes:
        n_boxes = box_limit

    cdef double box_width = (y_max - y_min) / n_boxes

    # Compute the box bounds
    cdef double[::1] box_lower_bounds = np.empty(n_boxes, dtype=float)
    cdef double[::1] box_upper_bounds = np.empty(n_boxes, dtype=float)
    for box_idx in range(n_boxes):
        box_lower_bounds[box_idx] = box_idx * box_width + y_min
        box_upper_bounds[box_idx] = (box_idx + 1) * box_width + y_min

    # Determine which box each point belongs to
    cdef int *point_box_idx = <int *>PyMem_Malloc(n_samples * sizeof(int))
    for i in range(n_samples):
        box_idx = <int>((embedding[i] - y_min) / box_width)
        # The right most point maps directly into `n_boxes`, while it should
        # belong to the last box
        if box_idx >= n_boxes:
            box_idx = n_boxes - 1

        point_box_idx[i] = box_idx

    cdef int n_interpolation_points_1d = n_interpolation_points * n_boxes
    # Prepare the interpolants for a single interval, so we can use their
    # relative positions later on
    cdef double[::1] y_tilde = np.empty(n_interpolation_points, dtype=float)
    cdef double h = 1. / n_interpolation_points
    y_tilde[0] = h / 2
    for i in range(1, n_interpolation_points):
        y_tilde[i] = y_tilde[i - 1] + h

    # Evaluate the the squared cauchy kernel at the interpolation nodes
    cdef double[::1] sq_kernel_tilde = compute_kernel_tilde_1d(
        KERNEL_CAUCHY_SQUARED, n_interpolation_points_1d, y_min, h * box_width, dof
    )
    # The non-square cauchy kernel is only used if dof != 1, so don't do unnecessary work
    cdef double[::1] kernel_tilde
    if dof != 1:
        kernel_tilde = compute_kernel_tilde_1d(
            KERNEL_CAUCHY, n_interpolation_points_1d, y_min, h * box_width, dof
        )
    # The dof-gradient kernel M = k * g is only needed when learning dof
    cdef double[::1] dof_kernel_tilde
    if compute_dof_grad:
        dof_kernel_tilde = compute_kernel_tilde_1d(
            KERNEL_DOF_GRAD, n_interpolation_points_1d, y_min, h * box_width, dof
        )

    # STEP 1: Compute the w coefficients
    # Set up q_j values
    # With dof = 1, Z needs no potential for q_j = y_j^2 (see below)
    cdef int n_terms = N_TERMS_1D if dof != 1 else N_TERMS_1D - 1
    cdef _WithNormTerm with_norm_term = _WithNormTerm(unused=0)
    cdef _WithoutNormTerm without_norm_term = _WithoutNormTerm(unused=0)
    cdef double[:, ::1] q_j = np.empty((n_samples, n_terms), dtype=float)
    if dof != 1:
        for i in range(n_samples):
            q_j[i, 0] = 1
            q_j[i, 1] = embedding[i]
            q_j[i, 2] = 1
    else:
        for i in range(n_samples):
            q_j[i, 0] = 1
            q_j[i, 1] = embedding[i]

    # Compute the relative position of each reference point in its box
    cdef double[::1] y_in_box = np.empty(n_samples, dtype=float)
    for i in range(n_samples):
        box_idx = point_box_idx[i]
        y_in_box[i] = (embedding[i] - box_lower_bounds[box_idx]) / box_width

    # Interpolate kernel using Lagrange polynomials
    cdef double[:, ::1] interpolated_values = interpolate(y_in_box, y_tilde, num_threads)

    # Actually compute w_{ij}s
    cdef double[:, ::1] w_coefficients = np.zeros((n_interpolation_points_1d, n_terms), dtype=float)
    if dof == 1:
        _scatter_1d(
            without_norm_term, w_coefficients, interpolated_values, q_j,
            point_box_idx, n_samples, n_boxes, n_interpolation_points,
            num_threads,
        )
    else:
        _scatter_1d(
            with_norm_term, w_coefficients, interpolated_values, q_j,
            point_box_idx, n_samples, n_boxes, n_interpolation_points,
            num_threads,
        )

    # STEP 2: Compute the kernel values evaluated at the interpolation nodes
    cdef double[:, ::1] y_tilde_values = np.empty((n_interpolation_points_1d, n_terms))
    if dof != 1:
        matrix_multiply_fft_1d(sq_kernel_tilde, w_coefficients[:, :2], y_tilde_values[:, :2], num_threads)
        matrix_multiply_fft_1d(kernel_tilde, w_coefficients[:, 2:], y_tilde_values[:, 2:], num_threads)
    else:
        matrix_multiply_fft_1d(sq_kernel_tilde, w_coefficients, y_tilde_values, num_threads)

    # The dof-gradient potential is a convolution of the M kernel against unit
    # charges, which are exactly the w coefficients of the first term
    cdef double[:, ::1] dof_y_tilde_values
    if compute_dof_grad:
        dof_y_tilde_values = np.empty((n_interpolation_points_1d, 1), dtype=float)
        matrix_multiply_fft_1d(dof_kernel_tilde, w_coefficients[:, :1], dof_y_tilde_values, num_threads)
    else:
        # Never read, but the gather takes it either way
        dof_y_tilde_values = np.empty((1, 1), dtype=float)

    # STEP 3: Compute the potentials \tilde{\phi(y_i)}
    cdef double[:, ::1] phi = np.zeros((n_samples, n_terms), dtype=float)
    cdef double dof_grad_neg_unnormalized
    if dof == 1:
        dof_grad_neg_unnormalized = _gather_1d(
            without_norm_term, phi, interpolated_values, y_tilde_values,
            dof_y_tilde_values, point_box_idx, n_samples,
            n_interpolation_points, compute_dof_grad, num_threads,
        )
    else:
        dof_grad_neg_unnormalized = _gather_1d(
            with_norm_term, phi, interpolated_values, y_tilde_values,
            dof_y_tilde_values, point_box_idx, n_samples,
            n_interpolation_points, compute_dof_grad, num_threads,
        )

    PyMem_Free(point_box_idx)

    # Compute the normalization term Z or sum of q_{ij}s
    cdef double sum_Q = 0, sum_Q_spread = 0
    if dof != 1:
        for i in range(n_samples):
            sum_Q += phi[i, 2]
    else:
        # With dof = 1, q_ij = k~_ij (1 + |y_i - y_j|^2), where k~ is the
        # interpolated squared kernel. Since k~ is symmetric,
        # sum_ij k~_ij |y_j|^2 = sum_j |y_j|^2 phi_0[j], so
        # Z = sum_i phi_0[i] + 2 sum_i y_i (y_i phi_0[i] - phi_1[i]). The two
        # sums are accumulated apart. While the embedding is compact, their
        # combined summands are nearly equal at every point, to within about
        # one unit in the last place of the total, so a single running sum
        # would round in the same direction at most steps.
        for i in range(n_samples):
            sum_Q += phi[i, 0]
            sum_Q_spread += embedding[i] * (embedding[i] * phi[i, 0] - phi[i, 1])
        sum_Q += 2 * sum_Q_spread

    sum_Q -= n_samples

    # The negative dof-gradient term shares the normalization Z = sum_Q. The
    # M kernel vanishes at zero distance, so unlike sum_Q it needs no
    # self-interaction correction.
    cdef double alpha_grad_neg = 0
    if compute_dof_grad:
        alpha_grad_neg = dof_grad_neg_unnormalized / (sum_Q + EPSILON)

    # The phis used here are not affected if dof != 1
    for i in range(n_samples):
        gradient[i] -= (embedding[i] * phi[i, 0] - phi[i, 1]) / (sum_Q + EPSILON)

    return sum_Q, alpha_grad_neg


cpdef tuple prepare_negative_gradient_fft_interpolation_grid_1d(
    double[::1] reference_embedding,
    Py_ssize_t n_interpolation_points=3,
    Py_ssize_t min_num_intervals=10,
    double ints_in_interval=1,
    double dof=1,
    double padding=0,
    Py_ssize_t num_threads=1,
):
    cdef:
        Py_ssize_t i, j, d, box_idx
        Py_ssize_t n_reference_samples = reference_embedding.shape[0]

        double y_max = -INFINITY, y_min = INFINITY
    if num_threads < 1:
        num_threads = 1

    # Determine the min/max values of the embedding
    # First, check the existing embedding
    for i in range(n_reference_samples):
        if reference_embedding[i] < y_min:
            y_min = reference_embedding[i]
        elif reference_embedding[i] > y_max:
            y_max = reference_embedding[i]

    # We assume here that the embedding is centered and we want to generate an
    # equal grid in both negative and positive lines
    if fabs(y_min) > fabs(y_max):
        coord_max = -y_min
    elif fabs(y_max) > fabs(y_min):
        coord_min = -y_max

    # Apply padding to the min/max coordinates
    y_min *= 1 + padding
    y_max *= 1 + padding

    cdef int n_boxes = <int>fmax(min_num_intervals, (y_max - y_min) / ints_in_interval)
    cdef double box_width = (y_max - y_min) / n_boxes

    # Compute the box bounds
    cdef double[::1] box_lower_bounds = np.empty(n_boxes, dtype=float)
    cdef double[::1] box_upper_bounds = np.empty(n_boxes, dtype=float)
    for box_idx in range(n_boxes):
        box_lower_bounds[box_idx] = box_idx * box_width + y_min
        box_upper_bounds[box_idx] = (box_idx + 1) * box_width + y_min

    # Determine which box each reference point belongs to
    cdef int *reference_point_box_idx = <int *>PyMem_Malloc(n_reference_samples * sizeof(int))
    for i in range(n_reference_samples):
        box_idx = <int>((reference_embedding[i] - y_min) / box_width)
        # The right most point maps directly into `n_boxes`, while it should
        # belong to the last box
        if box_idx >= n_boxes:
            box_idx = n_boxes - 1

        reference_point_box_idx[i] = box_idx

    cdef int n_interpolation_points_1d = n_interpolation_points * n_boxes
    # Prepare the interpolants for a single interval, so we can use their
    # relative positions later on
    cdef double[::1] y_tilde = np.empty(n_interpolation_points, dtype=float)
    cdef double h = 1. / n_interpolation_points
    y_tilde[0] = h / 2
    for i in range(1, n_interpolation_points):
        y_tilde[i] = y_tilde[i - 1] + h

    # Evaluate the squared cauchy kernel at the interpolation nodes
    cdef double[::1] sq_kernel_tilde = compute_kernel_tilde_1d(
        KERNEL_CAUCHY_SQUARED, n_interpolation_points_1d, y_min, h * box_width, dof
    )
    # The non-square cauchy kernel is only used if dof != 1, so don't do unnecessary work
    cdef double[::1] kernel_tilde
    if dof != 1:
        kernel_tilde = compute_kernel_tilde_1d(
            KERNEL_CAUCHY, n_interpolation_points_1d, y_min, h * box_width, dof
        )

    # STEP 1: Compute the w coefficients
    # Set up q_j values
    cdef int n_terms = 3
    cdef double[:, ::1] q_j = np.empty((n_reference_samples, n_terms), dtype=float)
    if dof != 1:
        for i in range(n_reference_samples):
            q_j[i, 0] = 1
            q_j[i, 1] = reference_embedding[i]
            q_j[i, 2] = 1
    else:
        for i in range(n_reference_samples):
            q_j[i, 0] = 1
            q_j[i, 1] = reference_embedding[i]
            q_j[i, 2] = reference_embedding[i] ** 2

    # Compute the relative position of each reference point in its box
    cdef double[::1] reference_y_in_box = np.empty(n_reference_samples, dtype=float)
    for i in range(n_reference_samples):
        box_idx = reference_point_box_idx[i]
        reference_y_in_box[i] = (reference_embedding[i] - box_lower_bounds[box_idx]) / box_width

    # Interpolate kernel using Lagrange polynomials
    cdef double[:, ::1] reference_interpolated_values = interpolate(
        reference_y_in_box, y_tilde, num_threads
    )

    # Actually compute w_{ij}s
    cdef double[:, ::1] w_coefficients = np.zeros((n_interpolation_points_1d, n_terms), dtype=float)
    cdef _WithNormTerm with_norm_term = _WithNormTerm(unused=0)
    _scatter_1d(
        with_norm_term, w_coefficients, reference_interpolated_values, q_j,
        reference_point_box_idx, n_reference_samples, n_boxes,
        n_interpolation_points, num_threads,
    )

    # STEP 2: Compute the kernel values evaluated at the interpolation nodes
    cdef double[:, ::1] y_tilde_values = np.empty((n_interpolation_points_1d, n_terms))
    if dof != 1:
        matrix_multiply_fft_1d(sq_kernel_tilde, w_coefficients[:, :2], y_tilde_values[:, :2], num_threads)
        matrix_multiply_fft_1d(kernel_tilde, w_coefficients[:, 2:], y_tilde_values[:, 2:], num_threads)
    else:
        matrix_multiply_fft_1d(sq_kernel_tilde, w_coefficients, y_tilde_values, num_threads)

    PyMem_Free(reference_point_box_idx)

    return np.asarray(y_tilde_values), np.asarray(box_lower_bounds)


cpdef double estimate_negative_gradient_fft_1d_with_grid(
    double[::1] embedding,
    double[::1] gradient,
    double[:, ::1] y_tilde_values,
    double[::1] box_lower_bounds,
    Py_ssize_t n_interpolation_points,
    double dof,
    Py_ssize_t num_threads=1,
):
    cdef:
        Py_ssize_t i, j, d, box_idx
        Py_ssize_t n_samples = embedding.shape[0]
        Py_ssize_t n_terms = y_tilde_values.shape[1]
        Py_ssize_t n_boxes = box_lower_bounds.shape[0]
        double y_min = box_lower_bounds[0]
        double box_width = box_lower_bounds[1] - box_lower_bounds[0]
    if num_threads < 1:
        num_threads = 1
    if n_terms != N_TERMS_1D:
        raise ValueError(
            "Expected an interpolation grid with %d potentials, got %d"
            % (N_TERMS_1D, n_terms)
        )

    # Determine which box each point belongs to
    cdef int *point_box_idx = <int *>PyMem_Malloc(n_samples * sizeof(int))
    for i in range(n_samples):
        box_idx = <int>((embedding[i] - y_min) / box_width)
        # The right most point maps directly into `n_boxes`, while it should
        # belong to the last box
        if box_idx >= n_boxes:
            box_idx = n_boxes - 1

        point_box_idx[i] = box_idx

    # Prepare the interpolants for a single interval, so we can use their
    # relative positions later on
    cdef double[::1] y_tilde = np.empty(n_interpolation_points, dtype=float)
    cdef double h = 1. / n_interpolation_points
    y_tilde[0] = h / 2
    for i in range(1, n_interpolation_points):
        y_tilde[i] = y_tilde[i - 1] + h

    # STEP 3: Compute the potentials \tilde{\phi(y_i)}
    # Compute the relative position of each new embedding point in its box
    cdef double[::1] y_in_box = np.empty(n_samples, dtype=float)
    for i in range(n_samples):
        box_idx = point_box_idx[i]
        y_in_box[i] = (embedding[i] - box_lower_bounds[box_idx]) / box_width

    # Interpolate kernel using Lagrange polynomials
    cdef double[:, ::1] interpolated_values = interpolate(y_in_box, y_tilde, num_threads)

    # Actually compute \tilde{\phi(y_i)}
    cdef double[:, ::1] phi = np.zeros((n_samples, n_terms), dtype=float)
    cdef _WithNormTerm with_norm_term = _WithNormTerm(unused=0)
    # Never read, but the gather takes it either way
    cdef double[:, ::1] dof_y_tilde_values = np.empty((1, 1), dtype=float)
    _gather_1d(
        with_norm_term, phi, interpolated_values, y_tilde_values,
        dof_y_tilde_values,
        point_box_idx, n_samples, n_interpolation_points, False, num_threads,
    )

    PyMem_Free(point_box_idx)

    # Compute the normalization term Z or sum of q_{ij}s
    cdef double[::1] sum_Qi = np.empty(n_samples, dtype=float)
    if dof != 1:
        for i in range(n_samples):
            sum_Qi[i] = phi[i, 2]
    else:
        for i in range(n_samples):
            sum_Qi[i] = (1 + embedding[i] ** 2) * phi[i, 0] - \
                         2 * embedding[i] * phi[i, 1] + \
                         phi[i, 2]

    cdef double sum_Q = 0
    for i in range(n_samples):
        sum_Q += sum_Qi[i]

    # The phis used here are not affected if dof != 1
    for i in range(n_samples):
        gradient[i] -= (embedding[i] * phi[i, 0] - phi[i, 1]) / (sum_Qi[i] + EPSILON)

    return sum_Q


cdef inline void _kernel_rows_2d(
    double * row_above,
    double * row_below,
    double y_diff,
    const double * x_tilde,
    Py_ssize_t n_interpolation_points_1d,
    KernelKind kind,
    double dof,
    double exponent,
    bint dof_is_one,
) noexcept nogil:
    """Fill the two rows of the embedded kernel matrix that belong to node
    row `i`, rows `n_interpolation_points_1d + i` and
    `n_interpolation_points_1d - i`, where `y_diff` is that row's vertical
    offset from node row 0."""
    cdef Py_ssize_t j
    cdef double x_diff, sq_dist, tmp
    for j in range(n_interpolation_points_1d):
        x_diff = x_tilde[0] - x_tilde[j]

        if kind == KERNEL_DOF_GRAD:
            sq_dist = y_diff * y_diff + x_diff * x_diff
            tmp = pow(1 + sq_dist / dof, exponent) * dof_grad_g(sq_dist, dof)
        elif dof_is_one:
            tmp = 1 + y_diff * y_diff + x_diff * x_diff
            if kind == KERNEL_CAUCHY_SQUARED:
                tmp = 1 / (tmp * tmp)
            else:
                tmp = 1 / tmp
        else:
            tmp = (1 + (y_diff * y_diff + x_diff * x_diff) / dof) ** exponent

        row_above[n_interpolation_points_1d + j] = tmp
        row_below[n_interpolation_points_1d + j] = tmp
        row_above[n_interpolation_points_1d - j] = tmp
        row_below[n_interpolation_points_1d - j] = tmp


cdef double[:, ::1] compute_kernel_tilde_2d(
    KernelKind kind,
    Py_ssize_t n_interpolation_points_1d,
    double coord_min,
    double coord_spacing,
    double dof,
    Py_ssize_t num_threads,
):
    """Evaluate the kernel at every pair of interpolation nodes.

    `kind` selects the kernel (see `KernelKind`). It is an enum rather than a
    function pointer because this is `n_interpolation_points_1d ** 2`
    evaluations per call -- 9 million on a grid of 1000 boxes a side with 3
    interpolation points each -- and an indirect call cannot be inlined;
    with the kernels written out here, the `kind` and `dof` branches are
    hoisted out of the loop and the whole body collapses to a handful of
    instructions. Each node row fills its own two rows of the embedded matrix,
    so the rows split across threads without write conflicts, and every entry
    is computed the same way for any thread count.
    """
    cdef:
        double[::1] y_tilde = np.empty(n_interpolation_points_1d, dtype=float)
        double[::1] x_tilde = np.empty(n_interpolation_points_1d, dtype=float)

        Py_ssize_t embedded_size = 2 * n_interpolation_points_1d
        double[:, ::1] kernel_tilde = _kernel_buffer_2d(embedded_size, kind)

        Py_ssize_t i
        double exponent
        bint dof_is_one = dof == 1
        double * kernel_ptr = &kernel_tilde[0, 0]
        const double * x_tilde_ptr = &x_tilde[0]

    x_tilde[0] = coord_min + coord_spacing / 2
    y_tilde[0] = coord_min + coord_spacing / 2
    for i in range(1, n_interpolation_points_1d):
        x_tilde[i] = x_tilde[i - 1] + coord_spacing
        y_tilde[i] = y_tilde[i - 1] + coord_spacing

    if kind == KERNEL_CAUCHY_SQUARED:
        exponent = -(dof + 1)
    else:
        exponent = -dof

    # Evaluate the kernel at the interpolation nodes and form the embedded
    # generating kernel matrix for a circulant matrix. Everything outside the
    # first row and column is written, so a reused buffer needs no clearing.
    # Like the other loops here, the single-threaded one runs outside OpenMP
    if num_threads <= 1:
        for i in range(n_interpolation_points_1d):
            _kernel_rows_2d(
                kernel_ptr + (n_interpolation_points_1d + i) * embedded_size,
                kernel_ptr + (n_interpolation_points_1d - i) * embedded_size,
                y_tilde[0] - y_tilde[i], x_tilde_ptr, n_interpolation_points_1d,
                kind, dof, exponent, dof_is_one,
            )
    else:
        for i in prange(
            n_interpolation_points_1d, nogil=True, schedule="static",
            num_threads=num_threads,
        ):
            _kernel_rows_2d(
                kernel_ptr + (n_interpolation_points_1d + i) * embedded_size,
                kernel_ptr + (n_interpolation_points_1d - i) * embedded_size,
                y_tilde[0] - y_tilde[i], x_tilde_ptr, n_interpolation_points_1d,
                kind, dof, exponent, dof_is_one,
            )

    return kernel_tilde


cpdef tuple estimate_negative_gradient_fft_2d(
    double[:, ::1] embedding,
    double[:, ::1] gradient,
    Py_ssize_t n_interpolation_points=3,
    Py_ssize_t min_num_intervals=10,
    double ints_in_interval=1,
    double dof=1,
    Py_ssize_t num_threads=1,
    bint compute_dof_grad=False,
    max_num_intervals=1000,
):
    """Estimate the negative t-SNE gradient using the FFT interpolation scheme.

    Returns
    -------
    sum_Q : double
        The sum of all q_{ij} values.
    alpha_grad_neg : double
        The negative term of the gradient with respect to alpha, i.e.
        (1/Z) sum_ij k(d_ij) g(d_ij). Zero unless ``compute_dof_grad`` is set.
    """
    cdef:
        Py_ssize_t i, j, d, box_idx
        Py_ssize_t n_samples = embedding.shape[0]
        Py_ssize_t n_dims = embedding.shape[1]

        double coord_max = -INFINITY, coord_min = INFINITY
    if num_threads < 1:
        num_threads = 1

    # Determine the min/max values of the embedding
    for i in range(n_samples):
        if embedding[i, 0] < coord_min:
            coord_min = embedding[i, 0]
        elif embedding[i, 0] > coord_max:
            coord_max = embedding[i, 0]
        if embedding[i, 1] < coord_min:
            coord_min = embedding[i, 1]
        elif embedding[i, 1] > coord_max:
            coord_max = embedding[i, 1]

    cdef int n_boxes_1d = <int>fmax(min_num_intervals, (coord_max - coord_min) / ints_in_interval)
    # At least 20 boxes, rounded up to a count the FFT handles well
    n_boxes_1d = next_smooth_size(max(n_boxes_1d, 20))
    # At most `max_num_intervals` boxes per dimension; None sets no limit.
    cdef Py_ssize_t box_limit = _box_limit(max_num_intervals)
    if 0 < box_limit < n_boxes_1d:
        n_boxes_1d = box_limit
    # The grid holds (n_boxes_1d * n_interpolation_points)^2 points, counted in a C int.
    # 46,340² = 2,147,395,600 ≤ 2,147,483,647 (INT_MAX)
    if n_boxes_1d * n_interpolation_points > 46340:
        raise ValueError(
            f"The embedding spans {n_boxes_1d} grid cells per dimension; with "
            f"{n_interpolation_points} interpolation points each the 2-D grid is too "
            f"large. Set `max_num_intervals` or increase `ints_in_interval`."
        )

    cdef int n_total_boxes = n_boxes_1d ** 2
    cdef double box_width = (coord_max - coord_min) / n_boxes_1d

    # Compute the box bounds
    cdef:
        double[::1] box_x_lower_bounds = np.empty(n_total_boxes, dtype=float)
        double[::1] box_x_upper_bounds = np.empty(n_total_boxes, dtype=float)
        double[::1] box_y_lower_bounds = np.empty(n_total_boxes, dtype=float)
        double[::1] box_y_upper_bounds = np.empty(n_total_boxes, dtype=float)

    for i in range(n_boxes_1d):
        for j in range(n_boxes_1d):
            box_x_lower_bounds[i * n_boxes_1d + j] = j * box_width + coord_min
            box_x_upper_bounds[i * n_boxes_1d + j] = (j + 1) * box_width + coord_min

            box_y_lower_bounds[i * n_boxes_1d + j] = i * box_width + coord_min
            box_y_upper_bounds[i * n_boxes_1d + j] = (i + 1) * box_width + coord_min

    # Determine which box each reference point belongs to
    cdef int *point_box_idx = <int *>PyMem_Malloc(n_samples * sizeof(int))
    cdef int box_x_idx, box_y_idx
    for i in range(n_samples):
        box_x_idx = <int>((embedding[i, 0] - coord_min) / box_width)
        box_y_idx = <int>((embedding[i, 1] - coord_min) / box_width)
        # The right most point maps directly into `n_boxes`, while it should
        # belong to the last box
        if box_x_idx >= n_boxes_1d:
            box_x_idx = n_boxes_1d - 1
        if box_y_idx >= n_boxes_1d:
            box_y_idx = n_boxes_1d - 1

        point_box_idx[i] = box_y_idx * n_boxes_1d + box_x_idx

    # Prepare the interpolants for a single interval, so we can use their
    # relative positions later on
    cdef double[::1] y_tilde = np.empty(n_interpolation_points, dtype=float)
    cdef double h = 1. / n_interpolation_points
    y_tilde[0] = h / 2
    for i in range(1, n_interpolation_points):
        y_tilde[i] = y_tilde[i - 1] + h

    # Evaluate the squared cauchy kernel at the interpolation nodes
    cdef double[:, ::1] sq_kernel_tilde = compute_kernel_tilde_2d(
         KERNEL_CAUCHY_SQUARED, n_interpolation_points * n_boxes_1d, coord_min, h * box_width, dof, num_threads,
    )
    # The non-square cauchy kernel is only used if dof != 1, so don't do unnecessary work
    cdef double[:, ::1] kernel_tilde
    if dof != 1:
        kernel_tilde = compute_kernel_tilde_2d(
            KERNEL_CAUCHY, n_interpolation_points * n_boxes_1d, coord_min, h * box_width, dof, num_threads,
        )
    # The dof-gradient kernel M = k * g is only needed when learning dof
    cdef double[:, ::1] dof_kernel_tilde
    if compute_dof_grad:
        dof_kernel_tilde = compute_kernel_tilde_2d(
            KERNEL_DOF_GRAD, n_interpolation_points * n_boxes_1d, coord_min, h * box_width, dof, num_threads,
        )

    # STEP 1: Compute the w coefficients
    # Set up q_j values
    # With dof = 1, Z needs no potential for q_j = |y_j|^2 (see below)
    cdef int n_terms = N_TERMS_2D if dof != 1 else N_TERMS_2D - 1
    cdef _WithNormTerm with_norm_term = _WithNormTerm(unused=0)
    cdef _WithoutNormTerm without_norm_term = _WithoutNormTerm(unused=0)
    cdef double[:, ::1] q_j = np.empty((n_samples, n_terms), dtype=float)
    if dof != 1:
        for i in range(n_samples):
            q_j[i, 0] = 1
            q_j[i, 1] = embedding[i, 0]
            q_j[i, 2] = embedding[i, 1]
            q_j[i, 3] = 1
    else:
        for i in range(n_samples):
            q_j[i, 0] = 1
            q_j[i, 1] = embedding[i, 0]
            q_j[i, 2] = embedding[i, 1]

    # Compute the relative position of each reference point in its box
    cdef:
        double[::1] x_in_box = np.empty(n_samples, dtype=float)
        double[::1] y_in_box = np.empty(n_samples, dtype=float)
        double y_min, x_min

    for i in range(n_samples):
        box_idx = point_box_idx[i]
        x_min = box_x_lower_bounds[box_idx]
        y_min = box_y_lower_bounds[box_idx]
        x_in_box[i] = (embedding[i, 0] - x_min) / box_width
        y_in_box[i] = (embedding[i, 1] - y_min) / box_width

    # Interpolate kernel using Lagrange polynomials
    cdef double[:, ::1] x_interpolated_values = interpolate(x_in_box, y_tilde, num_threads)
    cdef double[:, ::1] y_interpolated_values = interpolate(y_in_box, y_tilde, num_threads)

    # Actually compute w_{ij}s
    cdef:
        int total_interpolation_points = n_total_boxes * n_interpolation_points ** 2
        double[:, ::1] w_coefficients = np.zeros((total_interpolation_points, n_terms), dtype=float)

    if dof == 1:
        _scatter_2d(
            without_norm_term, w_coefficients, x_interpolated_values,
            y_interpolated_values, q_j, point_box_idx, n_samples, n_boxes_1d,
            n_interpolation_points, num_threads,
        )
    else:
        _scatter_2d(
            with_norm_term, w_coefficients, x_interpolated_values,
            y_interpolated_values, q_j, point_box_idx, n_samples, n_boxes_1d,
            n_interpolation_points, num_threads,
        )

    # STEP 2: Compute the kernel values evaluated at the interpolation nodes
    cdef double[:, ::1] y_tilde_values = np.empty((total_interpolation_points, n_terms))
    if dof != 1:
        matrix_multiply_fft_2d(sq_kernel_tilde, w_coefficients[:, :3], y_tilde_values[:, :3], num_threads)
        matrix_multiply_fft_2d(kernel_tilde, w_coefficients[:, 3:], y_tilde_values[:, 3:], num_threads)
    else:
        matrix_multiply_fft_2d(sq_kernel_tilde, w_coefficients, y_tilde_values, num_threads)

    # The dof-gradient potential is a convolution of the M kernel against unit
    # charges, which are exactly the w coefficients of the first term
    cdef double[:, ::1] dof_y_tilde_values
    if compute_dof_grad:
        dof_y_tilde_values = np.empty((total_interpolation_points, 1), dtype=float)
        matrix_multiply_fft_2d(dof_kernel_tilde, w_coefficients[:, :1], dof_y_tilde_values, num_threads)
    else:
        # Never read, but the gather takes it either way
        dof_y_tilde_values = np.empty((1, 1), dtype=float)

    # STEP 3: Compute the potentials \tilde{\phi(y_i)}
    cdef double[:, ::1] phi = np.zeros((n_samples, n_terms), dtype=float)
    cdef double dof_grad_neg_unnormalized
    if dof == 1:
        dof_grad_neg_unnormalized = _gather_2d(
            without_norm_term, phi, x_interpolated_values,
            y_interpolated_values, y_tilde_values, dof_y_tilde_values,
            point_box_idx, n_samples, n_boxes_1d, n_interpolation_points,
            compute_dof_grad, num_threads,
        )
    else:
        dof_grad_neg_unnormalized = _gather_2d(
            with_norm_term, phi, x_interpolated_values,
            y_interpolated_values, y_tilde_values, dof_y_tilde_values,
            point_box_idx, n_samples, n_boxes_1d, n_interpolation_points,
            compute_dof_grad, num_threads,
        )

    PyMem_Free(point_box_idx)

    # Compute the normalization term Z or sum of q_{ij}s
    cdef double sum_Q = 0, sum_Q_spread = 0, y1, y2
    if dof != 1:
        for i in range(n_samples):
            sum_Q += phi[i, 3]
    else:
        # With dof = 1, q_ij = k~_ij (1 + |y_i - y_j|^2), where k~ is the
        # interpolated squared kernel. Since k~ is symmetric,
        # sum_ij k~_ij |y_j|^2 = sum_j |y_j|^2 phi_0[j], so
        # Z = sum_i phi_0[i] + 2 sum_i y_i . (y_i phi_0[i] - phi_{1,2}[i]).
        # The two sums are accumulated apart. While the embedding is compact,
        # their combined summands are nearly equal at every point, to within
        # about one unit in the last place of the total, so a single running
        # sum would round in the same direction at most steps.
        for i in range(n_samples):
            y1 = embedding[i, 0]
            y2 = embedding[i, 1]

            sum_Q += phi[i, 0]
            sum_Q_spread += y1 * (y1 * phi[i, 0] - phi[i, 1]) + \
                            y2 * (y2 * phi[i, 0] - phi[i, 2])
        sum_Q += 2 * sum_Q_spread

    sum_Q -= n_samples

    # The negative dof-gradient term shares the normalization Z = sum_Q. The
    # M kernel vanishes at zero distance, so unlike sum_Q it needs no
    # self-interaction correction.
    cdef double alpha_grad_neg = 0
    if compute_dof_grad:
        alpha_grad_neg = dof_grad_neg_unnormalized / (sum_Q + EPSILON)

    # The phis used here are not affected if dof != 1
    for i in range(n_samples):
        gradient[i, 0] -= (embedding[i, 0] * phi[i, 0] - phi[i, 1]) / (sum_Q + EPSILON)
        gradient[i, 1] -= (embedding[i, 1] * phi[i, 0] - phi[i, 2]) / (sum_Q + EPSILON)

    return sum_Q, alpha_grad_neg


cpdef tuple prepare_negative_gradient_fft_interpolation_grid_2d(
    double[:, ::1] reference_embedding,
    Py_ssize_t n_interpolation_points=3,
    Py_ssize_t min_num_intervals=10,
    double ints_in_interval=1,
    double dof=1,
    double padding=0,
    Py_ssize_t num_threads=1,
):
    cdef:
        Py_ssize_t i, j, d, box_idx
        Py_ssize_t n_reference_samples = reference_embedding.shape[0]

        double coord_max = -INFINITY, coord_min = INFINITY
    if num_threads < 1:
        num_threads = 1

    # Determine the min/max values of the embedding
    # First, check the existing embedding
    for i in range(n_reference_samples):
        if reference_embedding[i, 0] < coord_min:
            coord_min = reference_embedding[i, 0]
        elif reference_embedding[i, 0] > coord_max:
            coord_max = reference_embedding[i, 0]
        if reference_embedding[i, 1] < coord_min:
            coord_min = reference_embedding[i, 1]
        elif reference_embedding[i, 1] > coord_max:
            coord_max = reference_embedding[i, 1]

    # We assume here that the embedding is centered and we want to generate an
    # equal grid in all quadrants
    if fabs(coord_min) > fabs(coord_max):
        coord_max = -coord_min
    elif fabs(coord_max) > fabs(coord_min):
        coord_min = -coord_max

    # Apply padding to the min/max coordinates
    coord_min *= 1 + padding
    coord_max *= 1 + padding

    cdef int n_boxes_1d = <int>fmax(min_num_intervals, (coord_max - coord_min) / ints_in_interval)
    cdef int n_total_boxes = n_boxes_1d ** 2
    cdef double box_width = (coord_max - coord_min) / n_boxes_1d

    # Compute the box bounds
    cdef:
        double[::1] box_x_lower_bounds = np.empty(n_total_boxes, dtype=float)
        double[::1] box_x_upper_bounds = np.empty(n_total_boxes, dtype=float)
        double[::1] box_y_lower_bounds = np.empty(n_total_boxes, dtype=float)
        double[::1] box_y_upper_bounds = np.empty(n_total_boxes, dtype=float)

    for i in range(n_boxes_1d):
        for j in range(n_boxes_1d):
            box_x_lower_bounds[i * n_boxes_1d + j] = j * box_width + coord_min
            box_x_upper_bounds[i * n_boxes_1d + j] = (j + 1) * box_width + coord_min

            box_y_lower_bounds[i * n_boxes_1d + j] = i * box_width + coord_min
            box_y_upper_bounds[i * n_boxes_1d + j] = (i + 1) * box_width + coord_min

    # Determine which box each reference point belongs to
    cdef int *reference_point_box_idx = <int *>PyMem_Malloc(n_reference_samples * sizeof(int))
    cdef int box_x_idx, box_y_idx
    for i in range(n_reference_samples):
        box_x_idx = <int>((reference_embedding[i, 0] - coord_min) / box_width)
        box_y_idx = <int>((reference_embedding[i, 1] - coord_min) / box_width)
        # The right most point maps directly into `n_boxes`, while it should
        # belong to the last box
        if box_x_idx >= n_boxes_1d:
            box_x_idx = n_boxes_1d - 1
        if box_y_idx >= n_boxes_1d:
            box_y_idx = n_boxes_1d - 1

        reference_point_box_idx[i] = box_y_idx * n_boxes_1d + box_x_idx

    # Prepare the interpolants for a single interval, so we can use their
    # relative positions later on
    cdef double[::1] y_tilde = np.empty(n_interpolation_points, dtype=float)
    cdef double h = 1. / n_interpolation_points
    y_tilde[0] = h / 2
    for i in range(1, n_interpolation_points):
        y_tilde[i] = y_tilde[i - 1] + h

    # Evaluate the the squared cauchy kernel at the interpolation nodes
    cdef double[:, ::1] sq_kernel_tilde = compute_kernel_tilde_2d(
         KERNEL_CAUCHY_SQUARED, n_interpolation_points * n_boxes_1d, coord_min, h * box_width, dof, num_threads,
    )
    # The non-square cauchy kernel is only used if dof != 1, so don't do unnecessary work
    cdef double[:, ::1] kernel_tilde
    if dof != 1:
        kernel_tilde = compute_kernel_tilde_2d(
            KERNEL_CAUCHY, n_interpolation_points * n_boxes_1d, coord_min, h * box_width, dof, num_threads,
        )

    # STEP 1: Compute the w coefficients
    # Set up q_j values
    cdef int n_terms = 4
    cdef double[:, ::1] q_j = np.empty((n_reference_samples, n_terms), dtype=float)
    if dof != 1:
        for i in range(n_reference_samples):
            q_j[i, 0] = 1
            q_j[i, 1] = reference_embedding[i, 0]
            q_j[i, 2] = reference_embedding[i, 1]
            q_j[i, 3] = 1
    else:
        for i in range(n_reference_samples):
            q_j[i, 0] = 1
            q_j[i, 1] = reference_embedding[i, 0]
            q_j[i, 2] = reference_embedding[i, 1]
            q_j[i, 3] = reference_embedding[i, 0] ** 2 + reference_embedding[i, 1] ** 2

    # Compute the relative position of each reference point in its box
    cdef:
        double[::1] reference_x_in_box = np.empty(n_reference_samples, dtype=float)
        double[::1] reference_y_in_box = np.empty(n_reference_samples, dtype=float)
        double y_min, x_min

    for i in range(n_reference_samples):
        box_idx = reference_point_box_idx[i]
        x_min = box_x_lower_bounds[box_idx]
        y_min = box_y_lower_bounds[box_idx]
        reference_x_in_box[i] = (reference_embedding[i, 0] - x_min) / box_width
        reference_y_in_box[i] = (reference_embedding[i, 1] - y_min) / box_width

    # Interpolate kernel using Lagrange polynomials
    cdef double[:, ::1] reference_x_interpolated_values = interpolate(
        reference_x_in_box, y_tilde, num_threads
    )
    cdef double[:, ::1] reference_y_interpolated_values = interpolate(
        reference_y_in_box, y_tilde, num_threads
    )

    # Actually compute w_{ij}s
    cdef:
        int total_interpolation_points = n_total_boxes * n_interpolation_points ** 2
        double[:, ::1] w_coefficients = np.zeros((total_interpolation_points, n_terms), dtype=float)

    cdef _WithNormTerm with_norm_term = _WithNormTerm(unused=0)
    _scatter_2d(
        with_norm_term, w_coefficients, reference_x_interpolated_values,
        reference_y_interpolated_values, q_j, reference_point_box_idx,
        n_reference_samples, n_boxes_1d, n_interpolation_points,
        num_threads,
    )

    # STEP 2: Compute the kernel values evaluated at the interpolation nodes
    cdef double[:, ::1] y_tilde_values = np.empty((total_interpolation_points, n_terms))
    if dof != 1:
        matrix_multiply_fft_2d(sq_kernel_tilde, w_coefficients[:, :3], y_tilde_values[:, :3], num_threads)
        matrix_multiply_fft_2d(kernel_tilde, w_coefficients[:, 3:], y_tilde_values[:, 3:], num_threads)
    else:
        matrix_multiply_fft_2d(sq_kernel_tilde, w_coefficients, y_tilde_values, num_threads)

    return (
        np.asarray(y_tilde_values),
        np.asarray(box_x_lower_bounds),
        np.asarray(box_y_lower_bounds),
    )


cpdef double estimate_negative_gradient_fft_2d_with_grid(
    double[:, ::1] embedding,
    double[:, ::1] gradient,
    double[:, ::1] y_tilde_values,
    double[::1] box_x_lower_bounds,
    double[::1] box_y_lower_bounds,
    Py_ssize_t n_interpolation_points,
    double dof,
    Py_ssize_t num_threads=1,
):
    cdef:
        Py_ssize_t i, j, d, box_idx
        Py_ssize_t n_samples = embedding.shape[0]
        Py_ssize_t n_terms = y_tilde_values.shape[1]
        Py_ssize_t n_boxes_1d = int(sqrt(box_x_lower_bounds.shape[0]))
        double coord_min = box_x_lower_bounds[0]
        double box_width = box_x_lower_bounds[1] - box_x_lower_bounds[0]
    if num_threads < 1:
        num_threads = 1
    if n_terms != N_TERMS_2D:
        raise ValueError(
            "Expected an interpolation grid with %d potentials, got %d"
            % (N_TERMS_2D, n_terms)
        )

    # Determine which box each point belongs to
    cdef int box_x_idx, box_y_idx
    cdef int *point_box_idx = <int *>PyMem_Malloc(n_samples * sizeof(int))
    for i in range(n_samples):
        box_x_idx = <int>((embedding[i, 0] - coord_min) / box_width)
        box_y_idx = <int>((embedding[i, 1] - coord_min) / box_width)
        # The right most point maps directly into `n_boxes`, while it should
        # belong to the last box
        if box_x_idx >= n_boxes_1d:
            box_x_idx = n_boxes_1d - 1
        if box_y_idx >= n_boxes_1d:
            box_y_idx = n_boxes_1d - 1

        point_box_idx[i] = box_y_idx * n_boxes_1d + box_x_idx

    # Prepare the interpolants for a single interval, so we can use their
    # relative positions later on
    cdef double[::1] y_tilde = np.empty(n_interpolation_points, dtype=float)
    cdef double h = 1. / n_interpolation_points
    y_tilde[0] = h / 2
    for i in range(1, n_interpolation_points):
        y_tilde[i] = y_tilde[i - 1] + h

    # STEP 3: Compute the potentials \tilde{\phi(y_i)}
    # Compute the relative position of each new embedding point in its box
    cdef:
        double[::1] x_in_box = np.empty(n_samples, dtype=float)
        double[::1] y_in_box = np.empty(n_samples, dtype=float)

    cdef double y_min, x_min
    for i in range(n_samples):
        box_idx = point_box_idx[i]
        x_min = box_x_lower_bounds[box_idx]
        y_min = box_y_lower_bounds[box_idx]
        x_in_box[i] = (embedding[i, 0] - x_min) / box_width
        y_in_box[i] = (embedding[i, 1] - y_min) / box_width

    # Interpolate kernel using Lagrange polynomials
    cdef double[:, ::1] x_interpolated_values = interpolate(x_in_box, y_tilde, num_threads)
    cdef double[:, ::1] y_interpolated_values = interpolate(y_in_box, y_tilde, num_threads)

    # Actually compute \tilde{\phi(y_i)}
    cdef double[:, ::1] phi = np.zeros((n_samples, n_terms), dtype=float)
    cdef _WithNormTerm with_norm_term = _WithNormTerm(unused=0)
    # Never read, but the gather takes it either way
    cdef double[:, ::1] dof_y_tilde_values = np.empty((1, 1), dtype=float)
    _gather_2d(
        with_norm_term, phi, x_interpolated_values, y_interpolated_values,
        y_tilde_values, dof_y_tilde_values, point_box_idx, n_samples, n_boxes_1d,
        n_interpolation_points, False, num_threads,
    )

    PyMem_Free(point_box_idx)

    # Compute the normalization term Z or sum of q_{ij}s
    cdef double[::1] sum_Qi = np.empty(n_samples, dtype=float)
    cdef double y1, y2
    if dof != 1:
        for i in range(n_samples):
            sum_Qi[i] = phi[i, 3]
    else:
        for i in range(n_samples):
            y1 = embedding[i, 0]
            y2 = embedding[i, 1]

            sum_Qi[i] = (1 + y1 ** 2 + y2 ** 2) * phi[i, 0] - \
                        2 * (y1 * phi[i, 1] + y2 * phi[i, 2]) + \
                        phi[i, 3]

    cdef sum_Q = 0
    for i in range(n_samples):
        sum_Q += sum_Qi[i]

    # The phis used here are not affected if dof != 1
    for i in range(n_samples):
        gradient[i, 0] -= (embedding[i, 0] * phi[i, 0] - phi[i, 1]) / (sum_Qi[i] + EPSILON)
        gradient[i, 1] -= (embedding[i, 1] * phi[i, 0] - phi[i, 2]) / (sum_Qi[i] + EPSILON)

    return sum_Q
