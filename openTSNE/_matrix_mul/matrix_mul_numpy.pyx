# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: initializedcheck=False
# cython: warn.undeclared=True
# cython: language_level=3
cimport numpy as cnp
cnp.import_array()
from cython.parallel cimport prange
import threading

import numpy as np
import scipy.fft
cimport openTSNE._matrix_mul.matrix_mul


# The transforms dominate the interpolation-based gradient once the embedding
# has spread out -- at 45k points a converged embedding needs a 1134 x 1134
# grid, and the nine transforms per call are essentially the whole cost. scipy
# exposes pocketfft's own thread pool through `workers`, which parallelizes
# them. The work between the transforms -- zero-padding the input, the spectrum
# product and the copies -- runs in OpenMP loops: done in NumPy it is
# single-threaded, and on 8 threads it took about 40% of the product's time.
# The first single-threaded pass over an array the transform threads have just
# written is several times slower than later passes over it, so the spectrum
# product alone grew from 0.9 to 6 ms per call at a 900 x 900 grid when
# scipy ran it with 8 workers.
#
# The buffers are large (tens of megabytes at that grid size) and the grid size
# changes only when the embedding's extent crosses a box boundary, so they are
# kept between calls. Only the last size is retained; holding on to more would
# waste more memory than the allocations cost. Each thread keeps its own: the
# transforms release the GIL, so embeddings optimized concurrently in different
# threads must not share them.
cdef object _local = threading.local()


cdef tuple _get_buffers_2d(Py_ssize_t n):
    """Zeroed buffers for an ``n x n`` circulant grid, reused across calls in
    this thread: the zero-padded top half of the coefficients' rows,
    ``(n // 2, n)``, and the coefficients' spectrum, ``(n, n // 2 + 1)``."""
    cdef tuple buffers = getattr(_local, "buffers_2d", None)
    if buffers is None or buffers[0] != n:
        # Free the previous size's buffers before allocating the new ones
        _local.buffers_2d = None
        buffers = _local.buffers_2d = (
            n,
            np.zeros((n // 2, n), dtype=float),
            np.zeros((n, n // 2 + 1), dtype=complex),
        )
    return buffers


cdef void matrix_multiply_fft_1d(
    double[::1] kernel_tilde,
    double[:, ::1] w_coefficients,
    double[:, ::1] out,
    Py_ssize_t num_threads=1,
):
    """Multiply the the kernel vectr K tilde with the w coefficients.

    Parameters
    ----------
    kernel_tilde : memoryview
        The generating vector of the 2d Toeplitz matrix i.e. the kernel
        evaluated all all interpolation points from the left most
        interpolation point, embedded in a circulant matrix (doubled in size
        from (n_interp, n_interp) to (2 * n_interp, 2 * n_interp) and
        symmetrized. See how to embed Toeplitz into circulant matrices.
    w_coefficients : memoryview
        The coefficients calculated in Step 1 of the paper, a
        (n_total_interp, n_terms) matrix. The coefficients are embedded into a
        larger matrix in this function, so no prior embedding is needed.
    out : memoryview
        Output matrix. Must be same size as ``w_coefficients``.
    num_threads : Py_ssize_t
        Threads to hand to the FFT backend.

    """
    cdef:
        Py_ssize_t n_interpolation_points_1d = w_coefficients.shape[0]
        Py_ssize_t n_terms = w_coefficients.shape[1]
        Py_ssize_t n_fft_coeffs = kernel_tilde.shape[0]
        Py_ssize_t d

    if num_threads < 1:
        num_threads = 1

    w = np.asarray(w_coefficients)
    o = np.asarray(out)

    fft_kernel_tilde = scipy.fft.rfft(
        np.asarray(kernel_tilde), workers=num_threads
    )

    for d in range(n_terms):
        # The coefficients occupy the leading half of the circulant embedding;
        # asking for a longer transform zero-pads the rest, so no padded input
        # buffer is needed
        fft_w_coeffs = scipy.fft.rfft(
            w[:, d], n=n_fft_coeffs, workers=num_threads
        )
        fft_w_coeffs *= fft_kernel_tilde
        fft_out_buffer = scipy.fft.irfft(
            fft_w_coeffs, n=n_fft_coeffs, workers=num_threads
        )

        o[:, d] = fft_out_buffer[n_interpolation_points_1d:]


cdef void matrix_multiply_fft_2d(
    double[:, ::1] kernel_tilde,
    double[:, ::1] w_coefficients,
    double[:, ::1] out,
    Py_ssize_t num_threads=1,
):
    """Multiply the the kernel matrix K tilde with the w coefficients.

    Parameters
    ----------
    kernel_tilde : memoryview
        The generating matrix of the 3d Toeplitz tensor i.e. the kernel
        evaluated all all interpolation points from the top left most
        interpolation point, embedded in a circulant matrix (doubled in size
        from (n_interp, n_interp) to (2 * n_interp, 2 * n_interp) and
        symmetrized. See how to embed Toeplitz into circulant matrices.
    w_coefficients : memoryview
        The coefficients calculated in Step 1 of the paper, a
        (n_total_interp, n_terms) matrix. The coefficients are embedded into a
        larger matrix in this function, so no prior embedding is needed.
    out : memoryview
        Output matrix. Must be same size as ``w_coefficients``.
    num_threads : Py_ssize_t
        Threads to hand to the FFT backend.

    """
    cdef:
        Py_ssize_t n_terms = w_coefficients.shape[1]
        Py_ssize_t n_fft_coeffs = kernel_tilde.shape[0]
        Py_ssize_t half = n_fft_coeffs // 2
        Py_ssize_t n_cols = n_fft_coeffs // 2 + 1
        Py_ssize_t d, i, j
        double[:, ::1] rows_in
        double complex[:, ::1] spectrum, rows_spec, product, fft_kernel
        double[:, ::1] rows_out
        object rows_in_arr, spectrum_arr, columns

    if num_threads < 1:
        num_threads = 1

    rows_in_arr, spectrum_arr = _get_buffers_2d(n_fft_coeffs)[1:]
    rows_in = rows_in_arr
    spectrum = spectrum_arr

    fft_kernel = scipy.fft.rfft2(np.asarray(kernel_tilde), workers=num_threads)

    # A two-dimensional transform is a pass along the rows followed by a pass
    # along the columns, and taking the two passes separately lets both of them
    # skip work that a single `rfft2`/`irfft2` cannot know about:
    #
    #   - the coefficients occupy only the top left quadrant of the circulant
    #     embedding, so the forward row pass has half its rows zero;
    #   - only the bottom right quadrant of the result is ever read, so the
    #     inverse row pass is needed for half the rows.
    #
    # Together that removes about a quarter of the transform work. The padded
    # rows and the column spectrum are kept between calls; only their left and
    # top halves are ever written, so the rest stays zero. Padding the rows here,
    # rather than asking `rfft` for a longer transform, keeps scipy from making a
    # single-threaded padded copy.
    for d in range(n_terms):
        for i in prange(half, nogil=True, num_threads=num_threads):
            for j in range(half):
                rows_in[i, j] = w_coefficients[i * half + j, d]

        rows_spec = scipy.fft.rfft(rows_in_arr, axis=1, workers=num_threads)
        for i in prange(half, nogil=True, num_threads=num_threads):
            for j in range(n_cols):
                spectrum[i, j] = rows_spec[i, j]

        product = scipy.fft.fft(spectrum_arr, axis=0, workers=num_threads)
        for i in prange(n_fft_coeffs, nogil=True, num_threads=num_threads):
            for j in range(n_cols):
                product[i, j] = product[i, j] * fft_kernel[i, j]

        columns = scipy.fft.ifft(
            np.asarray(product), axis=0, overwrite_x=True, workers=num_threads
        )
        rows_out = scipy.fft.irfft(
            columns[half:], n=n_fft_coeffs, axis=1, workers=num_threads
        )
        for i in prange(half, nogil=True, num_threads=num_threads):
            for j in range(half):
                out[i * half + j, d] = rows_out[i, half + j]
