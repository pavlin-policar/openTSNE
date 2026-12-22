# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""H2 repulsion after Xing (arXiv:2612.14547), adapted from tsne-h2pack.

For degrees of freedom a, K_ij = (1 + ||y_i - y_j||² / a)^(-a-1). A single H2
product of K without its diagonal gives s = K 1 and V = K Y, and with them the
repulsion on point i before normalization, g_i = y_i s_i - V_i = sum_j K_ij (y_i - y_j).
The identity q_ij = (1 + r_ij²/a) K_ij gives the normalization from the same product:
Z = sum_ij q_ij = sum_i s_i + (2/a) sum_i y_i . g_i.

Both g_i and Z are differences of terms that grow with the distance of the points
from the origin, so the product runs on coordinates centered on their mean, which
changes neither. What the differences still lose to rounding is estimated from the
size of their terms; an evaluation that loses more than the tolerance raises.

Where the degrees of freedom are learned, their gradient has the repulsive term
(1/Z) sum_ij M_ij with M_ij = q_ij (log(1 + x_ij) - x_ij / (1 + x_ij)), x = r²/a. M is
a second kernel on the same points, of which only the sum of all entries is needed,
and M_ij = K_ij ((1 + x_ij) log(1 + x_ij) - x_ij). So the product that applies K adds
up M as it goes: every block of K that it evaluates gives the same block of M for the
logarithm that K's power takes anyway. In the near field that is exact; in the far
field M is taken in the bases that compress K.

The far field of an H2 matrix is compressed against proxy points, which H2Pack
selects for one kernel and takes seconds over. They are generated for dof 1 and used
at every dof: the errors are those of proxy points generated for the dof at hand.
"""
import atexit
import os
import tempfile
import threading
import warnings
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np

from libc.float cimport DBL_EPSILON
from libc.stdlib cimport malloc, free
from libc.math cimport log, log1p, exp, log2, ceil, pow, fabs, sqrt, isfinite
from libc.stdio cimport FILE, fopen, fclose, fscanf
from cython.parallel cimport prange
cimport openmp


# H2Pack's proxy generator uses process-global scratch and random state.
_native_lock = threading.Lock()

cdef extern from *:
    """
    #include <omp.h>
    /* The size of the team that a parallel region asking for `requested` threads gets. */
    static int granted_threads(int requested) {
        int granted = 1;
        #pragma omp parallel num_threads(requested)
        {
            #pragma omp single
            granted = omp_get_num_threads();
        }
        return granted;
    }

    /* Kernel rows. A power, a logarithm or an exponential per matrix entry is what the
       kernels cost once dof is not 1, and one call of the math library per entry is
       several times slower than a vector routine. */
    #include <math.h>
    #ifdef __APPLE__
    /* Accelerate's vForce takes whole arrays. H2Pack's own kernel reaches pow() one
       entry at a time on NEON, so on Apple platforms these rows also stand in for it. */
    #include <Accelerate/Accelerate.h>
    #define H2_OWN_POWER_ROWS 1
    #else
    /* Elsewhere these rows call the math library once per entry: the compiler turns a
       loop over log, exp or pow into vector calls only under -ffast-math. H2Pack's
       kernel has a vector pow() where the build enables AVX, so it keeps K. Measured on
       x86-64 without AVX: K takes the same time either way. */
    #define H2_OWN_POWER_ROWS 0
    #endif
    #define H2_CHUNK 256

    /* x[j] = c |p - q_j|² for the point p = i of coord0 and the n points q_j from j0
       on of coord1; coordinates are dimension-major */
    static inline void h2_scaled_r2(const double *coord0, int ld0, int i, const double *coord1,
                                    int ld1, int j0, int n, int dim, double c, double *x) {
        const double px = coord0[i], py = coord0[ld0 + i];
        const double *x1 = coord1 + j0, *y1 = coord1 + ld1 + j0;
        if (dim == 2) {
            #pragma omp simd
            for (int j = 0; j < n; j++) {
                const double dx = px - x1[j], dy = py - y1[j];
                x[j] = c * (dx * dx + dy * dy);
            }
        } else {
            const double pz = coord0[2 * ld0 + i];
            const double *z1 = coord1 + 2 * ld1 + j0;
            #pragma omp simd
            for (int j = 0; j < n; j++) {
                const double dx = px - x1[j], dy = py - y1[j], dz = pz - z1[j];
                x[j] = c * (dx * dx + dy * dy + dz * dz);
            }
        }
    }

    /* out[j] = (1 + x[j])^a for x >= 0, n <= H2_CHUNK */
    static inline void h2_power_row(const double *x, int n, double a, double *out) {
    #ifdef __APPLE__
        double t[H2_CHUNK];
        vvlog1p(t, x, &n);
        for (int j = 0; j < n; j++) t[j] *= a;
        vvexp(out, t, &n);
    #else
        #pragma omp simd
        for (int j = 0; j < n; j++) out[j] = pow(1.0 + x[j], a);
    #endif
    }

    /* The n0 x n1 block of (1 + c r²)^a into mat */
    static void h2_kernel_rows(const double *coord0, int ld0, int n0, const double *coord1, int ld1,
                               int n1, int dim, double c, double a, double *mat, int ldm) {
        double x[H2_CHUNK];
        for (int i = 0; i < n0; i++) {
            double *row = mat + (size_t) i * ldm;
            for (int j0 = 0; j0 < n1; j0 += H2_CHUNK) {
                const int n = n1 - j0 < H2_CHUNK ? n1 - j0 : H2_CHUNK;
                h2_scaled_r2(coord0, ld0, i, coord1, ld1, j0, n, dim, c, x);
                h2_power_row(x, n, a, row + j0);
            }
        }
    }

    /* The n0 x n1 block of K = (1 + x)^a, x = c r², into mat; returns w0^T M w1 for the
       block of M on the same points. M = q g with q = (1 + x) K and
       g = log(1 + x) - x / (1 + x), so M = K ((1 + x) log(1 + x) - x): next to K, taken
       as exp(a log(1 + x)), it costs nothing but that product. Below x = 1e-3 the
       factor is the series of `_mval`: the difference of its two terms leaves x²/2. */
    static double h2_kernel_rows_with_dof(const double *coord0, int ld0, int n0, const double *coord1,
                                          int ld1, int n1, int dim, int unit, double c, double a,
                                          double *mat, int ldm, const double *w0, const double *w1) {
        double x[H2_CHUNK], t[H2_CHUNK], total = 0;
        for (int i = 0; i < n0; i++) {
            double *row = mat + (size_t) i * ldm;
            double sum = 0;
            for (int j0 = 0; j0 < n1; j0 += H2_CHUNK) {
                const int n = n1 - j0 < H2_CHUNK ? n1 - j0 : H2_CHUNK;
                double *k = row + j0;
                const double *w = w1 + j0;
                h2_scaled_r2(coord0, ld0, i, coord1, ld1, j0, n, dim, c, x);
    #ifdef __APPLE__
                vvlog1p(t, x, &n);
    #else
                /* log, not log1p: glibc's log is several times faster, and where its
                   argument 1 + x has lost the digits of a small x, K needs no more than
                   the absolute error and M takes its series */
                for (int j = 0; j < n; j++) t[j] = log(1.0 + x[j]);
    #endif
                if (unit) {
                    #pragma omp simd
                    for (int j = 0; j < n; j++) {
                        const double b = 1.0 + x[j];
                        k[j] = 1.0 / (b * b);
                    }
                } else {
    #ifdef __APPLE__
                    for (int j = 0; j < n; j++) k[j] = a * t[j];
                    vvexp(k, k, &n);
    #else
                    for (int j = 0; j < n; j++) k[j] = exp(a * t[j]);
    #endif
                }
                #pragma omp simd reduction(+:sum)
                for (int j = 0; j < n; j++) {
                    const double v = x[j];
                    const double series = (1.0 + v) * v * v * (0.5 - v * (2.0 / 3.0 - v * (0.75 - v * 0.8)));
                    sum += w[j] * k[j] * (v < 1e-3 ? series : (1.0 + v) * t[j] - v);
                }
            }
            total += w0[i] * sum;
        }
        return total;
    }
    """
    int granted_threads(int requested) nogil
    int H2_OWN_POWER_ROWS
    void h2_kernel_rows(const double *coord0, int ld0, int n0, const double *coord1, int ld1,
                        int n1, int dim, double c, double a, double *mat, int ldm) nogil
    double h2_kernel_rows_with_dof(const double *coord0, int ld0, int n0, const double *coord1,
                                   int ld1, int n1, int dim, bint unit, double c, double a,
                                   double *mat, int ldm, const double *w0, const double *w1) nogil

# Box widths covered by the proxy-point file, and the number of proxy-point sets an
# evaluator keeps in memory, as in the reference
cdef double CACHE_MIN_WIDTH = 1e-4
cdef double CACHE_MAX_WIDTH = 1e3
cdef enum:
    PP_CACHE_SLOTS = 8
# Below this many points, the sums are direct
cdef int MIN_H2_POINTS = 2000
# Fixed blocks for the sums over points, so that they do not depend on the number
# of threads
cdef enum:
    SUM_BLK = 4096
    SUM_NBLK = 256
    N_SUMS = 5
# The largest leaf whose dense block a thread may hold (32 MiB)
cdef int MAX_LEAF_POINTS = 2048
# Rounding error of the differences behind g_i and Z, relative to the size of their
# terms. Measured: 1 to 3 units of double precision (2.2e-16)
cdef double ROUNDING = 8 * 2.220446049250313e-16
# The degrees of freedom whose proxy points every dof uses. Measured at tolerances 1e-3
# and 1e-4 for dof 0.1 to 30: they leave the errors of the force, of Z and of the sum of
# M where proxy points generated for that dof have them, and take a third of the time to
# generate, since the kernel at dof 1 needs no power
cdef double PROXY_DOF = 1
cdef enum:
    FAILED_NATIVE = -1
    FAILED_EXTENT = -2
    FAILED_PROXIES = -3
_FAILURES = {
    FAILED_NATIVE: "H2Pack could not build or apply the H2 matrix; it most likely ran out of memory.",
    FAILED_EXTENT: "H2 requires an embedding of finite extent.",
    FAILED_PROXIES: "H2Pack could not generate or read the proxy points of the H2 matrix.",
}


ctypedef struct KernelParams:
    int pt_dim
    int unit         # dof == 1, where a divide stands in for pow()
    double dof
    double quad[2]   # {c, a} of H2Pack's quadratic kernel (1 + c r^2)^a, which is K


ctypedef struct PPEntry:
    double box_size
    int max_level
    int n_seen
    H2P_dense_mat_p *pp


cdef inline double _kval(const KernelParams *p, double r2) noexcept nogil:
    cdef double d = 1.0 + p.quad[0] * r2
    if p.unit:
        return 1.0 / (d * d)
    return pow(d, p.quad[1])


cdef inline double _mval(const KernelParams *p, double r2) noexcept nogil:
    """M = q g at squared distance r2: q = (1 + x)^-dof and g = log(1 + x) - x / (1 + x)
    with x = r2 / dof, as `dof_grad_g` of `_tsne.pyx` has it. M(0) = 0."""
    cdef double x = r2 * p.quad[0]
    cdef double t = log1p(x), g
    if x < 1e-3:
        # g is the difference of two terms of size x that leaves x²/2
        g = x * x * (0.5 - x * (2.0 / 3.0 - x * (0.75 - x * 0.8)))
    else:
        g = t - x / (1.0 + x)
    if p.unit:
        return g / (1.0 + x)
    return exp(-p.dof * t) * g


cdef void _kernel_eval(
    const double *coord0, const int ld0, const int n0,
    const double *coord1, const int ld1, const int n1,
    const void *krnl_param, double *mat, const int ldm,
) noexcept nogil:
    """K(coord0, coord1) into mat (n0 x n1); coordinates are dimension-major."""
    cdef const KernelParams *p = <const KernelParams *> krnl_param
    cdef const double *x0 = coord0
    cdef const double *y0 = coord0 + ld0
    cdef const double *x1 = coord1
    cdef const double *y1 = coord1 + ld1
    cdef const double *z0 = coord0 + 2 * ld0
    cdef const double *z1 = coord1 + 2 * ld1
    cdef double *row
    cdef double x0_i, y0_i, z0_i, dx, dy, dz, d
    cdef int i, j
    if H2_OWN_POWER_ROWS and not p.unit:
        h2_kernel_rows(coord0, ld0, n0, coord1, ld1, n1, p.pt_dim, p.quad[0], p.quad[1], mat, ldm)
    elif p.unit:
        # (1 + r^2)^-2 by one divide: H2Pack's quadratic kernel goes through pow(),
        # which on NEON without SLEEF is a scalar log/exp per entry
        for i in range(n0):
            row = mat + <size_t> i * ldm
            x0_i = x0[i]
            y0_i = y0[i]
            if p.pt_dim == 2:
                for j in range(n1):
                    dx = x0_i - x1[j]
                    dy = y0_i - y1[j]
                    d = 1.0 + dx * dx + dy * dy
                    row[j] = 1.0 / (d * d)
            else:
                z0_i = z0[i]
                for j in range(n1):
                    dx = x0_i - x1[j]
                    dy = y0_i - y1[j]
                    dz = z0_i - z1[j]
                    d = 1.0 + dx * dx + dy * dy + dz * dz
                    row[j] = 1.0 / (d * d)
    elif p.pt_dim == 2:
        Quadratic_2D_eval_intrin_t(coord0, ld0, n0, coord1, ld1, n1, <const void *> p.quad, mat, ldm)
    else:
        Quadratic_3D_eval_intrin_t(coord0, ld0, n0, coord1, ld1, n1, <const void *> p.quad, mat, ldm)


cdef double _kernel_eval_with_dof(
    const double *coord0, const int ld0, const int n0,
    const double *coord1, const int ld1, const int n1,
    const void *krnl_param, double *mat, const int ldm,
    const double *w0, const double *w1,
) noexcept nogil:
    """K(coord0, coord1) into mat as `_kernel_eval` has it, and w0^T M w1 for M on the same
    points."""
    cdef const KernelParams *p = <const KernelParams *> krnl_param
    return h2_kernel_rows_with_dof(coord0, ld0, n0, coord1, ld1, n1, p.pt_dim, p.unit,
                                   p.quad[0], p.quad[1], mat, ldm, w0, w1)


cdef void _kernel_bimv(
    const double *coord0, const int ld0, const int n0,
    const double *coord1, const int ld1, const int n1,
    const void *krnl_param, const double *x_in_0, const double *x_in_1,
    double *x_out_0, double *x_out_1,
) noexcept nogil:
    """H2P_build asks for one. Nothing calls it: only H2P_matvec would, and the fused
    product stands in for that."""
    cdef const KernelParams *p = <const KernelParams *> krnl_param
    if p.pt_dim == 2:
        Quadratic_2D_krnl_bimv_intrin_t(coord0, ld0, n0, coord1, ld1, n1, <const void *> p.quad,
                                        x_in_0, x_in_1, x_out_0, x_out_1)
    else:
        Quadratic_3D_krnl_bimv_intrin_t(coord0, ld0, n0, coord1, ld1, n1, <const void *> p.quad,
                                        x_in_0, x_in_1, x_out_0, x_out_1)


cdef inline void _direct_row(const KernelParams *p, const double *points, int d, int n, int i,
                             double *s, double *g, double *kr2, double *m) noexcept nogil:
    """s_i = sum_{j != i} K_ij, g_i = sum_{j != i} K_ij (y_i - y_j) and
    kr2_i = sum_{j != i} K_ij r_ij², term by term: nothing cancels. With m, also
    m_i = sum_{j != i} M_ij. Unlike the rest of this module, `points` holds one point
    after the other."""
    cdef int j
    cdef const double *y_i = points + <size_t> i * d
    cdef const double *y_j
    cdef double r2, w, dx, dy, dz = 0, acc_s = 0, acc_r = 0, acc_g0 = 0, acc_g1 = 0, acc_g2 = 0
    cdef double acc_m = 0
    for j in range(n):
        if j == i:
            continue
        y_j = points + <size_t> j * d
        dx = y_i[0] - y_j[0]
        dy = y_i[1] - y_j[1]
        r2 = dx * dx + dy * dy
        if d == 3:
            dz = y_i[2] - y_j[2]
            r2 = r2 + dz * dz
        w = _kval(p, r2)
        acc_s = acc_s + w
        acc_r = acc_r + w * r2
        acc_g0 = acc_g0 + w * dx
        acc_g1 = acc_g1 + w * dy
        acc_g2 = acc_g2 + w * dz
        if m != NULL:
            acc_m = acc_m + _mval(p, r2)
    if m != NULL:
        m[i] = acc_m
    s[i] = acc_s
    kr2[i] = acc_r
    g[i] = acc_g0
    g[<size_t> n + i] = acc_g1
    if d == 3:
        g[<size_t> 2 * n + i] = acc_g2


cdef inline void _sum_block(const double *Y, const double *s, double *g, const double *kr2,
                            int d, int n, int i_s, int i_e, bint direct, double *out) noexcept nogil:
    """The sums of `_sums` over the points [i_s, i_e)."""
    cdef int i, k
    cdef double a_s = 0, a_kr2 = 0, a_g2 = 0, c_z = 0, c_g = 0, norm2, ydotg, g2, y, gk
    for i in range(i_s, i_e):
        norm2 = 0
        ydotg = 0
        g2 = 0
        for k in range(d):
            y = Y[<size_t> k * n + i]
            gk = g[<size_t> k * n + i]
            if not direct:
                gk = y * s[i] - gk
                g[<size_t> k * n + i] = gk
            norm2 = norm2 + y * y
            ydotg = ydotg + y * gk
            g2 = g2 + gk * gk
        a_s = a_s + s[i]
        a_g2 = a_g2 + g2
        if direct:
            a_kr2 = a_kr2 + kr2[i]
        else:
            a_kr2 = a_kr2 + 2 * ydotg
            c_z = c_z + 2 * norm2 * s[i]
            c_g = c_g + norm2 * s[i] * s[i]
    out[0] = a_s
    out[1] = a_kr2
    out[2] = a_g2
    out[3] = c_z
    out[4] = c_g


cdef void _sums(const double *Y, const double *s, double *g, const double *kr2, int d, int n,
                int n_thread, bint direct, double *sums) noexcept nogil:
    """Sums over the points, block-wise in a fixed order:

        sums[0] = sum_i s_i
        sums[1] = sum_i sum_{j != i} K_ij r_ij²
        sums[2] = sum_i |g_i|²

    After direct sums that is all. After an H2 product, g holds V = K Y on entry and
    g_i = y_i s_i - V_i on exit, sums[1] is 2 sum_i y_i . g_i, and the sizes of the terms
    of those two differences, which bound what they lose to rounding, are

        sums[3] = 2 sum_i |y_i|² s_i     for sums[1]
        sums[4] = sum_i |y_i|² s_i²      for sums[2]
    """
    cdef double blk[N_SUMS * SUM_NBLK]
    cdef int s0 = 0, n_s, n_blk, b, k, i_s, i_e
    for k in range(N_SUMS):
        sums[k] = 0
    while s0 < n:
        n_s = min(n - s0, SUM_BLK * SUM_NBLK)
        n_blk = (n_s + SUM_BLK - 1) // SUM_BLK
        for b in prange(n_blk, nogil=True, schedule="static", num_threads=n_thread):
            i_s = s0 + b * SUM_BLK
            i_e = min(i_s + SUM_BLK, s0 + n_s)
            _sum_block(Y, s, g, kr2, d, n, i_s, i_e, direct, &blk[N_SUMS * b])
        for b in range(n_blk):
            for k in range(N_SUMS):
                sums[k] = sums[k] + blk[N_SUMS * b + k]
        s0 = s0 + SUM_BLK * SUM_NBLK


cdef void _pp_free(H2P_dense_mat_p *pp, int max_level) noexcept nogil:
    cdef int i
    if pp == NULL:
        return
    for i in range(max_level + 1):
        H2P_dense_mat_destroy(&pp[i])
    free(pp)


@lru_cache(maxsize=8)
def _initial_proxies(n_dim, dof, tolerance):
    # Cache only immutable bytes. H2Pack rewrites its input on every cache miss.
    cdef _Kernel kernel = _Kernel(n_dim, dof, tolerance)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "proxy"
        kernel._generate_proxy_file(os.fsencode(path), tolerance)
        return path.read_bytes()


cdef class _Kernel:
    """The kernel K: its parameters, the file of proxy points that its H2 matrices are
    compressed against, and the in-memory index of that file."""
    cdef KernelParams kp
    cdef double tolerance, proxy_dof
    cdef int n_dim, _next_evict
    cdef object _directory
    cdef bytes _pp_path
    cdef const char *_pp_c
    cdef PPEntry _pp_cache[PP_CACHE_SLOTS]

    def __cinit__(self, int n_dim, double dof, double tolerance):
        if n_dim not in (2, 3):
            raise ValueError("H2 requires a 2-D or 3-D embedding.")
        if not isfinite(dof) or dof <= 0:
            raise ValueError("H2 requires finite, positive degrees of freedom.")
        if not 0 < tolerance < 1:
            raise ValueError("H2 tolerance must be between 0 and 1.")
        self.n_dim = n_dim
        self.tolerance = tolerance
        self.kp.pt_dim = n_dim
        self.set_dof(dof, PROXY_DOF)

    def __dealloc__(self):
        cdef int i
        for i in range(PP_CACHE_SLOTS):
            _pp_free(self._pp_cache[i].pp, self._pp_cache[i].max_level)

    def __del__(self):
        # Not left to the directory's own finalizer, which warns
        if self._directory is not None:
            self._directory.cleanup()

    cdef void set_dof(self, double dof, double proxy_dof) except *:
        """Evaluate the kernel at dof from now on, with the proxy points of proxy_dof."""
        cdef int i
        self.kp.unit = dof == 1
        self.kp.dof = dof
        self.kp.quad[0] = 1.0 / dof
        self.kp.quad[1] = -(dof + 1.0)
        if proxy_dof != self.proxy_dof:
            for i in range(PP_CACHE_SLOTS):
                _pp_free(self._pp_cache[i].pp, self._pp_cache[i].max_level)
                self._pp_cache[i].pp = NULL
            if self._directory is not None:
                self._directory.cleanup()
            self._directory = None
            self._pp_path = None
            self._pp_c = NULL
            self.proxy_dof = proxy_dof

    cdef void _prepare_proxies(self) except *:
        if self._pp_path is None:
            data = _initial_proxies(self.n_dim, self.proxy_dof, min(max(self.tolerance, 1e-6), 1e-2))
            self._directory = tempfile.TemporaryDirectory()
            path = Path(self._directory.name) / "proxy"
            path.write_bytes(data)
            self._pp_path = os.fsencode(path)
            self._pp_c = self._pp_path

    cdef _generate_proxy_file(self, bytes path, double proxy_tol):
        """Proxy points for box widths CACHE_MIN_WIDTH ... CACHE_MAX_WIDTH."""
        cdef H2Pack_p h2 = NULL
        cdef H2P_dense_mat_p *pp = NULL
        cdef double tol = proxy_tol
        cdef double min_L = CACHE_MIN_WIDTH / 2.0, max_L = CACHE_MAX_WIDTH / 2.0
        cdef int n_levels = <int> ceil(log2(max_L / min_L)) + 2
        cdef int d = self.n_dim, k
        cdef const char *fname = path
        with nogil:
            H2P_init(&h2, d, 1, QR_REL_NRM, &tol)
            if h2 != NULL:
                h2.print_timers = 0
                h2.print_dbginfo = 0
                h2.root_enbox = <double *> malloc(sizeof(double) * 2 * d)
                if h2.root_enbox == NULL:
                    H2P_destroy(&h2)
                    raise MemoryError()
                for k in range(d):
                    h2.root_enbox[k] = -max_L
                    h2.root_enbox[d + k] = 2.0 * max_L
                h2.max_level = n_levels - 1
                H2P_generate_proxy_point_ID_file(h2, &self.kp, _kernel_eval, fname, &pp)
                _pp_free(pp, n_levels - 1)
                H2P_destroy(&h2)
        if h2 != NULL or pp == NULL:
            raise RuntimeError("Could not generate the proxy points of the H2 matrix.")

    cdef double *_root_enbox(self, const double *Y, int n) noexcept nogil:
        """The root box: centered on the mean, its half-width the largest coordinate
        deviation, rounded up to the proxy-point file's smallest half-width times a
        power of two."""
        cdef int d = self.n_dim, j, i, pt_dim_, n_layer, n_pp
        cdef double *enbox = <double *> malloc(sizeof(double) * 2 * d)
        cdef double acc, center, radius = 0, tmp, reltol, min_L
        cdef FILE *inf
        if enbox == NULL:
            return NULL
        for j in range(d):
            acc = 0
            for i in range(n):
                acc = acc + Y[<size_t> j * n + i]
            enbox[j] = acc / n
        for j in range(d):
            center = enbox[j]
            for i in range(n):
                tmp = fabs(Y[<size_t> j * n + i] - center)
                if tmp > radius:
                    radius = tmp
        inf = fopen(self._pp_c, "r")
        if inf != NULL:
            if fscanf(inf, "%d %lf %d %lf %d", &pt_dim_, &reltol, &n_layer, &min_L, &n_pp) == 5 \
                    and pt_dim_ == d and isfinite(min_L) and min_L > 0 and radius > 0:
                radius = min_L * pow(2.0, ceil(log2(radius / min_L)))
            fclose(inf)
        for j in range(d):
            center = enbox[j]
            enbox[j] = center - radius
            enbox[d + j] = 2 * radius
        return enbox

    cdef H2P_dense_mat_p *_proxy_points(self, H2Pack_p h2) noexcept nogil:
        """Proxy points for this root box and depth: from memory once H2Pack has
        returned the same set twice (by then read back from the file, so that a set
        is the same whether or not it came from memory), else from H2Pack."""
        cdef double box_size = h2.root_enbox[h2.pt_dim]
        cdef int i
        cdef PPEntry *entry = NULL
        cdef PPEntry *e
        cdef H2P_dense_mat_p *pp = NULL
        for i in range(PP_CACHE_SLOTS):
            e = &self._pp_cache[i]
            if e.pp != NULL and e.box_size == box_size and e.max_level == h2.max_level:
                entry = e
        if entry != NULL and entry.n_seen >= 2:
            return entry.pp
        H2P_generate_proxy_point_ID_file(h2, &self.kp, _kernel_eval, self._pp_c, &pp)
        if pp == NULL:
            return NULL
        if entry == NULL:
            entry = &self._pp_cache[self._next_evict]
            self._next_evict = (self._next_evict + 1) % PP_CACHE_SLOTS
            entry.n_seen = 0
        _pp_free(entry.pp, entry.max_level)
        entry.pp = pp
        entry.box_size = box_size
        entry.max_level = h2.max_level
        entry.n_seen = entry.n_seen + 1
        return pp

    cdef int _build(self, const double *Y, int n, bint product, H2Pack_p *out) noexcept nogil:
        """The H2 matrix of K on Y, or NULL in out where the sums are to be direct: with
        `product`, also where a leaf is too large for the dense block of a matrix product.
        Returns 0, or a negative number on failure."""
        cdef H2Pack_p h2 = NULL
        cdef double tol = self.tolerance
        cdef int i, node
        cdef double width, min_width
        cdef int bimv_flop = Quadratic_2D_krnl_bimv_flop if self.n_dim == 2 else Quadratic_3D_krnl_bimv_flop
        cdef H2P_dense_mat_p *pp
        out[0] = NULL
        if n < MIN_H2_POINTS:
            return 0
        H2P_init(&h2, self.n_dim, 1, QR_REL_NRM, &tol)
        if h2 == NULL:
            return FAILED_NATIVE
        h2.print_timers = 0
        h2.print_dbginfo = 0
        h2.root_enbox = self._root_enbox(Y, n)
        if h2.root_enbox == NULL:
            H2P_destroy(&h2)
            return FAILED_NATIVE
        width = h2.root_enbox[self.n_dim]
        if not isfinite(width):
            H2P_destroy(&h2)
            return FAILED_EXTENT
        # H2Pack pads children by 2e-12, so widths converge to 4e-12.
        # Stop above that fixed point and bound depth for coincident points.
        min_width = max(8e-12, width / (1 << 30))
        if width <= min_width:
            H2P_destroy(&h2)
            return 0
        H2P_partition_points(h2, n, Y, 100, min_width)
        if h2.n_leaf_node <= 0:
            H2P_destroy(&h2)
            return FAILED_NATIVE
        if h2.max_level <= 2:
            H2P_destroy(&h2)
            return 0
        # A stopped leaf can exceed the normal 100-point limit. Bound the
        # dense scratch block per thread rather than allocating N².
        for i in range(h2.n_leaf_node if product else 0):
            node = h2.height_nodes[i]
            # pt_cluster holds the first and the last point of a node
            if h2.pt_cluster[2 * node + 1] - h2.pt_cluster[2 * node] + 1 > MAX_LEAF_POINTS:
                H2P_destroy(&h2)
                return 0
        pp = self._proxy_points(h2)
        if pp == NULL:
            H2P_destroy(&h2)
            return FAILED_PROXIES
        # Just-in-time B and D blocks: the matrix serves one product
        H2P_build(h2, pp, 1, &self.kp, _kernel_eval, _kernel_bimv, bimv_flop)
        if h2.n_UJ <= 0:
            H2P_destroy(&h2)
            return FAILED_NATIVE
        out[0] = h2
        return 0


cdef int _evaluate(_Kernel kernel, const double *Y, const double *points, int n, int threads,
                   double *s, double *g, double *kr2, double *m, const double *ones,
                   double *sums, double *sum_m, int *used_h2) noexcept nogil:
    """s_i = sum_{j != i} K_ij and g_i = sum_{j != i} K_ij (y_i - y_j), the sums of `_sums`
    and, where m is given, sum_m = sum_i sum_{j != i} M_ij (m is scratch, one entry per
    point). Y holds the centered coordinates one dimension after the other, `points` the
    embedding as given. Returns 0, or a negative number on failure."""
    cdef int d = kernel.n_dim, i, k, status
    cdef H2Pack_p h2 = NULL
    cdef void *scratch = NULL
    cdef const double *inputs[4]
    cdef double *outputs[4]
    cdef double total = 0
    cdef tsne_h2_second_fptr second = NULL
    status = kernel._build(Y, n, True, &h2)
    if status != 0:
        return status
    used_h2[0] = h2 != NULL
    if h2 == NULL:
        # On the embedding as given: differences of the original coordinates are
        # exact, those of centered ones are not
        for i in prange(n, schedule="static", num_threads=threads):
            _direct_row(&kernel.kp, points, d, n, i, s, g, kr2, m)
        if m != NULL:
            # Terms that are all positive, added in the order of the points
            for i in range(n):
                total = total + m[i]
    else:
        inputs[0] = ones
        outputs[0] = s
        for k in range(d):
            inputs[k + 1] = Y + <size_t> k * n
            outputs[k + 1] = g + <size_t> k * n
        # Without the diagonal: next to K_ii = 1, the rest of a row of a spread-out
        # embedding is below rounding. The sum of M is that of the first input, the ones
        if m != NULL:
            second = _kernel_eval_with_dof
        status = tsne_h2_matmul(h2, d + 1, inputs, outputs, 1, second, &total, &scratch)
        tsne_h2_matmul_free(&scratch)
        H2P_destroy(&h2)
        if status != 0:
            return FAILED_NATIVE
    if m != NULL:
        sum_m[0] = total
    _sums(Y, s, g, kr2, d, n, threads, not used_h2[0], sums)
    return 0


@contextmanager
def _h2_threads(int requested):
    # H2Pack divides work by the size of the team it requests. A missing
    # thread would silently leave its share undone.
    with _native_lock:
        previous = openmp.omp_get_max_threads()
        dynamic = openmp.omp_get_dynamic()
        try:
            openmp.omp_set_dynamic(0)
            threads = granted_threads(requested)
            openmp.omp_set_num_threads(threads)
            yield threads
        finally:
            openmp.omp_set_num_threads(previous)
            openmp.omp_set_dynamic(dynamic)


cdef class H2Repulsion:
    """The repulsion of t-SNE, and the repulsive term of the gradient of the degrees of
    freedom, from an H2 matrix, at any degrees of freedom. Evaluations take turns on the
    module's lock, each at the degrees of freedom it asks for."""
    cdef readonly double tolerance, dof, proxy_dof
    cdef int n_dim
    cdef _Kernel _kernel

    def __cinit__(self, int n_dim, double dof=1, double tolerance=1e-3):
        self.n_dim = n_dim
        self.tolerance = tolerance
        self.dof = dof
        self.proxy_dof = PROXY_DOF
        self._kernel = _Kernel(n_dim, dof, tolerance)

    def _set_dof(self, double dof, proxy_dof=None):
        """Evaluate at dof from now on. The proxy points stay those of PROXY_DOF, unless
        proxy_dof names other degrees of freedom to take them from (to measure what
        sharing them costs)."""
        if not isfinite(dof) or dof <= 0:
            raise ValueError("H2 requires finite, positive degrees of freedom.")
        if proxy_dof is None:
            proxy_dof = PROXY_DOF
        with _native_lock:
            self.dof = dof
            self.proxy_dof = proxy_dof
            self._kernel.set_dof(dof, proxy_dof)

    cdef tuple _run(self, const double[:, ::1] embedding, int n_jobs, bint dof_grad, dof):
        """The evaluation at dof, or at the current degrees of freedom where dof is None."""
        cdef int d = self.n_dim, threads, status, used_h2 = 0
        cdef double a
        if dof is not None and (not isfinite(dof) or dof <= 0):
            raise ValueError("H2 requires finite, positive degrees of freedom.")
        if embedding.shape[0] > 2147483647 // d:
            raise OverflowError("Embedding exceeds H2Pack's integer index range.")
        cdef int n = embedding.shape[0]
        if n < 2 or embedding.shape[1] != d or n_jobs < 1:
            raise ValueError("Invalid H2 embedding shape or thread count.")
        if not np.isfinite(embedding).all():
            raise ValueError("H2 requires finite coordinates.")
        # Centered: see the module docstring
        coordinates = np.asarray(embedding)
        cdef const double[:, ::1] y = np.ascontiguousarray((coordinates - coordinates.mean(axis=0)).T)
        cdef double[::1] s = np.empty(n)
        cdef double[:, ::1] g = np.empty((d, n))
        cdef double[::1] kr2 = np.empty(n)
        cdef double[::1] ones = np.ones(n)
        cdef double[::1] m = np.zeros(n if dof_grad else 1)
        cdef double[:, ::1] force = np.empty((n, d))
        cdef double sums[N_SUMS]
        cdef double z, inv_z, sum_m = 0
        cdef bint accurate
        cdef int i, k
        cdef _Kernel kernel = self._kernel
        with _h2_threads(n_jobs) as threads:
            if dof is not None and dof != self.dof:
                self.dof = dof
                kernel.set_dof(dof, self.proxy_dof)
            a = self.dof
            if n >= MIN_H2_POINTS:
                kernel._prepare_proxies()
            with nogil:
                status = _evaluate(kernel, &y[0, 0], &embedding[0, 0], n, threads, &s[0], &g[0, 0],
                                   &kr2[0], &m[0] if dof_grad else NULL, &ones[0], sums, &sum_m,
                                   &used_h2)
        if status != 0:
            raise RuntimeError(_FAILURES[status])
        z = sums[0] + sums[1] / a
        if not isfinite(z) or (z <= 0 and sums[3] == 0):
            raise RuntimeError("H2 requires an embedding whose normalization is positive and finite.")
        # What rounding takes from Z and from the repulsion, by the size of the terms
        # of their differences. A Z that is not positive has lost everything
        accurate = z > 0 and ROUNDING * sums[3] / a <= self.tolerance * z
        if accurate and sums[2] > 0:
            accurate = ROUNDING * sqrt(sums[4] / sums[2]) <= self.tolerance
        if not accurate:
            raise RuntimeError(
                "H2 cannot evaluate this embedding to its tolerance of %g: rounding leaves too "
                "few digits of the repulsion, because tight groups of points lie too far from "
                "the center of the embedding." % self.tolerance)
        if n >= MIN_H2_POINTS and not used_h2:
            warnings.warn(
                "H2 summed over all pairs of points, which takes time quadratic in their "
                "number: the embedding has no extent, or more than %d points in one place."
                % MAX_LEAF_POINTS, RuntimeWarning)
        inv_z = 1.0 / z
        for i in prange(n, nogil=True, schedule="static", num_threads=threads):
            for k in range(d):
                force[i, k] = g[k, i] * inv_z
        return np.asarray(force), z, np.asarray(s), bool(used_h2), sum_m * inv_z

    def repulsion(self, const double[:, ::1] embedding not None, int n_jobs=1, dof=None):
        """Return the repulsion on each point divided by Z, Z, the sums
        s_i = sum_{j != i} K_ij, and whether they came from an H2 matrix."""
        return self._run(embedding, n_jobs, False, dof)[:4]

    def dof_gradient(self, const double[:, ::1] embedding not None, int n_jobs=1, dof=None):
        """Return the repulsive term of the gradient of the degrees of freedom,
        (1/Z) sum_ij M_ij."""
        return self._run(embedding, n_jobs, True, dof)[4]


cdef class H2Reference:
    """The fixed source side of a rectangular H2 product. It holds its own copy of the
    reference and never changes, so that evaluations, threads and copies of an embedding
    can share it."""
    cdef H2Pack_p tree
    cdef _Kernel kernel
    cdef const double[:, ::1] points
    cdef double[::1] center
    cdef Py_ssize_t[::1] offsets
    cdef double[:, ::1] weights

    def __cinit__(self, const double[:, ::1] reference not None, double dof,
                  double tolerance=1e-3, int num_threads=1):
        cdef int d = reference.shape[1], node, status
        cdef Py_ssize_t n = reference.shape[0], size = 0
        cdef const double[:, ::1] y
        self.kernel = _Kernel(d, dof, tolerance)
        if n == 0 or num_threads < 1:
            raise ValueError("Invalid H2 reference shape or thread count.")
        if n > 2147483647 // d:
            raise OverflowError("Reference exceeds H2Pack's integer index range.")
        if not np.isfinite(reference).all():
            raise ValueError("H2 requires finite reference coordinates.")
        self.points = np.array(reference)
        if n < MIN_H2_POINTS:
            return
        self.center = np.asarray(reference).mean(axis=0)
        y = np.ascontiguousarray((np.asarray(reference) - self.center).T)
        with _h2_threads(num_threads):
            self.kernel._prepare_proxies()
            with nogil:
                status = self.kernel._build(&y[0, 0], n, False, &self.tree)
        if status != 0:
            raise RuntimeError(_FAILURES[status])
        if self.tree == NULL:
            return
        # Keep the original coordinates in tree order: subtracting two centered
        # points can lose a small separation in an otherwise wide layout.
        self.points = np.asarray(reference)[np.asarray(<int[:n]>self.tree.coord_idx)]
        self.offsets = np.empty(self.tree.n_node, dtype=np.intp)
        for node in range(self.tree.n_node):
            self.offsets[node] = size
            size += self.tree.U[node].ncol
        self.weights = np.zeros((size, d + 2))
        with nogil:
            for node in range(self.tree.n_node):
                self._project(node)

    def __dealloc__(self):
        if self.tree != NULL:
            H2P_destroy(&self.tree)

    def __deepcopy__(self, memo):
        return self

    @property
    def compressed(self):
        """Whether the far field comes from an H2 matrix, rather than direct sums."""
        return self.tree != NULL

    def matches(self, const double[:, ::1] reference not None, double dof, double tolerance):
        """Whether this was built from exactly these coordinates and settings."""
        cdef Py_ssize_t i, j, n = self.points.shape[0]
        cdef int k, d = self.kernel.n_dim
        if (reference.shape[0] != n or reference.shape[1] != d or dof != self.kernel.kp.dof
                or tolerance != self.kernel.tolerance):
            return False
        for i in range(n):
            j = i if self.tree == NULL else self.tree.coord_idx[i]
            for k in range(d):
                if self.points[i, k] != reference[j, k]:
                    return False
        return True

    cdef void _project(self, int node) noexcept nogil:
        """Apply the nested U^T to [1, y, |y|²], relative to each node's first point."""
        cdef H2Pack_p t = self.tree
        cdef H2P_dense_mat_p u = t.U[node]
        cdef int d = t.pt_dim, start = t.pt_cluster[2 * node]
        cdef int c, child, i, j, k, row = 0, count
        cdef double a[5]
        cdef double shift, scale
        cdef const double *src
        cdef double *dst
        if u.ncol == 0:
            self.offsets[node] = -1
            return
        # Nodes are numbered in postorder. Internal rows concatenate the
        # projected rows of the children in H2Pack's child order.
        for c in range(max(1, t.n_child[node])):
            if t.n_child[node]:
                child = t.children[node * t.max_child + c]
                if self.offsets[child] < 0:
                    self.offsets[node] = -1
                    return
                count = t.U[child].ncol
            else:
                count = u.nrow
            for i in range(count):
                if t.n_child[node]:
                    src = &self.weights[self.offsets[child] + i, 0]
                    a[0] = src[0]
                    a[d + 1] = src[d + 1]
                    for k in range(d):
                        shift = self.points[t.pt_cluster[2 * child], k] - self.points[start, k]
                        a[k + 1] = src[k + 1] + shift * a[0]
                        a[d + 1] += shift * (src[k + 1] + a[k + 1])
                else:
                    a[0] = 1
                    a[d + 1] = 0
                    for k in range(d):
                        shift = self.points[start + i, k] - self.points[start, k]
                        a[k + 1] = shift
                        a[d + 1] += shift * shift
                for j in range(u.ncol):
                    scale = u.data[<size_t> row * u.ld + j]
                    dst = &self.weights[self.offsets[node] + j, 0]
                    for k in range(d + 2):
                        dst[k] += scale * a[k]
                row += 1

    cdef double _far(self, int node, const double *x, double *g) noexcept nogil:
        """Use the projected moments to sum K(x,y)(x-y) and K(x,y)(1+|x-y|²/dof)."""
        cdef H2Pack_p t = self.tree
        cdef KernelParams *p = &self.kernel.kp
        cdef int d = p.pt_dim, start = t.pt_cluster[2 * node], i, j, k
        cdef double delta[3]
        cdef double r2, dx, w, z = 0, norm = 0, cross
        cdef const double *a
        for k in range(d):
            delta[k] = x[k] - self.points[start, k]
            norm += delta[k] * delta[k]
        for j in range(t.U[node].ncol):
            i = t.J[node].data[j]
            r2 = 0
            for k in range(d):
                dx = x[k] - self.points[i, k]
                r2 += dx * dx
            w = _kval(p, r2)
            a = &self.weights[self.offsets[node] + j, 0]
            cross = 0
            for k in range(d):
                g[k] += w * (delta[k] * a[0] - a[k + 1])
                cross += delta[k] * a[k + 1]
            z += w * (a[0] + (norm * a[0] - 2 * cross + a[d + 1]) * p.quad[0])
        return z

    cdef double _direct(self, int start, int end, const double *x, double *g) noexcept nogil:
        cdef KernelParams *p = &self.kernel.kp
        cdef int i, k, d = p.pt_dim
        cdef double delta[3]
        cdef double r2, w, z = 0
        for i in range(start, end):
            r2 = 0
            for k in range(d):
                delta[k] = x[k] - self.points[i, k]
                r2 += delta[k] * delta[k]
            w = _kval(p, r2)
            for k in range(d):
                g[k] += w * delta[k]
            z += w * (1 + r2 * p.quad[0])
        return z

    cdef double _visit(self, int node, const double *x, double *g) noexcept nogil:
        cdef H2Pack_p t = self.tree
        cdef int d = self.kernel.n_dim, start, end, j, k
        cdef double dx, z = 0
        cdef const double *box
        if t == NULL:
            return self._direct(0, self.points.shape[0], x, g)
        start = t.pt_cluster[2 * node]
        end = t.pt_cluster[2 * node + 1] + 1
        box = t.enbox + <size_t> node * 2 * d
        if node == t.root_idx:
            # Outside the reference box the coarsest bases can extrapolate
            # beyond their proxy points and bias the entire row mass.
            for k in range(d):
                dx = x[k] - self.center[k] - box[k]
                if dx < 0 or dx > box[d + k]:
                    return self._direct(start, end, x, g)
        elif self.offsets[node] >= 0 and t.U[node].ncol < end - start:
            # H2Pack's proxy surface starts one box width outside the box.
            for k in range(d):
                dx = x[k] - self.center[k] - box[k]
                if dx < -box[d + k] or dx > 2 * box[d + k]:
                    return self._far(node, x, g)
        if not t.n_child[node]:
            return self._direct(start, end, x, g)
        for j in range(t.n_child[node]):
            z += self._visit(t.children[node * t.max_child + j], x, g)
        return z

    def subtract(self, const double[:, ::1] embedding not None, double[:, ::1] gradient not None,
                 int num_threads=1):
        """Normalize each query independently. Return the sum of row masses for KL."""
        cdef int d = self.kernel.n_dim, k, root = self.tree.root_idx if self.tree != NULL else 0
        cdef Py_ssize_t i, n = embedding.shape[0]
        if (embedding.shape[1] != d or gradient.shape[0] != n or gradient.shape[1] != d
                or num_threads < 1):
            raise ValueError("Invalid H2 query shape or thread count.")
        if not np.isfinite(embedding).all():
            raise ValueError("H2 requires finite coordinates.")
        cdef double[::1] mass = np.empty(n)
        cdef double[:, ::1] force = np.zeros((n, d))
        for i in prange(n, nogil=True, schedule='static', num_threads=num_threads):
            mass[i] = self._visit(root, &embedding[i, 0], &force[i, 0])
        cdef double total = 0
        for i in range(n):
            # A query so far out that every kernel value underflows has no mass and no force
            if not isfinite(mass[i]) or mass[i] < 0:
                raise RuntimeError("H2 requires non-negative, finite query normalizations.")
            total += mass[i]
            for k in range(d):
                gradient[i, k] -= force[i, k] / (mass[i] + DBL_EPSILON)
        return total


@lru_cache(maxsize=8)
def _shared_repulsion(int n_dim, double tolerance):
    """The evaluator for these settings, kept between calls and between fits with the
    proxy points it has read."""
    return H2Repulsion(n_dim, 1, tolerance)


# Release the evaluators, and with them their proxy-point files, before the interpreter
# finalizes what is left
atexit.register(_shared_repulsion.cache_clear)


def estimate_negative_gradient_h2(
    const double[:, ::1] embedding not None,
    double[:, ::1] gradient not None,
    double dof=1,
    double tolerance=1e-3,
    int num_threads=1,
    bint compute_dof_grad=False,
):
    """Subtract the repulsion on each point divided by Z from gradient, as the other
    negative-gradient estimates of openTSNE do. Return Z and the repulsive term of the
    gradient of the degrees of freedom, which is 0 unless compute_dof_grad."""
    if gradient.shape[0] != embedding.shape[0] or gradient.shape[1] != embedding.shape[1]:
        raise ValueError("The gradient must have the shape of the embedding.")
    if not 0 < tolerance < 1:
        raise ValueError("H2 tolerance must be between 0 and 1.")
    cdef H2Repulsion repulsion = _shared_repulsion(embedding.shape[1], tolerance)
    force, sum_Q, _, _, dof_term = repulsion._run(embedding, num_threads, compute_dof_grad, dof)
    np.subtract(gradient, force, out=np.asarray(gradient))
    return sum_Q, dof_term
