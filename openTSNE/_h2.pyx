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
from itertools import chain, product
from pathlib import Path

import numpy as np

from libc.float cimport DBL_EPSILON
from libc.stdlib cimport malloc, free
from libc.math cimport log, log1p, exp, log2, ceil, pow, fabs, sqrt, isfinite
from libc.stdio cimport FILE, fclose, fscanf
from cython.parallel cimport prange
cimport openmp


# One call at a time: each one sets the thread count of the process and uses all of them.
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
    """
    int granted_threads(int requested) nogil

cdef extern from "_h2_kernels.h" nogil:
    void h2_kernel_rows(const double *coord0, int ld0, int n0, const double *coord1, int ld1,
                        int n1, int dim, bint unit, double c, double a, double *mat, int ldm)
    double h2_kernel_rows_with_dof(const double *coord0, int ld0, int n0, const double *coord1,
                                   int ld1, int n1, int dim, bint unit, double c, double a,
                                   double *mat, int ldm, const double *w0, const double *w1)
    double h2_direct(const double *y, Py_ssize_t ld, Py_ssize_t n, const double *p, int dim,
                     bint unit, double c, double a, double *g)
    double h2_far(const double *y, const double *w, Py_ssize_t ld, int n, const double *p,
                  const double *delta, int dim, bint unit, double c, double a, double *g)
    enum: H2_MAX_ORDER
    void h2_chebyshev(double t, int order, double *T)
    double h2_expansion(const double *coef, int order, int dim, double (*T)[H2_MAX_ORDER])
    void h2_expansion_fit(double *v, double *tmp, int order, int dim, const double *C)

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
    double quad[2]   # {c, a} with K = (1 + c r^2)^a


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
    h2_kernel_rows(coord0, ld0, n0, coord1, ld1, n1, p.pt_dim, p.unit, p.quad[0], p.quad[1],
                   mat, ldm)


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
        inf = H2P_fopen(self._pp_c, "r")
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
        cdef H2P_dense_mat_p *pp
        out[0] = NULL
        if n < MIN_H2_POINTS:
            return 0
        H2P_init(&h2, self.n_dim, 1, QR_REL_NRM, &tol)
        if h2 == NULL:
            return FAILED_NATIVE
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
        H2P_build(h2, pp, &self.kp, _kernel_eval)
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


def _chebyshev(int order):
    """The Chebyshev nodes in [-1, 1], and the matrix from values there to coefficients."""
    angles = np.pi * (np.arange(order) + 0.5) / order
    matrix = 2.0 / order * np.cos(np.arange(order)[:, None] * angles)
    matrix[0] /= 2
    return np.cos(angles), matrix


@lru_cache(maxsize=64)
def _expansion_order(int n_dim, double dof, double tolerance, double width):
    """The order at which a polynomial over a box of this width has the force and the row
    mass of a point one width away to the tolerance, relative to their size where the
    polynomial is evaluated. 0 if no order up to H2_MAX_ORDER has: at high dof the kernel
    falls by orders of magnitude across a box."""
    cdef int order, k
    test = np.linspace(-1, 1, 9)
    # The nearest sources lie at 3 half widths from the center of the box
    sources = [(3.0,) + rest for rest in product((0.0, 0.5, 1.0, 2.0, 3.0), repeat=n_dim - 1)]

    def fields(axis, source):
        delta = np.stack(np.meshgrid(*[axis] * n_dim, indexing="ij"))
        delta = (delta - np.reshape(source, (n_dim,) + (1,) * n_dim)) * (width / 2)
        r2 = (delta**2).sum(axis=0)
        log_q = -dof * np.log1p(r2 / dof)
        # Relative to the largest mass over the box, which keeps clear of underflow
        q = np.exp(log_q - log_q.max())
        kernel = q / (1 + r2 / dof)
        return np.concatenate([q[None], kernel * delta]), q, kernel * np.sqrt(r2), log_q.max()

    for order in range(3, H2_MAX_ORDER + 1):
        nodes, matrix = _chebyshev(order)
        interpolate = np.cos(np.arccos(test)[:, None] * np.arange(order)) @ matrix
        error = 0.0
        for source in sources:
            values, _, _, scale = fields(nodes, source)
            expected, mass, force, expected_scale = fields(test, source)
            values = values * np.exp(scale - expected_scale)
            for k in range(1, n_dim + 1):
                values = np.moveaxis(np.tensordot(interpolate, values, (1, k)), 0, k)
            with np.errstate(divide="ignore", invalid="ignore"):
                relative = np.abs(values - expected) / np.stack([mass] + [force] * n_dim)
            error = max(error, relative.max())
            if not error <= tolerance:
                break
        else:
            return order
    return 0


cdef class H2Reference:
    """The fixed source side of a rectangular H2 product. It holds its own copy of the
    reference and never changes, so that evaluations, threads and copies of an embedding
    can share it.

    A query sums over the few nodes near it and takes the rest of the reference from a
    polynomial: every node of the tree has one for the field, in its box, of all that lies
    at least a box width away. The field does not depend on the queries, so it is expanded
    once, and a query is evaluated by itself whatever else is in its batch."""
    cdef H2Pack_p tree
    cdef _Kernel kernel
    cdef const double[:, ::1] points      # (d, n), in tree order once there is a tree
    cdef double[::1] center
    cdef Py_ssize_t[::1] offsets
    cdef double[:, ::1] skeleton          # (d, sum of ranks)
    cdef double[:, ::1] weights           # (d + 2, sum of ranks)
    # Local expansions of the row mass and of the force: (node, 1 + d, order^d)
    cdef readonly int order               # 0 without expansions
    cdef double[:, :, ::1] expansions
    cdef int[::1] near_ptr, near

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
        self.points = np.array(np.asarray(reference).T, order="C")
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
        self.points = np.ascontiguousarray(
            np.asarray(reference)[np.asarray(<int[:n]>self.tree.coord_idx)].T)
        self.offsets = np.empty(self.tree.n_node, dtype=np.intp)
        for node in range(self.tree.n_node):
            self.offsets[node] = size
            size += self.tree.U[node].ncol
        self.weights = np.zeros((d + 2, max(size, 1)))
        self.skeleton = np.empty((d, max(size, 1)))
        with nogil:
            for node in range(self.tree.n_node):
                self._project(node)
        self._expand(num_threads)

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
        cdef Py_ssize_t i, j, n = self.points.shape[1]
        cdef int k, d = self.kernel.n_dim
        if (reference.shape[0] != n or reference.shape[1] != d or dof != self.kernel.kp.dof
                or tolerance != self.kernel.tolerance):
            return False
        for i in range(n):
            j = i if self.tree == NULL else self.tree.coord_idx[i]
            for k in range(d):
                if self.points[k, i] != reference[j, k]:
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
        cdef Py_ssize_t src, dst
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
                    src = self.offsets[child] + i
                    a[0] = self.weights[0, src]
                    a[d + 1] = self.weights[d + 1, src]
                    for k in range(d):
                        shift = self.points[k, t.pt_cluster[2 * child]] - self.points[k, start]
                        a[k + 1] = self.weights[k + 1, src] + shift * a[0]
                        a[d + 1] += shift * (self.weights[k + 1, src] + a[k + 1])
                else:
                    a[0] = 1
                    a[d + 1] = 0
                    for k in range(d):
                        shift = self.points[k, start + i] - self.points[k, start]
                        a[k + 1] = shift
                        a[d + 1] += shift * shift
                for j in range(u.ncol):
                    scale = u.data[<size_t> row * u.ld + j]
                    dst = self.offsets[node] + j
                    for k in range(d + 2):
                        self.weights[k, dst] += scale * a[k]
                row += 1
        for j in range(u.ncol):
            for k in range(d):
                self.skeleton[k, self.offsets[node] + j] = self.points[k, t.J[node].data[j]]

    cdef double _far(self, int node, const double *x, double *g) noexcept nogil:
        """Use the projected moments to sum K(x,y)(x-y) and K(x,y)(1+|x-y|²/dof)."""
        cdef H2Pack_p t = self.tree
        cdef KernelParams *p = &self.kernel.kp
        cdef int start = t.pt_cluster[2 * node], k
        cdef double delta[3]
        for k in range(p.pt_dim):
            delta[k] = x[k] - self.points[k, start]
        return h2_far(&self.skeleton[0, self.offsets[node]], &self.weights[0, self.offsets[node]],
                      self.weights.shape[1], t.U[node].ncol, x, delta, p.pt_dim, p.unit,
                      p.quad[0], p.quad[1], g)

    cdef double _direct(self, int start, int end, const double *x, double *g) noexcept nogil:
        cdef KernelParams *p = &self.kernel.kp
        return h2_direct(&self.points[0, start], self.points.shape[1], end - start, x, p.pt_dim,
                         p.unit, p.quad[0], p.quad[1], g)

    cdef bint _is_compressed(self, int node) noexcept nogil:
        """Whether the node has a skeleton of fewer points than it holds."""
        cdef H2Pack_p t = self.tree
        return (self.offsets[node] >= 0
                and t.U[node].ncol <= t.pt_cluster[2 * node + 1] - t.pt_cluster[2 * node])

    def _expand(self, int num_threads):
        """Expand the far field of every node: that of its parent, and the nodes that the
        parent's near list still held and that lie a box width from this one."""
        cdef H2Pack_p t = self.tree
        cdef int d = t.pt_dim, root = t.root_idx, n_node = t.n_node, node, parent, child
        cdef int i, j, k, c, first, last, source, size, order
        cdef double gap, width, other
        cdef const double *box
        cdef const double *source_box
        # Two levels down is the largest box that has anything a width away
        width = t.enbox[<size_t> root * 2 * d + d] / 4
        order = _expansion_order(d, self.kernel.kp.dof, self.kernel.tolerance, width)
        if order == 0:
            return

        # Parents before children, a level at a time
        cdef int[::1] parents = np.full(n_node, -1, dtype=np.intc)
        cdef int[::1] nodes = np.empty(n_node, dtype=np.intc)
        levels = [0, 1]
        nodes[0] = root
        first, last = 0, 1
        while first < last:
            size = last
            for i in range(first, last):
                node = nodes[i]
                for j in range(t.n_child[node]):
                    child = t.children[node * t.max_child + j]
                    parents[child] = node
                    nodes[size] = child
                    size += 1
            first, last = last, size
            if first < last:
                levels.append(last)

        near = [None] * n_node
        far = [None] * n_node
        near[root], far[root] = [root], []
        for i in range(1, n_node):
            node = nodes[i]
            box = t.enbox + <size_t> node * 2 * d
            near_node, far_node = [], []
            for source in near[parents[node]]:
                # A leaf stays whole. Other nodes of the parent's level give their children
                for j in range(max(1, t.n_child[source])):
                    child = t.children[source * t.max_child + j] if t.n_child[source] else source
                    source_box = t.enbox + <size_t> child * 2 * d
                    gap = 0
                    for k in range(d):
                        gap = max(gap, source_box[k] - box[k] - box[d + k],
                                  box[k] - source_box[k] - source_box[d + k])
                    other = max(box[d], source_box[d])
                    # Boxes of a level have a width that rounding may differ in
                    if gap >= other * (1 - 1e-6):
                        far_node.append(child)
                    else:
                        near_node.append(child)
            near[node], far[node] = near_node, far_node

        def pack(lists):
            pointers = np.zeros(n_node + 1, dtype=np.intc)
            np.cumsum([len(nodes_) for nodes_ in lists], out=pointers[1:])
            return pointers, np.fromiter(chain.from_iterable(lists), dtype=np.intc,
                                         count=pointers[n_node])

        self.near_ptr, self.near = pack(near)
        far_ptr, far = pack(far)
        # One more entry than there are, for the address of the first
        far = np.append(far, np.intc(0))
        cdef int[::1] far_ptr_ = far_ptr, far_ = far
        cheb_nodes, matrix = _chebyshev(order)
        cdef double[::1] cheb = cheb_nodes
        cdef double[:, ::1] fit = np.ascontiguousarray(matrix)
        self.expansions = np.zeros((n_node, d + 1) + (order,) * d).reshape(n_node, d + 1, -1)
        self.order = order
        for i_level in range(2, len(levels)):
            first, last = levels[i_level - 1], levels[i_level]
            for i in prange(first, last, nogil=True, schedule="dynamic", num_threads=num_threads):
                self._expand_node(nodes[i], parents[nodes[i]], &far_[far_ptr_[nodes[i]]],
                                  far_ptr_[nodes[i] + 1] - far_ptr_[nodes[i]], &cheb[0], &fit[0, 0])

    cdef void _expand_node(self, int node, int parent, const int *far, int n_far,
                           const double *cheb, const double *fit) noexcept nogil:
        cdef H2Pack_p t = self.tree
        cdef int d = t.pt_dim, size = self.expansions.shape[2], i, j, k, rest
        cdef const double *box = t.enbox + <size_t> node * 2 * d
        cdef double x[3]
        cdef double tmp[H2_MAX_ORDER * H2_MAX_ORDER * H2_MAX_ORDER]
        cdef double g[3]
        cdef double z
        for i in range(size):
            rest = i
            for k in range(d - 1, -1, -1):
                x[k] = self.center[k] + box[k] + 0.5 * box[d + k] * (1 + cheb[rest % self.order])
                rest = rest // self.order
                g[k] = 0
            z = self._local(parent, x, g)
            for j in range(n_far):
                if self._is_compressed(far[j]):
                    z += self._far(far[j], x, g)
                else:
                    z += self._direct(t.pt_cluster[2 * far[j]], t.pt_cluster[2 * far[j] + 1] + 1, x, g)
            self.expansions[node, 0, i] = z
            for k in range(d):
                self.expansions[node, k + 1, i] = g[k]
        for k in range(d + 1):
            h2_expansion_fit(&self.expansions[node, k, 0], tmp, self.order, d, fit)

    cdef double _local(self, int node, const double *x, double *g) noexcept nogil:
        """The expansion of a node at a point of its box: adds to the force, returns the mass."""
        cdef int d = self.tree.pt_dim, k
        cdef const double *box = self.tree.enbox + <size_t> node * 2 * d
        cdef double T[3][H2_MAX_ORDER]
        for k in range(d):
            h2_chebyshev(2 * (x[k] - self.center[k] - box[k]) / box[d + k] - 1, self.order, T[k])
        for k in range(d):
            g[k] += h2_expansion(&self.expansions[node, k + 1, 0], self.order, d, T)
        return h2_expansion(&self.expansions[node, 0, 0], self.order, d, T)

    cdef bint _contains(self, int node, const double *x, double margin=0) noexcept nogil:
        """Whether x is in the box of a node, widened on every side by margin box widths."""
        cdef int d = self.tree.pt_dim, k
        cdef const double *box = self.tree.enbox + <size_t> node * 2 * d
        cdef double dx
        for k in range(d):
            dx = x[k] - self.center[k] - box[k]
            if dx < -margin * box[d + k] or dx > (1 + margin) * box[d + k]:
                return False
        return True

    cdef double _query(self, const double *x, double *g) noexcept nogil:
        """Add the force on x, the sum of K(x,y)(x-y), to g and return the row mass."""
        cdef H2Pack_p t = self.tree
        cdef int node, child, j
        cdef double z
        # The proxy points of a node reach 4 of its widths out, and the largest compressed
        # nodes are a quarter of the root box wide. So the bases hold up to a quarter of the
        # root box outside of it, which covers the ball that `gradient_descent` limits new
        # points to. Beyond, the coarsest ones can extrapolate and bias the entire row mass.
        if t == NULL or not self._contains(t.root_idx, x, 0.25):
            return self._direct(0, self.points.shape[1], x, g)
        node = t.root_idx
        if self.order == 0 or not self._contains(node, x):
            return self._visit(node, x, g)
        # The smallest box around x. A quadrant without reference points has none
        j = 0
        while j < t.n_child[node]:
            child = t.children[node * t.max_child + j]
            j += 1
            if self._contains(child, x):
                node = child
                j = 0
        z = self._local(node, x, g)
        for j in range(self.near_ptr[node], self.near_ptr[node + 1]):
            z += self._visit(self.near[j], x, g)
        return z

    cdef double _visit(self, int node, const double *x, double *g) noexcept nogil:
        """The sums over the points of one node, from the largest nodes below it that are
        far enough from x."""
        cdef H2Pack_p t = self.tree
        cdef int d = self.kernel.n_dim, j, k
        cdef double dx, z = 0
        cdef const double *box = t.enbox + <size_t> node * 2 * d
        if node != t.root_idx and self._is_compressed(node):
            # H2Pack's proxy surface starts one box width outside the box.
            for k in range(d):
                dx = x[k] - self.center[k] - box[k]
                if dx < -box[d + k] or dx > 2 * box[d + k]:
                    return self._far(node, x, g)
        if not t.n_child[node]:
            return self._direct(t.pt_cluster[2 * node], t.pt_cluster[2 * node + 1] + 1, x, g)
        for j in range(t.n_child[node]):
            z += self._visit(t.children[node * t.max_child + j], x, g)
        return z

    def subtract(self, const double[:, ::1] embedding not None, double[:, ::1] gradient not None,
                 int num_threads=1):
        """Normalize each query independently. Return the sum of row masses for KL."""
        cdef int d = self.kernel.n_dim, k
        cdef Py_ssize_t i, n = embedding.shape[0]
        if (embedding.shape[1] != d or gradient.shape[0] != n or gradient.shape[1] != d
                or num_threads < 1):
            raise ValueError("Invalid H2 query shape or thread count.")
        if not np.isfinite(embedding).all():
            raise ValueError("H2 requires finite coordinates.")
        cdef double[::1] mass = np.empty(n)
        cdef double[:, ::1] force = np.zeros((n, d))
        for i in prange(n, nogil=True, schedule='static', num_threads=num_threads):
            mass[i] = self._query(&embedding[i, 0], &force[i, 0])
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
