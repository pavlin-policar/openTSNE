# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""H2 repulsion after Xing (arXiv:2612.14547), adapted from tsne-h2pack.

For fixed degrees of freedom a, K_ij = (1 + ||y_i - y_j||² / a)^(-a-1). A single H2
product of K without its diagonal gives s = K 1 and V = K Y, and with them the
repulsion on point i before normalization, g_i = y_i s_i - V_i = sum_j K_ij (y_i - y_j).
The identity q_ij = (1 + r_ij²/a) K_ij gives the normalization from the same product:
Z = sum_ij q_ij = sum_i s_i + (2/a) sum_i y_i . g_i.

Both g_i and Z are differences of terms that grow with the distance of the points
from the origin, so the product runs on coordinates centered on their mean, which
changes neither. What the differences still lose to rounding is estimated from the
size of their terms; an evaluation that loses more than the tolerance raises.
"""
import os
import tempfile
import threading
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np

from libc.stdlib cimport malloc, free
from libc.math cimport log2, ceil, pow, fabs, sqrt, isfinite
from libc.stdio cimport FILE, fopen, fclose, fscanf
from cython.parallel cimport prange
cimport openmp

from openTSNE import _tsne
from openTSNE.tsne import EPSILON, GradientResult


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
    """
    int granted_threads(int requested) nogil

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
    int unit         # dof == 1: (1 + r^2)^-2, evaluated with one divide
    double quad[2]   # {c, a} of H2Pack's quadratic kernel (1 + c r^2)^a


ctypedef struct PPEntry:
    double box_size
    int max_level
    int n_seen
    H2P_dense_mat_p *pp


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
    cdef double *row
    cdef double x0_i, y0_i, dx, dy, d
    cdef int i, j
    if p.pt_dim == 2 and p.unit:
        # (1 + r^2)^-2 by one divide: H2Pack's quadratic kernel goes through pow(),
        # which on NEON without SLEEF is a scalar log/exp per entry
        for i in range(n0):
            row = mat + <size_t> i * ldm
            x0_i = x0[i]
            y0_i = y0[i]
            for j in range(n1):
                dx = x0_i - x1[j]
                dy = y0_i - y1[j]
                d = 1.0 + dx * dx + dy * dy
                row[j] = 1.0 / (d * d)
    elif p.pt_dim == 2:
        Quadratic_2D_eval_intrin_t(coord0, ld0, n0, coord1, ld1, n1, <const void *> p.quad, mat, ldm)
    else:
        Quadratic_3D_eval_intrin_t(coord0, ld0, n0, coord1, ld1, n1, <const void *> p.quad, mat, ldm)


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


cdef inline double _kval(const KernelParams *p, double r2) noexcept nogil:
    cdef double d = 1.0 + p.quad[0] * r2
    if p.unit:
        return 1.0 / (d * d)
    return pow(d, p.quad[1])


cdef inline void _direct_row(const KernelParams *p, const double *points, int d, int n, int i,
                             double *s, double *g, double *kr2) noexcept nogil:
    """s_i = sum_{j != i} K_ij, g_i = sum_{j != i} K_ij (y_i - y_j) and
    kr2_i = sum_{j != i} K_ij r_ij², term by term: nothing cancels. Unlike the rest of
    this module, `points` holds one point after the other."""
    cdef int j
    cdef const double *y_i = points + <size_t> i * d
    cdef const double *y_j
    cdef double r2, w, dx, dy, dz = 0, acc_s = 0, acc_r = 0, acc_g0 = 0, acc_g1 = 0, acc_g2 = 0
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


@lru_cache(maxsize=4)
def _initial_proxies(n_dim, dof, tolerance):
    # Cache only immutable bytes. H2Pack rewrites its input on every cache miss.
    cdef H2Objective evaluator = H2Objective(n_dim, dof, tolerance)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "proxy"
        evaluator._generate_proxy_file(os.fsencode(path), tolerance)
        return path.read_bytes()


cdef class H2Objective:
    """One optimization call owns the proxy file and its in-memory index."""
    cdef KernelParams kp
    cdef double tolerance, dof
    cdef int n_dim, _next_evict
    cdef object _directory
    cdef bytes _pp_path
    cdef const char *_pp_c
    cdef PPEntry _pp_cache[PP_CACHE_SLOTS]

    def __cinit__(self, int n_dim, double dof=1, tolerance=None):
        if n_dim not in (2, 3):
            raise ValueError("H2 requires a 2-D or 3-D embedding.")
        if not isfinite(dof) or dof <= 0:
            raise ValueError("H2 requires finite, positive degrees of freedom.")
        if tolerance is None:
            tolerance = 0.01 if n_dim == 2 else 0.03
        if not 0 < tolerance < 1:
            raise ValueError("H2 tolerance must be between 0 and 1.")
        self.n_dim = n_dim
        self.tolerance = tolerance
        self.dof = dof
        self.kp.pt_dim = n_dim
        self.kp.unit = dof == 1
        self.kp.quad[0] = 1.0 / dof
        self.kp.quad[1] = -(dof + 1.0)

    def __dealloc__(self):
        cdef int i
        for i in range(PP_CACHE_SLOTS):
            _pp_free(self._pp_cache[i].pp, self._pp_cache[i].max_level)

    def __del__(self):
        # Not left to the directory's own finalizer, which warns
        if self._directory is not None:
            self._directory.cleanup()

    cdef void _prepare_proxies(self) except *:
        if self._pp_path is None:
            data = _initial_proxies(self.n_dim, self.dof, min(max(self.tolerance, 1e-6), 1e-2))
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

    cdef int _build(self, const double *Y, int n, H2Pack_p *out) noexcept nogil:
        """The H2 matrix of K on Y, or NULL in out where the sums are to be direct.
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
        for i in range(h2.n_leaf_node):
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

    cdef int _evaluate(self, const double *Y, const double *points, int n, int threads,
                       double *s, double *g, double *kr2, const double *ones, double *sums,
                       int *used_h2) noexcept nogil:
        """s_i = sum_{j != i} K_ij and g_i = sum_{j != i} K_ij (y_i - y_j), and the sums of
        `_sums`. Y holds the centered coordinates one dimension after the other, `points`
        the embedding as given. Returns 0, or a negative number on failure."""
        cdef int d = self.n_dim, i, k, status
        cdef H2Pack_p h2 = NULL
        cdef void *scratch = NULL
        cdef const double *inputs[4]
        cdef double *outputs[4]
        status = self._build(Y, n, &h2)
        if status != 0:
            return status
        used_h2[0] = h2 != NULL
        if h2 == NULL:
            # On the embedding as given: differences of the original coordinates are
            # exact, those of centered ones are not
            for i in prange(n, schedule="static", num_threads=threads):
                _direct_row(&self.kp, points, d, n, i, s, g, kr2)
        else:
            inputs[0] = ones
            outputs[0] = s
            for k in range(d):
                inputs[k + 1] = Y + <size_t> k * n
                outputs[k + 1] = g + <size_t> k * n
            # Without the diagonal: next to K_ii = 1, the rest of a row of a spread-out
            # embedding is below rounding
            status = tsne_h2_matmul(h2, d + 1, inputs, outputs, 1, &scratch)
            tsne_h2_matmul_free(&scratch)
            H2P_destroy(&h2)
            if status != 0:
                return FAILED_NATIVE
        _sums(Y, s, g, kr2, d, n, threads, not used_h2[0], sums)
        return 0

    def repulsion(self, const double[:, ::1] embedding not None, int n_jobs=1):
        """Return the repulsion on each point divided by Z, Z, the sums
        s_i = sum_{j != i} K_ij, and whether they came from an H2 matrix."""
        cdef int d = self.n_dim, previous, dynamic, threads, status, used_h2 = 0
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
        cdef double[:, ::1] force = np.empty((n, d))
        cdef double sums[N_SUMS]
        cdef double z, inv_z
        cdef bint accurate
        cdef int i, k
        with _native_lock:
            previous = openmp.omp_get_max_threads()
            dynamic = openmp.omp_get_dynamic()
            try:
                # H2Pack splits its work by the number of threads it asks for and leaves
                # undone the share of a thread it does not get. So ask only for threads
                # that a thread limit grants, and keep the runtime from granting fewer
                openmp.omp_set_dynamic(0)
                threads = granted_threads(n_jobs)
                openmp.omp_set_num_threads(threads)
                if n >= MIN_H2_POINTS:
                    self._prepare_proxies()
                with nogil:
                    status = self._evaluate(&y[0, 0], &embedding[0, 0], n, threads, &s[0], &g[0, 0],
                                            &kr2[0], &ones[0], sums, &used_h2)
            finally:
                openmp.omp_set_num_threads(previous)
                openmp.omp_set_dynamic(dynamic)
        if status != 0:
            raise RuntimeError(_FAILURES[status])
        z = sums[0] + sums[1] / self.dof
        if not isfinite(z) or (z <= 0 and sums[3] == 0):
            raise RuntimeError("H2 requires an embedding whose normalization is positive and finite.")
        # What rounding takes from Z and from the repulsion, by the size of the terms
        # of their differences. A Z that is not positive has lost everything
        accurate = z > 0 and ROUNDING * sums[3] / self.dof <= self.tolerance * z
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
        return np.asarray(force), z, np.asarray(s), bool(used_h2)

    def __call__(self, embedding, P, dof, n_jobs=1, should_eval_error=False, **_):
        if dof != self.dof:
            # The kernel of the repulsion is fixed when the objective is built
            raise ValueError("This H2 objective has %g degrees of freedom, not %g." % (self.dof, dof))
        gradient, sum_Q = self.repulsion(embedding, n_jobs)[:2]
        gradient *= -1
        sum_P, error, _ = _tsne.estimate_positive_gradient_nn(
            P.indices, P.indptr, P.data, embedding, embedding, gradient, dof,
            num_threads=n_jobs, should_eval_error=should_eval_error,
        )
        if should_eval_error:
            error += sum_P * np.log(sum_Q + EPSILON)
        return GradientResult(error=error, gradient=gradient, dof_grad=0.0)
