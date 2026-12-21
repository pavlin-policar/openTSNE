# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""H2 repulsion after Xing (arXiv:2612.14547), adapted from tsne-h2pack.

For fixed degrees of freedom a, K_ij = (1 + ||y_i - y_j||² / a)^(-a-1).
A single H2 product gives s = K 1 and V = K Y. After removing self terms,
the repulsion is (y_i s_i - V_i) / Z. The identity q_ij = (1 + r²/a) K_ij
lets us recover Z = sum q_ij from the same product.
"""
import os
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from libc.stdlib cimport malloc, free
from libc.math cimport log2, ceil, pow, fabs, isfinite
from libc.stdio cimport FILE, fopen, fclose, fscanf
from cython.parallel cimport prange
cimport openmp

from openTSNE import _tsne
from openTSNE.tsne import EPSILON, GradientResult


# H2Pack's proxy generator uses process-global scratch and random state.
_native_lock = threading.Lock()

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
    """Only H2P_matvec uses this, as the fallback of the fused product."""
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


cdef inline void _direct_row(const KernelParams *p, const double *Y, int d, int n, int i,
                             double *s, double *v) noexcept nogil:
    """s_i = sum_{j != i} K_ij and v_i = sum_{j != i} K_ij y_j."""
    cdef int j, k
    cdef double r2, diff, w, acc_s = 0, acc_v0 = 0, acc_v1 = 0, acc_v2 = 0
    for j in range(n):
        if j == i:
            continue
        r2 = 0
        for k in range(d):
            diff = Y[<size_t> k * n + i] - Y[<size_t> k * n + j]
            r2 = r2 + diff * diff
        w = _kval(p, r2)
        acc_s = acc_s + w
        acc_v0 = acc_v0 + w * Y[j]
        acc_v1 = acc_v1 + w * Y[<size_t> n + j]
        if d == 3:
            acc_v2 = acc_v2 + w * Y[<size_t> 2 * n + j]
    s[i] = acc_s
    v[i] = acc_v0
    v[<size_t> n + i] = acc_v1
    if d == 3:
        v[<size_t> 2 * n + i] = acc_v2


cdef inline void _z_block(const double *Y, const double *s, const double *v, int d, int n,
                          int i_s, int i_e, double *out) noexcept nogil:
    cdef int i, k
    cdef double a1 = 0, a2 = 0, a3 = 0, norm2, ydotv, y
    for i in range(i_s, i_e):
        norm2 = 0
        ydotv = 0
        for k in range(d):
            y = Y[<size_t> k * n + i]
            norm2 = norm2 + y * y
            ydotv = ydotv + y * v[<size_t> k * n + i]
        a1 = a1 + s[i]
        a2 = a2 + norm2 * s[i]
        a3 = a3 + ydotv
    out[0] = a1
    out[1] = a2
    out[2] = a3


cdef double _normalization(const KernelParams *p, const double *Y, const double *s,
                           const double *v, int d, int n, int n_thread) noexcept nogil:
    """Z = sum s + (2 sum |y|^2 s - 2 sum y . v) / dof, block-wise in a fixed order."""
    cdef double blk[3 * SUM_NBLK]
    cdef double z1 = 0, z2 = 0, z3 = 0
    cdef int s0, n_s, n_blk, b, i_s, i_e
    s0 = 0
    while s0 < n:
        n_s = min(n - s0, SUM_BLK * SUM_NBLK)
        n_blk = (n_s + SUM_BLK - 1) // SUM_BLK
        for b in prange(n_blk, nogil=True, schedule="static", num_threads=n_thread):
            i_s = s0 + b * SUM_BLK
            i_e = min(i_s + SUM_BLK, s0 + n_s)
            _z_block(Y, s, v, d, n, i_s, i_e, &blk[3 * b])
        for b in range(n_blk):
            z1 = z1 + blk[3 * b]
            z2 = z2 + blk[3 * b + 1]
            z3 = z3 + blk[3 * b + 2]
        s0 = s0 + SUM_BLK * SUM_NBLK
    z2 = z2 * 2.0
    z3 = z3 * 2.0
    if p.unit:
        return z1 + z2 - z3
    # quad[0] is 1 / dof
    return z1 + (z2 - z3) * p.quad[0]


cdef void _pp_free(H2P_dense_mat_p *pp, int max_level) noexcept nogil:
    cdef int i
    if pp == NULL:
        return
    for i in range(max_level + 1):
        H2P_dense_mat_destroy(&pp[i])
    free(pp)


cdef double _direct_z(const KernelParams *p, const double *Y, const double *s,
                      const double *v, int d, int n) noexcept nogil:
    # The reference's direct path accumulates the last term coordinate first.
    cdef double a = 0, b = 0, c = 0, norm, y
    cdef int i, k
    for i in range(n):
        a += s[i]
        norm = 0
        for k in range(d):
            y = Y[<size_t> k * n + i]
            norm += y * y
        b += norm * s[i]
    for k in range(d):
        for i in range(n):
            c += Y[<size_t> k * n + i] * v[<size_t> k * n + i]
    return a + 2 * b * p.quad[0] - 2 * c * p.quad[0]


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
            return -1
        h2.print_timers = 0
        h2.print_dbginfo = 0
        h2.root_enbox = self._root_enbox(Y, n)
        if h2.root_enbox == NULL:
            H2P_destroy(&h2)
            return -1
        width = h2.root_enbox[self.n_dim]
        if not isfinite(width):
            H2P_destroy(&h2)
            return -2
        # H2Pack pads children by 2e-12, so widths converge to 4e-12.
        # Stop above that fixed point and bound depth for coincident points.
        min_width = max(8e-12, width / (1 << 30))
        if width <= min_width:
            H2P_destroy(&h2)
            return 0
        H2P_partition_points(h2, n, Y, 100, min_width)
        if h2.n_leaf_node <= 0:
            H2P_destroy(&h2)
            return -1
        if h2.max_level <= 2:
            H2P_destroy(&h2)
            return 0
        # A stopped leaf can exceed the normal 100-point limit. Bound the
        # dense scratch block to 32 MiB per thread rather than allocating N².
        for i in range(h2.n_leaf_node):
            node = h2.height_nodes[i]
            if h2.pt_cluster[2 * node + 1] - h2.pt_cluster[2 * node] >= 2048:
                H2P_destroy(&h2)
                return 0
        pp = self._proxy_points(h2)
        if pp == NULL:
            H2P_destroy(&h2)
            return -1
        # Just-in-time B and D blocks: the matrix serves one product
        H2P_build(h2, pp, 1, &self.kp, _kernel_eval, _kernel_bimv, bimv_flop)
        if h2.n_UJ <= 0:
            H2P_destroy(&h2)
            return -1
        out[0] = h2
        return 0

    cdef double _evaluate(self, const double *Y, int n, int threads, double *s,
                          double *v, const double *ones, int *used_h2) noexcept nogil:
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
            for i in prange(n, schedule="static", num_threads=threads):
                _direct_row(&self.kp, Y, d, n, i, s, v)
            return _direct_z(&self.kp, Y, s, v, d, n)

        inputs[0] = ones
        outputs[0] = s
        for k in range(d):
            inputs[k + 1] = Y + <size_t> k * n
            outputs[k + 1] = v + <size_t> k * n
        status = tsne_h2_matmul(h2, d + 1, inputs, outputs, &scratch)
        tsne_h2_matmul_free(&scratch)
        H2P_destroy(&h2)
        if status != 0:
            return -1
        for i in prange(n, schedule="static", num_threads=threads):
            s[i] -= 1.0
            for k in range(d):
                v[<size_t> k * n + i] -= Y[<size_t> k * n + i]
        return _normalization(&self.kp, Y, s, v, d, n, threads)

    def repulsion(self, const double[:, ::1] embedding not None, int n_jobs=1):
        """Return the normalized force, Z and the off-diagonal products."""
        cdef int d = self.n_dim, previous, used_h2 = 0
        if embedding.shape[0] > 2147483647 // d:
            raise OverflowError("Embedding exceeds H2Pack's integer index range.")
        cdef int n = embedding.shape[0]
        if n < 2 or embedding.shape[1] != d or n_jobs < 1:
            raise ValueError("Invalid H2 embedding shape or thread count.")
        if not np.isfinite(embedding).all():
            raise ValueError("H2 requires finite coordinates.")
        cdef const double[:, ::1] y = np.ascontiguousarray(np.asarray(embedding).T)
        cdef double[::1] s = np.empty(n)
        cdef double[:, ::1] v = np.empty((d, n))
        cdef double[::1] ones = np.ones(n)
        cdef double[:, ::1] force = np.empty((n, d))
        cdef double z, inv_z
        cdef int i, k
        with _native_lock:
            previous = openmp.omp_get_max_threads()
            try:
                openmp.omp_set_num_threads(n_jobs)
                if n >= MIN_H2_POINTS:
                    self._prepare_proxies()
                with nogil:
                    z = self._evaluate(&y[0, 0], n, n_jobs, &s[0], &v[0, 0], &ones[0], &used_h2)
            finally:
                openmp.omp_set_num_threads(previous)
        if not isfinite(z) or z <= 0:
            raise RuntimeError("H2 failed to compute a positive, finite normalization.")
        inv_z = 1.0 / z
        for i in prange(n, nogil=True, schedule="static", num_threads=n_jobs):
            for k in range(d):
                force[i, k] = (y[k, i] * s[i] - v[k, i]) * inv_z
        return np.asarray(force), z, np.asarray(s), np.asarray(v).T, bool(used_h2)

    def __call__(self, embedding, P, dof, n_jobs=1, should_eval_error=False, **_):
        gradient, sum_Q = self.repulsion(embedding, n_jobs)[:2]
        gradient *= -1
        sum_P, error, _ = _tsne.estimate_positive_gradient_nn(
            P.indices, P.indptr, P.data, embedding, embedding, gradient, dof,
            num_threads=n_jobs, should_eval_error=should_eval_error,
        )
        if should_eval_error:
            error += sum_P * np.log(sum_Q + EPSILON)
        return GradientResult(error=error, gradient=gradient, dof_grad=0.0)
