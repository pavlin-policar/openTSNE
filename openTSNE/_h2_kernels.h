/* Kernel rows of the H2 repulsion, for _h2.pyx.

   At degrees of freedom other than 1 the kernels need a logarithm and an exponential per
   pair of points, and one call of the math library per pair costs several times the rest
   of the row. h2_log and h2_exp use nothing but arithmetic and operations on the bits, so
   every compiler can turn a loop over them into vector instructions, with SSE2 or NEON and
   up. Both are within 3 units in the last place. macOS has array functions of its own in
   Accelerate, which are part of the system and somewhat faster still. */
#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

#define H2_CHUNK 256

typedef union { double d; uint64_t u; } h2_bits;

/* a * b + c, in one instruction where there is one: the build turns off the contraction of
   expressions, and without it the polynomials take twice as long */
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA) || defined(__aarch64__)
#define H2_FMA(a, b, c) fma(a, b, c)
#else
#define H2_FMA(a, b, c) ((a) * (b) + (c))
#endif

/* log(u) for u >= 1, after fdlibm's e_log.c: u = 2^k (1 + f) with 1 + f in
   [sqrt(1/2), sqrt(2)) */
static inline double h2_log(double u) {
    h2_bits b, m, k;
    b.d = u;
    k.u = (b.u - 0x3FE6A09E667F3BCDull) >> 52;
    m.u = b.u - (k.u << 52);
    /* The integer k as a double: the low bits of 2^52 + k hold it */
    k.u |= 0x4330000000000000ull;
    const double kd = k.d - 4503599627370496.0;
    const double f = m.d - 1.0;
    const double s = f / (2.0 + f), z = s * s, h = 0.5 * f * f;
    const double w = z * z;
    const double r1 = H2_FMA(w, H2_FMA(w, 1.531383769920937332e-01, 2.222219843214978396e-01),
                             3.999999999940941908e-01);
    const double r2 = H2_FMA(w, H2_FMA(w, H2_FMA(w, 1.479819860511658591e-01, 1.818357216161805012e-01),
                                       2.857142874366239149e-01), 6.666666666666735130e-01);
    const double r = H2_FMA(w, r1, z * r2);
    return kd * 6.93147180369123816490e-01 - ((h - (s * (h + r) + kd * 1.90821492927058770002e-10)) - f);
}

/* exp(y) for y <= 700, with 0 for what would be subnormal: y = k log(2) + r with
   |r| <= log(2) / 2, and the Taylor polynomial of exp(r) */
static inline double h2_exp(double y) {
    h2_bits t, scale;
    /* Adding 1.5 * 2^52 rounds to an integer, which the low bits of the sum then hold */
    t.d = y * 1.44269504088896338700e+00 + 6755399441055744.0;
    const double kd = t.d - 6755399441055744.0;
    const double r = H2_FMA(kd, -1.90821492927058770002e-10, H2_FMA(kd, -6.93147180369123816490e-01, y));
    const double r2 = r * r, r4 = r2 * r2;
    scale.u = (t.u + 1023u) << 52;
    /* 1 + r + r² / 2 + ... + r^12 / 12!, in pairs of terms, which do not wait for each other */
    const double p1 = H2_FMA(r2, H2_FMA(r, 1.0 / 6, 1.0 / 2), r);
    const double p2 = H2_FMA(r2, H2_FMA(r, 1.0 / 5040, 1.0 / 720), H2_FMA(r, 1.0 / 120, 1.0 / 24));
    const double p3 = H2_FMA(r2, H2_FMA(r, 1.0 / 39916800, 1.0 / 3628800), H2_FMA(r, 1.0 / 362880, 1.0 / 40320));
    const double p4 = H2_FMA(r4, 1.0 / 479001600, p3);
    const double p = 1.0 + H2_FMA(r4, H2_FMA(r4, p4, p2), p1);
    return y < -708.0 ? 0.0 : p * scale.d;
}

/* t[j] = log(1 + x[j]) for x[j] >= 0 */
static inline void h2_log_row(const double *x, int n, double *t) {
#ifdef __APPLE__
    vvlog1p(t, x, &n);
#else
    int j;
    #pragma omp simd
    for (j = 0; j < n; j++) t[j] = h2_log(1.0 + x[j]);
#endif
}

/* k[j] = exp(a t[j]) */
static inline void h2_exp_row(const double *t, int n, double a, double *k) {
    int j;
#ifdef __APPLE__
    #pragma omp simd
    for (j = 0; j < n; j++) k[j] = a * t[j];
    vvexp(k, k, &n);
#else
    #pragma omp simd
    for (j = 0; j < n; j++) k[j] = h2_exp(a * t[j]);
#endif
}

/* x[j] = c |p - q_j|² for the point p = i of coord0 and the n points q_j from j0 on of
   coord1; coordinates are dimension-major */
static inline void h2_scaled_r2(const double *coord0, int ld0, int i, const double *coord1, int ld1,
                                int j0, int n, int dim, double c, double *x) {
    const double px = coord0[i], py = coord0[(size_t) ld0 + i];
    const double *x1 = coord1 + j0, *y1 = coord1 + (size_t) ld1 + j0;
    int j;
    if (dim == 2) {
        #pragma omp simd
        for (j = 0; j < n; j++) {
            const double dx = px - x1[j], dy = py - y1[j];
            x[j] = c * (dx * dx + dy * dy);
        }
    } else {
        const double pz = coord0[2 * (size_t) ld0 + i];
        const double *z1 = coord1 + 2 * (size_t) ld1 + j0;
        #pragma omp simd
        for (j = 0; j < n; j++) {
            const double dx = px - x1[j], dy = py - y1[j], dz = pz - z1[j];
            x[j] = c * (dx * dx + dy * dy + dz * dz);
        }
    }
}

/* k[j] = (1 + x[j])^a for n <= H2_CHUNK values x[j] >= 0; `unit` says that a is -2 */
static inline void h2_power_row(const double *x, int n, int unit, double a, double *k) {
    if (unit) {
        int j;
        #pragma omp simd
        for (j = 0; j < n; j++) {
            const double b = 1.0 + x[j];
            k[j] = 1.0 / (b * b);
        }
    } else {
        double t[H2_CHUNK];
        h2_log_row(x, n, t);
        h2_exp_row(t, n, a, k);
    }
}

/* The n0 x n1 block of K = (1 + c r²)^a into mat */
static void h2_kernel_rows(const double *coord0, int ld0, int n0, const double *coord1, int ld1, int n1,
                           int dim, int unit, double c, double a, double *mat, int ldm) {
    double x[H2_CHUNK];
    for (int i = 0; i < n0; i++) {
        double *row = mat + (size_t) i * ldm;
        if (unit && dim == 2) {
            /* The common case, dof 1 and so c = 1, without the detour over x */
            const double px = coord0[i], py = coord0[(size_t) ld0 + i], *y1 = coord1 + ld1;
            int j;
            #pragma omp simd
            for (j = 0; j < n1; j++) {
                const double dx = px - coord1[j], dy = py - y1[j];
                const double b = 1.0 + dx * dx + dy * dy;
                row[j] = 1.0 / (b * b);
            }
            continue;
        }
        for (int j0 = 0; j0 < n1; j0 += H2_CHUNK) {
            const int n = n1 - j0 < H2_CHUNK ? n1 - j0 : H2_CHUNK;
            h2_scaled_r2(coord0, ld0, i, coord1, ld1, j0, n, dim, c, x);
            h2_power_row(x, n, unit, a, row + j0);
        }
    }
}

/* The n0 x n1 block of K = (1 + x)^a, x = c r², into mat; returns w0^T M w1 for the block of
   M on the same points. M = q g with q = (1 + x) K and g = log(1 + x) - x / (1 + x), so
   M = K ((1 + x) log(1 + x) - x): next to K, taken as exp(a log(1 + x)), it costs nothing
   but that product. Below x = 1e-3, where the difference of the two terms leaves x²/2 and
   1 + x has lost digits of x, the factor is the series of `_mval`. */
static double h2_kernel_rows_with_dof(const double *coord0, int ld0, int n0, const double *coord1, int ld1,
                                      int n1, int dim, int unit, double c, double a, double *mat, int ldm,
                                      const double *w0, const double *w1) {
    double x[H2_CHUNK], t[H2_CHUNK], total = 0;
    int j;
    for (int i = 0; i < n0; i++) {
        double *row = mat + (size_t) i * ldm;
        double sum = 0;
        for (int j0 = 0; j0 < n1; j0 += H2_CHUNK) {
            const int n = n1 - j0 < H2_CHUNK ? n1 - j0 : H2_CHUNK;
            double *k = row + j0;
            const double *w = w1 + j0;
            h2_scaled_r2(coord0, ld0, i, coord1, ld1, j0, n, dim, c, x);
            h2_log_row(x, n, t);
            if (unit) h2_power_row(x, n, 1, a, k);
            else h2_exp_row(t, n, a, k);
            #pragma omp simd reduction(+:sum)
            for (j = 0; j < n; j++) {
                const double v = x[j];
                const double series = (1.0 + v) * v * v * (0.5 - v * (2.0 / 3.0 - v * (0.75 - v * 0.8)));
                sum += w[j] * k[j] * (v < 1e-3 ? series : (1.0 + v) * t[j] - v);
            }
        }
        total += w0[i] * sum;
    }
    return total;
}
