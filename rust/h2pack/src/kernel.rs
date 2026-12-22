use crate::math::{exp, log1p};
use crate::simd::dispatch;

/// Points, one slice per dimension.
pub type Points<'a, const D: usize> = [&'a [f64]; D];

/// Entries of a row that are computed at a time.
const CHUNK: usize = 256;
/// Scaled squared distances are cut here, so that nothing computed from them overflows. K
/// and M are 0 or negligible long before.
const LARGEST: f64 = 1e300;

/// The kernels of the t-SNE gradient at `dof` degrees of freedom. With x = r² / dof for two
/// points at distance r, these are
///
/// - K = (1 + x)^-(dof + 1), which the forces are sums of, and
/// - M = q (log(1 + x) - x / (1 + x)) with q = (1 + x)^-dof, whose sum is the repulsive
///   term of the gradient of the degrees of freedom, up to normalization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kernel {
    dof: f64,
}

impl Kernel {
    /// # Panics
    ///
    /// If `dof` is not positive and finite.
    pub fn new(dof: f64) -> Self {
        assert!(dof > 0.0 && dof.is_finite(), "degrees of freedom have to be positive and finite: {dof}");
        Self { dof }
    }

    pub fn dof(&self) -> f64 {
        self.dof
    }

    /// The block of K on two sets of points, row-major into `out`.
    pub fn block<const D: usize>(&self, rows: Points<D>, columns: Points<D>, out: &mut [f64]) {
        assert_eq!(out.len(), rows[0].len() * columns[0].len());
        if self.dof == 1.0 {
            unit_block(rows, columns, out)
        } else {
            power_block(self.dof, rows, columns, out)
        }
    }

    /// The block of K into `out`. Returns `row_weights`ᵀ M `column_weights` for the block of
    /// M on the same points.
    ///
    /// M is K ((1 + x) log(1 + x) - x), so it takes the logarithm that K's power needs
    /// anyway.
    pub fn block_with_dof<const D: usize>(
        &self,
        rows: Points<D>,
        columns: Points<D>,
        row_weights: &[f64],
        column_weights: &[f64],
        out: &mut [f64],
    ) -> f64 {
        assert_eq!(out.len(), rows[0].len() * columns[0].len());
        assert!(row_weights.len() == rows[0].len() && column_weights.len() == columns[0].len());
        dof_block(self.dof, rows, columns, row_weights, column_weights, out)
    }
}

dispatch! {
    fn unit_block<const D: usize>(rows: Points<D>, columns: Points<D>, out: &mut [f64]) = unit_block_body
}
dispatch! {
    fn power_block<const D: usize>(dof: f64, rows: Points<D>, columns: Points<D>, out: &mut [f64])
    = power_block_body
}
dispatch! {
    fn dof_block<const D: usize>(
        dof: f64, rows: Points<D>, columns: Points<D>, row_weights: &[f64], column_weights: &[f64],
        out: &mut [f64],
    ) -> f64 = dof_block_body
}

/// `scale` times the squared distances of `point` to the columns.
#[inline(always)]
fn squared_distances<const D: usize>(point: [f64; D], columns: Points<D>, scale: f64, out: &mut [f64]) {
    let columns = columns.map(|x| &x[..out.len()]);
    for (j, out) in out.iter_mut().enumerate() {
        let mut sum = 0.0;
        for k in 0..D {
            let difference = point[k] - columns[k][j];
            sum += difference * difference;
        }
        *out = (scale * sum).min(LARGEST);
    }
}

#[inline(always)]
fn unit_block_body<const FUSED: bool, const D: usize>(rows: Points<D>, columns: Points<D>, out: &mut [f64]) {
    let n = columns[0].len();
    let columns = columns.map(|x| &x[..n]);
    for i in 0..rows[0].len() {
        let point = rows.map(|x| x[i]);
        for (j, out) in out[i * n..][..n].iter_mut().enumerate() {
            let mut b = 1.0;
            for k in 0..D {
                let difference = point[k] - columns[k][j];
                b += difference * difference;
            }
            *out = 1.0 / (b * b);
        }
    }
}

#[inline(always)]
fn power_block_body<const FUSED: bool, const D: usize>(
    dof: f64,
    rows: Points<D>,
    columns: Points<D>,
    out: &mut [f64],
) {
    let n = columns[0].len();
    for i in 0..rows[0].len() {
        let point = rows.map(|x| x[i]);
        for (c, out) in out[i * n..][..n].chunks_mut(CHUNK).enumerate() {
            squared_distances(point, columns.map(|x| &x[c * CHUNK..]), 1.0 / dof, out);
            // In two passes: together they hold more constants than there are registers
            for v in &mut *out {
                *v = log1p::<FUSED>(*v);
            }
            for v in out {
                *v = exp::<FUSED>(-(dof + 1.0) * *v);
            }
        }
    }
}

#[inline(always)]
fn dof_block_body<const FUSED: bool, const D: usize>(
    dof: f64,
    rows: Points<D>,
    columns: Points<D>,
    row_weights: &[f64],
    column_weights: &[f64],
    out: &mut [f64],
) -> f64 {
    let n = columns[0].len();
    let mut distances = [0.0; CHUNK];
    let mut terms = [0.0; CHUNK];
    let mut total = 0.0;
    for i in 0..rows[0].len() {
        let point = rows.map(|x| x[i]);
        let mut row = 0.0;
        for (c, out) in out[i * n..][..n].chunks_mut(CHUNK).enumerate() {
            let x = &mut distances[..out.len()];
            squared_distances(point, columns.map(|x| &x[c * CHUNK..]), 1.0 / dof, x);
            let terms = &mut terms[..out.len()];
            for ((&x, k), m) in x.iter().zip(&mut *out).zip(&mut *terms) {
                let b = 1.0 + x;
                let log = log1p::<FUSED>(x);
                *k = log;
                // The two terms of b log(b) - x cancel down to x² / 2: below 1e-3, the
                // series of that difference
                let series = b * x * x * (0.5 - x * (2.0 / 3.0 - x * (0.75 - x * 0.8)));
                *m = if x < 1e-3 { series } else { b * log - x };
            }
            if dof == 1.0 {
                for (&x, k) in x.iter().zip(&mut *out) {
                    let b = 1.0 + x;
                    *k = 1.0 / (b * b);
                }
            } else {
                for k in &mut *out {
                    *k = exp::<FUSED>(-(dof + 1.0) * *k);
                }
            }
            for (k, m) in out.iter().zip(&mut *terms) {
                *m *= k;
            }
            row += dot(terms, &column_weights[c * CHUNK..][..terms.len()]);
        }
        total += row_weights[i] * row;
    }
    total
}

/// A dot product in eight running sums, which the compiler may not introduce by itself:
/// they change the rounding.
#[inline(always)]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut sums = [0.0; 8];
    for (a, b) in a.iter().zip(b) {
        for l in 0..8 {
            sums[l] += a[l] * b[l];
        }
    }
    let rest: f64 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    let [s0, s1, s2, s3, s4, s5, s6, s7] = sums;
    ((s0 + s4) + (s1 + s5)) + ((s2 + s6) + (s3 + s7)) + rest
}
