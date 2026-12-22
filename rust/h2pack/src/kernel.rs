use std::ops::Range;

use crate::math::{exp, log1p};
use crate::simd::{Simd, dispatch, dot};

/// Points, one slice per dimension.
pub type Points<'a, const D: usize> = [&'a [f64]; D];

/// Entries that are computed at a time, unless a row is longer.
const CHUNK: usize = 1024;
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
fn unit_block_body<S: Simd, const D: usize>(rows: Points<D>, columns: Points<D>, out: &mut [f64]) {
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

// Loops of their own, so that each has the registers for its constants
dispatch! {
    #[inline(never)]
    fn log1p_all<>(values: &mut [f64]) = log1p_all_body
}
#[inline(always)]
fn log1p_all_body<S: Simd>(values: &mut [f64]) {
    for v in values {
        *v = log1p::<S>(*v);
    }
}
dispatch! {
    #[inline(never)]
    fn exp_all<>(scale: f64, values: &mut [f64]) = exp_all_body
}
#[inline(always)]
fn exp_all_body<S: Simd>(scale: f64, values: &mut [f64]) {
    for v in values {
        *v = exp::<S>(scale * *v);
    }
}

/// Calls `f` with groups of consecutive rows of `n` entries each. A group has about `CHUNK` entries, or one row: enough of them for
/// loops over a group to be worth their start, and few enough to stay in the cache.
#[inline(always)]
fn for_each_group(rows: usize, n: usize, mut f: impl FnMut(Range<usize>)) {
    let group = (CHUNK / n.max(1)).max(1);
    for start in (0..rows).step_by(group) {
        f(start..(start + group).min(rows));
    }
}

#[inline(always)]
fn power_block_body<S: Simd, const D: usize>(dof: f64, rows: Points<D>, columns: Points<D>, out: &mut [f64]) {
    let n = columns[0].len();
    for_each_group(rows[0].len(), n, |group| {
        let out = &mut out[group.start * n..group.end * n];
        for (i, out) in group.zip(out.chunks_exact_mut(n.max(1))) {
            squared_distances(rows.map(|x| x[i]), columns, 1.0 / dof, out);
        }
        log1p_all(out);
        exp_all(-(dof + 1.0), out);
    });
}

#[inline(always)]
fn dof_block_body<S: Simd, const D: usize>(
    dof: f64,
    rows: Points<D>,
    columns: Points<D>,
    row_weights: &[f64],
    column_weights: &[f64],
    out: &mut [f64],
) -> f64 {
    let n = columns[0].len();
    let mut distances = Vec::new();
    let mut terms = Vec::new();
    let mut total = 0.0;
    for_each_group(rows[0].len(), n, |group| {
        let out = &mut out[group.start * n..group.end * n];
        distances.resize(out.len(), 0.0);
        terms.resize(out.len(), 0.0);
        for (i, x) in group.clone().zip(distances.chunks_exact_mut(n.max(1))) {
            squared_distances(rows.map(|x| x[i]), columns, 1.0 / dof, x);
        }
        terms.copy_from_slice(&distances);
        log1p_all(&mut terms);
        if dof == 1.0 {
            for (&x, k) in distances.iter().zip(&mut *out) {
                let b = 1.0 + x;
                *k = 1.0 / (b * b);
            }
        } else {
            out.copy_from_slice(&terms);
            exp_all(-(dof + 1.0), out);
        }
        for ((&x, k), m) in distances.iter().zip(&*out).zip(&mut terms) {
            let b = 1.0 + x;
            // The two terms of b log(b) - x cancel down to x² / 2: below 1e-3, the series of
            // that difference
            let series = b * x * x * (0.5 - x * (2.0 / 3.0 - x * (0.75 - x * 0.8)));
            *m = k * if x < 1e-3 { series } else { b * *m - x };
        }
        for (weight, row) in row_weights[group].iter().zip(terms.chunks_exact(n.max(1))) {
            total += weight * dot::<S>(row, column_weights);
        }
    });
    total
}
