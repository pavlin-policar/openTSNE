//! Interpolative decomposition: a matrix from a few of its own rows.

use rayon::prelude::*;

use crate::simd::{Simd, dispatch, dot, mul_add};

/// Matrices of at least this many entries are reduced by several threads.
const PARALLEL_ENTRIES: usize = 1 << 17;
/// Entries that a task updates at least
const TASK_ENTRIES: usize = 1 << 14;
/// The squared norm of what is left of a row is kept up to date by subtraction. Once it is
/// this small next to the square of the largest row, rounding has taken too much of it, and it
/// is computed anew.
const SMALLEST_UPDATED: f64 = 1e-10;
/// Squares of norms below this one lose digits, and then become 0.
const SMALLEST_NORM: f64 = 1e-140;

/// Rows J of a matrix A and U with A ≈ U A(J, :).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Decomposition {
    /// J, ascending
    pub skeleton: Vec<usize>,
    /// U, row-major, one column for each entry of J. Its rows J are those of the identity.
    pub basis: Vec<f64>,
}

/// Decompose a row-major `matrix` whose rows have `columns` entries, leaving out what is
/// smaller than `tolerance` times its largest row. Overwrites the matrix.
pub fn decompose(matrix: &mut [f64], columns: usize, tolerance: f64) -> Decomposition {
    let (order, rank) = triangularize(matrix, columns, tolerance);
    let rows = order.len();
    // Where each of the first `rank` rows goes when these are sorted
    let mut sorted: Vec<usize> = (0..rank).collect();
    sorted.sort_unstable_by_key(|&k| order[k]);

    let mut basis = vec![0.0; rows * rank];
    for (column, &k) in sorted.iter().enumerate() {
        basis[order[k] * rank + column] = 1.0;
    }
    // The other rows are combinations of the first: Rᵀ is lower triangular in these, and
    // each other row e solves e R₁₁ᵀ = R₁₂ᵀ
    let (triangle, rest) = matrix.split_at_mut(rank * columns);
    for (row, &target) in rest.chunks_exact_mut(columns.max(1)).zip(&order[rank..]) {
        let row = &mut row[..rank];
        solve(triangle, columns, row);
        for (column, &k) in sorted.iter().enumerate() {
            basis[target * rank + column] = row[k];
        }
    }
    Decomposition { skeleton: sorted.into_iter().map(|k| order[k]).collect(), basis }
}

/// The skeleton of [`decompose`] alone.
pub(crate) fn skeleton(matrix: &mut [f64], columns: usize, tolerance: f64) -> Vec<usize> {
    let (mut order, rank) = triangularize(matrix, columns, tolerance);
    order.truncate(rank);
    order.sort_unstable();
    order
}

/// QR of the transpose with pivoting, in place: each row turns into a column of R. Returns
/// the original indices of the rows in their new order, and how many come before what is
/// left is below the tolerance.
fn triangularize(matrix: &mut [f64], columns: usize, tolerance: f64) -> (Vec<usize>, usize) {
    assert!(columns > 0 && matrix.len().is_multiple_of(columns), "incomplete rows");
    let rows = matrix.len() / columns;
    let parallel = matrix.len() >= PARALLEL_ENTRIES;
    let mut order: Vec<usize> = (0..rows).collect();
    let norms_of = |matrix: &[f64]| -> Vec<f64> {
        if parallel {
            matrix.par_chunks_exact(columns).with_min_len(TASK_ENTRIES.div_ceil(columns)).map(norm).collect()
        } else {
            matrix.chunks_exact(columns).map(norm).collect()
        }
    };
    let mut norms = norms_of(matrix);
    if largest(&norms).1 < SMALLEST_NORM {
        // Neither rows nor coefficients depend on the scale of the matrix
        let entry = matrix.iter().fold(0.0, |max: f64, v| max.max(v.abs()));
        if entry == 0.0 {
            return (order, 0);
        }
        // Twice, since the inverse of a subnormal number overflows
        let scale = 2f64.powi(500).min(1.0 / entry);
        matrix.iter_mut().for_each(|v| *v *= scale);
        matrix.iter_mut().for_each(|v| *v *= 1.0 / (entry * scale));
        norms = norms_of(matrix);
    }
    let first = largest(&norms).1;
    let smallest = tolerance.max((columns as f64).sqrt() * 1e-15) * first;
    let updated = SMALLEST_UPDATED * first * first;

    let full_rank = rows.min(columns);
    for i in 0..full_rank {
        let (pivot, value) = largest(&norms[i..]);
        // Not `value < smallest`, so that a matrix of zeros has rank 0
        if value < smallest || value == 0.0 {
            return (order, i);
        }
        let pivot = i + pivot;
        if pivot != i {
            order.swap(i, pivot);
            norms.swap(i, pivot);
            let (head, tail) = matrix.split_at_mut(pivot * columns);
            head[i * columns..][..columns].swap_with_slice(&mut tail[..columns]);
        }

        let (head, rest) = matrix.split_at_mut((i + 1) * columns);
        let reflector = &mut head[i * columns + i..];
        let length = norm(reflector);
        let diagonal = if reflector[0] > 0.0 { -length } else { length };
        reflector[0] -= diagonal;
        let scale = 1.0 / norm(reflector);
        reflector.iter_mut().for_each(|v| *v *= scale);
        let norms = &mut norms[i + 1..];
        if parallel {
            let task = TASK_ENTRIES.div_ceil(columns - i);
            rest.par_chunks_mut(task * columns)
                .zip(norms.par_chunks_mut(task))
                .for_each(|(rows, norms)| reflect(reflector, rows, columns, i, norms, [smallest, updated]));
        } else {
            reflect(reflector, rest, columns, i, norms, [smallest, updated]);
        }
        reflector.fill(0.0);
        reflector[0] = diagonal;
    }
    (order, full_rank)
}

/// The largest value and the first place it is in.
fn largest(values: &[f64]) -> (usize, f64) {
    values.iter().enumerate().fold((0, 0.0), |best, (i, &v)| if v > best.1 { (i, v) } else { best })
}

dispatch! {
    fn norm<f64:>(values: &[f64]) -> f64 = norm_body
}
#[inline(always)]
fn norm_body<S: Simd<Real = f64>>(values: &[f64]) -> f64 {
    dot::<S>(values, values).sqrt()
}

dispatch! {
    /// Apply the reflection I - 2 h hᵀ to the entries of each row from `start` on, and update
    /// the norm of what is left after `start`. A norm below the first limit becomes 0: such a
    /// row is never a pivot. A square below the second one is computed anew.
    fn reflect<f64:>(h: &[f64], rows: &mut [f64], columns: usize, start: usize, norms: &mut [f64], limits: [f64; 2])
    = reflect_body
}
#[inline(always)]
fn reflect_body<S: Simd<Real = f64>>(
    h: &[f64],
    rows: &mut [f64],
    columns: usize,
    start: usize,
    norms: &mut [f64],
    [smallest, updated]: [f64; 2],
) {
    for (row, norm) in rows.chunks_exact_mut(columns).zip(norms) {
        let row = &mut row[start..];
        let scale = -2.0 * dot::<S>(h, row);
        for (v, h) in row.iter_mut().zip(h) {
            *v = mul_add::<S>(scale, *h, *v);
        }
        if *norm < smallest {
            *norm = 0.0;
            continue;
        }
        let left = *norm * *norm - row[0] * row[0];
        *norm = if left <= updated { dot::<S>(&row[1..], &row[1..]) } else { left }.sqrt();
    }
}

dispatch! {
    /// Solve R x = b in place, with column i of the upper triangular R in row i of `triangle`.
    fn solve<f64:>(triangle: &[f64], columns: usize, b: &mut [f64]) = solve_body
}
#[inline(always)]
fn solve_body<S: Simd<Real = f64>>(triangle: &[f64], columns: usize, b: &mut [f64]) {
    for i in (0..b.len()).rev() {
        let column = &triangle[i * columns..][..=i];
        let x = b[i] / column[i];
        b[i] = x;
        for (b, r) in b[..i].iter_mut().zip(column) {
            *b = mul_add::<S>(-x, *r, *b);
        }
    }
}
