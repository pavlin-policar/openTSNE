//! Small matrices that multiply a few columns at a time.

use std::array;

use crate::real::Real;
use crate::simd::{Simd, dispatch};

/// Rows of a panel. A multiple of the lanes of every vector.
const ROWS: usize = 8;
/// Vectors of rows that a pass over the columns takes at most
const VECTORS: usize = 4;

/// A matrix in panels of 8 rows, and in these one column after the other. A product keeps the
/// sums of a panel in registers: they are neither loaded for each column, nor are the lanes of
/// a vector added up for each row.
#[derive(Clone, Debug, Default)]
pub(crate) struct Panels<T> {
    rows: usize,
    columns: usize,
    /// The last panel is filled up with zeros
    entries: Vec<T>,
}

impl<T: Real> Panels<T> {
    /// From the row-major entries.
    pub(crate) fn new<U: Real>(rows: usize, columns: usize, entries: &[U]) -> Self {
        let mut new = Self::default();
        new.fill(rows, columns, |i, j| T::of(entries[i * columns + j].wide()));
        new
    }

    /// The transpose of that.
    pub(crate) fn transposed<U: Real>(rows: usize, columns: usize, entries: &[U]) -> Self {
        let mut new = Self::default();
        new.fill(columns, rows, |i, j| T::of(entries[j * columns + i].wide()));
        new
    }

    /// Replace the matrix by one with these entries.
    #[inline]
    pub(crate) fn fill(&mut self, rows: usize, columns: usize, entry: impl Fn(usize, usize) -> T) {
        (self.rows, self.columns) = (rows, columns);
        self.entries.clear();
        self.entries.reserve_exact(rows.next_multiple_of(ROWS) * columns);
        for start in (0..rows).step_by(ROWS) {
            for j in 0..columns {
                let row = |i| if start + i < rows { entry(start + i, j) } else { T::ZERO };
                self.entries.extend_from_slice(&array::from_fn::<T, ROWS, _>(row));
            }
        }
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn columns(&self) -> usize {
        self.columns
    }

    pub(crate) fn entry(&self, i: usize, j: usize) -> T {
        self.entries[i / ROWS * ROWS * self.columns + j * ROWS + i % ROWS]
    }

    /// Add A x_c + s_c A x_0 to each column c of `y`, with x the `N` columns of `x`, one after
    /// the other. For coefficients [Σ w, Σ w x], this moves the origin of the coordinates by
    /// -s. s_0 has to be 0.
    pub(crate) fn add_product<const N: usize>(&self, x: &[T], shift: [T; N], y: &mut [T]) {
        assert!(x.len() == N * self.columns && y.len() == N * self.rows);
        add_product::<T, N>(self.rows, self.columns, &self.entries, x, shift, y);
    }
}

dispatch! {
    fn add_product<T, const N: usize>(
        rows: usize, columns: usize, entries: &[T], x: &[T], shift: [T; N], y: &mut [T],
    ) = add_product_body
}
#[inline(always)]
fn add_product_body<S: Simd, const N: usize>(
    rows: usize,
    columns: usize,
    entries: &[S::Real],
    x: &[S::Real],
    shift: [S::Real; N],
    y: &mut [S::Real],
) {
    let vectors = ROWS / S::LANES;
    assert!(
        entries.len() == rows.next_multiple_of(ROWS) * columns
            && x.len() == N * columns
            && y.len() == N * rows
    );
    let mut start = 0;
    while start < rows {
        let count = if start + ROWS < rows { (VECTORS / vectors).min(2) } else { 1 };
        // SAFETY: the panels from this one on, all of `x`, and the rows of `y` from `start` on
        // are there, as checked above
        unsafe {
            let (from, to) = (entries.as_ptr().add(start * columns), y.as_mut_ptr().add(start));
            match count * vectors {
                1 => add_rows::<S, N, 1>(from, columns, x.as_ptr(), &shift, to, rows, rows - start),
                2 => add_rows::<S, N, 2>(from, columns, x.as_ptr(), &shift, to, rows, rows - start),
                _ => add_rows::<S, N, 4>(from, columns, x.as_ptr(), &shift, to, rows, rows - start),
            }
        }
        start += count * ROWS;
    }
}

/// The product for the first `V` vectors of rows of the panels from `a` on, of which `left`
/// are in the matrix.
///
/// # Safety
///
/// `a` has to be valid for panels with that many rows, `x` for `N` columns of `columns` values,
/// and `y` for `left` values, `N` times and `stride` apart.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn add_rows<S: Simd, const N: usize, const V: usize>(
    a: *const S::Real,
    columns: usize,
    x: *const S::Real,
    shift: &[S::Real; N],
    y: *mut S::Real,
    stride: usize,
    left: usize,
) {
    let mut sums = [[S::splat(S::Real::ZERO); V]; N];
    // SAFETY: vector v is in panel v * LANES / ROWS, and the rest is the caller's
    unsafe {
        for j in 0..columns {
            let entries: [S; V] = array::from_fn(|v| {
                let row = v * S::LANES;
                S::load(a.add(row / ROWS * ROWS * columns + j * ROWS + row % ROWS))
            });
            for c in 0..N {
                let x = S::splat(*x.add(c * columns + j));
                for v in 0..V {
                    sums[c][v] = entries[v].mul_add(x, sums[c][v]);
                }
            }
        }
        add_sums::<S, N, V>(sums, shift, y, stride, left);
    }
}

/// A matrix whose rows are 0 from some column on, sooner for later rows, in the same panels. Each
/// has as many columns as its rows need.
#[derive(Clone, Debug, Default)]
pub(crate) struct Staircase<T> {
    rows: usize,
    columns: usize,
    /// The columns of each panel, not rising. Panels of zeros at the end are left out
    widths: Vec<usize>,
    entries: Vec<T>,
}

impl<T: Real> Staircase<T> {
    /// Leaves out what is smaller than `limit`, where the shape allows it: for square blocks of
    /// a panel's height as a whole, so that the transpose of a square matrix has the transposed
    /// shape.
    pub(crate) fn new(rows: usize, columns: usize, limit: f64, entry: impl Fn(usize, usize) -> f64) -> Self {
        let width = |start: usize| {
            let row = |i: usize| {
                (0..columns)
                    .rev()
                    .find(|&j| entry(i, j).abs() > limit)
                    .map_or(0, |j| (j + 1).next_multiple_of(ROWS).min(columns))
            };
            (start..(start + ROWS).min(rows)).map(row).max().unwrap_or(0)
        };
        let mut widths: Vec<usize> = (0..rows).step_by(ROWS).map(width).collect();
        for i in (1..widths.len()).rev() {
            widths[i - 1] = widths[i - 1].max(widths[i]);
        }
        widths.truncate(widths.iter().position(|&width| width == 0).unwrap_or(widths.len()));
        let mut entries = Vec::with_capacity(ROWS * widths.iter().sum::<usize>());
        for (panel, &width) in widths.iter().enumerate() {
            for j in 0..width {
                let row =
                    |i| if panel * ROWS + i < rows { T::of(entry(panel * ROWS + i, j)) } else { T::ZERO };
                entries.extend_from_slice(&array::from_fn::<T, ROWS, _>(row));
            }
        }
        Self { rows, columns, widths, entries }
    }

    /// The number of entries that a product takes
    pub(crate) fn size(&self) -> usize {
        self.entries.len()
    }

    /// As for [`Panels::add_product`].
    pub(crate) fn add_product<const N: usize>(&self, x: &[T], shift: [T; N], y: &mut [T]) {
        assert!(x.len() == N * self.columns && y.len() == N * self.rows);
        staircase_product::<T, N>(self, x, shift, y);
    }
}

dispatch! {
    fn staircase_product<T, const N: usize>(a: &Staircase<T>, x: &[T], shift: [T; N], y: &mut [T])
    = staircase_product_body
}
#[inline(always)]
fn staircase_product_body<S: Simd, const N: usize>(
    a: &Staircase<S::Real>,
    x: &[S::Real],
    shift: [S::Real; N],
    y: &mut [S::Real],
) {
    let vectors = ROWS / S::LANES;
    assert!(
        a.entries.len() == ROWS * a.widths.iter().sum::<usize>() && a.widths.len() * ROWS < a.rows + ROWS
    );
    assert!(a.widths.iter().all(|&width| width <= a.columns) && a.widths.is_sorted_by(|a, b| a >= b));
    assert!(x.len() == N * a.columns && y.len() == N * a.rows);
    let mut from = a.entries.as_ptr();
    for (i, widths) in a.widths.chunks(2).enumerate() {
        let start = 2 * i * ROWS;
        // SAFETY: the panels are there, and as wide as checked above
        unsafe {
            let to = y.as_mut_ptr().add(start);
            let (x, left) = (x.as_ptr(), a.rows - start);
            match (widths, vectors) {
                (&[first, second], 1) => {
                    add_steps::<S, N, 1, 2>(from, [first, second], x, a.columns, &shift, to, a.rows, left)
                }
                (&[first, second], 2) => {
                    add_steps::<S, N, 2, 4>(from, [first, second], x, a.columns, &shift, to, a.rows, left)
                }
                (&[first, second], _) => {
                    add_steps::<S, N, 4, 8>(from, [first, second], x, a.columns, &shift, to, a.rows, left)
                }
                (_, 1) => {
                    add_steps::<S, N, 1, 1>(from, [widths[0], 0], x, a.columns, &shift, to, a.rows, left)
                }
                (_, 2) => {
                    add_steps::<S, N, 2, 2>(from, [widths[0], 0], x, a.columns, &shift, to, a.rows, left)
                }
                _ => add_steps::<S, N, 4, 4>(from, [widths[0], 0], x, a.columns, &shift, to, a.rows, left),
            }
            from = from.add(ROWS * widths.iter().sum::<usize>());
        }
    }
}

/// The product for one panel or two, of `P` vectors each and `V` in all, the first with the first
/// of these widths.
///
/// # Safety
///
/// `a` has to be valid for panels of these widths, `x` for `N` columns of `columns` values, and `y`
/// for `left` values, `N` times and `stride` apart.
#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn add_steps<S: Simd, const N: usize, const P: usize, const V: usize>(
    a: *const S::Real,
    widths: [usize; 2],
    x: *const S::Real,
    columns: usize,
    shift: &[S::Real; N],
    y: *mut S::Real,
    stride: usize,
    left: usize,
) {
    let mut sums = [[S::splat(S::Real::ZERO); V]; N];
    // SAFETY: the caller's
    unsafe {
        let second = a.add(widths[0] * ROWS);
        let both = if V > P { widths[1] } else { 0 };
        for j in 0..both {
            let entries: [S; V] = array::from_fn(|v| {
                let panel = if v < P { a } else { second };
                S::load(panel.add(j * ROWS + v % P * S::LANES))
            });
            for c in 0..N {
                let x = S::splat(*x.add(c * columns + j));
                for v in 0..V {
                    sums[c][v] = entries[v].mul_add(x, sums[c][v]);
                }
            }
        }
        for j in both..widths[0] {
            let entries: [S; P] = array::from_fn(|v| S::load(a.add(j * ROWS + v * S::LANES)));
            for c in 0..N {
                let x = S::splat(*x.add(c * columns + j));
                for v in 0..P {
                    sums[c][v] = entries[v].mul_add(x, sums[c][v]);
                }
            }
        }
        add_sums::<S, N, V>(sums, shift, y, stride, left);
    }
}

/// Add sums to `y` as at the end of a product.
///
/// # Safety
///
/// `y` has to be valid for `left` values, `N` times and `stride` apart.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn add_sums<S: Simd, const N: usize, const V: usize>(
    mut sums: [[S; V]; N],
    shift: &[S::Real; N],
    y: *mut S::Real,
    stride: usize,
    left: usize,
) {
    // SAFETY: the caller's
    unsafe {
        for c in 1..N {
            for v in 0..V {
                sums[c][v] = sums[0][v].mul_add(S::splat(shift[c]), sums[c][v]);
            }
        }
        if left >= V * S::LANES {
            for c in 0..N {
                for v in 0..V {
                    let to = y.add(c * stride + v * S::LANES);
                    S::load(to).plus(sums[c][v]).store(to);
                }
            }
        } else {
            let mut part = [S::Real::ZERO; 2 * ROWS];
            for c in 0..N {
                for v in 0..V {
                    sums[c][v].store(part.as_mut_ptr().add(v * S::LANES));
                }
                for i in 0..left {
                    *y.add(c * stride + i) += part[i];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check<T: Real>() {
        // Small integers, so that the results are exact
        let value = |i: usize| T::of(((i * 7919) % 13) as f64 - 6.0);
        for rows in 0..36 {
            for columns in 0..7 {
                let a: Vec<T> = (0..rows * columns).map(value).collect();
                let x: Vec<T> = (0..3 * columns).map(|i| value(i + 5)).collect();
                let shift = [0.0, 3.0, -2.0].map(T::of);
                let mut expected = vec![T::ONE; 3 * rows];
                for i in 0..rows {
                    for j in 0..columns {
                        for c in 0..3 {
                            expected[c * rows + i] +=
                                a[i * columns + j] * (x[c * columns + j] + shift[c] * x[j]);
                        }
                    }
                }
                let panels = Panels::<T>::new(rows, columns, &a);
                let mut y = vec![T::ONE; 3 * rows];
                panels.add_product::<3>(&x, shift, &mut y);
                assert_eq!(y, expected);

                let transposed: Vec<T> = (0..columns)
                    .flat_map(|j| (0..rows).map(move |i| (i, j)))
                    .map(|(i, j)| panels.entry(i, j))
                    .collect();
                let mut y = vec![T::ONE; 3 * rows];
                Panels::<T>::transposed(columns, rows, &transposed).add_product::<3>(&x, shift, &mut y);
                assert_eq!(y, expected);

                // The same entries, but 0 to the right of a diagonal
                let step = |i: usize, j: usize| {
                    if 2 * j + i < 2 * columns { a[i * columns + j].wide() } else { 0.0 }
                };
                let square: Vec<T> =
                    (0..rows * columns).map(|e| T::of(step(e / columns, e % columns))).collect();
                let [mut y, mut expected] = [vec![T::ONE; 3 * rows], vec![T::ONE; 3 * rows]];
                let staircase = Staircase::<T>::new(rows, columns, 0.0, step);
                staircase.add_product::<3>(&x, shift, &mut y);
                Panels::<T>::new(rows, columns, &square).add_product::<3>(&x, shift, &mut expected);
                assert_eq!(y, expected);
                assert!(staircase.size() <= rows.next_multiple_of(ROWS) * columns);
            }
        }
    }

    #[test]
    fn products_are_those_of_the_definition() {
        check::<f32>();
        check::<f64>();
    }
}
