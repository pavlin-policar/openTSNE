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
            }
        }
    }

    #[test]
    fn products_are_those_of_the_definition() {
        check::<f32>();
        check::<f64>();
    }
}
