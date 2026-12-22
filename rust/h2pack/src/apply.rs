//! Products of small matrices with `N` columns at a time. A set of columns lies in one
//! slice, one column after the other.

use std::array;

use crate::simd::{Simd, dispatch, mul_add};

dispatch! {
    /// y += A x for the row-major A
    pub(crate) fn apply<const N: usize>(a: &[f64], x: &[f64], y: &mut [f64]) = apply_body
}
#[inline(always)]
fn apply_body<S: Simd, const N: usize>(a: &[f64], x: &[f64], y: &mut [f64]) {
    sweep::<S, N, true, false>(a, x, &[], y, &mut []);
}

dispatch! {
    /// z += Aᵀ w for the row-major A
    pub(crate) fn apply_transposed<const N: usize>(a: &[f64], w: &[f64], z: &mut [f64])
    = apply_transposed_body
}
#[inline(always)]
fn apply_transposed_body<S: Simd, const N: usize>(a: &[f64], w: &[f64], z: &mut [f64]) {
    sweep::<S, N, false, true>(a, &[], w, &mut [], z);
}

dispatch! {
    /// y += A x and z += Aᵀ w for the row-major A, in one pass
    pub(crate) fn apply_both<const N: usize>(a: &[f64], x: &[f64], w: &[f64], y: &mut [f64], z: &mut [f64])
    = apply_both_body
}
#[inline(always)]
fn apply_both_body<S: Simd, const N: usize>(a: &[f64], x: &[f64], w: &[f64], y: &mut [f64], z: &mut [f64]) {
    sweep::<S, N, true, true>(a, x, w, y, z);
}

/// y += A x if `ROWS`, and z += Aᵀ w if `COLUMNS`. The vectors of the other are not used.
#[inline(always)]
fn sweep<S: Simd, const N: usize, const ROWS: bool, const COLUMNS: bool>(
    a: &[f64],
    x: &[f64],
    w: &[f64],
    y: &mut [f64],
    z: &mut [f64],
) {
    let width = if ROWS { x.len() } else { z.len() } / N;
    let rows = if ROWS { y.len() } else { w.len() } / N;
    // What the pointers in `sweep_rows` rely on
    assert_eq!(a.len(), rows * width);
    assert!(!ROWS || (x.len() == N * width && y.len() == N * rows));
    assert!(!COLUMNS || (z.len() == N * width && w.len() == N * rows));
    // Two rows at a time halve the loads of x and the loads and stores of z
    for i in (0..rows / 2).map(|i| 2 * i) {
        // SAFETY: the sizes are those checked above, and rows `i` and `i + 1` are among `rows`
        unsafe { sweep_rows::<S, N, 2, ROWS, COLUMNS>(a, width, rows, i, x, w, y, z) };
    }
    if rows % 2 == 1 {
        // SAFETY: as above
        unsafe { sweep_rows::<S, N, 1, ROWS, COLUMNS>(a, width, rows, rows - 1, x, w, y, z) };
    }
}

/// `sweep` for the `R` rows of A from `i` on.
///
/// # Safety
///
/// `a` has to hold `rows` rows of `width` entries, with `i + R <= rows`. With `ROWS`, `x` and
/// `y` have to hold `N` columns of `width` and of `rows` values, and with `COLUMNS` `z` and `w`.
#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn sweep_rows<S: Simd, const N: usize, const R: usize, const ROWS: bool, const COLUMNS: bool>(
    a: &[f64],
    width: usize,
    rows: usize,
    i: usize,
    x: &[f64],
    w: &[f64],
    y: &mut [f64],
    z: &mut [f64],
) {
    // SAFETY: every place below is column `c < N`, row `i + r < rows` and entry `j < width`
    unsafe {
        let a: [*const f64; R] = array::from_fn(|r| a.as_ptr().add((i + r) * width));
        let weight = |c: usize, r: usize| if COLUMNS { *w.as_ptr().add(c * rows + i + r) } else { 0.0 };
        let weights: [[f64; R]; N] = array::from_fn(|c| array::from_fn(|r| weight(c, r)));
        let wide_weights = weights.map(|w| w.map(S::splat));
        let mut wide_sums = [[S::splat(0.0); R]; N];
        let mut j = 0;
        while j + S::LANES <= width {
            let entries: [S; R] = array::from_fn(|r| S::load(a[r].add(j)));
            for c in 0..N {
                if ROWS {
                    let x = S::load(x.as_ptr().add(c * width + j));
                    for r in 0..R {
                        wide_sums[c][r] = entries[r].mul_add(x, wide_sums[c][r]);
                    }
                }
                if COLUMNS {
                    let to = z.as_mut_ptr().add(c * width + j);
                    let mut value = S::load(to);
                    for r in 0..R {
                        value = entries[r].mul_add(wide_weights[c][r], value);
                    }
                    value.store(to);
                }
            }
            j += S::LANES;
        }
        let mut sums = wide_sums.map(|sums| sums.map(S::sum));
        while j < width {
            for c in 0..N {
                for r in 0..R {
                    let entry = *a[r].add(j);
                    if ROWS {
                        sums[c][r] = mul_add::<S>(entry, *x.as_ptr().add(c * width + j), sums[c][r]);
                    }
                    if COLUMNS {
                        let to = z.as_mut_ptr().add(c * width + j);
                        *to = mul_add::<S>(entry, weights[c][r], *to);
                    }
                }
            }
            j += 1;
        }
        if ROWS {
            for c in 0..N {
                for r in 0..R {
                    *y.as_mut_ptr().add(c * rows + i + r) += sums[c][r];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_are_those_of_the_definition() {
        // Small integers, so that the results are exact
        let value = |i: usize| ((i * 7919) % 13) as f64 - 6.0;
        for rows in 0..6 {
            for width in 0..11 {
                let a: Vec<f64> = (0..rows * width).map(value).collect();
                let x: Vec<f64> = (0..3 * width).map(|i| value(i + 5)).collect();
                let w: Vec<f64> = (0..3 * rows).map(|i| value(i + 3)).collect();
                let (y, z) = (vec![1.0; 3 * rows], vec![2.0; 3 * width]);
                let (mut ax, mut aw) = (y.clone(), z.clone());
                for c in 0..3 {
                    for i in 0..rows {
                        for j in 0..width {
                            ax[c * rows + i] += a[i * width + j] * x[c * width + j];
                            aw[c * width + j] += a[i * width + j] * w[c * rows + i];
                        }
                    }
                }
                let (mut y1, mut z1) = (y.clone(), z.clone());
                apply::<3>(&a, &x, &mut y1);
                apply_transposed::<3>(&a, &w, &mut z1);
                assert_eq!((&y1, &z1), (&ax, &aw));
                let (mut y2, mut z2) = (y, z);
                apply_both::<3>(&a, &x, &w, &mut y2, &mut z2);
                assert_eq!((y2, z2), (ax, aw));
            }
        }
    }
}
