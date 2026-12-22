//! Products of small matrices with `N` columns at a time. A set of columns lies in one
//! slice, one column after the other.

use std::array;

use crate::simd::{dispatch, mul_add};

/// Entries of a row that are taken together.
const LANES: usize = 4;

/// `N` columns of equal length.
#[inline(always)]
fn columns<const N: usize>(values: &[f64]) -> [&[f64]; N] {
    let length = values.len() / N;
    array::from_fn(|c| &values[c * length..][..length])
}

#[inline(always)]
fn columns_mut<const N: usize>(values: &mut [f64]) -> [&mut [f64]; N] {
    let mut parts = values.chunks_exact_mut((values.len() / N).max(1));
    array::from_fn(|_| parts.next().unwrap_or_default())
}

dispatch! {
    /// y += A x for the row-major A
    pub(crate) fn apply<const N: usize>(a: &[f64], x: &[f64], y: &mut [f64]) = apply_body
}
#[inline(always)]
fn apply_body<const FUSED: bool, const N: usize>(a: &[f64], x: &[f64], y: &mut [f64]) {
    let width = x.len() / N;
    if width == 0 {
        return;
    }
    let (x, mut y) = (columns::<N>(x), columns_mut::<N>(y));
    let wide = x.map(|x| x.as_chunks::<LANES>());
    for (i, row) in a.chunks_exact(width).enumerate() {
        let (row, row_rest) = row.as_chunks::<LANES>();
        let mut sums = [[0.0; LANES]; N];
        for (j, a) in row.iter().enumerate() {
            for c in 0..N {
                let x = &wide[c].0[j];
                for l in 0..LANES {
                    sums[c][l] = mul_add::<FUSED>(a[l], x[l], sums[c][l]);
                }
            }
        }
        for c in 0..N {
            let mut sum = sums[c].iter().sum::<f64>();
            for (a, x) in row_rest.iter().zip(wide[c].1) {
                sum = mul_add::<FUSED>(*a, *x, sum);
            }
            y[c][i] += sum;
        }
    }
}

dispatch! {
    /// y += Aᵀ x for the row-major A
    pub(crate) fn apply_transposed<const N: usize>(a: &[f64], x: &[f64], y: &mut [f64])
    = apply_transposed_body
}
#[inline(always)]
fn apply_transposed_body<const FUSED: bool, const N: usize>(a: &[f64], x: &[f64], y: &mut [f64]) {
    let width = y.len() / N;
    if width == 0 {
        return;
    }
    let (x, y) = (columns::<N>(x), columns_mut::<N>(y));
    for (x, y) in x.into_iter().zip(y) {
        for (row, x) in a.chunks_exact(width).zip(x) {
            for (a, y) in row.iter().zip(&mut *y) {
                *y = mul_add::<FUSED>(*a, *x, *y);
            }
        }
    }
}

dispatch! {
    /// y += A x and z += Aᵀ w for the row-major A, in one pass
    pub(crate) fn apply_both<const N: usize>(a: &[f64], x: &[f64], w: &[f64], y: &mut [f64], z: &mut [f64])
    = apply_both_body
}
#[inline(always)]
fn apply_both_body<const FUSED: bool, const N: usize>(
    a: &[f64],
    x: &[f64],
    w: &[f64],
    y: &mut [f64],
    z: &mut [f64],
) {
    let width = x.len() / N;
    if width == 0 {
        return;
    }
    let (x, w) = (columns::<N>(x), columns::<N>(w));
    let (mut y, mut z) = (columns_mut::<N>(y), columns_mut::<N>(z));
    let rows = a.len() / width;
    // Two rows at a time halve the loads and stores of z
    for i in (0..rows / 2).map(|i| 2 * i) {
        both_rows::<FUSED, N, 2>(a, width, i, &x, &w, &mut y, &mut z);
    }
    if rows % 2 == 1 {
        both_rows::<FUSED, N, 1>(a, width, rows - 1, &x, &w, &mut y, &mut z);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn both_rows<const FUSED: bool, const N: usize, const R: usize>(
    a: &[f64],
    width: usize,
    i: usize,
    x: &[&[f64]; N],
    w: &[&[f64]; N],
    y: &mut [&mut [f64]; N],
    z: &mut [&mut [f64]; N],
) {
    let rows: [&[f64]; R] = array::from_fn(|r| &a[(i + r) * width..][..width]);
    let w: [[f64; R]; N] = array::from_fn(|c| array::from_fn(|r| w[c][i + r]));
    let blocks = width / LANES;
    let mut sums = [[[0.0; LANES]; R]; N];
    {
        let rows: [&[[f64; LANES]]; R] = rows.map(|a| &a.as_chunks().0[..blocks]);
        let x: [&[[f64; LANES]]; N] = array::from_fn(|c| &x[c].as_chunks().0[..blocks]);
        let mut z = z.each_mut().map(|z| &mut z.as_chunks_mut::<LANES>().0[..blocks]);
        for j in 0..blocks {
            for c in 0..N {
                let (x, z) = (&x[c][j], &mut z[c][j]);
                for r in 0..R {
                    let a = &rows[r][j];
                    for l in 0..LANES {
                        sums[c][r][l] = mul_add::<FUSED>(a[l], x[l], sums[c][r][l]);
                        z[l] = mul_add::<FUSED>(a[l], w[c][r], z[l]);
                    }
                }
            }
        }
    }
    for c in 0..N {
        for r in 0..R {
            let mut sum = sums[c][r].iter().sum::<f64>();
            for j in blocks * LANES..width {
                sum = mul_add::<FUSED>(rows[r][j], x[c][j], sum);
                z[c][j] = mul_add::<FUSED>(rows[r][j], w[c][r], z[c][j]);
            }
            y[c][i + r] += sum;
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
