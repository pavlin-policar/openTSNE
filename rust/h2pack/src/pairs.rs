//! Sums over pairs of points in two leaves, and over pairs of a point in a leaf and a point of
//! a skeleton.
//!
//! The coordinates of a leaf are relative to the center of its box, and so are those of a
//! skeleton. This keeps the differences of near points exact to rounding in either precision,
//! however far from the origin the box is.
//!
//! Sums lie in one slice, one column after the other: Σ K, then for each dimension
//! Σ K (x - y) for a point x of a leaf, or Σ K y for a point of a skeleton.
//!
//! Leaves are small, so what is left of a row after its last whole vector would take as long as
//! the vectors. Instead, each column of a [`Leaf`] ends with points that are so far away that
//! what they add is 0 next to anything else.

use std::array;
use std::ops::Range;

use crate::kernel::{CHUNK, Kernel, Places};
use crate::real::Real;
use crate::simd::{Simd, dispatch, sum};

/// The values after each column of a leaf, for vectors that start at its last point
const PADDING: usize = 7;
/// The coordinates of points that are no points. Their squares are no more than `Real::LARGEST`.
const FAR_AWAY: f64 = 1e18;

/// The length of a column with the values of `n` points.
pub(crate) fn padded(n: usize) -> usize {
    n + PADDING
}

/// The points of a leaf.
#[derive(Clone, Copy)]
pub(crate) struct Leaf<'a, T, const D: usize> {
    /// Columns of `padded(n)` coordinates
    places: Places<'a, T, D>,
    n: usize,
}

impl<'a, T: Real, const D: usize> Leaf<'a, T, D> {
    /// `D` columns that `fill` has written.
    pub(crate) fn new(values: &'a [T], n: usize) -> Self {
        assert_eq!(values.len(), D * padded(n));
        Self { places: array::from_fn(|d| &values[d * padded(n)..][..padded(n)]), n }
    }

    /// Write a column with these coordinates.
    pub(crate) fn fill(column: &mut [T], coordinates: impl Iterator<Item = T>) {
        let mut rest = column.iter_mut();
        for (to, x) in rest.by_ref().zip(coordinates.chain([T::of(FAR_AWAY); PADDING])) {
            *to = x;
        }
    }

    /// The sums of the coordinates
    fn sums(&self) -> [f64; D] {
        self.points().map(|x| x.iter().map(|v| v.wide()).sum())
    }

    /// Add n and n (x + shift) - Σ y for each point x, with `n` points y of these `sums`.
    fn add_flat(&self, n: usize, sums: [f64; D], shift: [T; D], out: &mut [T]) {
        let n = n as f64;
        out[..self.n].iter_mut().for_each(|out| *out += T::of(n));
        for (d, x) in self.points().iter().enumerate() {
            let rest = n * shift[d].wide() - sums[d];
            for (out, x) in out[(d + 1) * padded(self.n)..].iter_mut().zip(*x) {
                *out += T::of(n * x.wide() + rest);
            }
        }
    }

    /// The points without what follows them.
    pub(crate) fn points(&self) -> Places<'a, T, D> {
        self.places.map(|x| &x[..self.n])
    }
}

/// The pairs of points of two different leaves. `shift` is the center of the box of the first
/// less that of the second. Returns Σ M if `with_dof`, otherwise 0.
pub(crate) fn leaf_leaf<T: Real, const D: usize>(
    kernel: Kernel,
    a: Leaf<T, D>,
    shift: [T; D],
    b: Leaf<T, D>,
    [y, z]: [&mut [T]; 2],
    with_dof: bool,
) -> f64 {
    assert!(y.len() == (D + 1) * padded(a.n) && z.len() == (D + 1) * padded(b.n));
    let sums = Points { y: y.as_mut_ptr(), rows: padded(a.n), z: z.as_mut_ptr(), columns: padded(b.n) };
    points::<T, D>(kernel, a.points(), shift, b, sums, false, with_dof)
}

/// The pairs of different points of one leaf. Returns Σ M over i < j if `with_dof`,
/// otherwise 0.
pub(crate) fn within_leaf<T: Real, const D: usize>(
    kernel: Kernel,
    leaf: Leaf<T, D>,
    y: &mut [T],
    with_dof: bool,
) -> f64 {
    assert!(y.len() == (D + 1) * padded(leaf.n));
    let y = y.as_mut_ptr();
    // Both sums may be the same: a row does not read those of the columns
    let sums = Points { y, rows: padded(leaf.n), z: y, columns: padded(leaf.n) };
    points::<T, D>(kernel, leaf.points(), [T::ZERO; D], leaf, sums, true, with_dof)
}

/// The pairs of points of two different leaves so close together that K is 1 for all of them,
/// and M is 0.
pub(crate) fn flat_leaves<T: Real, const D: usize>(
    a: Leaf<T, D>,
    shift: [T; D],
    b: Leaf<T, D>,
    [y, z]: [&mut [T]; 2],
) {
    let [sums_a, sums_b] = [a.sums(), b.sums()];
    a.add_flat(b.n, sums_b, shift, y);
    b.add_flat(a.n, sums_a, shift.map(|v| -v), z);
}

/// The pairs of different points of one such leaf.
pub(crate) fn within_flat_leaf<T: Real, const D: usize>(leaf: Leaf<T, D>, y: &mut [T]) {
    leaf.add_flat(leaf.n, leaf.sums(), [T::ZERO; D], y);
    // Without the points themselves, which only the first column has a term for
    y[..leaf.n].iter_mut().for_each(|y| *y += -T::ONE);
}

/// The pairs of the points of a leaf and those of a skeleton with the coefficients [Σ 1, Σ y]
/// in `x`. `shift` is the center of the leaf less that of the skeleton. The sums of the leaf are
/// in `y` and those of the skeleton in `z`. Returns Σ M weighted with the first coefficients if
/// `with_dof`, otherwise 0.
pub(crate) fn leaf_skeleton<T: Real, const D: usize>(
    kernel: Kernel,
    leaf: Leaf<T, D>,
    shift: [T; D],
    skeleton: Places<T, D>,
    x: &[T],
    [y, z]: [&mut [T]; 2],
    with_dof: bool,
) -> f64 {
    let n = skeleton[0].len();
    assert!(skeleton.iter().all(|x| x.len() == n));
    assert!(x.len() == (D + 1) * n && z.len() == (D + 1) * n && y.len() == (D + 1) * padded(leaf.n));
    let sums = Skeleton { shift, x, y: y.as_mut_ptr(), points: padded(leaf.n), z };
    // The points of the leaf are the columns, since these are taken a vector at a time: there
    // are more of them
    skeleton_points::<T, D>(kernel, skeleton, shift.map(|v| -v), leaf, sums, with_dof)
}

dispatch! {
    fn points<T, const D: usize>(
        kernel: Kernel, rows: Places<T, D>, shift: [T; D], columns: Leaf<T, D>, sums: Points<T>,
        triangle: bool, with_dof: bool,
    ) -> f64 = points_body
}
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn points_body<S: Simd, const D: usize>(
    kernel: Kernel,
    rows: Places<S::Real, D>,
    shift: [S::Real; D],
    columns: Leaf<S::Real, D>,
    sums: Points<S::Real>,
    triangle: bool,
    with_dof: bool,
) -> f64 {
    sweep::<S, D>(kernel, rows, shift, columns, sums, triangle, with_dof)
}

dispatch! {
    fn skeleton_points<T, const D: usize>(
        kernel: Kernel, rows: Places<T, D>, shift: [T; D], columns: Leaf<T, D>, sums: Skeleton<T, D>,
        with_dof: bool,
    ) -> f64 = skeleton_points_body
}
#[inline(always)]
fn skeleton_points_body<S: Simd, const D: usize>(
    kernel: Kernel,
    rows: Places<S::Real, D>,
    shift: [S::Real; D],
    columns: Leaf<S::Real, D>,
    sums: Skeleton<S::Real, D>,
    with_dof: bool,
) -> f64 {
    sweep::<S, D>(kernel, rows, shift, columns, sums, false, with_dof)
}

/// Where the pairs of one row and a range of columns are added to.
trait Sums<S: Simd, const D: usize> {
    /// `kernel` gives K from the place in the range and the squared distance, for a vector that
    /// starts there. `x` is the point of the row in the coordinates of the columns.
    ///
    /// # Safety
    ///
    /// The sums have to be valid for this row and these columns, those of the columns also for
    /// the values after the last one, and `range` has to be among the points.
    unsafe fn add(
        &mut self,
        row: usize,
        x: [S::Real; D],
        columns: Leaf<S::Real, D>,
        range: Range<usize>,
        kernel: impl Fn(usize, S) -> S,
    );

    /// What M is weighted with in a row
    fn weight(&self, row: usize) -> f64;
}

/// Evaluate all pairs, or with `triangle` those of row i and the columns after i. `shift` takes
/// the rows to the coordinates of the columns. Returns the weighted Σ M if `with_dof`,
/// otherwise 0.
#[inline(always)]
fn sweep<S: Simd, const D: usize>(
    kernel: Kernel,
    rows: Places<S::Real, D>,
    shift: [S::Real; D],
    columns: Leaf<S::Real, D>,
    mut sums: impl Sums<S, D>,
    triangle: bool,
    with_dof: bool,
) -> f64 {
    let (m, n) = (rows[0].len(), columns.n);
    let point = |i: usize| -> [S::Real; D] { array::from_fn(|d| rows[d][i] + shift[d]) };
    let first = |i: usize| if triangle { i + 1 } else { 0 };
    if kernel.dof() == 1.0 && !with_dof {
        for i in 0..m {
            let one = S::splat(S::Real::ONE);
            let kernel = |_, r2| {
                let b = one.plus(r2);
                one.over(b.times(b))
            };
            // SAFETY: the functions above check the sizes of what they pass
            unsafe { sums.add(i, point(i), columns, first(i)..n, kernel) };
        }
        return 0.0;
    }

    // Values of K for a few rows at a time, one row after the other
    let mut k = [S::Real::ZERO; CHUNK];
    let mut terms = [S::Real::ZERO; CHUNK];
    let mut total = 0.0;
    for start in (0..n).step_by(CHUNK / 2) {
        let end = (start + CHUNK / 2).min(n);
        let range = |i: usize| first(i).clamp(start, end)..end;
        // In whole vectors
        let size = |i: usize| range(i).len().next_multiple_of(S::LANES);
        let mut i = 0;
        while i < m {
            let (from, mut filled) = (i, 0);
            while i < m && filled + size(i) <= CHUNK {
                let (first, x, to) = (range(i).start, point(i).map(S::splat), &mut k[filled..][..size(i)]);
                for j in (0..to.len()).step_by(S::LANES) {
                    // SAFETY: the size is a multiple of the lanes, and the last vector of columns ends
                    // in the padding
                    unsafe {
                        let difference =
                            |d: usize| x[d].minus(S::load(columns.places[d].as_ptr().add(first + j)));
                        squared_norm::<S, D>(array::from_fn(difference)).store(to.as_mut_ptr().add(j));
                    }
                }
                filled += size(i);
                i += 1;
            }
            kernel.values(&mut k[..filled], if with_dof { &mut terms[..filled] } else { &mut [] });
            let mut start = 0;
            for i in from..i {
                let row = k[start..start + size(i)].as_ptr();
                // SAFETY: as above, and `row` has the values of this row
                unsafe { sums.add(i, point(i), columns, range(i), |j, _| S::load(row.add(j))) };
                if with_dof {
                    // M falls slowly for few degrees of freedom: not to 0 far away
                    let sum: S::Real = sum::<S>(&terms[start..start + range(i).len()]);
                    total += sums.weight(i) * sum.wide();
                }
                start += size(i);
            }
        }
    }
    total
}

/// The sums of the points of two leaves, a column of `rows` and of `columns` values for each.
/// Both may be the same: nothing is read from one while the other changes.
struct Points<T> {
    y: *mut T,
    rows: usize,
    z: *mut T,
    columns: usize,
}

impl<S: Simd, const D: usize> Sums<S, D> for Points<S::Real> {
    #[inline(always)]
    unsafe fn add(
        &mut self,
        row: usize,
        x: [S::Real; D],
        columns: Leaf<S::Real, D>,
        range: Range<usize>,
        kernel: impl Fn(usize, S) -> S,
    ) {
        let (start, n) = (range.start, range.len());
        assert!(range.end <= columns.n);
        let columns = columns.places.map(|x| x[start..].as_ptr());
        let wide_x = x.map(S::splat);
        let (mut wide_s, mut wide_g) = (S::splat(S::Real::ZERO), [S::splat(S::Real::ZERO); D]);
        let mut j = 0;
        // SAFETY: a vector from before the last point on ends in the padding; the rest is the
        // caller's
        unsafe {
            let z: [*mut S::Real; 4] = array::from_fn(|d| self.z.wrapping_add(d * self.columns + start));
            while j < n {
                let difference: [S; D] = array::from_fn(|d| wide_x[d].minus(S::load(columns[d].add(j))));
                let k = kernel(j, squared_norm(difference));
                wide_s = wide_s.plus(k);
                S::load(z[0].add(j)).plus(k).store(z[0].add(j));
                for d in 0..D {
                    wide_g[d] = k.mul_add(difference[d], wide_g[d]);
                    let to = z[d + 1].add(j);
                    k.mul_sub_from(difference[d], S::load(to)).store(to);
                }
                j += S::LANES;
            }
            let y = self.y.add(row);
            *y += wide_s.sum();
            for (d, sum) in wide_g.iter().enumerate() {
                *y.add((d + 1) * self.rows) += sum.sum();
            }
        }
    }

    #[inline(always)]
    fn weight(&self, _: usize) -> f64 {
        1.0
    }
}

/// The sums of the places of a skeleton, the rows, and of the points of a leaf.
struct Skeleton<'a, T, const D: usize> {
    /// Takes the points of the leaf to the coordinates of the skeleton
    shift: [T; D],
    /// The coefficients of the skeleton
    x: &'a [T],
    y: *mut T,
    points: usize,
    z: &'a mut [T],
}

impl<S: Simd, const D: usize> Sums<S, D> for Skeleton<'_, S::Real, D> {
    /// For the point p of the leaf and the coefficients m and f of the row, K m goes to the
    /// point, and K (m p - f) for each dimension.
    #[inline(always)]
    unsafe fn add(
        &mut self,
        row: usize,
        x: [S::Real; D],
        columns: Leaf<S::Real, D>,
        range: Range<usize>,
        kernel: impl Fn(usize, S) -> S,
    ) {
        let rows = self.x.len() / (D + 1);
        let (start, n) = (range.start, range.len());
        assert!(range.end <= columns.n);
        let columns = columns.places.map(|x| x[start..].as_ptr());
        let mass = self.x[row];
        // Of p in the coordinates of the leaf, m p + (m shift - f)
        let rest: [S::Real; D] = array::from_fn(|d| mass * self.shift[d] + -self.x[(d + 1) * rows + row]);
        let (wide_x, wide_mass, wide_rest) = (x.map(S::splat), S::splat(mass), rest.map(S::splat));
        let (mut wide_s, mut wide_f) = (S::splat(S::Real::ZERO), [S::splat(S::Real::ZERO); D]);
        let mut j = 0;
        // SAFETY: a vector from before the last point on ends in the padding; the rest is the
        // caller's
        unsafe {
            let y: [*mut S::Real; 4] = array::from_fn(|d| self.y.wrapping_add(d * self.points + start));
            while j < n {
                let point: [S; D] = array::from_fn(|d| S::load(columns[d].add(j)));
                let k = kernel(j, squared_norm::<S, D>(array::from_fn(|d| wide_x[d].minus(point[d]))));
                wide_s = wide_s.plus(k);
                k.mul_add(wide_mass, S::load(y[0].add(j))).store(y[0].add(j));
                for d in 0..D {
                    wide_f[d] = k.mul_add(point[d], wide_f[d]);
                    let to = y[d + 1].add(j);
                    k.mul_add(point[d].mul_add(wide_mass, wide_rest[d]), S::load(to)).store(to);
                }
                j += S::LANES;
            }
            let s = wide_s.sum();
            self.z[row] += s;
            for d in 0..D {
                self.z[(d + 1) * rows + row] += wide_f[d].sum() + s * self.shift[d];
            }
        }
    }

    #[inline(always)]
    fn weight(&self, row: usize) -> f64 {
        self.x[row].wide()
    }
}

#[inline(always)]
fn squared_norm<S: Simd, const D: usize>(x: [S; D]) -> S {
    let mut sum = x[0].times(x[0]);
    for v in &x[1..] {
        sum = v.mul_add(*v, sum);
    }
    sum
}
