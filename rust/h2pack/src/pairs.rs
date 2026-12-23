//! Sums over pairs of points in two leaves, and over pairs of a point in a leaf and a point of
//! a skeleton.
//!
//! The coordinates of a leaf are relative to the center of its box, and so are those of a
//! skeleton. This keeps the differences of near points exact to rounding in either precision,
//! however far from the origin the box is.
//!
//! The sums of a leaf are Σ K (x - y) for each of its points x, one column for each dimension.
//! Of Σ K, only the total is needed. Those of a skeleton are Σ K and Σ K y for each of its places.
//!
//! Leaves are small, so what is left of a row after its last whole vector would take as long as
//! the vectors. Instead, each column of a [`Leaf`] ends with points that are so far away that
//! what they add is 0 next to anything else. With few degrees of freedom, the kernel falls slowly:
//! this takes a layout that is much smaller than that distance, see [`Real::FAR_AWAY`].

use std::array;
use std::ops::Range;

use crate::kernel::{Kernel, Places};
use crate::real::Real;
use crate::simd::{Simd, dispatch, sum};

/// The length of columns is a multiple of this, which is one of the lanes of every vector.
const PADDING: usize = 16;
/// Rows that are taken at a time: their sums stay in registers, and those of the columns are
/// loaded and stored once for all of them.
const ROWS: usize = 4;
/// Columns whose kernel values are computed at a time, where that takes loops of its own
const COLUMNS: usize = 256;
const ROOM: usize = ROWS * COLUMNS;

/// The length of a column with the values of `n` points.
pub(crate) fn padded(n: usize) -> usize {
    n.next_multiple_of(PADDING)
}

/// The points of a leaf.
#[derive(Clone, Copy)]
pub(crate) struct Leaf<'a, T, const D: usize> {
    /// Columns of `padded(n)` coordinates
    pub(crate) places: Places<'a, T, D>,
    pub(crate) n: usize,
}

/// A few rows and a range of columns, which starts at a multiple of the lanes. Only the rows get
/// their sums if `one_sided`.
#[derive(Clone, Copy)]
struct Block {
    first: usize,
    rows: usize,
    start: usize,
    end: usize,
    one_sided: bool,
}

/// Room for the values of K and M between a few rows and columns. Clearing it for each block
/// would take longer than many blocks do.
pub(crate) struct Buffer<T> {
    k: [T; ROOM],
    m: [T; ROOM],
}

impl<T: Real> Default for Buffer<T> {
    fn default() -> Self {
        Self { k: [T::ZERO; ROOM], m: [T::ZERO; ROOM] }
    }
}

/// Totals over pairs, each counted once.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Totals {
    /// Σ K
    pub(crate) k: f64,
    /// Σ M, or 0 where it was not asked for
    pub(crate) m: f64,
    /// About Σ_i |e_i|² at most, with e_i what rounding the coordinates takes from the sum of
    /// point i. Only of pairs of points, see [`Totals::rounded`]
    pub(crate) lost2: f64,
}

impl Totals {
    pub(crate) fn plus(self, other: Self) -> Self {
        Self { k: self.k + other.k, m: self.m + other.m, lost2: self.lost2 + other.lost2 }
    }

    /// These totals of a block of up to `n` points on a side, whose differences are off by up to
    /// `error`.
    ///
    /// A term K r then is off by about K times this, and the sum of point i by s_i = Σ_j K_ij
    /// times this. Σ s_i² is at most Σ s_i times the largest s_i, which is neither above `n` nor
    /// above the sum over all pairs.
    pub(crate) fn rounded(self, n: usize, error: f64) -> Self {
        Self { lost2: 2.0 * self.k * self.k.min(n as f64) * error * error, ..self }
    }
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
        for (to, x) in rest.by_ref().zip(coordinates.chain([T::of(T::FAR_AWAY); PADDING])) {
            *to = x;
        }
    }

    /// The sums of the coordinates
    fn sums(&self) -> [f64; D] {
        self.points().map(|x| x.iter().map(|v| v.wide()).sum())
    }

    /// Add n (x + shift) - Σ y for each point x, with `n` points y of these `sums`.
    fn add_flat(&self, n: usize, sums: [f64; D], shift: [T; D], out: &mut [T]) {
        let n = n as f64;
        for (d, x) in self.points().iter().enumerate() {
            let rest = n * shift[d].wide() - sums[d];
            for (out, x) in out[d * padded(self.n)..].iter_mut().zip(*x) {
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
/// less that of the second.
pub(crate) fn leaf_leaf<T: Real, const D: usize>(
    kernel: Kernel,
    a: Leaf<T, D>,
    shift: [T; D],
    b: Leaf<T, D>,
    [y, z]: [&mut [T]; 2],
    with_dof: bool,
    buffer: &mut Buffer<T>,
) -> Totals {
    assert!(y.len() == D * padded(a.n) && z.len() == D * padded(b.n));
    // Rows are cheaper than columns if there are few: the last vector of these is not full
    let (rows, columns, shift, y, z) =
        if a.n <= b.n { (a, b, shift, y, z) } else { (b, a, shift.map(|v| -v), z, y) };
    let sums = Points { y: y.as_mut_ptr(), z: z.as_mut_ptr() };
    points::<T, D>(kernel, rows, shift, columns, sums, false, with_dof, buffer)
}

/// The pairs of different points of one leaf.
pub(crate) fn within_leaf<T: Real, const D: usize>(
    kernel: Kernel,
    leaf: Leaf<T, D>,
    y: &mut [T],
    with_dof: bool,
    buffer: &mut Buffer<T>,
) -> Totals {
    assert!(y.len() == D * padded(leaf.n));
    let y = y.as_mut_ptr();
    // Both sums may be the same: those of rows are not read while those of columns change
    points::<T, D>(kernel, leaf, [T::ZERO; D], leaf, Points { y, z: y }, true, with_dof, buffer)
}

/// The pairs of points of two different leaves so close together that K is 1 for all of them,
/// and M is 0.
pub(crate) fn flat_leaves<T: Real, const D: usize>(
    a: Leaf<T, D>,
    shift: [T; D],
    b: Leaf<T, D>,
    [y, z]: [&mut [T]; 2],
) -> Totals {
    let [sums_a, sums_b] = [a.sums(), b.sums()];
    a.add_flat(b.n, sums_b, shift, y);
    b.add_flat(a.n, sums_a, shift.map(|v| -v), z);
    Totals { k: a.n as f64 * b.n as f64, ..Totals::default() }
}

/// The pairs of different points of one such leaf.
pub(crate) fn within_flat_leaf<T: Real, const D: usize>(leaf: Leaf<T, D>, y: &mut [T]) -> Totals {
    leaf.add_flat(leaf.n, leaf.sums(), [T::ZERO; D], y);
    Totals { k: 0.5 * leaf.n as f64 * (leaf.n as f64 - 1.0), ..Totals::default() }
}

/// The pairs of the points of a leaf and those of a skeleton with the coefficients [Σ 1, Σ y]
/// in `x`. `shift` is the center of the leaf less that of the skeleton. The sums of the leaf are
/// in `y` and those of the skeleton in `z`. The totals are weighted with the first coefficients.
#[allow(clippy::too_many_arguments)]
pub(crate) fn leaf_skeleton<T: Real, const D: usize>(
    kernel: Kernel,
    leaf: Leaf<T, D>,
    shift: [T; D],
    skeleton: Places<T, D>,
    x: &[T],
    [y, z]: [&mut [T]; 2],
    with_dof: bool,
    buffer: &mut Buffer<T>,
) -> Totals {
    let n = skeleton[0].len();
    assert!(skeleton.iter().all(|x| x.len() == n));
    assert!(x.len() == (D + 1) * n && z.len() == (D + 1) * n && y.len() == D * padded(leaf.n));
    skeleton_points::<T, D>(kernel, skeleton, leaf, shift, x, y, z, with_dof, buffer)
}

/// The sums of the points of two leaves, `D` columns for each. Both may be the same.
#[derive(Clone, Copy)]
struct Points<T> {
    y: *mut T,
    z: *mut T,
}

dispatch! {
    fn points<T, const D: usize>(
        kernel: Kernel, rows: Leaf<T, D>, shift: [T; D], columns: Leaf<T, D>, sums: Points<T>,
        triangle: bool, with_dof: bool, buffer: &mut Buffer<T>,
    ) -> Totals = points_body
}
/// All pairs, or with `triangle` those of different points of one leaf. `shift` takes the rows to
/// the coordinates of the columns.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn points_body<S: Simd, const D: usize>(
    kernel: Kernel,
    rows: Leaf<S::Real, D>,
    shift: [S::Real; D],
    columns: Leaf<S::Real, D>,
    sums: Points<S::Real>,
    triangle: bool,
    with_dof: bool,
    buffer: &mut Buffer<S::Real>,
) -> Totals {
    let rows = Rows::<S, D> { kernel, points: rows, shift, columns, sums, with_dof };
    // No closures for what is large: the compiler could leave them as functions, without the
    // instruction set of this one
    if kernel.dof() == 1.0 && !with_dof {
        rows.sweep::<true>(triangle, buffer)
    } else {
        rows.sweep::<false>(triangle, buffer)
    }
}

struct Rows<'a, S: Simd, const D: usize> {
    kernel: Kernel,
    points: Leaf<'a, S::Real, D>,
    shift: [S::Real; D],
    columns: Leaf<'a, S::Real, D>,
    sums: Points<S::Real>,
    with_dof: bool,
}

impl<S: Simd, const D: usize> Rows<'_, S, D> {
    /// Go through the rows. `UNIT` is for one degree of freedom, without M.
    #[inline(always)]
    fn sweep<const UNIT: bool>(&self, triangle: bool, buffer: &mut Buffer<S::Real>) -> Totals {
        let (m, n) = (self.points.n, self.columns.n);
        // Those of blocks that have each pair twice, and the others
        let (mut twice, mut totals) = (Totals::default(), Totals::default());
        // Next to the diagonal are square blocks of whole vectors, which have each pair twice
        let block = if triangle { ROWS.max(S::LANES) } else { m.max(1) };
        for start in (0..m).step_by(block) {
            let end = (start + block).min(m);
            for first in (start..end).step_by(ROWS) {
                let rows = ROWS.min(end - first);
                if triangle {
                    let block = Block { first, rows, start, end, one_sided: true };
                    twice = twice.plus(self.block::<UNIT>(block, buffer));
                }
                let rest = if triangle { end..n } else { 0..n };
                for start in rest.clone().step_by(COLUMNS) {
                    let end = (start + COLUMNS).min(n);
                    let block = Block { first, rows, start, end, one_sided: false };
                    totals = totals.plus(self.block::<UNIT>(block, buffer));
                }
            }
        }
        totals.plus(Totals { k: 0.5 * twice.k, m: 0.5 * twice.m, ..twice })
    }

    /// Add the pairs of a block. Returns their totals.
    #[inline(always)]
    fn block<const UNIT: bool>(&self, block: Block, buffer: &mut Buffer<S::Real>) -> Totals {
        if UNIT {
            let kernel = |_, _, difference: [S; D]| {
                let mut b = S::splat(S::Real::ONE);
                for v in difference {
                    b = v.mul_add(v, b);
                }
                let q = b.reciprocal();
                q.times(q)
            };
            return Totals { k: self.apply(block, kernel), ..Totals::default() };
        }
        let (n, row) = (block.end - block.start, block.rows * S::LANES);
        let size = row * n.div_ceil(S::LANES);
        let k = &mut buffer.k[..size];
        let m = &mut buffer.m[..if self.with_dof { size } else { 0 }];
        self.fill(block, k);
        self.kernel.values(k, m);
        // M falls slowly for few degrees of freedom: not to 0 far away
        let left = n % S::LANES;
        if self.with_dof && left > 0 {
            for row in m[size - row..].chunks_exact_mut(S::LANES) {
                row[left..].fill(S::Real::ZERO);
            }
        }
        // SAFETY: these are the values of this block
        let kernel =
            |v: usize, r: usize, _: [S; D]| unsafe { S::load(k.as_ptr().add(v * row + r * S::LANES)) };
        Totals { k: self.apply(block, kernel), m: sum::<S>(m).wide(), ..Totals::default() }
    }

    /// Write the squared distances of a block: vector after vector of columns, for each the rows.
    #[inline(always)]
    fn fill(&self, block: Block, to: &mut [S::Real]) {
        let x: [[S; D]; ROWS] = self.wide_points(block.first, block.rows);
        for (to, j) in to.chunks_exact_mut(block.rows * S::LANES).zip((block.start..).step_by(S::LANES)) {
            let places = self.columns.places.map(|x| &x[j..][..S::LANES]);
            for (to, x) in to.chunks_exact_mut(S::LANES).zip(&x) {
                // SAFETY: the slices have the size of a vector
                unsafe {
                    let difference = |d: usize| x[d].minus(S::load(places[d].as_ptr()));
                    squared_norm::<S, D>(array::from_fn(difference)).store(to.as_mut_ptr());
                }
            }
        }
    }

    /// A point of the rows in the coordinates of the columns
    #[inline(always)]
    fn point(&self, i: usize) -> [S::Real; D] {
        array::from_fn(|d| self.points.places[d][i] + self.shift[d])
    }

    /// The first `rows` points from `first` on in the coordinates of the columns, the last of them
    /// again for the rest. In a loop: on x86, the compiler left a closure as a function without the
    /// instruction set of its caller.
    #[inline(always)]
    fn wide_points<const R: usize>(&self, first: usize, rows: usize) -> [[S; D]; R] {
        let mut wide = [[S::splat(S::Real::ZERO); D]; R];
        for (r, wide) in wide.iter_mut().enumerate() {
            *wide = self.point(first + r.min(rows - 1)).map(S::splat);
        }
        wide
    }

    #[inline(always)]
    fn apply(&self, block: Block, kernel: impl Fn(usize, usize, [S; D]) -> S + Copy) -> f64 {
        let Block { first, rows, start, end, one_sided } = block;
        assert!(first + rows <= self.points.n && start <= end && end <= self.columns.n);
        // SAFETY: just checked, and the callers of `points` check the size of the sums
        unsafe {
            match (rows, one_sided) {
                (4, false) => self.pairs::<4, true>(first, start..end, kernel),
                (4, true) => self.pairs::<4, false>(first, start..end, kernel),
                (3, false) => self.pairs::<3, true>(first, start..end, kernel),
                (3, true) => self.pairs::<3, false>(first, start..end, kernel),
                (2, false) => self.pairs::<2, true>(first, start..end, kernel),
                (2, true) => self.pairs::<2, false>(first, start..end, kernel),
                (_, false) => self.pairs::<1, true>(first, start..end, kernel),
                (_, true) => self.pairs::<1, false>(first, start..end, kernel),
            }
        }
    }

    /// Add the pairs of `R` rows and a range of columns, to the sums of the columns too if `BOTH`.
    /// Otherwise the columns are those of the rows, from the start of a block that the rows are in.
    /// `kernel` gives K from the number of a vector in the range, that of a row, and the
    /// differences of the points. Returns Σ K.
    ///
    /// # Safety
    ///
    /// The rows and columns have to be there, and the sums valid for them.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    unsafe fn pairs<const R: usize, const BOTH: bool>(
        &self,
        first: usize,
        columns: Range<usize>,
        kernel: impl Fn(usize, usize, [S; D]) -> S,
    ) -> f64 {
        let zero = S::splat(S::Real::ZERO);
        let x: [[S; D]; R] = self.wide_points(first, R);
        let places = self.columns.places.map(<[_]>::as_ptr);
        let (mut total, mut sums) = ([zero; R], [[zero; D]; R]);
        // SAFETY: a vector from before the last point on ends in the padding; the rest is the
        // caller's
        unsafe {
            for (v, j) in columns.step_by(S::LANES).enumerate() {
                let y: [S; D] = array::from_fn(|d| S::load(places[d].add(j)));
                let to: [*mut S::Real; D] =
                    array::from_fn(|d| self.sums.z.wrapping_add(d * self.columns.places[0].len() + j));
                let mut z = if BOTH { to.map(|to| S::load(to)) } else { [zero; D] };
                for r in 0..R {
                    let difference: [S; D] = array::from_fn(|d| x[r][d].minus(y[d]));
                    let k = kernel(v, r, difference);
                    // K of a point and itself is 1, next to which those of a sparse layout are lost
                    let counted = if BOTH { k } else { k.times(all_but::<S>(first + r, j)) };
                    total[r] = total[r].plus(counted);
                    for d in 0..D {
                        sums[r][d] = k.mul_add(difference[d], sums[r][d]);
                        if BOTH {
                            z[d] = k.mul_sub_from(difference[d], z[d]);
                        }
                    }
                }
                if BOTH {
                    for d in 0..D {
                        z[d].store(to[d]);
                    }
                }
            }
            for (r, sums) in sums.iter().enumerate() {
                for (d, sum) in sums.iter().enumerate() {
                    *self.sums.y.add(d * self.points.places[0].len() + first + r) += sum.sum();
                }
            }
        }
        total.iter().map(|v| v.sum().wide()).sum()
    }
}

/// 1 for each of the columns of a vector from `start` on, but 0 for column `i`.
#[inline(always)]
fn all_but<S: Simd>(i: usize, start: usize) -> S {
    let mut ones = [S::Real::ONE; PADDING];
    if (start..start + S::LANES).contains(&i) {
        ones[i - start] = S::Real::ZERO;
    }
    const { assert!(S::LANES <= PADDING) };
    // SAFETY: just checked
    unsafe { S::load(ones.as_ptr()) }
}

dispatch! {
    fn skeleton_points<T, const D: usize>(
        kernel: Kernel, skeleton: Places<T, D>, leaf: Leaf<T, D>, shift: [T; D], x: &[T], y: &mut [T],
        z: &mut [T], with_dof: bool, buffer: &mut Buffer<T>,
    ) -> Totals = skeleton_points_body
}
/// For the point p of the leaf and the coefficients m and f of a place, K (m p - f) goes to the
/// point, and K and K p to the place.
#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn skeleton_points_body<S: Simd, const D: usize>(
    kernel: Kernel,
    skeleton: Places<S::Real, D>,
    leaf: Leaf<S::Real, D>,
    shift: [S::Real; D],
    x: &[S::Real],
    y: &mut [S::Real],
    z: &mut [S::Real],
    with_dof: bool,
    buffer: &mut Buffer<S::Real>,
) -> Totals {
    let (m, stride) = (skeleton[0].len(), padded(leaf.n));
    let zero = S::splat(S::Real::ZERO);
    let mut totals = Totals::default();
    let Buffer { k, m: terms } = buffer;
    for start in (0..leaf.n).step_by(COLUMNS) {
        let end = (start + COLUMNS).min(leaf.n);
        let width = (end - start).next_multiple_of(S::LANES);
        for first in (0..m).step_by(ROWS) {
            // Where there are fewer rows, the last one again without a weight
            let row = |r: usize| (first + r).min(m - 1);
            let is_row = |r: usize| first + r < m;
            let weight = |c: usize, r: usize| if is_row(r) { x[c * m + row(r)] } else { S::Real::ZERO };
            let place: [[S; D]; ROWS] =
                array::from_fn(|r| array::from_fn(|d| S::splat(skeleton[d][row(r)] + -shift[d])));
            let mass: [S; ROWS] = array::from_fn(|r| S::splat(weight(0, r)));
            // Of p in the coordinates of the leaf, m p + (m shift - f)
            let rest: [[S; D]; ROWS] =
                array::from_fn(|r| array::from_fn(|d| S::splat(weight(0, r) * shift[d] + -weight(d + 1, r))));
            // SAFETY: columns are padded to whole vectors
            let point = |j: usize| -> [S; D] {
                array::from_fn(|d| unsafe { S::load(leaf.places[d].as_ptr().add(start + j)) })
            };
            let size = ROWS * width;
            for (v, j) in (0..width).step_by(S::LANES).enumerate() {
                let p = point(j);
                for r in 0..ROWS {
                    let r2 = squared_norm::<S, D>(array::from_fn(|d| place[r][d].minus(p[d])));
                    // SAFETY: there is room for all rows of all vectors
                    unsafe { r2.store(k.as_mut_ptr().add((v * ROWS + r) * S::LANES)) };
                }
            }
            kernel.values(&mut k[..size], if with_dof { &mut terms[..size] } else { &mut [] });
            if with_dof {
                for r in 0..ROWS {
                    // Up to the last point
                    let mut sum = 0.0;
                    for (v, j) in (0..width).step_by(S::LANES).enumerate() {
                        let values = &terms[(v * ROWS + r) * S::LANES..][..S::LANES.min(end - start - j)];
                        sum += values.iter().map(|v| v.wide()).sum::<f64>();
                    }
                    totals.m += sum * weight(0, r).wide();
                }
            }
            let (mut sums, mut moments) = ([zero; ROWS], [[zero; D]; ROWS]);
            for (v, j) in (0..width).step_by(S::LANES).enumerate() {
                let p = point(j);
                let mut scale = zero;
                let mut force = [zero; D];
                for r in 0..ROWS {
                    // SAFETY: as above
                    let k = unsafe { S::load(k.as_ptr().add((v * ROWS + r) * S::LANES)) };
                    sums[r] = sums[r].plus(k);
                    scale = k.mul_add(mass[r], scale);
                    for d in 0..D {
                        moments[r][d] = k.mul_add(p[d], moments[r][d]);
                        force[d] = k.mul_add(rest[r][d], force[d]);
                    }
                }
                for d in 0..D {
                    let to = &mut y[d * stride + start + j..][..S::LANES];
                    // SAFETY: the slice has the size of a vector
                    unsafe {
                        let sum = scale.mul_add(p[d], force[d]).plus(S::load(to.as_ptr()));
                        sum.store(to.as_mut_ptr());
                    }
                }
            }
            for r in 0..ROWS.min(m - first) {
                let sum = sums[r].sum();
                z[first + r] += sum;
                totals.k += sum.wide() * weight(0, r).wide();
                for d in 0..D {
                    z[(d + 1) * m + first + r] += moments[r][d].sum() + sum * shift[d];
                }
            }
        }
    }
    totals
}

#[inline(always)]
fn squared_norm<S: Simd, const D: usize>(x: [S; D]) -> S {
    let mut sum = x[0].times(x[0]);
    for v in &x[1..] {
        sum = v.mul_add(*v, sum);
    }
    sum
}
