//! Bases that all boxes of a level share.
//!
//! Seen from a box width away, the kernel is smooth over a box: a polynomial of low degree
//! stands for it. A box has the same shape as every other one of its level, so one set of
//! places in it, the skeleton, and one polynomial for each of these serve them all, whatever
//! points they hold. For two boxes of a level, the kernel between their skeletons depends on
//! nothing but the offset between the two. None of this depends on the layout, and a fit
//! needs it for a few levels only, so it is kept between evaluations.

use std::any::{Any, TypeId};
use std::array;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use crate::decomposition::{decompose, skeleton};
use crate::expansion::{Expansion, FIELDS};
use crate::kernel::{Kernel, Places};
use crate::pairs::padded;
use crate::panels::Panels;
use crate::real::Real;
use crate::simd::{Simd, dispatch};

/// The errors of the polynomials at most, relative to the tolerance. With these and the errors
/// of the skeletons, forces are within the tolerance.
const POLYNOMIALS: f64 = 0.5;
/// The tolerance that skeletons are selected with, relative to the tolerance
pub(crate) const SKELETONS: f64 = 0.5;
/// Beyond these orders, bases of the points of each box are better.
const LARGEST_ORDER: [usize; 2] = [17, 17];
/// The largest offset between two boxes of a level whose parents are near, in box widths
const LARGEST_OFFSET: i32 = 3;
const OFFSETS: usize = 2 * LARGEST_OFFSET as usize + 1;
/// How much more accurately than to the tolerance sources are selected
const SOURCE_MARGIN: f64 = 0.1;
/// Levels are kept while one of this many of the last layouts has used them. In 3-D, one takes
/// up to hundreds of megabytes, and a fit that learns the degrees of freedom needs new ones for
/// each layout.
const KEPT: u64 = 3;

#[derive(Debug)]
pub(crate) struct Level<T, const D: usize> {
    kernel: Kernel,
    with_dof: bool,
    width: f64,
    /// The products of Chebyshev polynomials that the basis combines, by the degree in each
    /// dimension. Their total degree is below `order`.
    degrees: Vec<[u8; D]>,
    /// Relative to the center of the box
    pub(crate) skeleton: [Vec<f64>; D],
    pub(crate) places: [Vec<T>; D],
    /// Row-major, one row for each of `degrees`, one column for each place of the skeleton
    basis: Vec<f64>,
    /// That and its transpose
    down: Panels<T>,
    up: Panels<T>,
    // What fills these must not use other threads: while it waits for them, its own could take
    // up a task that waits for the same value, and so for itself
    /// For each half in each dimension, the basis at the skeleton of the child
    children: OnceLock<Vec<Step<T>>>,
    /// K, and M with `with_dof`, between the skeletons of two boxes, by offset
    blocks: Vec<OnceLock<[Panels<T>; 2]>>,
}

/// The basis of a node at the skeleton of a child, one row for each place of that.
#[derive(Clone, Debug, Default)]
pub(crate) struct Step<T> {
    pub(crate) down: Panels<T>,
    /// Its transpose
    pub(crate) up: Panels<T>,
}

impl<T: Real> Step<T> {
    pub(crate) fn new(rows: usize, columns: usize, entries: &[f64]) -> Self {
        Self { down: Panels::new(rows, columns, entries), up: Panels::transposed(rows, columns, entries) }
    }

    /// The entries, row-major
    pub(crate) fn entries(&self) -> Vec<f64> {
        let row = |i| (0..self.down.columns()).map(move |j| self.down.entry(i, j).wide());
        (0..self.down.rows()).flat_map(row).collect()
    }
}

/// The offset between two boxes of a level in box widths, and a number for it below
/// `OFFSETS`^D.
fn offset_steps<const D: usize>(offset: [f64; D], width: f64) -> ([i32; D], usize) {
    let steps = offset.map(|v| (v / width).round() as i32);
    debug_assert!(steps.iter().all(|v| v.abs() <= LARGEST_OFFSET));
    (steps, steps.iter().fold(0, |index, v| index * OFFSETS + (v + LARGEST_OFFSET) as usize))
}

/// K between places in one box and the skeleton of another one of its level, by offset.
pub(crate) struct Transfers<'a, const D: usize> {
    level: &'a Level<f64, D>,
    /// Relative to the center of the box
    pub(crate) places: [Vec<f64>; D],
    blocks: Vec<OnceLock<Panels<f64>>>,
}

impl<'a, const D: usize> Transfers<'a, D> {
    pub(crate) fn new(level: &'a Level<f64, D>, places: [Vec<f64>; D]) -> Self {
        Self { level, places, blocks: (0..OFFSETS.pow(D as u32)).map(|_| OnceLock::new()).collect() }
    }

    /// One row for each of the places. `offset` is the center of their box less that of the other.
    pub(crate) fn block(&self, offset: [f64; D]) -> &Panels<f64> {
        let (steps, index) = offset_steps(offset, self.level.width);
        // As for the blocks of a level, this must not use other threads
        self.blocks[index].get_or_init(|| {
            let (rows, columns) = (self.places[0].len(), self.level.rank());
            let mut k = vec![0.0; rows * columns];
            let [places, skeleton] =
                [&self.places, &self.level.skeleton].map(|x| x.each_ref().map(Vec::as_slice));
            let shift = steps.map(|v| f64::from(v) * self.level.width);
            self.level.kernel.shifted_block(places, shift, skeleton, &mut k, &mut []);
            Panels::new(rows, columns, &k)
        })
    }
}

type Key = (TypeId, usize, u64, u64, bool, i32);
type Kept = Result<Arc<dyn Any + Send + Sync>, Arc<Vec<Vec<f64>>>>;
/// How many layouts have asked for levels, and the levels, each with the last to use it
type Levels = (u64, HashMap<Key, (u64, Kept)>);
static LEVELS: Mutex<Option<Levels>> = Mutex::new(None);

fn levels() -> MutexGuard<'static, Option<Levels>> {
    LEVELS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Announce the use of levels by another layout. Drops those that have not been in use lately.
pub(crate) fn begin() {
    let dropped: Vec<Kept> = {
        let mut levels = levels();
        let (now, levels) = levels.get_or_insert_default();
        *now += 1;
        levels.extract_if(|_, (used, _)| *used + KEPT <= *now).map(|(_, (_, level))| level).collect()
    };
    // Without the lock, as this takes a while
    drop(dropped);
}

impl<T: Real, const D: usize> Level<T, D> {
    /// The level of boxes of width 2^`exponent`. Where the kernel falls too fast across a box
    /// for polynomials, these are points that stand for all far from a box around the origin:
    /// what is a basis for the kernel with them is one for the kernel with any others.
    #[allow(clippy::type_complexity)]
    pub(crate) fn get(
        kernel: Kernel,
        tolerance: f64,
        with_dof: bool,
        exponent: i32,
    ) -> Result<Arc<Self>, Arc<Vec<Vec<f64>>>> {
        let key = (TypeId::of::<T>(), D, kernel.dof().to_bits(), tolerance.to_bits(), with_dof, exponent);
        let find = || {
            let mut levels = levels();
            let (now, levels) = levels.get_or_insert_default();
            let (used, level) = levels.get_mut(&key)?;
            *used = *now;
            Some(level.clone())
        };
        // Not built under the lock: a thread waiting for it could be one that this needs. Two
        // threads that both get here build the same level
        let level = find().unwrap_or_else(|| {
            let width = 2f64.powi(exponent);
            let level = match Self::new(kernel, tolerance, with_dof, width) {
                Some(level) => Ok(Arc::new(level) as Arc<dyn Any + Send + Sync>),
                None => Err(Arc::new(selected_sources::<D>(kernel, tolerance, with_dof, width).to_vec())),
            };
            let mut levels = levels();
            let (now, levels) = levels.get_or_insert_default();
            levels.entry(key).or_insert((*now, level)).1.clone()
        });
        level.map(|level| level.downcast().expect("the key has the type"))
    }

    fn new(kernel: Kernel, tolerance: f64, with_dof: bool, width: f64) -> Option<Self> {
        let half = 0.5 * width;
        let sources = sources::<D>(tolerance).map(|x| x.iter().map(|v| v * half).collect::<Vec<_>>());
        // The mirror images of a source, in the axes and the diagonals, have those of its
        // field, so that it is enough to approximate one of them
        let is_first = |i: &usize| {
            (0..D).all(|d| sources[d][*i] >= sources.get(d + 1).map_or(0.0, |x: &Vec<f64>| x[*i]))
        };
        let first: Vec<usize> = (0..sources[0].len()).filter(is_first).collect();
        let first: [Vec<f64>; D] = array::from_fn(|d| first.iter().map(|&i| sources[d][i]).collect());
        // K at places of the box, one row each, and M with these scales
        let sample = |places: &[Vec<f64>; D], sources: &[Vec<f64>; D], scales: &mut Vec<f64>| -> Vec<f64> {
            let n = sources[0].len();
            let size = places[0].len() * n;
            let (mut k, mut m) = (vec![0.0; size], vec![0.0; if with_dof { size } else { 0 }]);
            let [rows, columns] = [places, sources].map(|x| x.each_ref().map(Vec::as_slice));
            kernel.shifted_block(rows, [0.0; D], columns, &mut k, &mut m);
            if !with_dof {
                return k;
            }
            if scales.is_empty() {
                *scales = column_scales(kernel, width, &m, n);
            }
            side_by_side(&k, &m, n, scales)
        };
        let kernels = if with_dof { 2 } else { 1 };

        let tests: [Vec<f64>; D] = {
            let n = [9usize, if tolerance < 1e-4 { 7 } else { 5 }][D - 2];
            array::from_fn(|d| {
                let place = |i: usize| 2.0 * (i / n.pow(d as u32) % n) as f64 / (n - 1) as f64 - 1.0;
                (0..n.pow(D as u32)).map(place).collect()
            })
        };
        let mut scales = Vec::new();
        let expected =
            sample(&tests.each_ref().map(|x| x.iter().map(|v| v * half).collect()), &first, &mut scales);
        let limit = POLYNOMIALS * tolerance * largest(&expected);
        if limit == 0.0 || !limit.is_finite() {
            return None;
        }
        let columns = kernels * first[0].len();
        for order in 2..=LARGEST_ORDER[D - 2] {
            let grid = Expansion::<D>::new(order);
            let nodes: [Vec<f64>; D] =
                array::from_fn(|d| (0..grid.size()).map(|i| grid.node(i)[d] * half).collect());
            let degrees = degrees::<D>(order);
            let values = sample(&nodes, &first, &mut scales);
            let products = products(&degrees, &tests);
            let fitted = coefficients(&grid, &degrees, &values, columns);
            let actual = multiply(&products, &fitted, degrees.len(), columns);
            if !actual.iter().zip(&expected).all(|(a, e)| (a - e).abs() <= limit) {
                continue;
            }

            let mut values = sample(&nodes, &sources, &mut Vec::new());
            let columns = kernels * sources[0].len();
            let selected = decompose(&mut values, columns, SKELETONS * tolerance);
            let rank = selected.skeleton.len();
            let basis = coefficients(&grid, &degrees, &selected.basis, rank);
            let skeleton: [Vec<f64>; D] =
                array::from_fn(|d| selected.skeleton.iter().map(|&i| nodes[d][i]).collect());
            return Some(Self {
                kernel,
                with_dof,
                width,
                degrees,
                places: skeleton.each_ref().map(|x| x.iter().map(|&v| T::of(v)).collect()),
                skeleton,
                down: Panels::new(basis.len() / rank, rank, &basis),
                up: Panels::transposed(basis.len() / rank, rank, &basis),
                basis,
                children: OnceLock::new(),
                blocks: (0..OFFSETS.pow(D as u32)).map(|_| OnceLock::new()).collect(),
            });
        }
        None
    }

    pub(crate) fn rank(&self) -> usize {
        self.places[0].len()
    }

    /// The basis at points of a box, row-major. The coordinates are relative to its center.
    pub(crate) fn at(&self, points: &[Vec<f64>; D]) -> Vec<f64> {
        let scaled = points.each_ref().map(|x| x.iter().map(|v| v * 2.0 / self.width).collect());
        multiply(&products(&self.degrees, &scaled), &self.basis, self.degrees.len(), self.rank())
    }

    /// The basis at the skeleton of a child of the next level, one row for each of its places.
    /// Bit j of `child` is set for the upper half of dimension j.
    pub(crate) fn child(&self, next: &Self, child: usize) -> &Step<T> {
        &self.children.get_or_init(|| {
            let build = |child: usize| {
                let places = array::from_fn(|d| {
                    let center = if child >> d & 1 == 1 { 0.25 } else { -0.25 } * self.width;
                    next.skeleton[d].iter().map(|v| v + center).collect()
                });
                Step::new(next.rank(), self.rank(), &self.at(&places))
            };
            (0..1 << D).map(build).collect()
        })[child]
    }

    /// K and M between the skeletons of two boxes, one row for each place of the first. M is
    /// empty unless the level has it. `offset` is the center of the first box less that of the
    /// second.
    pub(crate) fn block(&self, offset: [f64; D]) -> &[Panels<T>; 2] {
        let (steps, index) = offset_steps(offset, self.width);
        self.blocks[index].get_or_init(|| {
            let size = self.rank() * self.rank();
            let (mut k, mut m) = (vec![0.0; size], vec![0.0; if self.with_dof { size } else { 0 }]);
            let places = self.skeleton.each_ref().map(Vec::as_slice);
            self.kernel.shifted_block(
                places,
                steps.map(|v| f64::from(v) * self.width),
                places,
                &mut k,
                &mut m,
            );
            let rank = self.rank();
            [
                Panels::new(rank, rank, &k),
                if self.with_dof { Panels::new(rank, rank, &m) } else { Panels::default() },
            ]
        })
    }

    /// The coefficients of the points of a leaf: the sums of the basis over them, and with
    /// each coordinate for a weight.
    pub(crate) fn leaf_to_skeleton<const N: usize>(
        &self,
        points: Places<T, D>,
        out: &mut [T],
        scratch: &mut Vec<T>,
    ) {
        scratch.clear();
        scratch.resize(N * self.degrees.len(), T::ZERO);
        up::<T, D, N>(points, T::of(2.0 / self.width), &self.degrees, scratch);
        self.up.add_product::<N>(scratch, [T::ZERO; N], out);
    }

    /// Add the field of the coefficients [Σ K, Σ K y] at the skeleton to the sums [Σ K, Σ K (x - y)]
    /// of the points x of a leaf.
    pub(crate) fn skeleton_to_leaf<const N: usize>(
        &self,
        points: Places<T, D>,
        x: &[T],
        y: &mut [T],
        scratch: &mut Vec<T>,
    ) {
        scratch.clear();
        scratch.resize(N * self.degrees.len(), T::ZERO);
        self.down.add_product::<N>(x, [T::ZERO; N], scratch);
        down::<T, D, N>(points, T::of(2.0 / self.width), &self.degrees, scratch, y);
    }
}

/// The factors for the columns of M that make it as accurate as K, both relative to what they
/// are next to a box of this width. K falls with the distance, and is not needed any better far
/// away. But over a small layout it hardly changes, while M grows with the fourth power of the
/// distance: there, each column gets what it takes to be as large as K.
pub(crate) fn column_scales(kernel: Kernel, width: f64, m: &[f64], columns: usize) -> Vec<f64> {
    let (near_k, near_m) = (kernel.at(width * width), kernel.term_at(width * width));
    let mut largest = vec![near_m.max(1e-200); columns];
    for row in m.chunks_exact(columns) {
        largest.iter_mut().zip(row).for_each(|(max, v)| *max = max.max(*v));
    }
    largest.iter().map(|max| near_k / max).collect()
}

/// The rows of K, each followed by that of M with its columns scaled.
pub(crate) fn side_by_side(k: &[f64], m: &[f64], columns: usize, scales: &[f64]) -> Vec<f64> {
    let rows = k.chunks_exact(columns).zip(m.chunks_exact(columns));
    rows.flat_map(|(k, m)| k.iter().copied().chain(m.iter().zip(scales).map(|(m, scale)| m * scale)))
        .collect()
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |max: f64, v| max.max(v.abs()))
}

/// Points around the box [-1, 1], from one box width away on. What lies beyond them looks like
/// what lies among the last ones.
fn sources<const D: usize>(tolerance: f64) -> [Vec<f64>; D] {
    // Polynomials of a high order need more points to be told apart
    let near = if tolerance < 1e-4 { 8 } else { 6 };
    // Farther away, the kernel changes less with the direction
    shells([(3.0, [9, near]), (4.0, [9, 6]), (5.5, [9, 6]), (8.0, [7, 5]), (14.0, [5, 4]), (30.0, [5, 3])])
}

/// Out of more of these, around a box of this width, some that stand for all, for kernels that
/// fall fast.
pub(crate) fn selected_sources<const D: usize>(
    kernel: Kernel,
    tolerance: f64,
    with_dof: bool,
    width: f64,
) -> [Vec<f64>; D] {
    let points = shells([
        (3.0, [17, 9]),
        (3.5, [15, 8]),
        (4.0, [13, 7]),
        (5.0, [11, 6]),
        (7.0, [9, 5]),
        (14.0, [7, 4]),
        (30.0, [5, 3]),
    ]);
    let points: [Vec<f64>; D] = points.map(|x| x.iter().map(|v| v * 0.5 * width).collect());
    // The kernel with points all over the box, one row for each source
    let n = [13usize, 7][D - 2];
    let place = |i: usize, d: usize| ((i / n.pow(d as u32) % n) as f64 / (n - 1) as f64 - 0.5) * width;
    let inner: [Vec<f64>; D] = array::from_fn(|d| (0..n.pow(D as u32)).map(|i| place(i, d)).collect());
    let mut columns = inner[0].len();
    let mut k = vec![0.0; points[0].len() * columns];
    let mut m = vec![0.0; if with_dof { k.len() } else { 0 }];
    let [rows, inner] = [&points, &inner].map(|x| x.each_ref().map(Vec::as_slice));
    kernel.shifted_block(rows, [0.0; D], inner, &mut k, &mut m);
    if with_dof {
        let mut rows = Vec::with_capacity(2 * k.len());
        for (k, m) in k.chunks_exact(columns).zip(m.chunks_exact(columns)) {
            // The factor of `column_scales` for this source
            let column = [largest(m)];
            let scale = column_scales(kernel, width, &column, 1)[0];
            rows.extend_from_slice(k);
            rows.extend(m.iter().map(|m| m * scale));
        }
        k = rows;
        columns *= 2;
    }
    let selected = skeleton(&mut k, columns, SOURCE_MARGIN * tolerance);
    points.map(|x| selected.iter().map(|&i| x[i]).collect())
}

/// The surfaces of boxes around the origin with these half widths, each with a number of
/// points along an edge, in 2-D and in 3-D.
fn shells<const D: usize, const S: usize>(shells: [(f64, [usize; 2]); S]) -> [Vec<f64>; D] {
    let mut points: [Vec<f64>; D] = array::from_fn(|_| Vec::new());
    for (radius, n) in shells {
        let n = n[D - 2];
        for i in 0..n.pow(D as u32) {
            let place: [usize; D] = array::from_fn(|d| i / n.pow(d as u32) % n);
            if place.iter().any(|&v| v == 0 || v == n - 1) {
                for (x, v) in points.iter_mut().zip(place) {
                    x.push(radius * (2.0 * v as f64 / (n - 1) as f64 - 1.0));
                }
            }
        }
    }
    points
}

fn degrees<const D: usize>(order: usize) -> Vec<[u8; D]> {
    (0..order.pow(D as u32))
        .map(|i| -> [usize; D] { array::from_fn(|d| i / order.pow((D - 1 - d) as u32) % order) })
        .filter(|degrees| degrees.iter().sum::<usize>() < order)
        .map(|degrees| degrees.map(|v| v as u8))
        .collect()
}

/// The products of Chebyshev polynomials at places in [-1, 1], one row for each place.
fn products<const D: usize>(degrees: &[[u8; D]], places: &[Vec<f64>; D]) -> Vec<f64> {
    let mut out = Vec::with_capacity(degrees.len() * places[0].len());
    for i in 0..places[0].len() {
        let values = places.each_ref().map(|places| {
            let (x, mut values) = (places[i], [1.0; TERMS]);
            values[1] = x;
            for k in 2..TERMS {
                values[k] = 2.0 * x * values[k - 1] - values[k - 2];
            }
            values
        });
        out.extend(degrees.iter().map(|k| (0..D).map(|d| values[d][k[d] as usize]).product::<f64>()));
    }
    out
}

/// The coefficients of `degrees` for `columns` functions with these values at the grid, one
/// row for each of the degrees.
fn coefficients<const D: usize>(
    grid: &Expansion<D>,
    degrees: &[[u8; D]],
    values: &[f64],
    columns: usize,
) -> Vec<f64> {
    let mut out = vec![0.0; degrees.len() * columns];
    for start in (0..columns).step_by(FIELDS) {
        let width = FIELDS.min(columns - start);
        let row = |row: &[f64]| array::from_fn(|f| if f < width { row[start + f] } else { 0.0 });
        let mut fields: Vec<[f64; FIELDS]> = values.chunks_exact(columns).map(row).collect();
        grid.fit(&mut fields);
        for (row, k) in out.chunks_exact_mut(columns).zip(degrees) {
            let place = k.iter().fold(0, |place, &k| place * grid.order + k as usize);
            row[start..start + width].copy_from_slice(&fields[place][..width]);
        }
    }
    out
}

/// A B for row-major matrices, with `inner` columns of A.
fn multiply(a: &[f64], b: &[f64], inner: usize, columns: usize) -> Vec<f64> {
    let mut out = vec![0.0; a.len() / inner * columns];
    if columns > 0 {
        for (out, a) in out.chunks_exact_mut(columns).zip(a.chunks_exact(inner)) {
            for (a, b) in a.iter().zip(b.chunks_exact(columns)) {
                for (out, b) in out.iter_mut().zip(b) {
                    *out += a * b;
                }
            }
        }
    }
    out
}

/// Products of a total degree below the largest order: at most 17 · 18 · 19 / 6 in 3-D
const LARGEST_TERMS: usize = 969;
/// Chebyshev polynomials that `values` holds at most
const TERMS: usize = LARGEST_ORDER[0];

/// The Chebyshev polynomials at a vector of coordinates.
#[inline(always)]
fn chebyshev<S: Simd>(x: S, order: usize) -> [S; TERMS] {
    let twice = x.plus(x);
    let mut values = [S::splat(S::Real::ONE); TERMS];
    values[1] = x;
    for k in 2..order {
        values[k] = twice.times(values[k - 1]).minus(values[k - 2]);
    }
    values
}

/// `LANES` values from `i` on, and zeros after the end of the slice.
#[inline(always)]
fn load_part<S: Simd>(values: &[S::Real], i: usize) -> S {
    let part = &values[i..];
    if part.len() >= S::LANES {
        // SAFETY: just checked
        return unsafe { S::load(part.as_ptr()) };
    }
    let mut padded = [S::Real::ZERO; 8];
    padded[..part.len()].copy_from_slice(part);
    // SAFETY: no vector has more than 8 lanes
    unsafe { S::load(padded.as_ptr()) }
}

dispatch! {
    /// Σ_i P_k(x_i) and Σ_i P_k(x_i) x_i over points, into one column each, a row for each P_k
    fn up<T, const D: usize, const N: usize>(points: Places<T, D>, scale: T, degrees: &[[u8; D]], out: &mut [T])
    = up_body
}
#[inline(always)]
fn up_body<S: Simd, const D: usize, const N: usize>(
    points: Places<S::Real, D>,
    scale: S::Real,
    degrees: &[[u8; D]],
    out: &mut [S::Real],
) {
    let (n, terms) = (points[0].len(), degrees.len());
    let order = degrees[degrees.len() - 1][0] as usize + 1;
    // Not cleared beyond the terms in use, which takes longer than a small leaf
    let mut sums = [const { std::mem::MaybeUninit::<[S; N]>::uninit() }; LARGEST_TERMS];
    let sums = &mut sums[..terms];
    for sum in sums.iter_mut() {
        sum.write([S::splat(S::Real::ZERO); N]);
    }
    // SAFETY: these have just been written, and a `MaybeUninit` has the layout of its content
    let sums = unsafe { &mut *(sums as *mut [_] as *mut [[S; N]]) };
    let ones = [S::Real::ONE; 8];
    for i in (0..n).step_by(S::LANES) {
        let x: [S; D] = array::from_fn(|d| load_part::<S>(points[d], i));
        let mass = load_part::<S>(&ones[..S::LANES.min(n - i)], 0);
        let weights: [S; N] = array::from_fn(|c| if c == 0 { mass } else { x[c - 1] });
        let values = x.map(|x| chebyshev(x.times(S::splat(scale)), order));
        for (sums, k) in sums.iter_mut().zip(degrees) {
            let mut product = values[0][k[0] as usize];
            for d in 1..D {
                product = product.times(values[d][k[d] as usize]);
            }
            for (sum, weight) in sums.iter_mut().zip(weights) {
                *sum = product.mul_add(weight, *sum);
            }
        }
    }
    for (k, sums) in sums.iter().enumerate() {
        for (c, sum) in sums.iter().enumerate() {
            out[c * terms + k] = sum.sum();
        }
    }
}

dispatch! {
    /// To columns of `padded` sums, add s = Σ_k P_k(x_i) a_k0 and, for each dimension, x_i s - Σ_k P_k(x_i) a_kd
    fn down<T, const D: usize, const N: usize>(
        points: Places<T, D>, scale: T, degrees: &[[u8; D]], coefficients: &[T], out: &mut [T],
    ) = down_body
}
#[inline(always)]
fn down_body<S: Simd, const D: usize, const N: usize>(
    points: Places<S::Real, D>,
    scale: S::Real,
    degrees: &[[u8; D]],
    coefficients: &[S::Real],
    out: &mut [S::Real],
) {
    let (n, terms) = (points[0].len(), degrees.len());
    assert!(coefficients.len() == N * terms && out.len() == N * padded(n));
    let order = degrees[degrees.len() - 1][0] as usize + 1;
    for i in (0..n).step_by(S::LANES) {
        let x: [S; D] = array::from_fn(|d| load_part::<S>(points[d], i));
        let values = x.map(|x| chebyshev(x.times(S::splat(scale)), order));
        let mut sums = [S::splat(S::Real::ZERO); N];
        for (row, k) in degrees.iter().enumerate() {
            let mut product = values[0][k[0] as usize];
            for d in 1..D {
                product = product.times(values[d][k[d] as usize]);
            }
            for (c, sum) in sums.iter_mut().enumerate() {
                // SAFETY: the size of the coefficients is checked above
                let coefficient = unsafe { *coefficients.get_unchecked(c * terms + row) };
                *sum = product.mul_add(S::splat(coefficient), *sum);
            }
        }
        for (c, sum) in sums.iter().enumerate() {
            let value = if c == 0 { *sum } else { x[c - 1].times(sums[0]).minus(*sum) };
            // After the last point comes room for a vector
            let to = &mut out[c * padded(n) + i..][..S::LANES];
            // SAFETY: the slice has the size of a vector
            unsafe { value.plus(S::load(to.as_ptr())).store(to.as_mut_ptr()) };
        }
    }
}
