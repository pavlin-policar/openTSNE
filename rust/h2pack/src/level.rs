//! Bases that all boxes of a level share.
//!
//! Seen from a box width away, the kernel is smooth over a box: a polynomial of low degree
//! stands for it. A box has the same shape as every other one of its level, so the same
//! polynomials serve them all, whatever points they hold. For two boxes of a level, the kernel in
//! polynomials, or in the modes made of them, depends on nothing but the offset between the two.
//! Next to boxes of other sizes and to points, the values at a set of places in the box, the
//! skeleton, take the role of the polynomials. None of this depends on the layout, and a fit needs
//! it for a few levels only, so it is kept between evaluations.

use std::any::{Any, TypeId};
use std::array;
use std::collections::HashMap;
use std::ops::Deref;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use crate::decomposition::{decompose, skeleton};
use crate::expansion::{Expansion, FIELDS};
use crate::kernel::Kernel;
use crate::modes::{Combinations, Modes, offset_index};
use crate::moments::{Columns, Family, MAX_ORDER};
use crate::panels::{Panels, Staircase};
use crate::real::Real;

/// The errors of the polynomials at most, relative to the tolerance. With these and the errors
/// of the skeletons, forces are within the tolerance. In 1-D, those of different boxes cancel less,
/// and higher orders cost next to nothing.
const POLYNOMIALS: [f64; 3] = [0.02, 2.0, 2.0];
/// The tolerance that skeletons are selected with, relative to the tolerance, in 1-D stricter for the
/// same reasons
pub(crate) const SKELETONS: [f64; 3] = [0.005, 0.5, 0.5];
/// Beyond these orders, bases of the points of each box are better.
const LARGEST_ORDER: usize = MAX_ORDER;
/// The largest offset between two boxes of a level whose parents are near, in box widths
pub(crate) const LARGEST_OFFSET: i32 = 3;
pub(crate) const OFFSETS: usize = 2 * LARGEST_OFFSET as usize + 1;
/// How much more accurately than to the tolerance sources are selected
const SOURCE_MARGIN: f64 = 0.1;
/// How many distances sources have in 1-D
const DISTANCES: usize = 48;
/// Levels are kept while one of this many of the last layouts has used them, and others while all
/// take no more than this many bytes. Fits that run at the same time may each need their own. But in
/// 3-D, those of one layout take up to hundreds of megabytes, and a fit that learns the degrees of
/// freedom needs new ones for each.
const KEPT: u64 = 3;
const KEPT_BYTES: usize = 256 << 20;
/// About what each takes besides its numbers. A fit that learns the degrees of freedom leaves
/// levels without any behind, and these add up too
const BYTES_OF_ENTRY: usize = 512;
/// Kernels share bases with that of the nearest of these many degrees of freedom to a factor of
/// two. They only have to be bases, and those of neighbors are as good.
const STEPS_OF_DOF: f64 = 16.0;

/// What boxes of a level share for a kernel.
#[derive(Debug)]
pub(crate) struct Level<T, const D: usize> {
    fit: Arc<Fit<T, D>>,
    kernel: Kernel,
    /// K, and M with `with_dof`, between the modes of two boxes, by the number of their offset.
    /// Empty if not asked for
    blocks: Vec<[Staircase<T>; 2]>,
}

impl<T, const D: usize> Deref for Level<T, D> {
    type Target = Fit<T, D>;

    fn deref(&self) -> &Fit<T, D> {
        &self.fit
    }
}

/// The bases of boxes of a level, for all kernels of about the same degrees of freedom.
#[derive(Debug)]
pub(crate) struct Fit<T, const D: usize> {
    width: f64,
    /// Polynomials in each dimension
    pub(crate) order: usize,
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
    /// From and to the polynomials of the children
    family: OnceLock<Family<T>>,
    /// Only if asked for
    in_modes: Option<Modes<D>>,
    pub(crate) modes: Combinations<T>,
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
    (steps, offset_index(steps))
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

type Key = (TypeId, usize, u64, u64, [bool; 2], i32);
/// A `Level` or a `Fit`, or sources
type Kept = Result<Arc<dyn Any + Send + Sync>, Arc<Vec<Vec<f64>>>>;
#[derive(Default)]
struct Levels {
    /// How many layouts have asked for levels
    now: u64,
    /// The levels, each with the last to use it and about its size in bytes
    kept: HashMap<Key, (u64, usize, Kept)>,
    /// The size of all
    bytes: usize,
}
static LEVELS: Mutex<Option<Levels>> = Mutex::new(None);

fn levels() -> MutexGuard<'static, Option<Levels>> {
    LEVELS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Announce the use of levels by another layout, and drop some that have not been in use lately.
pub(crate) fn begin() {
    let dropped = {
        let mut levels = levels();
        let levels = levels.get_or_insert_default();
        levels.now += 1;
        // Looking for old ones takes a while where there are thousands, so rarely and many at once
        if levels.bytes > KEPT_BYTES { levels.take_old(KEPT_BYTES / 2) } else { Vec::new() }
    };
    // Without the lock, as this takes a while
    drop(dropped);
}

impl Levels {
    /// Take out levels that have not been in use lately, the oldest first, until all others have no
    /// more than `limit` bytes.
    fn take_old(&mut self, limit: usize) -> Vec<Kept> {
        let mut old: Vec<(u64, Key)> = self.kept.iter().map(|(key, (used, ..))| (*used, *key)).collect();
        old.retain(|(used, _)| used + KEPT <= self.now);
        old.sort_unstable_by_key(|(used, _)| *used);
        let mut taken = Vec::new();
        for (_, key) in old {
            if self.bytes <= limit {
                break;
            }
            let (_, bytes, level) = self.kept.remove(&key).expect("the keys are those of the map");
            self.bytes -= bytes;
            taken.push(level);
        }
        taken
    }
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
        with_blocks: bool,
        exponent: i32,
    ) -> Result<Arc<Self>, Arc<Vec<Vec<f64>>>> {
        let flags = [with_dof, with_blocks];
        let key = |of: TypeId, kernel: Kernel| {
            (of, D, kernel.dof().to_bits(), tolerance.to_bits(), flags, exponent)
        };
        let width = 2f64.powi(exponent);
        kept(
            key(TypeId::of::<Self>(), kernel),
            || {
                let steps = (kernel.dof().log2() * STEPS_OF_DOF).round();
                let shared = Kernel::of_bases((steps / STEPS_OF_DOF).exp2());
                let fit = kept(
                    key(TypeId::of::<Fit<T, D>>(), shared),
                    || {
                        Fit::<T, D>::new(shared, tolerance, with_dof, with_blocks, width).ok_or_else(|| {
                            Arc::new(selected_sources::<D>(shared, tolerance, with_dof, width).to_vec())
                        })
                    },
                    |fit| match fit {
                        Ok(fit) => fit.bytes(),
                        Err(sources) => sources.iter().map(|x| size_of_val(&**x)).sum(),
                    },
                )?;
                let blocks =
                    fit.in_modes.as_ref().map(|modes| modes.blocks(kernel, tolerance, with_dof, width));
                Ok(Self { fit, kernel, blocks: blocks.unwrap_or_default() })
            },
            // Sources are those of the fit
            |level| level.as_ref().map_or(0, Self::bytes),
        )
    }

    /// The size of the blocks, without the bases.
    fn bytes(&self) -> usize {
        size_of_val(&*self.blocks)
            + size_of::<T>() * self.blocks.iter().flatten().map(Staircase::size).sum::<usize>()
    }

    /// Whether there are blocks for two boxes that are this far apart.
    pub(crate) fn reaches(&self, offset: [f64; D]) -> bool {
        offset.iter().all(|v| v.abs() < (f64::from(LARGEST_OFFSET) + 0.5) * self.width)
    }

    /// K and M between the modes of two boxes, one row for each mode of the first. M is empty unless
    /// the level has it. `offset` is the center of the first box less that of the second.
    pub(crate) fn block(&self, offset: [f64; D]) -> &[Staircase<T>; 2] {
        &self.blocks[offset_steps(offset, self.width).1]
    }
}

/// What has been kept for a key, or this.
fn kept<V: Send + Sync + 'static>(
    key: Key,
    new: impl FnOnce() -> Result<V, Arc<Vec<Vec<f64>>>>,
    bytes: impl Fn(&Result<V, Arc<Vec<Vec<f64>>>>) -> usize,
) -> Result<Arc<V>, Arc<Vec<Vec<f64>>>> {
    let find = || {
        let mut levels = levels();
        let levels = levels.get_or_insert_default();
        let (used, _, level) = levels.kept.get_mut(&key)?;
        *used = levels.now;
        Some(level.clone())
    };
    // Not built under the lock: a thread waiting for it could be one that this needs. Two threads
    // that both get here build the same
    let level = find().unwrap_or_else(|| {
        let new = new();
        let bytes = BYTES_OF_ENTRY + bytes(&new);
        let level = new.map(|level| Arc::new(level) as Arc<dyn Any + Send + Sync>);
        let mut levels = levels();
        let levels = levels.get_or_insert_default();
        let entry = levels.kept.entry(key).or_insert_with(|| {
            levels.bytes += bytes;
            (levels.now, bytes, level)
        });
        entry.2.clone()
    });
    level.map(|level| level.downcast().expect("the key has the type"))
}

impl<T: Real, const D: usize> Fit<T, D> {
    /// About its size, with the steps to the children.
    fn bytes(&self) -> usize {
        self.basis.len() * (size_of::<f64>() + 2 * (1 + (1 << D)) * size_of::<T>())
            + self.in_modes.as_ref().map_or(0, Modes::bytes)
            + self.modes.bytes()
    }

    fn new(kernel: Kernel, tolerance: f64, with_dof: bool, with_modes: bool, width: f64) -> Option<Self> {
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
            let n = [33usize, 9, if tolerance < 1e-4 { 7 } else { 5 }][D - 1];
            array::from_fn(|d| {
                let place = |i: usize| 2.0 * (i / n.pow(d as u32) % n) as f64 / (n - 1) as f64 - 1.0;
                (0..n.pow(D as u32)).map(place).collect()
            })
        };
        let mut scales = Vec::new();
        let expected =
            sample(&tests.each_ref().map(|x| x.iter().map(|v| v * half).collect()), &first, &mut scales);
        let limit = POLYNOMIALS[D - 1] * tolerance * largest(&expected);
        if limit == 0.0 || !limit.is_finite() {
            return None;
        }
        let columns = kernels * first[0].len();
        for order in 2..=LARGEST_ORDER {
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
            let selected = decompose(&mut values, columns, SKELETONS[D - 1] * tolerance);
            let rank = selected.skeleton.len();
            let basis = coefficients(&grid, &degrees, &selected.basis, rank);
            let skeleton: [Vec<f64>; D] =
                array::from_fn(|d| selected.skeleton.iter().map(|&i| nodes[d][i]).collect());
            let modes = with_modes.then(|| Modes::new(kernel, tolerance, with_dof, width, &degrees));
            return Some(Self {
                modes: modes.as_ref().map(Modes::combinations).unwrap_or_default(),
                in_modes: modes,
                width,
                order,
                degrees,
                places: skeleton.each_ref().map(|x| x.iter().map(|&v| T::of(v)).collect()),
                skeleton,
                down: Panels::new(basis.len() / rank, rank, &basis),
                up: Panels::transposed(basis.len() / rank, rank, &basis),
                basis,
                children: OnceLock::new(),
                family: OnceLock::new(),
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

    /// What takes the moments of boxes of the next level to one of this level, and fields back.
    pub(crate) fn family(&self, next: &Self) -> &Family<T> {
        self.family.get_or_init(|| Family::new::<D>([next.order, self.order]))
    }

    /// The coefficients of a box at its skeleton from its moments, in a column for each of `N`.
    pub(crate) fn to_skeleton<const N: usize>(
        &self,
        moments: &[Columns<T>],
        out: &mut [T],
        scratch: &mut Vec<T>,
    ) {
        scratch.clear();
        (0..N).for_each(|c| scratch.extend(moments.iter().map(|m| m[c])));
        self.up.add_product::<N>(scratch, [T::ZERO; N], out);
    }

    /// Add to the field of a box what comes at its skeleton, in a column for each of `N`.
    pub(crate) fn add_skeleton<const N: usize>(
        &self,
        x: &[T],
        field: &mut [Columns<T>],
        scratch: &mut Vec<T>,
    ) {
        scratch.clear();
        scratch.resize(N * field.len(), T::ZERO);
        self.down.add_product::<N>(x, [T::ZERO; N], scratch);
        for (c, column) in scratch.chunks_exact(field.len()).enumerate() {
            field.iter_mut().zip(column).for_each(|(field, v)| field[c] += *v);
        }
    }

    /// The factor that takes places relative to the center of a box to [-1, 1]
    pub(crate) fn scale(&self) -> T {
        T::of(2.0 / self.width)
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
    if D == 3 || tolerance >= 1e-4 {
        return shells([
            (3.0, [9, near]),
            (4.0, [9, 6]),
            (5.5, [9, 6]),
            (8.0, [7, 5]),
            (14.0, [5, 4]),
            (30.0, [5, 3]),
        ]);
    }
    // In 2-D, these are too few for a skeleton of as many places: it is off for points between two of
    // the distances
    let distances = [(3.0, 9), (3.3, 9), (3.7, 9), (4.2, 9), (4.8, 9), (5.7, 9), (7.0, 7), (9.0, 7)];
    let [a, b, c, d, e, f, g, h] = distances.map(|(radius, n)| (radius, [n, near]));
    shells([a, b, c, d, e, f, g, h, (14.0, [5, near]), (30.0, [5, near])])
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
    // The kernel with points all over the box, one row for each source. Too few leave out sources
    let n = [49usize, 13, if tolerance < 1e-5 { 10 } else { 7 }][D - 1];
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
/// points along an edge, in 2-D and in 3-D. In 1-D, where a surface is two points, these are
/// `DISTANCES` others, the closer together the nearer they are.
fn shells<const D: usize, const S: usize>(shells: [(f64, [usize; 2]); S]) -> [Vec<f64>; D] {
    let mut points: [Vec<f64>; D] = array::from_fn(|_| Vec::new());
    if D == 1 {
        let nearest = shells[0].0;
        let distances = (0..DISTANCES).map(|i| nearest * DISTANCES as f64 / (DISTANCES - i) as f64);
        points[0].extend(distances.flat_map(|x| [-x, x]));
        return points;
    }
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
            let (x, mut values) = (places[i], [1.0; MAX_ORDER]);
            values[1] = x;
            for k in 2..MAX_ORDER {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_levels_are_dropped_only_if_there_are_too_many() {
        let key = |i: u64| (TypeId::of::<f64>(), 2, 0, 0, [false; 2], i as i32);
        // One in use by each of ten layouts, of 100 bytes
        for (limit, taken) in [(1000, 0), (999, 1), (450, 6), (0, 7)] {
            let kept = (1..=10).map(|i| (key(i), (i, 100, Err(Arc::default())))).collect();
            let mut levels = Levels { now: 10, kept, bytes: 1000 };
            assert_eq!(levels.take_old(limit).len(), taken);
            assert!((1..=10).all(|i| levels.kept.contains_key(&key(i)) == (i as usize > taken)), "{limit}");
            assert_eq!(levels.bytes, 100 * levels.kept.len());
        }
    }

    #[test]
    fn levels_without_numbers_count() {
        // This kernel falls too fast for polynomials across such a box, so that there are only sources.
        // A tolerance that no other test uses tells its levels from theirs
        let tolerance = 1.234e-3;
        let sources = |dof: f64| {
            Level::<f32, 2>::get(Kernel::new(dof), tolerance, false, false, 5).expect_err("no polynomials")
        };
        let of_test = || {
            let levels = levels();
            let kept = &levels.as_ref().unwrap().kept;
            kept.iter().filter(|(key, _)| key.3 == tolerance.to_bits()).map(|(_, kept)| kept.1).collect()
        };
        let size: usize = sources(100.0).iter().map(|x| size_of_val(&**x)).sum();
        let first: Vec<usize> = of_test();
        assert!(size > 0);
        assert_eq!((first.len(), first.iter().sum()), (2, size + 2 * BYTES_OF_ENTRY));
        // They share the sources
        (1..=20).for_each(|i| drop(sources(100.0 + 0.01 * f64::from(i))));
        let all: Vec<usize> = of_test();
        assert_eq!((all.len(), all.iter().sum()), (22, size + 22 * BYTES_OF_ENTRY));
    }
}
