//! The repulsion of t-SNE, and the repulsive term of the gradient of its degrees of freedom.
//!
//! For a degrees of freedom, K_ij = (1 + |y_i - y_j|² / a)^-(a + 1). A product gives
//! s_i = Σ_j K_ij and the repulsion on each point before normalization, g_i = Σ_j K_ij (y_i - y_j).
//! From q_ij = (1 + r_ij² / a) K_ij, the same product gives the normalization
//! Z = Σ_ij q_ij = Σ_i s_i + (2 / a) Σ_i y_i · g_i. The second sum is a difference of terms that
//! grow with the distance of the points from the origin, so it takes centered coordinates. What
//! rounding still takes from it is estimated from the size of its terms.

use std::array;
use std::fmt;
use std::mem;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use crate::basis::Bases;
use crate::geometry::Aabb;
use crate::kernel::{Kernel, SCALE_OF_TINY};
use crate::level;
use crate::pairs::padded;
use crate::product::{Local, are_flat, by_leaf, product};
use crate::real::Real;
use crate::tree::Tree;

/// Below this many points, the sums run over all pairs.
pub const MIN_COMPRESSED_POINTS: usize = 1000;
/// The tolerances that can be asked for. Rounding leaves no result that is much better
pub const TOLERANCE: Range<f64> = 1e-14..1.0;
/// What rounding takes from Z, relative to the size of the terms behind it and to the unit of
/// the precision
const ROUNDING: f64 = 4.0;
/// How far the estimate of what rounding takes from the forces may exceed the tolerance. The estimate
/// has all coordinates off by as much as they can be, in the same direction. In layouts where that was
/// more than the tolerance, forces were off by an eighth of it at most
const ROUNDING_OF_FORCES: f64 = 4.0;
/// Tolerances from which on sums are taken in single precision
const SINGLE: f64 = 1e-5;
/// The widest layouts in single and in double precision. The points that fill up vectors are more than
/// 1e7 times as far away, so that their forces are below any tolerance of that precision
const WIDEST_SINGLE: f64 = 1e10;
const WIDEST: f64 = 1e120;
/// Squares of kernel values that are not much smaller than this become 0
const SMALLEST: f64 = 1e-140;
/// What it does not need to hold
const TINY: f64 = 1e-30;
/// Degrees of freedom from which on the kernel may fall so fast that boxes share no bases. All its
/// terms fall from this distance on
const FAST: f64 = 3.0;
const FALLING: f64 = 4.0;
/// What may be left out of a sum over all pairs, relative to it and to the tolerance
const LEFT_OUT: f64 = 0.1;
/// What all pairs that are left out may add to a point, relative to the tolerance. Next to a point
/// at a distance of about 1, this is little
const LEFT_OUT_OF_POINT: f64 = 0.01;
/// Up to this many points, many small pairs take less time than bases of single boxes.
const FEW_POINTS: usize = 15_000;
/// Points whose terms are added up at a time, so that sums do not depend on the threads
const CHUNK: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Error {
    /// The points spread over more than what the sums can be evaluated for with floating-point numbers.
    Extent,
    /// Z is not finite, or too small.
    Normalization,
    /// Rounding takes more from the result than this tolerance.
    Rounding(f64),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Extent => write!(f, "H2 cannot evaluate an embedding of such a large extent."),
            Self::Normalization => {
                write!(f, "H2 requires an embedding whose normalization is finite and does not underflow.")
            }
            Self::Rounding(tolerance) => write!(
                f,
                "H2 cannot evaluate this embedding to its tolerance of {tolerance}: rounding leaves too few \
                 digits, because tight groups of points lie too far from the center of the embedding."
            ),
        }
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Debug, PartialEq)]
pub struct Repulsion<const D: usize> {
    /// Σ_j q_ij (y_i - y_j) / (1 + r_ij² / a) / Z for each point
    pub force: Vec<[f64; D]>,
    pub z: f64,
    /// (1 / Z) Σ_ij q_ij (log(1 + x_ij) - x_ij / (1 + x_ij)) with x = r² / a, or 0 if it was
    /// not asked for
    pub dof_term: f64,
    /// Whether boxes that lie apart acted on each other through their bases. Otherwise all sums
    /// ran over pairs of points: all of them, or with a tree those that add anything.
    pub compressed: bool,
}

/// The repulsion between all points. The forces as a whole and Z are accurate to about
/// `tolerance`, relative to their size. The result does not depend on the number of threads.
pub fn repulsion<const D: usize>(
    points: &[[f64; D]],
    kernel: Kernel,
    tolerance: f64,
    with_dof: bool,
) -> Result<Repulsion<D>, Error> {
    let mut force = vec![[0.0; D]; points.len()];
    let sums = add_repulsion(points, kernel, tolerance, with_dof, 1.0, &mut force)?;
    Ok(Repulsion { force, z: sums.z, dof_term: sums.dof_term, compressed: sums.compressed })
}

/// Subtract the forces of [`repulsion`] from `gradient`. The `force` of the result is empty.
pub fn subtract_repulsion<const D: usize>(
    points: &[[f64; D]],
    kernel: Kernel,
    tolerance: f64,
    with_dof: bool,
    gradient: &mut [[f64; D]],
) -> Result<Repulsion<D>, Error> {
    add_repulsion(points, kernel, tolerance, with_dof, -1.0, gradient)
}

/// Add the forces times `factor` to `out`.
fn add_repulsion<const D: usize>(
    points: &[[f64; D]],
    kernel: Kernel,
    tolerance: f64,
    with_dof: bool,
    factor: f64,
    out: &mut [[f64; D]],
) -> Result<Repulsion<D>, Error> {
    assert!(TOLERANCE.contains(&tolerance), "unsupported tolerance: {tolerance}");
    assert_eq!(points.len(), out.len());
    if points.len() < MIN_COMPRESSED_POINTS {
        let ((mut forces, mut sums), mut scale) = (direct(points, kernel, with_dof), 1.0);
        if kernel.underflows(sums.z(kernel), extent(points)) {
            ((forces, sums), scale) = (tiny(points, kernel, with_dof), SCALE_OF_TINY);
        }
        let z = sums.checked_z(kernel, tolerance)?;
        for (out, force) in out.iter_mut().zip(&forces) {
            *out = array::from_fn(|k| out[k] + factor / (scale * z) * force[k]);
        }
        return Ok(Repulsion { force: Vec::new(), z, dof_term: sums.m / z, compressed: false });
    }
    let mut tree = divide(center(points)?, kernel, tolerance, leaf_points::<D>(kernel, with_dof))?;
    // From FAST on, terms this small are nothing next to those of closer points
    let smallest = kernel.at(diameter(&tree).powi(2));
    if diameter(&tree) > WIDEST || (kernel.dof() < FAST && smallest < SMALLEST) {
        return Err(Error::Extent);
    }
    level::begin();
    let is_single = tolerance >= SINGLE && diameter(&tree) <= WIDEST_SINGLE;
    // Single precision holds the kernel over the whole layout, and has digits to spare
    let is_held = smallest > TINY;
    let by_points = with_dof && points.len() <= points_without_bases::<D>(kernel, tolerance);
    let mut sums = None;
    if by_points || kernel.dof() >= FAST {
        sums = if is_single {
            add_nearer_forces::<f32, D>(
                points, &mut tree, kernel, tolerance, with_dof, by_points, is_held, factor, out,
            )
        } else {
            add_nearer_forces::<f64, D>(
                points, &mut tree, kernel, tolerance, with_dof, by_points, true, factor, out,
            )
        };
    }
    if sums.is_none() && is_single && is_held {
        let bases = Bases::<f32, D>::new(&tree, tree.min_far_level, kernel, tolerance, with_dof, true);
        sums = add_forces(points, &tree, &bases, kernel, tolerance, with_dof, None, factor, out).ok();
    }
    let (z, m) = match sums {
        Some(sums) => sums,
        None => {
            let bases = Bases::<f64, D>::new(&tree, tree.min_far_level, kernel, tolerance, with_dof, true);
            add_forces(points, &tree, &bases, kernel, tolerance, with_dof, None, factor, out)?
        }
    };
    // The tree is the lowered one if that gave the sums
    let compressed = !tree.far.is_empty();
    Ok(Repulsion { force: Vec::new(), z, dof_term: m / z, compressed })
}

/// [`add_forces`] without bases of boxes of their own. With many degrees of freedom, the kernel
/// falls too fast for others across the largest boxes, and making them takes longer than everything
/// else. But then, what these boxes add to each other is most often nothing next to the rest,
/// except for parts of them that are next to each other. `None`, with `out` as it was, if it is more,
/// or if there are no such boxes and the kernel `is_held` over the whole layout.
///
/// With `by_points`, no boxes have bases, and all pairs that are left are taken point by point.
#[allow(clippy::too_many_arguments)]
fn add_nearer_forces<T: Real, const D: usize>(
    points: &[[f64; D]],
    tree: &mut Tree<D>,
    kernel: Kernel,
    tolerance: f64,
    with_dof: bool,
    by_points: bool,
    is_held: bool,
    factor: f64,
    out: &mut [[f64; D]],
) -> Option<(f64, f64)> {
    let (first, most) = match by_points {
        true => (tree.levels.len(), usize::MAX),
        false if tree.order().len() <= FEW_POINTS => (tree.min_far_level, usize::MAX),
        false => (tree.min_far_level, 2 * (tree.far.len() + tree.near.len())),
    };
    let bases = Bases::<T, D>::shared(tree, first, kernel, tolerance, with_dof);
    let mut left_out = LeftOut::default();
    if !is_held {
        let n = tree.order().len() as f64;
        left_out.q = n * n * TINY;
        left_out.m = left_out.q;
        left_out.force = n * n.sqrt() * TINY * diameter(tree);
    }
    if bases.shared <= tree.min_far_level {
        if is_held {
            return None;
        }
        return add_forces(points, tree, &bases, kernel, tolerance, with_dof, Some(left_out), factor, out)
            .ok();
    }

    let limit = LEFT_OUT_OF_POINT * tolerance;
    let limit_of_pair = limit / tree.order().len() as f64;
    // K r, q and M at the distance between two nodes
    let terms = |a: usize, b: usize| {
        let distance = tree.nodes[a].bounds.distance(&tree.nodes[b].bounds);
        let (r2, k) = (distance * distance, kernel.at(distance * distance));
        (distance, [k * distance, k * (1.0 + r2 / kernel.dof()), kernel.term_at(r2)])
    };
    let is_nothing = |a: usize, b: usize| {
        let (distance, terms) = terms(a, b);
        kernel.dof() >= FAST && distance >= FALLING && terms.iter().all(|&v| v <= limit_of_pair)
    };
    let mut lowered = tree.lowered(bases.shared, most, is_nothing)?;
    let mut forces = 0.0;
    for [a, b] in mem::take(&mut lowered.left_out) {
        let pairs = 2.0 * (tree.nodes[a].points.len() * tree.nodes[b].points.len()) as f64;
        let [kr, q, m] = terms(a, b).1.map(|v| pairs * v);
        forces += kr;
        left_out.q += q;
        left_out.m += m;
    }
    // Σ v² is at most Σ v times the largest v
    left_out.force += (limit * forces).sqrt();
    let before = tree.exchange(lowered);
    let sums =
        add_forces(points, tree, &bases, kernel, tolerance, with_dof, Some(left_out), factor, out).ok();
    if sums.is_none() {
        tree.exchange(before);
    }
    sums
}

/// What pairs that a product leaves out add to its sums at most.
#[derive(Clone, Copy, Debug, Default)]
struct LeftOut {
    q: f64,
    m: f64,
    /// The norm of the forces of all points
    force: f64,
}

/// At least the distance between any two points
fn diameter<const D: usize>(tree: &Tree<D>) -> f64 {
    tree.width(0) * (D as f64).sqrt()
}

/// Add the forces times `factor` to `out`, unless rounding, or what is `left_out`, takes too much
/// from the sums. Returns Z and Σ_ij M_ij.
#[allow(clippy::too_many_arguments)]
fn add_forces<T: Real, const D: usize>(
    points: &[[f64; D]],
    tree: &Tree<D>,
    bases: &Bases<T, D>,
    kernel: Kernel,
    tolerance: f64,
    with_dof: bool,
    left_out: Option<LeftOut>,
    factor: f64,
    out: &mut [[f64; D]],
) -> Result<(f64, f64), Error> {
    let width = kernel.flat_width(tolerance);
    let local = Local::new(tree);
    let of_leaf = |leaf: usize, y: &[T]| {
        let mut sums = Sums::default();
        let points = tree.nodes[leaf].points.clone();
        for (x, y) in tree.coords.iter().zip(y.chunks_exact(padded(points.len()))) {
            for (x, y) in x[points.clone()].iter().zip(y) {
                sums.add_product(x * y.wide());
                sums.g2 += y.wide() * y.wide();
            }
        }
        sums
    };
    // A const expression cannot add 1 to D
    let (mut y, totals, of_leaves) = match D {
        1 => product::<T, D, 2, _>(tree, bases, kernel, &local, width, with_dof, of_leaf),
        2 => product::<T, D, 3, _>(tree, bases, kernel, &local, width, with_dof, of_leaf),
        3 => product::<T, D, 4, _>(tree, bases, kernel, &local, width, with_dof, of_leaf),
        _ => unreachable!("trees have 1 to 3 dimensions"),
    };
    let start = Sums { k: totals.k, m: totals.m, ..Sums::default() };
    let mut sums = of_leaves.into_iter().fold(start, Sums::plus);
    // A Z that has its digits says nothing about the forces. Points that are close together in a large
    // leaf may be the same after rounding, which takes all of their repulsion and little from Z
    if totals.lost2.sqrt() > ROUNDING_OF_FORCES * tolerance * sums.g2.sqrt() {
        // Double precision is next
        if T::EPSILON > f64::EPSILON || !is_apart(tree, tolerance) {
            return Err(Error::Rounding(tolerance));
        }
        let k = restore_near(points, tree, &local, kernel, width, &mut y);
        let of_leaves = by_leaf(tree, D, padded, &mut y).into_iter().map(|(leaf, y)| of_leaf(leaf, y));
        sums = of_leaves.fold(Sums { k: totals.k + k, m: totals.m, ..Sums::default() }, Sums::plus);
    }
    let z = sums.checked_z(kernel, tolerance)?;
    if kernel.underflows(z, diameter(tree).powi(2)) {
        return Err(Error::Normalization);
    }
    let is_nothing = |left_out: LeftOut| sums.outweigh(left_out, kernel, with_dof, LEFT_OUT * tolerance);
    if !sums.is_accurate::<T>(kernel, tolerance) || !left_out.is_none_or(is_nothing) {
        return Err(Error::Rounding(tolerance));
    }

    let scale = factor / z;
    // Threads write to scattered places. As atomics these need no proof that they are
    // different ones, and cost the same
    let out = out.as_flattened_mut();
    // SAFETY: both types have the same size and alignment on 64-bit machines, which is
    // checked, and nothing else has access to `out` for as long
    const { assert!(align_of::<AtomicU64>() == align_of::<f64>()) };
    let out = unsafe { &*(out as *mut [f64] as *const [AtomicU64]) };
    by_leaf(tree, D, padded, &mut y).into_par_iter().with_min_len(16).for_each(|(leaf, y)| {
        let points = &tree.order()[tree.nodes[leaf].points.clone()];
        let stride = padded(points.len());
        for (j, &i) in points.iter().enumerate() {
            for (k, out) in out[i as usize * D..][..D].iter().enumerate() {
                let value = f64::from_bits(out.load(Ordering::Relaxed)) + scale * y[k * stride + j].wide();
                out.store(value.to_bits(), Ordering::Relaxed);
            }
        }
    });
    Ok((z, sums.m))
}

/// Whether the distance between points of any two far boxes has the digits that the tolerance needs,
/// in coordinates relative to the center of the layout.
fn is_apart<const D: usize>(tree: &Tree<D>, tolerance: f64) -> bool {
    let distance = |&[a, b]: &[usize; 2]| tree.nodes[a].bounds.distance(&tree.nodes[b].bounds);
    let smallest = tree.far.par_iter().with_min_len(CHUNK).map(distance).reduce(|| f64::INFINITY, f64::min);
    f64::EPSILON * tree.width(0) <= tolerance * smallest
}

/// Replace what near points add to the sums `y` of [`product`] by what they add with the coordinates
/// as they are given, whose differences are exact for points close together. Returns the change of
/// Σ K. This is for layouts so wide that distances between their closest points are lost next to it.
fn restore_near<T: Real, const D: usize>(
    points: &[[f64; D]],
    tree: &Tree<D>,
    local: &Local<T>,
    kernel: Kernel,
    flat_width: f64,
    y: &mut [T],
) -> f64 {
    let mut near: Vec<Vec<usize>> = (0..tree.nodes.len()).map(|i| vec![i]).collect();
    for &[a, b] in &tree.near {
        near[a].push(b);
        near[b].push(a);
    }
    let given = |leaf: usize| {
        tree.order()[tree.nodes[leaf].points.clone()].iter().map(|&i| points[i as usize]).collect::<Vec<_>>()
    };
    let minus = |a: &[f64; D], b: &[f64; D]| -> [f64; D] { array::from_fn(|k| a[k] - b[k]) };
    let restore = |(a, y): (usize, &mut [T])| {
        // Relative to the center of `a`, as the product had them
        let rounded = |leaf: usize| {
            let [to, from] = [a, leaf].map(|i| tree.nodes[i].bounds.center());
            let (places, n) = (local.leaf(tree, leaf).places, tree.nodes[leaf].points.len());
            (0..n)
                .map(|i| -> [f64; D] { array::from_fn(|k| places[k][i].wide() + (from[k] - to[k])) })
                .collect::<Vec<_>>()
        };
        let (given_a, rounded_a) = (given(a), rounded(a));
        let mut change = vec![[0.0; D]; given_a.len()];
        let mut change_of_k = 0.0;
        for &b in &near[a] {
            let (given_b, rounded_b) = (given(b), rounded(b));
            if are_flat(tree, flat_width, a, b) {
                // Any number of points, with K = 1: n x_i - Σ x_j, relative to one of them
                let n = given_b.len() as f64;
                let sum = |all: &[[f64; D]], first: &[f64; D]| {
                    all.iter().fold([0.0; D], |sum, x| {
                        let x = minus(x, first);
                        array::from_fn(|k| sum[k] + x[k])
                    })
                };
                let [exact, had] = [sum(&given_b, &given_a[0]), sum(&rounded_b, &rounded_a[0])];
                for (i, change) in change.iter_mut().enumerate() {
                    let x = minus(&given_a[i], &given_a[0]);
                    let x_had = minus(&rounded_a[i], &rounded_a[0]);
                    (0..D).for_each(|k| change[k] += (n * x[k] - exact[k]) - (n * x_had[k] - had[k]));
                }
                continue;
            }
            for (i, change) in change.iter_mut().enumerate() {
                for j in 0..given_b.len() {
                    let exact = minus(&given_a[i], &given_b[j]);
                    let had = minus(&rounded_a[i], &rounded_b[j]);
                    if exact == had {
                        continue;
                    }
                    let [k, k_had] = [exact, had].map(|d| kernel.at(d.iter().map(|v| v * v).sum()));
                    change_of_k += k - k_had;
                    (0..D).for_each(|d| change[d] += k * exact[d] - k_had * had[d]);
                }
            }
        }
        for (k, y) in y.chunks_exact_mut(padded(change.len())).enumerate() {
            y.iter_mut().zip(&change).for_each(|(y, change)| *y += T::of(change[k]));
        }
        change_of_k
    };
    let changes: Vec<f64> = by_leaf(tree, D, padded, y).into_par_iter().map(restore).collect();
    changes.iter().sum()
}

/// Σ_j K_ij (y_i - y_j) for each point, and the sums over all pairs.
type Summed<const D: usize> = (Vec<[f64; D]>, Sums);

/// Coordinates relative to the mean of the points.
pub(crate) struct Centered<const D: usize> {
    pub(crate) center: [f64; D],
    pub(crate) coords: [Vec<f64>; D],
    /// The largest of them
    radius: f64,
}

pub(crate) fn center<const D: usize>(points: &[[f64; D]]) -> Result<Centered<D>, Error> {
    // The sum, the smallest and the largest in each dimension
    let start = [[0.0; D], [f64::INFINITY; D], [f64::NEG_INFINITY; D]];
    let of_chunk = |points: &[[f64; D]]| {
        points.iter().fold(start, |[sum, low, high], p| {
            [
                array::from_fn(|k| sum[k] + p[k]),
                array::from_fn(|k| low[k].min(p[k])),
                array::from_fn(|k| high[k].max(p[k])),
            ]
        })
    };
    let chunks: Vec<[[f64; D]; 3]> = points.par_chunks(CHUNK).map(of_chunk).collect();
    let [sum, low, high] = chunks.iter().fold(start, |[sum, low, high], chunk| {
        [
            array::from_fn(|k| sum[k] + chunk[0][k]),
            array::from_fn(|k| low[k].min(chunk[1][k])),
            array::from_fn(|k| high[k].max(chunk[2][k])),
        ]
    });
    let center = sum.map(|v| v / points.len() as f64);
    let radius = (0..D).fold(0.0, |max: f64, k| max.max(high[k] - center[k]).max(center[k] - low[k]));
    if !center.iter().all(|v| v.is_finite()) || !radius.is_finite() {
        return Err(Error::Extent);
    }
    let coords =
        array::from_fn(|k| points.par_iter().with_min_len(CHUNK).map(|p| p[k] - center[k]).collect());
    Ok(Centered { center, coords, radius })
}

/// The tree of the points, with at most `leaf_points` in a leaf.
pub(crate) fn divide<const D: usize>(
    points: Centered<D>,
    kernel: Kernel,
    tolerance: f64,
    leaf_points: usize,
) -> Result<Tree<D>, Error> {
    let Centered { coords, radius, .. } = points;
    // Boxes have a power of two for a width, so that layouts of any extent share the bases of
    // their levels. One is wide enough for points in one place, or almost
    let flat = kernel.flat_width(tolerance);
    let mut exponent = (radius.log2().ceil()).max(flat.log2() - 1.0) as i32;
    if 2f64.powi(exponent) < radius {
        exponent += 1;
    }
    let width = 2f64.powi(exponent + 1);
    if !width.is_finite() {
        return Err(Error::Extent);
    }
    let root = Aabb { corner: [-0.5 * width; D], width: [width; D] };
    Ok(Tree::new(coords, root, leaf_points, flat))
}

/// Up to how many points a product with the dof term is faster without bases. It is for a fit that
/// learns the degrees of freedom, where each layout has others. What boxes of a level share then
/// serves only one product, and in 3-D takes a time that does not depend on the points: longer the
/// stricter the tolerance is and the faster the kernel falls. This has to follow from the arguments
/// alone, and not from what has been kept, so that the same ones give the same result.
fn points_without_bases<const D: usize>(kernel: Kernel, tolerance: f64) -> usize {
    if D <= 2 {
        return 0;
    }
    // Measured. For fast kernels, most of the pairs are left out
    let dof = kernel.dof();
    let points = 15_000.0 * dof.sqrt() * (dof / 4.0).max(1.0) * (1e-3 / tolerance).powf(0.4);
    // Pairs take twice as long in double precision
    let points = if tolerance >= SINGLE { points } else { points / 2f64.sqrt() };
    points.min(90_000.0) as usize
}

/// The number of points in a leaf at most, where a product is fastest.
fn leaf_points<const D: usize>(kernel: Kernel, with_dof: bool) -> usize {
    match (D, kernel.dof() == 1.0 && !with_dof) {
        (1, true) => 96,
        (1, false) => 48,
        (2, true) => 130,
        (2, false) => 70,
        (_, true) => 300,
        (_, false) => 130,
    }
}

/// Sums over all pairs of different points.
#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    /// Σ_ij K_ij
    k: f64,
    /// Σ_ij M_ij
    m: f64,
    /// Σ_ij K_ij r_ij² = 2 Σ_i y_i · g_i
    kr2: f64,
    /// The size of what `kr2` is a sum of
    z_terms: f64,
    /// Σ_i |g_i|². Only of products
    g2: f64,
}

impl Sums {
    /// Add one of the products y g
    #[inline(always)]
    fn add_product(&mut self, product: f64) {
        self.kr2 += 2.0 * product;
        self.z_terms += 2.0 * product.abs();
    }

    fn plus(self, other: Self) -> Self {
        Self {
            k: self.k + other.k,
            m: self.m + other.m,
            kr2: self.kr2 + other.kr2,
            z_terms: self.z_terms + other.z_terms,
            g2: self.g2 + other.g2,
        }
    }

    fn z(&self, kernel: Kernel) -> f64 {
        self.k + self.kr2 / kernel.dof()
    }

    /// Z, if it is a number that forces can be divided by and has enough digits.
    fn checked_z(&self, kernel: Kernel, tolerance: f64) -> Result<f64, Error> {
        let z = self.z(kernel);
        if !z.is_finite() || (z < f64::MIN_POSITIVE && self.z_terms == 0.0) {
            return Err(Error::Normalization);
        }
        if !self.is_accurate::<f64>(kernel, tolerance) {
            return Err(Error::Rounding(tolerance));
        }
        Ok(z)
    }

    /// Whether something is less than `limit` times these sums.
    fn outweigh(&self, other: LeftOut, kernel: Kernel, with_dof: bool, limit: f64) -> bool {
        other.q <= limit * self.z(kernel)
            && other.force <= limit * self.g2.sqrt()
            && (!with_dof || other.m <= limit * self.m)
    }

    /// Whether what rounding took from Z is within the tolerance. A Z that is not positive has
    /// lost everything.
    fn is_accurate<T: Real>(&self, kernel: Kernel, tolerance: f64) -> bool {
        let z = self.z(kernel);
        z > 0.0 && ROUNDING * T::EPSILON * self.z_terms / kernel.dof() <= tolerance * z
    }
}

/// The same summed term by term, in the order of the points. Nothing cancels: differences of the
/// coordinates as they are given are exact, those of centered ones are not.
fn direct<const D: usize>(points: &[[f64; D]], kernel: Kernel, with_dof: bool) -> Summed<D> {
    let n = points.len();
    let coords: [Vec<f64>; D] = array::from_fn(|k| points.iter().map(|p| p[k]).collect());
    let columns = coords.each_ref().map(Vec::as_slice);
    let (forces, sums): (Vec<[f64; D]>, Vec<Sums>) = (0..n)
        .into_par_iter()
        .map_init(
            || (vec![0.0; n], vec![0.0; if with_dof { n } else { 0 }]),
            |(k_row, m_row), i| {
                let point = array::from_fn(|k| &coords[k][i..=i]);
                kernel.shifted_block(point, [0.0; D], columns, k_row, m_row);
                let mut sums = Sums { m: m_row.iter().sum(), ..Sums::default() };
                k_row[i] = 0.0;
                let mut force = [0.0; D];
                for (j, &k) in k_row.iter().enumerate() {
                    let difference: [f64; D] = array::from_fn(|d| points[i][d] - points[j][d]);
                    sums.k += k;
                    let r2: f64 = difference.iter().map(|v| v * v).sum();
                    // K vanishes long before r² overflows
                    if k > 0.0 {
                        sums.kr2 += k * r2;
                        for (g, v) in force.iter_mut().zip(difference) {
                            *g += k * v;
                        }
                    }
                }
                (force, sums)
            },
        )
        .unzip();
    (forces, sums.into_iter().fold(Sums::default(), Sums::plus))
}

/// At least the largest squared distance between two of the points.
fn extent<const D: usize>(points: &[[f64; D]]) -> f64 {
    let end = |k: usize, start: f64, of: fn(f64, f64) -> f64| points.iter().map(|p| p[k]).fold(start, of);
    (0..D).map(|k| (end(k, f64::NEG_INFINITY, f64::max) - end(k, f64::INFINITY, f64::min)).powi(2)).sum()
}

/// As [`direct`], where K may underflow and q does not. The forces have a factor of `SCALE_OF_TINY`.
fn tiny<const D: usize>(points: &[[f64; D]], kernel: Kernel, with_dof: bool) -> Summed<D> {
    let of_point = |i: usize| {
        let (mut force, mut sums) = ([0.0; D], Sums::default());
        for (_, other) in points.iter().enumerate().filter(|(j, _)| *j != i) {
            let difference: [f64; D] = array::from_fn(|d| points[i][d] - other[d]);
            let (q, of_pair) = kernel.tiny(difference);
            // Here, this is all of Z
            sums.k += q;
            force.iter_mut().zip(of_pair).for_each(|(g, v)| *g += v);
            if with_dof {
                let r2 = difference.iter().map(|v| v * v).sum::<f64>();
                let x = (r2 / kernel.dof()).min(f64::MAX);
                sums.m += q * (x.ln_1p() - x / (1.0 + x));
            }
        }
        (force, sums)
    };
    let (forces, sums): (Vec<_>, Vec<_>) = (0..points.len()).into_par_iter().map(of_point).unzip();
    (forces, sums.into_iter().fold(Sums::default(), Sums::plus))
}
