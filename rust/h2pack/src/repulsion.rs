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
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use crate::basis::Bases;
use crate::geometry::Aabb;
use crate::kernel::Kernel;
use crate::level;
use crate::pairs::padded;
use crate::product::{Local, by_leaf, product};
use crate::real::Real;
use crate::tree::Tree;

/// Below this many points, the sums run over all pairs.
pub const MIN_COMPRESSED_POINTS: usize = 1000;
/// What rounding takes from Z, relative to the size of the terms behind it and to the unit of
/// the precision
const ROUNDING: f64 = 4.0;
/// Tolerances from which on sums are taken in single precision
const SINGLE: f64 = 1e-5;
/// Points whose terms are added up at a time, so that sums do not depend on the threads
const CHUNK: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Error {
    /// The points spread over more than what floating-point numbers can hold.
    Extent,
    /// Z is not positive and finite.
    Normalization,
    /// Rounding takes more from the result than this tolerance.
    Rounding(f64),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Extent => write!(f, "H2 requires an embedding of finite extent."),
            Self::Normalization => {
                write!(f, "H2 requires an embedding whose normalization is positive and finite.")
            }
            Self::Rounding(tolerance) => write!(
                f,
                "H2 cannot evaluate this embedding to its tolerance of {tolerance}: rounding leaves too few \
                 digits of the normalization, because tight groups of points lie too far from the center of the \
                 embedding."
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
    /// Whether the far field was compressed. Otherwise the sums ran over all pairs.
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
    assert!(tolerance > 0.0 && tolerance < 1.0, "a tolerance between 0 and 1");
    assert_eq!(points.len(), out.len());
    if points.len() < MIN_COMPRESSED_POINTS {
        let (forces, sums) = direct(points, kernel, with_dof);
        let z = sums.checked_z(kernel, tolerance)?;
        for (out, force) in out.iter_mut().zip(&forces) {
            *out = array::from_fn(|k| out[k] + factor / z * force[k]);
        }
        return Ok(Repulsion { force: Vec::new(), z, dof_term: sums.m / z, compressed: false });
    }
    let tree = divide(center(points)?, kernel, tolerance, leaf_points::<D>(kernel, with_dof))?;
    level::begin();
    // Single precision holds the kernel over the whole layout, and has digits to spare
    let diameter = tree.nodes[tree.root()].bounds.width[0] * (D as f64).sqrt();
    let sums = if tolerance >= SINGLE && kernel.at(diameter * diameter) > 1e-30 {
        add_forces::<f32, D>(&tree, kernel, tolerance, with_dof, factor, out).ok()
    } else {
        None
    };
    let (z, m) = match sums {
        Some(sums) => sums,
        None => add_forces::<f64, D>(&tree, kernel, tolerance, with_dof, factor, out)?,
    };
    Ok(Repulsion { force: Vec::new(), z, dof_term: m / z, compressed: true })
}

/// Add the forces times `factor` to `out`, unless rounding takes too much from Z. Returns Z and
/// Σ_ij M_ij.
fn add_forces<T: Real, const D: usize>(
    tree: &Tree<D>,
    kernel: Kernel,
    tolerance: f64,
    with_dof: bool,
    factor: f64,
    out: &mut [[f64; D]],
) -> Result<(f64, f64), Error> {
    let bases = Bases::<T, D>::new(tree, tree.min_far_level, kernel, tolerance, with_dof, true);
    let width = kernel.flat_width(tolerance);
    let local = Local::new(tree);
    let of_leaf = |leaf: usize, y: &[T]| {
        let mut sums = Sums::default();
        let points = tree.nodes[leaf].points.clone();
        for (x, y) in tree.coords.iter().zip(y.chunks_exact(padded(points.len()))) {
            x[points.clone()].iter().zip(y).for_each(|(x, y)| sums.add_product(x * y.wide()));
        }
        sums
    };
    // A const expression cannot add 1 to D
    let (mut y, totals, of_leaves) = match D {
        2 => product::<T, D, 3, _>(tree, &bases, kernel, &local, width, with_dof, of_leaf),
        3 => product::<T, D, 4, _>(tree, &bases, kernel, &local, width, with_dof, of_leaf),
        _ => unreachable!("trees have 2 or 3 dimensions"),
    };
    let start = Sums { k: totals.k, m: totals.m, ..Sums::default() };
    let sums = of_leaves.into_iter().fold(start, Sums::plus);
    let z = sums.checked_z(kernel, tolerance)?;
    if !sums.is_accurate::<T>(kernel, tolerance) {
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

/// The number of points in a leaf at most, where a product is fastest.
fn leaf_points<const D: usize>(kernel: Kernel, with_dof: bool) -> usize {
    match (D, kernel.dof() == 1.0 && !with_dof) {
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
        }
    }

    fn z(&self, kernel: Kernel) -> f64 {
        self.k + self.kr2 / kernel.dof()
    }

    /// Z, if it is a number that forces can be divided by and has enough digits.
    fn checked_z(&self, kernel: Kernel, tolerance: f64) -> Result<f64, Error> {
        let z = self.z(kernel);
        if !z.is_finite() || (z <= 0.0 && self.z_terms == 0.0) {
            return Err(Error::Normalization);
        }
        if !self.is_accurate::<f64>(kernel, tolerance) {
            return Err(Error::Rounding(tolerance));
        }
        Ok(z)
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
