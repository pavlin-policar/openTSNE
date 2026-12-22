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
    let compressed = points.len() >= MIN_COMPRESSED_POINTS;
    let (order, (rows, sums, dof_sum)) = if compressed {
        let (_, coords) = center(points)?;
        let tree = divide(&coords, kernel, tolerance, leaf_points::<D>(kernel, with_dof))?;
        level::begin();
        // Single precision holds the kernel over the whole layout, and has digits to spare
        let diameter = tree.nodes[tree.root()].bounds.width[0] * (D as f64).sqrt();
        let mut summed = None;
        if tolerance >= SINGLE && kernel.at(diameter * diameter) > 1e-30 {
            let single = product_rows::<f32, D>(&tree, kernel, tolerance, with_dof);
            summed = Some(single).filter(|(_, sums, _)| sums.is_accurate::<f32>(kernel, tolerance));
        }
        let summed = summed.unwrap_or_else(|| product_rows::<f64, D>(&tree, kernel, tolerance, with_dof));
        (Some(tree), summed)
    } else {
        let (rows, dof_sum) = direct_rows(points, kernel, with_dof);
        let sums = Sums::of(&rows);
        (None, (rows, sums, dof_sum))
    };

    let z = sums.z(kernel);
    if !z.is_finite() || (z <= 0.0 && sums.z_terms == 0.0) {
        return Err(Error::Normalization);
    }
    if !sums.is_accurate::<f64>(kernel, tolerance) {
        return Err(Error::Rounding(tolerance));
    }
    let scale = factor / z;
    match order {
        None => {
            for (out, row) in out.iter_mut().zip(&rows) {
                *out = array::from_fn(|k| out[k] + scale * row.g[k]);
            }
        }
        Some(tree) => {
            // Threads write to scattered places. As atomics these need no proof that they are
            // different ones, and cost the same
            let out = out.as_flattened_mut();
            // SAFETY: both types have the same size and alignment on 64-bit machines, which is
            // checked, and nothing else has access to `out` for as long
            const { assert!(align_of::<AtomicU64>() == align_of::<f64>()) };
            let out = unsafe { &*(out as *mut [f64] as *const [AtomicU64]) };
            rows.par_iter().zip(tree.order()).with_min_len(CHUNK).for_each(|(row, &i)| {
                for (out, g) in out[i as usize * D..][..D].iter().zip(row.g) {
                    let value = f64::from_bits(out.load(Ordering::Relaxed)) + scale * g;
                    out.store(value.to_bits(), Ordering::Relaxed);
                }
            });
        }
    }
    Ok(Repulsion { force: Vec::new(), z, dof_term: dof_sum / z, compressed })
}

/// The rows of all points, their sums, and Σ_ij M_ij.
type Summed<const D: usize> = (Vec<Row<D>>, Sums, f64);

fn product_rows<T: Real, const D: usize>(
    tree: &Tree<D>,
    kernel: Kernel,
    tolerance: f64,
    with_dof: bool,
) -> Summed<D> {
    let bases = Bases::<T, D>::new(tree, tree.min_far_level, kernel, tolerance, with_dof);
    let width = kernel.flat_width(tolerance); // A const expression cannot add 1 to D
    let (rows, dof_sum) = match D {
        2 => rows::<T, D, 3>(tree, &bases, kernel, width, with_dof),
        3 => rows::<T, D, 4>(tree, &bases, kernel, width, with_dof),
        _ => unreachable!("trees have 2 or 3 dimensions"),
    };
    let sums = Sums::of(&rows);
    (rows, sums, dof_sum)
}

/// The mean of the points, and what is left of their coordinates without it.
pub(crate) fn center<const D: usize>(points: &[[f64; D]]) -> Result<([f64; D], [Vec<f64>; D]), Error> {
    let sum = |points: &[[f64; D]]| {
        points.iter().fold([0.0; D], |sum: [f64; D], p| array::from_fn(|k| sum[k] + p[k]))
    };
    let sums: Vec<[f64; D]> = points.par_chunks(CHUNK).map(sum).collect();
    let center = sum(&sums).map(|v| v / points.len() as f64);
    if !center.iter().all(|v| v.is_finite()) {
        return Err(Error::Extent);
    }
    let coords =
        array::from_fn(|k| points.par_iter().with_min_len(CHUNK).map(|p| p[k] - center[k]).collect());
    Ok((center, coords))
}

/// The tree of centered points, with at most `leaf_points` in a leaf.
pub(crate) fn divide<const D: usize>(
    coords: &[Vec<f64>; D],
    kernel: Kernel,
    tolerance: f64,
    leaf_points: usize,
) -> Result<Tree<D>, Error> {
    let largest = |x: &Vec<f64>| {
        let largest = |x: &[f64]| x.iter().fold(0.0, |max: f64, v| max.max(v.abs()));
        x.par_chunks(CHUNK).map(largest).reduce(|| 0.0, f64::max)
    };
    let radius = coords.iter().map(largest).fold(0.0, f64::max);
    if !radius.is_finite() {
        return Err(Error::Extent);
    }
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
    let coords = coords.each_ref().map(Vec::as_slice);
    Ok(Tree::new(coords, root, leaf_points, flat))
}

/// The number of points in a leaf at most, where a product is fastest.
fn leaf_points<const D: usize>(kernel: Kernel, with_dof: bool) -> usize {
    match (D, kernel.dof() == 1.0 && !with_dof) {
        (2, true) => 130,
        (2, false) => 80,
        (_, true) => 400,
        (_, false) => 300,
    }
}

/// The sums over the rows, in tree order, and Σ_ij M_ij.
fn rows<T: Real, const D: usize, const N: usize>(
    tree: &Tree<D>,
    bases: &Bases<T, D>,
    kernel: Kernel,
    flat_width: f64,
    with_dof: bool,
) -> (Vec<Row<D>>, f64) {
    let (mut y, dof_sum) = product::<T, D, N>(tree, bases, kernel, &Local::new(tree), flat_width, with_dof);
    let mut rows = vec![Row::default(); tree.coords[0].len()];
    let sums = by_leaf(tree, N, padded, &mut y);
    let rows_of = by_leaf(tree, 1, |n| n, &mut rows);
    rows_of.into_par_iter().zip(sums).with_min_len(16).for_each(|((leaf, rows), (_, y))| {
        let (start, m) = (tree.nodes[leaf].points.start, padded(rows.len()));
        for (i, row) in rows.iter_mut().enumerate() {
            *row = Row::new(
                array::from_fn(|k| tree.coords[k][start + i]),
                y[i].wide(),
                array::from_fn(|k| y[(k + 1) * m + i].wide()),
            );
        }
    });
    (rows, dof_sum)
}

/// The sums over the row of a point, without the point itself.
#[derive(Clone, Copy, Debug)]
struct Row<const D: usize> {
    /// Σ_j K_ij
    s: f64,
    /// Σ_j K_ij (y_i - y_j)
    g: [f64; D],
    /// A term whose sum over all rows is Σ_ij K_ij r_ij²
    kr2: f64,
    /// The size of what `kr2` is a sum of
    z_terms: f64,
}

impl<const D: usize> Row<D> {
    fn new(point: [f64; D], s: f64, g: [f64; D]) -> Self {
        let products = point.iter().zip(&g).map(|(y, g)| 2.0 * y * g);
        let (kr2, z_terms) = products.fold((0.0, 0.0), |(sum, size), v| (sum + v, size + v.abs()));
        Self { s, g, kr2, z_terms }
    }
}

impl<const D: usize> Default for Row<D> {
    fn default() -> Self {
        Self { s: 0.0, g: [0.0; D], kr2: 0.0, z_terms: 0.0 }
    }
}

/// Sums over all rows.
#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    s: f64,
    kr2: f64,
    z_terms: f64,
}

impl Sums {
    fn of<const D: usize>(rows: &[Row<D>]) -> Self {
        let chunk = |rows: &[Row<D>]| {
            rows.iter().fold(Self::default(), |sum, row| {
                sum.plus(Self { s: row.s, kr2: row.kr2, z_terms: row.z_terms })
            })
        };
        let sums: Vec<Self> = rows.par_chunks(CHUNK).map(chunk).collect();
        sums.into_iter().fold(Self::default(), Self::plus)
    }

    fn plus(self, other: Self) -> Self {
        Self { s: self.s + other.s, kr2: self.kr2 + other.kr2, z_terms: self.z_terms + other.z_terms }
    }

    fn z(&self, kernel: Kernel) -> f64 {
        self.s + self.kr2 / kernel.dof()
    }

    /// Whether what rounding took from Z is within the tolerance. A Z that is not positive has
    /// lost everything.
    fn is_accurate<T: Real>(&self, kernel: Kernel, tolerance: f64) -> bool {
        let z = self.z(kernel);
        z > 0.0 && ROUNDING * T::EPSILON * self.z_terms / kernel.dof() <= tolerance * z
    }
}

/// The rows summed term by term, in the order of the points, and Σ_ij M_ij. Nothing cancels:
/// differences of the coordinates as they are given are exact, those of centered ones are not.
fn direct_rows<const D: usize>(points: &[[f64; D]], kernel: Kernel, with_dof: bool) -> (Vec<Row<D>>, f64) {
    let n = points.len();
    let coords: [Vec<f64>; D] = array::from_fn(|k| points.iter().map(|p| p[k]).collect());
    let columns = coords.each_ref().map(Vec::as_slice);
    let (rows, dof_sums): (Vec<Row<D>>, Vec<f64>) = (0..n)
        .into_par_iter()
        .map_init(
            || (vec![0.0; n], vec![0.0; if with_dof { n } else { 0 }]),
            |(k_row, m_row), i| {
                let point = array::from_fn(|k| &coords[k][i..=i]);
                kernel.shifted_block(point, [0.0; D], columns, k_row, m_row);
                let dof_sum: f64 = m_row.iter().sum();
                k_row[i] = 0.0;
                let mut row = Row::default();
                for (j, &k) in k_row.iter().enumerate() {
                    let difference: [f64; D] = array::from_fn(|d| points[i][d] - points[j][d]);
                    row.s += k;
                    let r2: f64 = difference.iter().map(|v| v * v).sum();
                    // K vanishes long before r² overflows
                    if k > 0.0 {
                        row.kr2 += k * r2;
                        for (g, v) in row.g.iter_mut().zip(difference) {
                            *g += k * v;
                        }
                    }
                }
                (row, dof_sum)
            },
        )
        .unzip();
    (rows, dof_sums.iter().sum())
}
