//! The repulsion of t-SNE, and the repulsive term of the gradient of its degrees of freedom.
//!
//! For a degrees of freedom, K_ij = (1 + |y_i - y_j|² / a)^-(a + 1). One product of K without
//! its diagonal gives s = K 1 and V = K Y, and with them the repulsion on each point before
//! normalization, g_i = y_i s_i - V_i = Σ_j K_ij (y_i - y_j). From q_ij = (1 + r_ij² / a) K_ij,
//! the same product gives the normalization Z = Σ_ij q_ij = Σ_i s_i + (2 / a) Σ_i y_i · g_i.
//!
//! Both are differences of terms that grow with the distance of the points from the origin.
//! The product therefore runs on centered coordinates, which changes neither. What rounding
//! still takes from the differences is estimated from the size of their terms.

use std::array;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use crate::basis::{Basis, bases};
use crate::geometry::{Aabb, MIN_LEAF_WIDTH};
use crate::kernel::Kernel;
use crate::product::product;
use crate::proxy::proxy_points;
use crate::tree::Tree;

/// Below this many points, the sums run over all pairs.
pub const MIN_COMPRESSED_POINTS: usize = 2000;
const MAX_LEAF_POINTS: usize = 100;
/// Points in one place cannot be divided. The dense block of a larger leaf than this would
/// take more than 32 MiB for each thread.
pub const MAX_COINCIDENT_POINTS: usize = 2048;
/// Halvings of the root box at most, for points that are almost in one place
const MAX_LEVELS: i32 = 30;
/// What rounding takes from the differences behind the repulsion and Z, relative to the size
/// of their terms. Measured: 1 to 3 units of double precision.
const ROUNDING: f64 = 8.0 * f64::EPSILON;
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
                 digits of the repulsion, because tight groups of points lie too far from the center of the \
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

/// The repulsion between all points, to a relative accuracy of about `tolerance`. It does not
/// depend on the number of threads.
pub fn repulsion<const D: usize>(
    points: &[[f64; D]],
    kernel: Kernel,
    tolerance: f64,
    with_dof: bool,
) -> Result<Repulsion<D>, Error> {
    assert!(tolerance > 0.0 && tolerance < 1.0, "a tolerance between 0 and 1");
    let n = points.len();
    let mut compressed = None;
    if n >= MIN_COMPRESSED_POINTS {
        let (_, coords) = center(points)?;
        compressed = Compressed::new(&coords, kernel, tolerance)?;
    }
    let is_compressed = compressed.is_some();
    let (rows, order, dof_sum) = match compressed {
        Some(matrix) => {
            let (rows, dof_sum) = matrix.rows(kernel, with_dof);
            (rows, Some(matrix.tree), dof_sum)
        }
        None => direct_rows(points, kernel, with_dof),
    };
    let sums = Sums::of(&rows);

    let dof = kernel.dof();
    let z = sums.s + sums.kr2 / dof;
    if !z.is_finite() || (z <= 0.0 && sums.z_terms == 0.0) {
        return Err(Error::Normalization);
    }
    // A Z that is not positive has lost everything
    let mut accurate = z > 0.0 && ROUNDING * sums.z_terms / dof <= tolerance * z;
    if accurate && sums.g2 > 0.0 {
        accurate = ROUNDING * (sums.g_terms / sums.g2).sqrt() <= tolerance;
    }
    if !accurate {
        return Err(Error::Rounding(tolerance));
    }

    let force = match order {
        None => rows.iter().map(|row| row.g.map(|g| g / z)).collect(),
        Some(tree) => {
            // Threads write to scattered places. As atomics these need no proof that they
            // are different ones, and cost the same
            let force: Vec<[AtomicU64; D]> =
                (0..n).into_par_iter().map(|_| array::from_fn(|_| AtomicU64::new(0))).collect();
            rows.par_iter().zip(tree.order()).with_min_len(CHUNK).for_each(|(row, &i)| {
                for (to, g) in force[i as usize].iter().zip(row.g) {
                    to.store((g / z).to_bits(), Ordering::Relaxed);
                }
            });
            force.into_iter().map(|f| f.map(|v| f64::from_bits(v.into_inner()))).collect()
        }
    };
    Ok(Repulsion { force, z, dof_term: dof_sum / z, compressed: is_compressed })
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

/// The kernel matrix of some points with a compressed far field.
#[derive(Debug)]
pub(crate) struct Compressed<const D: usize> {
    pub tree: Tree<D>,
    pub bases: Vec<Basis<D>>,
}

impl<const D: usize> Compressed<D> {
    /// The matrix of centered points, or `None` where nothing can be compressed or a leaf
    /// would be too large.
    pub fn new(coords: &[Vec<f64>; D], kernel: Kernel, tolerance: f64) -> Result<Option<Self>, Error> {
        let largest = |x: &Vec<f64>| {
            let largest = |x: &[f64]| x.iter().fold(0.0, |max: f64, v| max.max(v.abs()));
            x.par_chunks(CHUNK).map(largest).reduce(|| 0.0, f64::max)
        };
        let radius = coords.iter().map(largest).fold(0.0, f64::max);
        if !radius.is_finite() {
            return Err(Error::Extent);
        }
        if radius < MIN_LEAF_WIDTH {
            return Ok(None);
        }
        // Boxes have a power of two for a width, so that layouts of any extent share the
        // proxy points
        let mut exponent = radius.log2().ceil() as i32;
        if 2f64.powi(exponent) < radius {
            exponent += 1;
        }
        exponent += 1;
        let width = 2f64.powi(exponent);
        if !width.is_finite() {
            return Err(Error::Extent);
        }
        let root = Aabb { corner: [-0.5 * width; D], width: [width; D] };
        let min_width = (width * 0.5f64.powi(MAX_LEVELS)).max(MIN_LEAF_WIDTH);
        if width <= min_width {
            return Ok(None);
        }
        let tree = Tree::new(coords.each_ref().map(Vec::as_slice), root, MAX_LEAF_POINTS, min_width);
        let largest_leaf = tree.leaves.iter().map(|&i| tree.nodes[i].points.len()).max();
        if tree.levels.len() <= 3 || largest_leaf > Some(MAX_COINCIDENT_POINTS) {
            return Ok(None);
        }

        let proxies: Vec<Arc<Vec<f64>>> = (0..tree.levels.len())
            .map(|level| match level < tree.min_far_level {
                true => Arc::default(),
                false => proxy_points::<D>(exponent - level as i32, tolerance),
            })
            .collect();
        let proxies: Vec<[&[f64]; D]> =
            proxies.iter().map(|p| array::from_fn(|k| &p[k * (p.len() / D)..][..p.len() / D])).collect();
        let bases = bases(&tree, kernel, tolerance, &proxies);
        Ok(Some(Self { tree, bases }))
    }

    /// The sums over the rows, in tree order, and Σ_ij M_ij.
    fn rows(&self, kernel: Kernel, with_dof: bool) -> (Vec<Row<D>>, f64) {
        // A const expression cannot add 1 to D
        match D {
            2 => self.rows_of::<3>(kernel, with_dof),
            3 => self.rows_of::<4>(kernel, with_dof),
            _ => unreachable!("trees have 2 or 3 dimensions"),
        }
    }

    fn rows_of<const N: usize>(&self, kernel: Kernel, with_dof: bool) -> (Vec<Row<D>>, f64) {
        let tree = &self.tree;
        let n = tree.coords[0].len();
        let mut x = vec![0.0; N * n];
        let mut rest = &mut x[..];
        for &leaf in &tree.leaves {
            let points = tree.nodes[leaf].points.clone();
            let (ones, coords) = rest.split_off_mut(..N * points.len()).unwrap().split_at_mut(points.len());
            ones.fill(1.0);
            for (to, from) in coords.chunks_exact_mut(points.len()).zip(&tree.coords) {
                to.copy_from_slice(&from[points.clone()]);
            }
        }
        let (y, dof_sum) = product::<D, N>(tree, &self.bases, kernel, &x, with_dof);

        let mut rows = vec![Row::default(); n];
        let mut rest = &mut rows[..];
        let leaves: Vec<(usize, &mut [Row<D>])> = (tree.leaves.iter())
            .map(|&i| (i, rest.split_off_mut(..tree.nodes[i].points.len()).unwrap()))
            .collect();
        leaves.into_par_iter().with_min_len(16).for_each(|(leaf, rows)| {
            let (start, m) = (tree.nodes[leaf].points.start, rows.len());
            let y = &y[N * start..][..N * m];
            for (i, row) in rows.iter_mut().enumerate() {
                let point: [f64; D] = array::from_fn(|k| tree.coords[k][start + i]);
                let s = y[i];
                let g: [f64; D] = array::from_fn(|k| point[k] * s - y[(k + 1) * m + i]);
                let norm2: f64 = point.iter().map(|v| v * v).sum();
                let kr2 = 2.0 * point.iter().zip(&g).map(|(y, g)| y * g).sum::<f64>();
                *row = Row { s, g, kr2, z_terms: 2.0 * norm2 * s, g_terms: norm2 * s * s };
            }
        });
        (rows, dof_sum)
    }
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
    /// The size of the terms that `kr2` is a difference of
    z_terms: f64,
    /// The square of the size of the terms that `g` is a difference of
    g_terms: f64,
}

impl<const D: usize> Default for Row<D> {
    fn default() -> Self {
        Self { s: 0.0, g: [0.0; D], kr2: 0.0, z_terms: 0.0, g_terms: 0.0 }
    }
}

/// Sums over all rows.
#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    s: f64,
    kr2: f64,
    g2: f64,
    z_terms: f64,
    g_terms: f64,
}

impl Sums {
    fn of<const D: usize>(rows: &[Row<D>]) -> Self {
        let chunk = |rows: &[Row<D>]| {
            rows.iter().fold(Self::default(), |sum, row| {
                let g2 = row.g.iter().map(|g| g * g).sum();
                sum.plus(Self { s: row.s, kr2: row.kr2, g2, z_terms: row.z_terms, g_terms: row.g_terms })
            })
        };
        let sums: Vec<Self> = rows.par_chunks(CHUNK).map(chunk).collect();
        sums.into_iter().fold(Self::default(), Self::plus)
    }

    fn plus(self, other: Self) -> Self {
        Self {
            s: self.s + other.s,
            kr2: self.kr2 + other.kr2,
            g2: self.g2 + other.g2,
            z_terms: self.z_terms + other.z_terms,
            g_terms: self.g_terms + other.g_terms,
        }
    }
}

/// The rows summed term by term, in the order of the points, and Σ_ij M_ij. Nothing cancels:
/// differences of the coordinates as they are given are exact, those of centered ones are not.
fn direct_rows<const D: usize>(
    points: &[[f64; D]],
    kernel: Kernel,
    with_dof: bool,
) -> (Vec<Row<D>>, Option<Tree<D>>, f64) {
    let n = points.len();
    let coords: [Vec<f64>; D] = array::from_fn(|k| points.iter().map(|p| p[k]).collect());
    let columns = coords.each_ref().map(Vec::as_slice);
    let ones = vec![1.0; n];
    let (rows, dof_sums): (Vec<Row<D>>, Vec<f64>) = (0..n)
        .into_par_iter()
        .map_init(
            || vec![0.0; n],
            |k_row, i| {
                let point = array::from_fn(|k| &coords[k][i..=i]);
                let mut dof_sum = 0.0;
                if with_dof {
                    dof_sum = kernel.block_with_dof(point, columns, &[1.0], &ones, k_row);
                } else {
                    kernel.block(point, columns, k_row);
                }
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
    (rows, None, dof_sums.iter().sum())
}
