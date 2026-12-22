//! The repulsion of a fixed layout on other points.

use std::array;

use rayon::prelude::*;

use crate::kernel::{Kernel, Points};
use crate::repulsion::{Compressed, Error, MIN_COMPRESSED_POINTS, center};

/// Kernel values that are computed at a time
const CHUNK: usize = 256;

/// A layout that repels other points. It holds its own copy of the points and never changes.
#[derive(Debug)]
pub struct Reference<const D: usize> {
    kernel: Kernel,
    tolerance: f64,
    /// The points as they were given, in tree order where there is a tree. Subtracting two
    /// centered points can lose a small distance in an otherwise wide layout.
    coords: [Vec<f64>; D],
    tree: Option<Hierarchy<D>>,
}

#[derive(Debug)]
struct Hierarchy<const D: usize> {
    matrix: Compressed<D>,
    center: [f64; D],
    /// The far field of each node. `None` for a node that has no basis, or has a child
    /// without one.
    far: Vec<Option<Far<D>>>,
}

/// What stands for the points of a node: its skeleton, and what each point of that carries.
#[derive(Debug)]
struct Far<const D: usize> {
    coords: [Vec<f64>; D],
    moments: Vec<Moments<D>>,
}

/// The sums of [1, y, |y|²] over points, each with a weight, with y relative to the first
/// point of the node.
#[derive(Clone, Copy, Debug)]
struct Moments<const D: usize> {
    mass: f64,
    first: [f64; D],
    second: f64,
}

impl<const D: usize> Moments<D> {
    /// The same sums relative to a point that lies `shift` before the current one.
    fn shifted(self, shift: [f64; D]) -> Self {
        let first: [f64; D] = array::from_fn(|k| self.first[k] + shift[k] * self.mass);
        let second = (0..D).fold(self.second, |sum, k| sum + shift[k] * (self.first[k] + first[k]));
        Self { mass: self.mass, first, second }
    }
}

impl<const D: usize> Reference<D> {
    pub fn new(points: &[[f64; D]], kernel: Kernel, tolerance: f64) -> Result<Self, Error> {
        assert!(!points.is_empty(), "a layout has points");
        assert!(tolerance > 0.0 && tolerance < 1.0, "a tolerance between 0 and 1");
        let mut tree = None;
        let mut coords: [Vec<f64>; D] = array::from_fn(|k| points.iter().map(|p| p[k]).collect());
        if points.len() >= MIN_COMPRESSED_POINTS {
            let (center, centered) = center(points)?;
            if let Some(matrix) = Compressed::new(&centered, kernel, tolerance)? {
                coords =
                    array::from_fn(|k| matrix.tree.order().iter().map(|&i| points[i as usize][k]).collect());
                let far = far_fields(&matrix, &coords);
                tree = Some(Hierarchy { matrix, center, far });
            }
        }
        Ok(Self { kernel, tolerance, coords, tree })
    }

    /// Whether this is the reference of exactly these points and settings.
    pub fn matches(&self, points: &[[f64; D]], kernel: Kernel, tolerance: f64) -> bool {
        let same = |(place, i): (usize, usize)| (0..D).all(|k| self.coords[k][place] == points[i][k]);
        self.kernel == kernel
            && self.tolerance == tolerance
            && points.len() == self.coords[0].len()
            && match &self.tree {
                None => (0..points.len()).all(|i| same((i, i))),
                Some(tree) => tree.matrix.tree.order().iter().map(|&i| i as usize).enumerate().all(same),
            }
    }

    /// Σ_j q_ij and Σ_j q_ij (x_i - y_j) / (1 + r_ij² / a) for each of `points`, over the
    /// points y_j of the reference. Neither depends on the other points.
    pub fn sums(&self, points: &[[f64; D]]) -> Vec<(f64, [f64; D])> {
        let sum = |x: &[f64; D]| {
            let mut sum = Sum { z: 0.0, g: [0.0; D] };
            match &self.tree {
                None => self.near(0, self.coords[0].len(), x, &mut sum),
                Some(tree) => {
                    let root = tree.matrix.tree.root();
                    // Outside the root box, the bases of the largest boxes would have to
                    // reach past their proxy points
                    let bounds = &tree.matrix.tree.nodes[root].bounds;
                    let outside = (0..D).any(|k| {
                        let distance = x[k] - tree.center[k] - bounds.corner[k];
                        !(0.0..=bounds.width[k]).contains(&distance)
                    });
                    if outside {
                        self.near(0, self.coords[0].len(), x, &mut sum);
                    } else {
                        self.visit(tree, root, x, &mut sum);
                    }
                }
            }
            (sum.z, sum.g)
        };
        points.par_iter().map(sum).collect()
    }

    fn visit(&self, tree: &Hierarchy<D>, i: usize, x: &[f64; D], sum: &mut Sum<D>) {
        let node = &tree.matrix.tree.nodes[i];
        if let Some(far) = &tree.far[i]
            && far.moments.len() < node.points.len()
        {
            // The proxy points begin one width from the box
            let (corner, width) = (&node.bounds.corner, &node.bounds.width);
            let apart = (0..D).any(|k| {
                let distance = x[k] - tree.center[k] - corner[k];
                distance < -width[k] || distance > 2.0 * width[k]
            });
            if apart {
                return self.far(far, node.points.start, x, sum);
            }
        }
        if node.children.is_empty() {
            self.near(node.points.start, node.points.end, x, sum);
        }
        for &child in &node.children {
            self.visit(tree, child, x, sum);
        }
    }

    /// Call `f` with each of the points and K between it and `x`.
    fn for_each(&self, points: Points<D>, x: &[f64; D], mut f: impl FnMut(usize, f64)) {
        let mut values = [0.0; CHUNK];
        let n = points[0].len();
        for start in (0..n).step_by(CHUNK) {
            let values = &mut values[..CHUNK.min(n - start)];
            let chunk = points.map(|p| &p[start..start + values.len()]);
            self.kernel.block(x.each_ref().map(array::from_ref::<f64>).map(|x| &x[..]), chunk, values);
            for (i, &k) in values.iter().enumerate() {
                f(start + i, k);
            }
        }
    }

    fn near(&self, start: usize, end: usize, x: &[f64; D], sum: &mut Sum<D>) {
        let points = self.coords.each_ref().map(|p| &p[start..end]);
        self.for_each(points, x, |i, k| {
            let difference: [f64; D] = array::from_fn(|d| x[d] - points[d][i]);
            let r2: f64 = difference.iter().map(|v| v * v).sum();
            // K vanishes long before r² overflows
            if k > 0.0 {
                sum.z += k * (1.0 + r2 / self.kernel.dof());
                for (g, v) in sum.g.iter_mut().zip(difference) {
                    *g += k * v;
                }
            }
        });
    }

    fn far(&self, far: &Far<D>, first: usize, x: &[f64; D], sum: &mut Sum<D>) {
        let delta: [f64; D] = array::from_fn(|k| x[k] - self.coords[k][first]);
        let norm2: f64 = delta.iter().map(|v| v * v).sum();
        self.for_each(far.coords.each_ref().map(Vec::as_slice), x, |i, k| {
            let m = &far.moments[i];
            let mut cross = 0.0;
            for d in 0..D {
                sum.g[d] += k * (delta[d] * m.mass - m.first[d]);
                cross += delta[d] * m.first[d];
            }
            let kr2 = norm2 * m.mass - 2.0 * cross + m.second;
            sum.z += k * (m.mass + kr2 / self.kernel.dof());
        });
    }
}

struct Sum<const D: usize> {
    z: f64,
    g: [f64; D],
}

/// Take the moments of the points up the tree, with the transposes of the bases.
fn far_fields<const D: usize>(matrix: &Compressed<D>, coords: &[Vec<f64>; D]) -> Vec<Option<Far<D>>> {
    let tree = &matrix.tree;
    let mut fields: Vec<Option<Far<D>>> = Vec::with_capacity(tree.nodes.len());
    // Children come before their parents
    for (node, basis) in tree.nodes.iter().zip(&matrix.bases) {
        let start = node.points.start;
        let from = |i: usize| -> [f64; D] { array::from_fn(|k| coords[k][i] - coords[k][start]) };
        let rows: Option<Vec<Moments<D>>> = if basis.rank() == 0 {
            None
        } else if node.children.is_empty() {
            let point = Moments { mass: 1.0, first: [0.0; D], second: 0.0 };
            Some(node.points.clone().map(|i| point.shifted(from(i))).collect())
        } else {
            let children = node.children.iter().map(|&child| {
                let shift = from(tree.nodes[child].points.start);
                let far = fields[child].as_ref()?;
                Some(far.moments.iter().map(move |m| m.shifted(shift)))
            });
            children.collect::<Option<Vec<_>>>().map(|children| children.into_iter().flatten().collect())
        };
        fields.push(rows.map(|rows| {
            let mut moments = vec![Moments { mass: 0.0, first: [0.0; D], second: 0.0 }; basis.rank()];
            for (row, weights) in rows.iter().zip(basis.matrix.chunks_exact(basis.rank())) {
                for (m, w) in moments.iter_mut().zip(weights) {
                    m.mass += w * row.mass;
                    m.second += w * row.second;
                    for (m, v) in m.first.iter_mut().zip(row.first) {
                        *m += w * v;
                    }
                }
            }
            let coords = coords.each_ref().map(|x| basis.skeleton.iter().map(|&i| x[i]).collect());
            Far { coords, moments }
        }));
    }
    fields
}
