//! The repulsion of a fixed layout on other points.

use std::array;
use std::ops::Range;

use rayon::prelude::*;

use crate::expansion::{Expansion, FIELDS};
use crate::geometry::{Aabb, SEPARATION};
use crate::kernel::{Kernel, Points};
use crate::repulsion::{Compressed, Error, MIN_COMPRESSED_POINTS, center};
use crate::simd::{Simd, dispatch, dot};

/// Kernel values that are computed at a time
const CHUNK: usize = 256;
/// How far outside the root box points can be for the compressed far field, in its widths. The
/// proxy points of a box reach 4 of its widths out, and the largest boxes with a basis are a
/// quarter of the root wide. This covers the range that openTSNE limits new points to.
const MARGIN: f64 = 0.25;

/// A layout that repels other points. It holds its own copy of the points and never changes.
///
/// A point sums over the few boxes next to it. The rest of the layout it takes from a
/// polynomial: each box has one for the field, inside it, of all that lies at least a box
/// width away. The field does not depend on the points that it acts on, so it is expanded
/// once, and each of these is evaluated by itself.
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
    fields: Option<Fields<D>>,
}

/// The field of the layout in each box.
#[derive(Debug)]
struct Fields<const D: usize> {
    expansion: Expansion<D>,
    /// By node, the coefficients of the sums over what lies a box width away
    coefficients: Vec<Vec<[f64; FIELDS]>>,
    /// By node, the nodes that hold everything else
    near: Vec<Vec<usize>>,
}

/// What stands for the points of a node: its skeleton, and what each point of that carries.
/// This is the sums of [1, y, |y|²] over the points of the node, each with a weight, with y
/// relative to the first of them.
#[derive(Debug)]
struct Far<const D: usize> {
    coords: [Vec<f64>; D],
    mass: Vec<f64>,
    first: [Vec<f64>; D],
    second: Vec<f64>,
}

/// These sums for one point.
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

impl<const D: usize> Far<D> {
    fn moments(&self, i: usize) -> Moments<D> {
        Moments { mass: self.mass[i], first: array::from_fn(|k| self.first[k][i]), second: self.second[i] }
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
                tree = Some(Hierarchy { matrix, center, far, fields: None });
            }
        }
        let mut reference = Self { kernel, tolerance, coords, tree };
        let fields = reference.tree.as_ref().and_then(|tree| reference.expand(tree));
        if let Some(tree) = &mut reference.tree {
            tree.fields = fields;
        }
        Ok(reference)
    }

    /// Whether the far field is compressed. Otherwise sums run over all points.
    pub fn is_compressed(&self) -> bool {
        self.tree.is_some()
    }

    /// The order of the polynomials, or 0 where the kernel falls too fast across a box for
    /// any. Each point then walks the tree by itself.
    pub fn order(&self) -> usize {
        self.tree.as_ref().and_then(|tree| tree.fields.as_ref()).map_or(0, |fields| fields.expansion.order)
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
                Some(tree) => self.query(tree, x, &mut sum),
                None => self.near(0..self.coords[0].len(), x, &mut sum),
            }
            (sum.z, sum.g)
        };
        points.par_iter().with_min_len(16).map(sum).collect()
    }

    fn query(&self, tree: &Hierarchy<D>, x: &[f64; D], sum: &mut Sum<D>) {
        let nodes = &tree.matrix.tree.nodes;
        let mut node = tree.matrix.tree.root();
        let centered = tree.centered(x);
        if !nodes[node].bounds.contains(&centered, MARGIN) {
            return self.near(0..self.coords[0].len(), x, sum);
        }
        let Some(fields) = tree.fields.as_ref().filter(|_| nodes[node].bounds.contains(&centered, 0.0))
        else {
            return self.visit(tree, node, x, &centered, sum);
        };
        // The smallest box around x. Where there are no points of the reference there is none
        while let Some(&child) =
            nodes[node].children.iter().find(|&&child| nodes[child].bounds.contains(&centered, 0.0))
        {
            node = child;
        }
        fields.add(node, &nodes[node].bounds, &centered, sum);
        for &near in &fields.near[node] {
            self.visit(tree, near, x, &centered, sum);
        }
    }

    /// Add the sums over the points of a node, from the largest nodes below it that are far
    /// enough from `x`.
    fn visit(&self, tree: &Hierarchy<D>, i: usize, x: &[f64; D], centered: &[f64; D], sum: &mut Sum<D>) {
        let node = &tree.matrix.tree.nodes[i];
        // The proxy points begin one width from the box
        if i != tree.matrix.tree.root()
            && let Some(far) = tree.compressed(i)
            && !node.bounds.contains(centered, 1.0)
        {
            return self.far(far, node.points.start, x, sum);
        }
        if node.children.is_empty() {
            self.near(node.points.clone(), x, sum);
        }
        for &child in &node.children {
            self.visit(tree, child, x, centered, sum);
        }
    }

    /// The fields in all boxes, from the largest ones down: the field in a box is that in its
    /// parent, and those of the nodes next to the parent that lie a width from the box.
    fn expand(&self, tree: &Hierarchy<D>) -> Option<Fields<D>> {
        let (nodes, root) = (&tree.matrix.tree.nodes, tree.matrix.tree.root());
        // Two levels down are the largest boxes that have anything a width away
        let width = 0.25 * nodes[root].bounds.width[0];
        let expansion = Expansion::for_box(width, self.kernel.dof(), self.tolerance)?;
        let mut near = vec![Vec::new(); nodes.len()];
        let mut far = near.clone();
        near[root].push(root);
        // Parents come after their children
        for (i, node) in nodes.iter().enumerate().rev() {
            let Some(parent) = node.parent else { continue };
            let (mut near_node, mut far_node) = (Vec::new(), Vec::new());
            for source in &near[parent] {
                // A leaf stays whole
                let whole = std::slice::from_ref(source);
                let children = &nodes[*source].children;
                for &part in if children.is_empty() { whole } else { children } {
                    let bounds = &nodes[part].bounds;
                    let apart = SEPARATION * node.bounds.width[0].max(bounds.width[0]);
                    if node.bounds.gap(bounds) >= apart { &mut far_node } else { &mut near_node }.push(part);
                }
            }
            (near[i], far[i]) = (near_node, far_node);
        }

        let mut fields = Fields { expansion, coefficients: vec![Vec::new(); nodes.len()], near };
        fields.coefficients[root] = vec![[0.0; FIELDS]; fields.expansion.size()];
        for level in &tree.matrix.tree.levels[1..] {
            let expand = |&i: &usize| {
                let (node, parent) = (&nodes[i], nodes[i].parent.unwrap());
                let value = |j: usize| {
                    let place = fields.expansion.node(j);
                    let centered: [f64; D] = array::from_fn(|k| {
                        node.bounds.corner[k] + 0.5 * node.bounds.width[k] * (1.0 + place[k])
                    });
                    let x = array::from_fn(|k| tree.center[k] + centered[k]);
                    let mut sum = Sum { z: 0.0, g: [0.0; D] };
                    fields.add(parent, &nodes[parent].bounds, &centered, &mut sum);
                    for &source in &far[i] {
                        match tree.compressed(source) {
                            Some(far) => self.far(far, nodes[source].points.start, &x, &mut sum),
                            None => self.near(nodes[source].points.clone(), &x, &mut sum),
                        }
                    }
                    let mut values = [0.0; FIELDS];
                    values[0] = sum.z;
                    values[1..=D].copy_from_slice(&sum.g);
                    values
                };
                let mut values = (0..fields.expansion.size()).map(value).collect();
                fields.expansion.fit(&mut values);
                values
            };
            let expanded: Vec<_> = level.par_iter().map(expand).collect();
            for (&i, coefficients) in level.iter().zip(expanded) {
                fields.coefficients[i] = coefficients;
            }
        }
        Some(fields)
    }

    fn near(&self, points: Range<usize>, x: &[f64; D], sum: &mut Sum<D>) {
        self.for_each_chunk(self.coords.each_ref().map(|p| &p[points.clone()]), x, |chunk, k| {
            let points = self.coords.each_ref().map(|p| &p[points.clone()][chunk.clone()]);
            let sums = near_sums(k, points, x);
            sum.z += sums.0 + sums.1 / self.kernel.dof();
            sum.g.iter_mut().zip(sums.2).for_each(|(g, v)| *g += v);
        });
    }

    fn far(&self, far: &Far<D>, first: usize, x: &[f64; D], sum: &mut Sum<D>) {
        let delta: [f64; D] = array::from_fn(|k| x[k] - self.coords[k][first]);
        self.for_each_chunk(far.coords.each_ref().map(Vec::as_slice), x, |chunk, k| {
            let mass = product(k, &far.mass[chunk.clone()]);
            let mut r2 =
                delta.iter().map(|v| v * v).sum::<f64>() * mass + product(k, &far.second[chunk.clone()]);
            for d in 0..D {
                let first = product(k, &far.first[d][chunk.clone()]);
                sum.g[d] += delta[d] * mass - first;
                r2 -= 2.0 * delta[d] * first;
            }
            sum.z += mass + r2 / self.kernel.dof();
        });
    }

    /// Call `f` with ranges of the points and K between these and `x`.
    fn for_each_chunk(&self, points: Points<D>, x: &[f64; D], mut f: impl FnMut(Range<usize>, &[f64])) {
        let mut values = [0.0; CHUNK];
        let n = points[0].len();
        for start in (0..n).step_by(CHUNK) {
            let chunk = start..(start + CHUNK).min(n);
            let values = &mut values[..chunk.len()];
            let x = x.each_ref().map(|x| array::from_ref(x).as_slice());
            self.kernel.block(x, points.map(|p| &p[chunk.clone()]), values);
            f(chunk, values);
        }
    }
}

impl<const D: usize> Hierarchy<D> {
    fn centered(&self, x: &[f64; D]) -> [f64; D] {
        array::from_fn(|k| x[k] - self.center[k])
    }

    /// The far field of a node, if it has fewer points than the node.
    fn compressed(&self, node: usize) -> Option<&Far<D>> {
        self.far[node].as_ref().filter(|far| far.mass.len() < self.matrix.tree.nodes[node].points.len())
    }
}

impl<const D: usize> Fields<D> {
    /// Add the field of a node at a point in its box.
    fn add(&self, node: usize, bounds: &Aabb<D>, centered: &[f64; D], sum: &mut Sum<D>) {
        let place = array::from_fn(|k| 2.0 * (centered[k] - bounds.corner[k]) / bounds.width[k] - 1.0);
        let values = self.expansion.evaluate(&self.coefficients[node], place);
        sum.z += values[0];
        sum.g.iter_mut().zip(&values[1..]).for_each(|(g, v)| *g += v);
    }
}

struct Sum<const D: usize> {
    z: f64,
    g: [f64; D],
}

dispatch! {
    fn product<>(a: &[f64], b: &[f64]) -> f64 = dot
}
dispatch! {
    /// Σ k, Σ k r² and Σ k (x - y) over the points y, with r their distance to x
    fn near_sums<const D: usize>(k: &[f64], points: Points<D>, x: &[f64; D]) -> (f64, f64, [f64; D])
    = near_sums_body
}
#[inline(always)]
fn near_sums_body<S: Simd, const D: usize>(
    k: &[f64],
    points: Points<D>,
    x: &[f64; D],
) -> (f64, f64, [f64; D]) {
    let n = k.len();
    assert!(points.iter().all(|p| p.len() == n));
    let (wide_x, minus) = (x.map(S::splat), S::splat(-1.0));
    let mut wide = (S::splat(0.0), S::splat(0.0), [S::splat(0.0); D]);
    let mut j = 0;
    // SAFETY: `k` and each dimension of the points hold `n` values
    while j + S::LANES <= n {
        let weight = unsafe { S::load(k.as_ptr().add(j)) };
        let mut kr2 = wide.1;
        for d in 0..D {
            let difference = unsafe { S::load(points[d].as_ptr().add(j)) }.mul_add(minus, wide_x[d]);
            let product = weight.times(difference);
            kr2 = product.mul_add(difference, kr2);
            wide.2[d] = wide.2[d].plus(product);
        }
        (wide.0, wide.1) = (wide.0.plus(weight), kr2);
        j += S::LANES;
    }
    let mut sums = (wide.0.sum(), wide.1.sum(), wide.2.map(S::sum));
    for j in j..n {
        sums.0 += k[j];
        for d in 0..D {
            let difference = x[d] - points[d][j];
            sums.1 += k[j] * difference * difference;
            sums.2[d] += k[j] * difference;
        }
    }
    sums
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
                Some((0..far.mass.len()).map(move |i| far.moments(i).shifted(shift)))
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
            Far {
                coords: coords.each_ref().map(|x| basis.skeleton.iter().map(|&i| x[i]).collect()),
                mass: moments.iter().map(|m| m.mass).collect(),
                first: array::from_fn(|k| moments.iter().map(|m| m.first[k]).collect()),
                second: moments.iter().map(|m| m.second).collect(),
            }
        }));
    }
    fields
}
