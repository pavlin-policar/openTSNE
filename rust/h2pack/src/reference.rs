//! The repulsion of a fixed layout on other points.

use std::array;
use std::ops::Range;

use rayon::prelude::*;

use crate::basis::Bases;
use crate::expansion::{Expansion, FIELDS};
use crate::geometry::{Aabb, SEPARATION};
use crate::kernel::{Kernel, Points, SCALE_OF_TINY};
use crate::level::{self, Transfers};
use crate::repulsion::{Error, MIN_COMPRESSED_POINTS, TOLERANCE, center, divide};
use crate::simd::{Simd, dispatch};
use crate::tree::{Node, Tree};

/// Kernel values that are computed at a time
const CHUNK: usize = 256;
/// Room for these. Clearing it for each block takes longer than most blocks do
type Buffer = [f64; CHUNK];
/// How far outside the root box points can be for the compressed far field, in its widths. The
/// largest boxes with a basis are a quarter of the root wide, and their bases are made for
/// points up to 15 of their widths away. This covers the range that openTSNE limits new points
/// to.
const MARGIN: f64 = 0.25;
/// The number of points in a leaf at most, in 1-D, 2-D and 3-D. Fewer make for faster sums, but
/// the fields take longer to expand. Optimizing new points takes hundreds of sums.
const LEAF_POINTS: [usize; 3] = [80, 80, 120];
/// By how much what boxes add to a point one width away may exceed what they add to this one. They
/// are accurate relative to the former. With few degrees of freedom, a point is never that far
/// from everything.
const TRUSTED: f64 = 10.0;
/// What may be left out of a sum over the points, relative to it and to the tolerance
const LEFT_OUT: f64 = 0.01;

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
    /// The smallest and the largest of these
    extent: [[f64; D]; 2],
    tree: Option<Hierarchy<D>>,
}

#[derive(Debug)]
struct Hierarchy<const D: usize> {
    tree: Tree<D>,
    center: [f64; D],
    flat_width: f64,
    /// By level, q one box width away, or 0 where K does not change across a box
    beside: Vec<f64>,
    /// The far field of each node. `None` for a node that has no basis, or has a child
    /// without one.
    far: Vec<Option<Far<D>>>,
    fields: Option<Fields<D>>,
}

/// The field of the layout in each box.
#[derive(Debug)]
struct Fields<const D: usize> {
    /// By level. The kernel changes less across smaller boxes, which most are
    expansions: Vec<Expansion<D>>,
    /// By node, the coefficients of the sums over what lies a box width away
    coefficients: Vec<Vec<[f64; FIELDS]>>,
    /// By node, the nodes that hold everything else
    near: Vec<Vec<usize>>,
}

/// What stands for the points of a node: its skeleton, and what each point of that carries.
/// This is the sums of [1, y, |y|²] over the points of the node, each with a weight, with y
/// relative to the center of its box.
#[derive(Debug)]
struct Far<const D: usize> {
    center: [f64; D],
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
        assert!(TOLERANCE.contains(&tolerance), "unsupported tolerance: {tolerance}");
        let (mut tree, mut bases) = (None, None);
        let mut coords: [Vec<f64>; D] = array::from_fn(|k| points.iter().map(|p| p[k]).collect());
        if points.len() >= MIN_COMPRESSED_POINTS {
            let centered = center(points)?;
            let center = centered.center;
            let divided = divide(centered, kernel, tolerance, LEAF_POINTS[D - 1])?;
            coords = array::from_fn(|k| divided.order().iter().map(|&i| points[i as usize][k]).collect());
            // Boxes that K does not change across have one from any distance
            let flat_width = kernel.flat_width(tolerance);
            let is_flat = |level: &Vec<usize>| divided.nodes[level[0]].bounds.width[0] <= flat_width;
            let flat_level = divided.levels.iter().position(is_flat).unwrap_or(usize::MAX);
            level::begin();
            let first = divided.min_far_level.min(flat_level);
            let bases = bases.insert(Bases::new(&divided, first, kernel, tolerance, false, false));
            let far = far_fields(&divided, bases, &center, &coords);
            let beside = |level: &Vec<usize>| match divided.nodes[level[0]].bounds.width[0] {
                width if width <= flat_width => 0.0,
                width => kernel.q_at(width * width),
            };
            let beside = divided.levels.iter().map(beside).collect();
            tree = Some(Hierarchy { tree: divided, center, flat_width, beside, far, fields: None });
        }
        let extent = [
            coords.each_ref().map(|x| x.iter().copied().fold(f64::INFINITY, f64::min)),
            coords.each_ref().map(|x| x.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
        ];
        let mut reference = Self { kernel, tolerance, coords, extent, tree };
        let fields = reference.tree.as_ref().zip(bases.as_ref()).and_then(|(tree, bases)| match D {
            1 => reference.expand::<3>(tree, bases),
            2 => reference.expand::<4>(tree, bases),
            _ => reference.expand::<5>(tree, bases),
        });
        if let Some(tree) = &mut reference.tree {
            tree.fields = fields;
        }
        Ok(reference)
    }

    /// Whether the far field is compressed. Otherwise sums run over all points.
    pub fn is_compressed(&self) -> bool {
        self.tree.is_some()
    }

    /// The largest order of the polynomials, or 0 where the kernel falls too fast across a box for
    /// any. Each point then walks the tree by itself.
    pub fn order(&self) -> usize {
        self.tree
            .as_ref()
            .and_then(|tree| tree.fields.as_ref())
            .map_or(0, |fields| fields.expansions[0].order)
    }

    /// Whether this is the reference of exactly these points and settings.
    pub fn matches(&self, points: &[[f64; D]], kernel: Kernel, tolerance: f64) -> bool {
        let same = |(place, i): (usize, usize)| (0..D).all(|k| self.coords[k][place] == points[i][k]);
        self.kernel == kernel
            && self.tolerance == tolerance
            && points.len() == self.coords[0].len()
            && match &self.tree {
                None => (0..points.len()).all(|i| same((i, i))),
                Some(tree) => tree.tree.order().iter().map(|&i| i as usize).enumerate().all(same),
            }
    }

    /// Z_i = Σ_j q_ij and the force Σ_j q_ij (x_i - y_j) / (1 + r_ij² / a) / Z_i for each of `points`, over
    /// the points y_j of the reference. Neither depends on the other points. Where rounding is all that is
    /// left of Z_i, or nothing is, there is no force.
    pub fn sums(&self, points: &[[f64; D]]) -> Vec<(f64, [f64; D])> {
        let sum = |buffer: &mut Buffer, x: &[f64; D]| {
            let (mut sum, mut scale) = (Sum::default(), 1.0);
            match &self.tree {
                Some(tree) => {
                    self.query(tree, x, &mut sum, buffer);
                    // A sum that is nothing but errors may also be negative
                    if sum.beside > TRUSTED * sum.z || sum.z.is_nan() {
                        sum = Sum::default();
                        self.nearest_first(tree, tree.tree.root(), x, false, &mut sum, buffer);
                    }
                }
                None => self.near(0..self.coords[0].len(), x, &mut sum, buffer),
            }
            if self.kernel.underflows(sum.z, self.farthest(x)) {
                (sum, scale) = (Sum::default(), SCALE_OF_TINY);
                match &self.tree {
                    Some(tree) => self.nearest_first(tree, tree.tree.root(), x, true, &mut sum, buffer),
                    None => self.tiny(0..self.coords[0].len(), x, &mut sum),
                }
            }
            let has_force = sum.z >= f64::MIN_POSITIVE;
            (sum.z, sum.g.map(|g| if has_force { g / (scale * sum.z) } else { 0.0 }))
        };
        points.par_iter().with_min_len(16).map_init(|| [0.0; CHUNK], sum).collect()
    }

    fn query(&self, tree: &Hierarchy<D>, x: &[f64; D], sum: &mut Sum<D>, buffer: &mut Buffer) {
        let nodes = &tree.tree.nodes;
        let mut node = tree.tree.root();
        let centered = tree.centered(x);
        if !nodes[node].bounds.contains(&centered, MARGIN) {
            return self.near(0..self.coords[0].len(), x, sum, buffer);
        }
        let Some(fields) = tree.fields.as_ref().filter(|_| nodes[node].bounds.contains(&centered, 0.0))
        else {
            return self.visit(tree, node, x, &centered, sum, buffer);
        };
        // The smallest box around x. Where there are no points of the reference there is none
        while let Some(&child) =
            nodes[node].children.iter().find(|&&child| nodes[child].bounds.contains(&centered, 0.0))
        {
            node = child;
        }
        fields.add(node, &nodes[node], &centered, sum);
        for &near in &fields.near[node] {
            self.visit(tree, near, x, &centered, sum, buffer);
        }
    }

    /// Add the sums over the points of a node, from the largest nodes below it that are far
    /// enough from `x`.
    fn visit(
        &self,
        tree: &Hierarchy<D>,
        i: usize,
        x: &[f64; D],
        centered: &[f64; D],
        sum: &mut Sum<D>,
        buffer: &mut Buffer,
    ) {
        let node = &tree.tree.nodes[i];
        // Bases are for points from one width on
        if let Some(far) = tree.compressed(i)
            && (node.bounds.width[0] <= tree.flat_width || !node.bounds.contains(centered, 1.0))
        {
            sum.beside += node.points.len() as f64 * tree.beside[node.level];
            return self.far(far, x, sum, buffer);
        }
        if node.children.is_empty() {
            self.near(node.points.clone(), x, sum, buffer);
        }
        for &child in &node.children {
            self.visit(tree, child, x, centered, sum, buffer);
        }
    }

    /// The largest squared distance that a point of the reference may have to `x`.
    fn farthest(&self, x: &[f64; D]) -> f64 {
        let [low, high] = &self.extent;
        (0..D).map(|k| (x[k] - low[k]).abs().max((x[k] - high[k]).abs()).powi(2)).sum()
    }

    /// Add the sums over the points of a node, from the nearest boxes on. Those that add nothing next to
    /// what is there are left out, and those whose errors are small next to it are taken as a whole. This
    /// is for places where the kernel has fallen by so much from everything that the errors of other
    /// boxes would be larger than the sums. With `is_tiny`, the kernel itself has fallen too far for them,
    /// and all that is left is summed point by point.
    fn nearest_first(
        &self,
        tree: &Hierarchy<D>,
        i: usize,
        x: &[f64; D],
        is_tiny: bool,
        sum: &mut Sum<D>,
        buffer: &mut Buffer,
    ) {
        let centered = tree.centered(x);
        let place = Aabb { corner: centered, width: [0.0; D] };
        let distance = |i: usize| tree.tree.nodes[i].bounds.distance(&place);
        let limit = LEFT_OUT * self.tolerance / self.coords[0].len() as f64;
        if self.kernel.q_at(distance(i).powi(2)) <= limit * sum.z {
            return;
        }
        let node = &tree.tree.nodes[i];
        let beside = sum.beside + node.points.len() as f64 * tree.beside[node.level];
        if let Some(far) = tree.compressed(i)
            && !is_tiny
            && beside <= TRUSTED * sum.z
            && !node.bounds.contains(&centered, 1.0)
        {
            sum.beside = beside;
            return self.far(far, x, sum, buffer);
        }
        if node.children.is_empty() {
            let points = node.points.clone();
            return if is_tiny { self.tiny(points, x, sum) } else { self.near(points, x, sum, buffer) };
        }
        let mut children = node.children.clone();
        children.sort_by(|&a, &b| distance(a).total_cmp(&distance(b)));
        for child in children {
            self.nearest_first(tree, child, x, is_tiny, sum, buffer);
        }
    }

    /// The fields in all boxes, from the largest ones down: the field in a box is that in its
    /// parent, and those of the nodes next to the parent that lie a width from the box. `N` is
    /// `D` + 2.
    fn expand<const N: usize>(&self, tree: &Hierarchy<D>, bases: &Bases<f64, D>) -> Option<Fields<D>> {
        let (nodes, root) = (&tree.tree.nodes, tree.tree.root());
        let expansion = |level: usize| {
            // Two levels down are the largest boxes that have anything a width away
            let width = nodes[root].bounds.width[0] * 0.5f64.powi(level.max(2) as i32);
            Expansion::for_box(width, self.kernel.dof(), self.tolerance)
        };
        let expansions =
            (0..tree.tree.levels.len()).into_par_iter().map(expansion).collect::<Option<Vec<_>>>()?;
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

        let mut fields = Fields { expansions, coefficients: vec![Vec::new(); nodes.len()], near };
        fields.coefficients[root] = vec![[0.0; FIELDS]; fields.expansions[0].size()];
        for level in &tree.tree.levels[1..] {
            let first = &nodes[level[0]];
            let expansion = &fields.expansions[first.level];
            let places: [Vec<f64>; D] = array::from_fn(|k| {
                let place = |j| 0.5 * first.bounds.width[k] * expansion.node(j)[k];
                (0..expansion.size()).map(place).collect()
            });
            let transfers = bases.level(&tree.tree, level[0]).map(|level| Transfers::new(level, places));
            let expand = |&i: &usize| {
                let (node, parent) = (&nodes[i], nodes[i].parent.unwrap());
                // Most of the sources are boxes of the same level
                let transfer = |source: usize| {
                    let far = tree.compressed(source).filter(|_| nodes[source].level == node.level)?;
                    Some((source, far, transfers.as_ref()?))
                };
                let mut transferred = vec![Sum::default(); expansion.size()];
                let (mut moments, mut sums) = (Vec::new(), Vec::new());
                for (source, far, transfers) in far[i].iter().filter_map(|&source| transfer(source)) {
                    let (to, from) = (node.bounds.center(), nodes[source].bounds.center());
                    let offset: [f64; D] = array::from_fn(|k| to[k] - from[k]);
                    moments.clear();
                    moments.extend_from_slice(&far.mass);
                    moments.extend_from_slice(&far.second);
                    far.first.iter().for_each(|first| moments.extend_from_slice(first));
                    let size = expansion.size();
                    sums.clear();
                    sums.resize(N * size, 0.0);
                    transfers.block(offset).add_product::<N>(&moments, [0.0; N], &mut sums);
                    for (j, sum) in transferred.iter_mut().enumerate() {
                        let delta = array::from_fn(|k| offset[k] + transfers.places[k][j]);
                        let first = array::from_fn(|k| sums[(k + 2) * size + j]);
                        sum.add_moments(delta, sums[j], first, sums[size + j], self.kernel.dof());
                    }
                }
                let mut buffer = [0.0; CHUNK];
                let value = |j: usize| {
                    let place = expansion.node(j);
                    let centered: [f64; D] = array::from_fn(|k| {
                        node.bounds.corner[k] + 0.5 * node.bounds.width[k] * (1.0 + place[k])
                    });
                    let x = array::from_fn(|k| tree.center[k] + centered[k]);
                    let mut sum = transferred[j].clone();
                    fields.add(parent, &nodes[parent], &centered, &mut sum);
                    for &source in far[i].iter().filter(|&&source| transfer(source).is_none()) {
                        match tree.compressed(source) {
                            Some(far) => self.far(far, &x, &mut sum, &mut buffer),
                            None => self.near(nodes[source].points.clone(), &x, &mut sum, &mut buffer),
                        }
                    }
                    let mut values = [0.0; FIELDS];
                    values[0] = sum.z;
                    values[1..=D].copy_from_slice(&sum.g);
                    values
                };
                let mut values = (0..expansion.size()).map(value).collect();
                expansion.fit(&mut values);
                values
            };
            let expanded: Vec<_> = level.par_iter().map(expand).collect();
            for (&i, coefficients) in level.iter().zip(expanded) {
                fields.coefficients[i] = coefficients;
            }
        }
        Some(fields)
    }

    fn near(&self, points: Range<usize>, x: &[f64; D], sum: &mut Sum<D>, buffer: &mut Buffer) {
        self.for_each_chunk(self.coords.each_ref().map(|p| &p[points.clone()]), x, buffer, |chunk, k| {
            let points = self.coords.each_ref().map(|p| &p[points.clone()][chunk.clone()]);
            let sums = near_sums(k, points, x);
            sum.z += sums.0 + sums.1 / self.kernel.dof();
            sum.g.iter_mut().zip(sums.2).for_each(|(g, v)| *g += v);
        });
    }

    /// As `near`, where K may underflow and q does not. The forces have a factor of `SCALE_OF_TINY`.
    fn tiny(&self, points: Range<usize>, x: &[f64; D], sum: &mut Sum<D>) {
        for i in points {
            let difference: [f64; D] = array::from_fn(|k| x[k] - self.coords[k][i]);
            let (q, force) = self.kernel.tiny(difference);
            sum.z += q;
            sum.g.iter_mut().zip(force).for_each(|(g, v)| *g += v);
        }
    }

    fn far(&self, far: &Far<D>, x: &[f64; D], sum: &mut Sum<D>, buffer: &mut Buffer) {
        let delta: [f64; D] = array::from_fn(|k| x[k] - far.center[k]);
        self.for_each_chunk(far.coords.each_ref().map(Vec::as_slice), x, buffer, |chunk, k| {
            let first = far.first.each_ref().map(|v| &v[chunk.clone()]);
            let (mass, first, second) = far_sums(k, &far.mass[chunk.clone()], first, &far.second[chunk]);
            sum.add_moments(delta, mass, first, second, self.kernel.dof());
        });
    }

    /// Call `f` with ranges of the points and K between these and `x`.
    fn for_each_chunk(
        &self,
        points: Points<D>,
        x: &[f64; D],
        buffer: &mut Buffer,
        mut f: impl FnMut(Range<usize>, &[f64]),
    ) {
        let n = points[0].len();
        for start in (0..n).step_by(CHUNK) {
            let chunk = start..(start + CHUNK).min(n);
            let values = &mut buffer[..chunk.len()];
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
        self.far[node].as_ref().filter(|far| far.mass.len() < self.tree.nodes[node].points.len())
    }
}

impl<const D: usize> Fields<D> {
    /// Add the field of a node at a point in its box.
    fn add(&self, i: usize, node: &Node<D>, centered: &[f64; D], sum: &mut Sum<D>) {
        let bounds = &node.bounds;
        let place = array::from_fn(|k| 2.0 * (centered[k] - bounds.corner[k]) / bounds.width[k] - 1.0);
        let values = self.expansions[node.level].evaluate(&self.coefficients[i], place);
        sum.z += values[0];
        sum.g.iter_mut().zip(&values[1..]).for_each(|(g, v)| *g += v);
    }
}

#[derive(Clone, Debug)]
struct Sum<const D: usize> {
    z: f64,
    g: [f64; D],
    /// What the compressed boxes in these sums add to a point that is one width away from them
    beside: f64,
}

impl<const D: usize> Default for Sum<D> {
    fn default() -> Self {
        Self { z: 0.0, g: [0.0; D], beside: 0.0 }
    }
}

impl<const D: usize> Sum<D> {
    /// Add the sums over points y next to a center: `mass` is Σ K, `first` Σ K y and `second`
    /// Σ K |y|², with y relative to that, as is `delta` for the point that they repel.
    fn add_moments(&mut self, delta: [f64; D], mass: f64, first: [f64; D], second: f64, dof: f64) {
        let mut r2 = delta.iter().map(|v| v * v).sum::<f64>() * mass + second;
        for d in 0..D {
            self.g[d] += delta[d] * mass - first[d];
            r2 -= 2.0 * delta[d] * first[d];
        }
        self.z += mass + r2 / dof;
    }
}

dispatch! {
    /// Σ k m for the mass, the first moments and the second
    fn far_sums<f64: const D: usize>(
        k: &[f64], mass: &[f64], first: Points<D>, second: &[f64],
    ) -> (f64, [f64; D], f64) = far_sums_body
}
#[inline(always)]
fn far_sums_body<S: Simd<Real = f64>, const D: usize>(
    k: &[f64],
    mass: &[f64],
    first: Points<D>,
    second: &[f64],
) -> (f64, [f64; D], f64) {
    let n = k.len();
    assert!(mass.len() == n && second.len() == n && first.iter().all(|m| m.len() == n));
    let mut wide = (S::splat(0.0), [S::splat(0.0); D], S::splat(0.0));
    let mut j = 0;
    // SAFETY: all of these hold `n` values
    while j + S::LANES <= n {
        let weight = unsafe { S::load(k.as_ptr().add(j)) };
        wide.0 = weight.mul_add(unsafe { S::load(mass.as_ptr().add(j)) }, wide.0);
        for d in 0..D {
            wide.1[d] = weight.mul_add(unsafe { S::load(first[d].as_ptr().add(j)) }, wide.1[d]);
        }
        wide.2 = weight.mul_add(unsafe { S::load(second.as_ptr().add(j)) }, wide.2);
        j += S::LANES;
    }
    let mut sums = (wide.0.sum(), wide.1.map(S::sum), wide.2.sum());
    for j in j..n {
        sums.0 += k[j] * mass[j];
        for d in 0..D {
            sums.1[d] += k[j] * first[d][j];
        }
        sums.2 += k[j] * second[j];
    }
    sums
}
dispatch! {
    /// Σ k, Σ k r² and Σ k (x - y) over the points y, with r their distance to x
    fn near_sums<f64: const D: usize>(k: &[f64], points: Points<D>, x: &[f64; D]) -> (f64, f64, [f64; D])
    = near_sums_body
}
#[inline(always)]
fn near_sums_body<S: Simd<Real = f64>, const D: usize>(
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

/// Take the moments of the points up the tree, with the transposes of the bases. The boxes are
/// relative to `origin`, and `coords` are not.
fn far_fields<const D: usize>(
    tree: &Tree<D>,
    bases: &Bases<f64, D>,
    origin: &[f64; D],
    coords: &[Vec<f64>; D],
) -> Vec<Option<Far<D>>> {
    let mut fields: Vec<Option<Far<D>>> = tree.nodes.iter().map(|_| None).collect();
    let field = |fields: &[Option<Far<D>>], i: usize| {
        let node = &tree.nodes[i];
        let places = bases.places(tree, i);
        let rank = places[0].len();
        let boxed = node.bounds.center();
        let center: [f64; D] = array::from_fn(|k| origin[k] + boxed[k]);
        let mut moments = vec![Moments { mass: 0.0, first: [0.0; D], second: 0.0 }; rank];
        let mut gather = |rows: &mut dyn Iterator<Item = Moments<D>>, basis: &[f64]| {
            for (row, weights) in rows.zip(basis.chunks_exact(rank)) {
                for (m, w) in moments.iter_mut().zip(weights) {
                    m.mass += w * row.mass;
                    m.second += w * row.second;
                    for (m, v) in m.first.iter_mut().zip(row.first) {
                        *m += w * v;
                    }
                }
            }
        };
        let mut complete = rank > 0;
        if complete && node.children.is_empty() {
            let local: [Vec<f64>; D] =
                array::from_fn(|k| coords[k][node.points.clone()].iter().map(|x| x - center[k]).collect());
            let point = Moments { mass: 1.0, first: [0.0; D], second: 0.0 };
            let mut rows = (0..node.points.len()).map(|i| point.shifted(array::from_fn(|k| local[k][i])));
            gather(&mut rows, &bases.leaf(tree, i, &local));
        }
        for (number, &child) in node.children.iter().enumerate() {
            let Some(far) = fields[child].as_ref().filter(|_| complete) else {
                complete = false;
                break;
            };
            let from = tree.nodes[child].bounds.center();
            let shift = array::from_fn(|k| from[k] - boxed[k]);
            let mut rows = (0..far.mass.len()).map(|i| far.moments(i).shifted(shift));
            gather(&mut rows, &bases.child(tree, i, number).entries());
        }
        complete.then(|| Far {
            center,
            coords: array::from_fn(|k| places[k].iter().map(|x| x + center[k]).collect()),
            mass: moments.iter().map(|m| m.mass).collect(),
            first: array::from_fn(|k| moments.iter().map(|m| m.first[k]).collect()),
            second: moments.iter().map(|m| m.second).collect(),
        })
    };
    // Children come before their parents
    for level in tree.levels.iter().rev() {
        let of_level: Vec<_> = level.par_iter().map(|&i| field(&fields, i)).collect();
        for (&i, far) in level.iter().zip(of_level) {
            fields[i] = far;
        }
    }
    fields
}
