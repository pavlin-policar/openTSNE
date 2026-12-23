use std::array;
use std::mem;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

use crate::geometry::Aabb;

/// A box of at least this many points is divided by several threads, each taking a chunk
/// of at least `CHUNK_POINTS`.
const PARALLEL_POINTS: usize = 4 * CHUNK_POINTS;
const CHUNK_POINTS: usize = 8192;
/// A box of at least this many points is divided further in a task of its own.
const TASK_POINTS: usize = 2048;

/// A box of the tree and the points in it.
#[derive(Clone, Debug)]
pub struct Node<const D: usize> {
    pub bounds: Aabb<D>,
    /// Its points, in tree order
    pub points: Range<usize>,
    /// 0 for the root
    pub level: usize,
    /// 0 for a leaf, otherwise one more than the highest child
    pub height: usize,
    pub parent: Option<usize>,
    /// The boxes that hold points, in the order of `points`; empty for a leaf
    pub children: Vec<usize>,
}

/// Points divided into a tree of boxes, and the blocks that the tree divides a matrix on
/// these points into.
///
/// Nodes are numbered in post-order: children before their parent, the root last. The tree
/// does not depend on the number of threads.
#[derive(Clone, Debug)]
pub struct Tree<const D: usize> {
    pub nodes: Vec<Node<D>>,
    /// The coordinates in tree order
    pub coords: [Vec<f64>; D],
    /// See [`Tree::order`]
    order: Vec<u32>,
    /// The nodes of each level, the root's first
    pub levels: Vec<Vec<usize>>,
    pub leaves: Vec<usize>,
    /// The pairs of nodes whose block is compressed. A pair stands for its block and the
    /// transpose.
    pub far: Vec<[usize; 2]>,
    /// The pairs of different leaves whose block is dense
    pub near: Vec<[usize; 2]>,
    /// The first level with a node that needs a basis: the smallest, over the far pairs,
    /// of the deeper level of the two. The last level where there are no far pairs.
    pub min_far_level: usize,
}

impl<const D: usize> Tree<D> {
    /// Divide `root` until a box holds at most `max_leaf_points` points or is no wider than
    /// `min_leaf_width`.
    ///
    /// # Panics
    ///
    /// If `D` is not 1, 2 or 3, there are no points or 2³² or more, the dimensions differ in
    /// length, `max_leaf_points` is 0, `min_leaf_width` is not positive, or the
    /// root box is not finite.
    pub fn new(points: [Vec<f64>; D], root: Aabb<D>, max_leaf_points: usize, min_leaf_width: f64) -> Self {
        const { assert!(1 <= D && D <= 3) };
        let n = points[0].len();
        assert!(n > 0 && u32::try_from(n).is_ok(), "unsupported number of points: {n}");
        assert!(points.iter().all(|x| x.len() == n), "dimensions differ in length");
        assert!(max_leaf_points > 0, "a leaf holds at least one point");
        assert!(min_leaf_width > 0.0, "points in one place cannot be divided");
        assert!(root.corner.iter().chain(&root.width).all(|v| v.is_finite()), "the root box is not finite");

        let mut coords = points;
        let mut order: Vec<u32> = (0..n as u32).into_par_iter().with_min_len(CHUNK_POINTS).collect();
        let mut spare_coords: [Vec<f64>; D] = array::from_fn(|_| vec![0.0; n]);
        let mut spare_order = vec![0; n];
        let mut part_of = vec![0; n];
        let divider = Divider { max_leaf_points, min_leaf_width };
        let branch = divider.divide(
            root,
            0,
            Points { coords: coords.each_mut().map(Vec::as_mut_slice), order: &mut order },
            Points { coords: spare_coords.each_mut().map(Vec::as_mut_slice), order: &mut spare_order },
            Location::Output,
            &mut part_of,
        );

        let mut nodes = Vec::new();
        branch.flatten(0, &mut nodes);
        let mut levels = vec![Vec::new(); nodes[nodes.len() - 1].height + 1];
        for (i, node) in nodes.iter().enumerate() {
            levels[node.level].push(i);
        }
        let leaves = (0..nodes.len()).filter(|&i| nodes[i].children.is_empty()).collect();

        let [far, near] = blocks(&nodes);
        let deeper = |&[a, b]: &[usize; 2]| nodes[a].level.max(nodes[b].level);
        let min_far_level =
            far.par_iter().with_min_len(CHUNK_POINTS).map(deeper).min().unwrap_or(levels.len() - 1);
        Self { nodes, coords, order, levels, leaves, far, near, min_far_level }
    }

    /// The original index of each point in tree order.
    pub fn order(&self) -> &[u32] {
        &self.order
    }

    pub fn root(&self) -> usize {
        self.nodes.len() - 1
    }

    /// The width of the boxes of a level.
    pub(crate) fn width(&self, level: usize) -> f64 {
        self.nodes[self.levels[level][0]].bounds.width[0]
    }

    /// Pairs instead of the far ones of nodes that both lie above a level: of nodes below these
    /// that do not both, or of leaves, which count as near. Those that `is_nothing` says so of are
    /// left out. `None` if there would be more pairs than `most`, with those that are near.
    pub(crate) fn lowered(
        &self,
        level: usize,
        most: usize,
        is_nothing: impl Fn(usize, usize) -> bool + Sync,
    ) -> Option<Lowered> {
        // Threads that stop because of the others change nothing: there are too many then
        let number = AtomicUsize::new(self.near.len());
        let lower = |pairs: &[[usize; 2]]| {
            let mut lowered = Lowered::default();
            for &[a, b] in pairs {
                self.lower([a, b], level, &is_nothing, &mut lowered);
                let new = mem::replace(&mut lowered.new, 0);
                if number.fetch_add(new, Ordering::Relaxed) + new > most {
                    return None;
                }
            }
            Some(lowered)
        };
        let parts: Option<Vec<Lowered>> = self.far.par_chunks(256).map(lower).collect();
        let parts = parts?;
        let all = |of: fn(&Lowered) -> &[[usize; 2]]| parts.iter().map(of).collect::<Vec<_>>().concat();
        Some(Lowered {
            far: all(|part| &part.far),
            near: [&self.near[..], &all(|part| &part.near)].concat(),
            left_out: all(|part| &part.left_out),
            min_far_level: level,
            new: 0,
        })
    }

    fn lower(
        &self,
        [a, b]: [usize; 2],
        level: usize,
        is_nothing: &impl Fn(usize, usize) -> bool,
        out: &mut Lowered,
    ) {
        let [node_a, node_b] = [&self.nodes[a], &self.nodes[b]];
        if node_a.level.max(node_b.level) >= level {
            out.new += 1;
            return out.far.push([a, b]);
        }
        if is_nothing(a, b) {
            return out.left_out.push([a, b]);
        }
        if node_a.children.is_empty() && node_b.children.is_empty() {
            out.new += 1;
            return out.near.push([a, b]);
        }
        // A leaf stays whole next to the children of the other node
        let (whole_a, whole_b) = ([a], [b]);
        let parts_a = if node_a.children.is_empty() { &whole_a } else { &node_a.children[..] };
        let parts_b = if node_b.children.is_empty() { &whole_b } else { &node_b.children[..] };
        for &a in parts_a {
            for &b in parts_b {
                self.lower([a, b], level, is_nothing, out);
            }
        }
    }

    /// Take these pairs, and return those so far in their place.
    pub(crate) fn exchange(&mut self, mut pairs: Lowered) -> Lowered {
        mem::swap(&mut self.far, &mut pairs.far);
        mem::swap(&mut self.near, &mut pairs.near);
        mem::swap(&mut self.min_far_level, &mut pairs.min_far_level);
        pairs
    }
}

/// The pairs of nodes that [`Tree::lowered`] makes, as those of a tree.
#[derive(Default)]
pub(crate) struct Lowered {
    far: Vec<[usize; 2]>,
    near: Vec<[usize; 2]>,
    min_far_level: usize,
    pub(crate) left_out: Vec<[usize; 2]>,
    /// Pairs that have not been counted yet
    new: usize,
}

/// The points of one box, in one of the two buffers.
struct Points<'a, const D: usize> {
    coords: [&'a mut [f64]; D],
    order: &'a mut [u32],
}

impl<'a, const D: usize> Points<'a, D> {
    fn len(&self) -> usize {
        self.order.len()
    }

    /// The first `n` points; `self` keeps the rest.
    fn take_front(&mut self, n: usize) -> Points<'a, D> {
        Points {
            coords: self.coords.each_mut().map(|x| x.split_off_mut(..n).unwrap()),
            order: self.order.split_off_mut(..n).unwrap(),
        }
    }

    fn reborrow(&mut self) -> Points<'_, D> {
        Points { coords: self.coords.each_mut().map(|x| &mut **x), order: self.order }
    }

    fn copy_from(&mut self, other: &Points<D>) {
        for (to, from) in self.coords.iter_mut().zip(&other.coords) {
            to.copy_from_slice(from);
        }
        self.order.copy_from_slice(other.order);
    }
}

/// Which buffer the points of a box are in. Sorting them by child moves them to the other
/// one, so that no level is copied back.
#[derive(Clone, Copy, PartialEq)]
enum Location {
    Output,
    Spare,
}

/// A node with its children, before they are numbered.
struct Branch<const D: usize> {
    bounds: Aabb<D>,
    points: Range<usize>,
    children: Vec<Branch<D>>,
}

impl<const D: usize> Branch<D> {
    /// Append this node's descendants and then the node itself. Returns its index.
    fn flatten(self, level: usize, nodes: &mut Vec<Node<D>>) -> usize {
        let children: Vec<usize> =
            self.children.into_iter().map(|child| child.flatten(level + 1, nodes)).collect();
        let index = nodes.len();
        let mut height = 0;
        for &child in &children {
            nodes[child].parent = Some(index);
            height = height.max(nodes[child].height + 1);
        }
        let Self { bounds, points, .. } = self;
        nodes.push(Node { bounds, points, level, height, parent: None, children });
        index
    }
}

struct Divider {
    max_leaf_points: usize,
    min_leaf_width: f64,
}

/// The largest number of parts that a box is divided into at once
const MAX_PARTS: usize = 64;

impl Divider {
    fn is_leaf<const D: usize>(&self, bounds: &Aabb<D>, n: usize) -> bool {
        n <= self.max_leaf_points || bounds.width[0] <= self.min_leaf_width
    }

    /// Divide a box whose points, from `start` on in tree order, are in `points`. `other` is
    /// the same range of the other buffer, and `part_of` scratch space.
    #[allow(clippy::too_many_arguments)]
    fn divide<const D: usize>(
        &self,
        bounds: Aabb<D>,
        start: usize,
        mut points: Points<D>,
        mut other: Points<D>,
        location: Location,
        part_of: &mut [u8],
    ) -> Branch<D> {
        let n = points.len();
        if self.is_leaf(&bounds, n) {
            return leaf(bounds, start, points, other, location);
        }
        // Several levels at a time, as many as it takes for leaves if the points are spread
        // evenly: each time, all points move
        let mut levels = 1;
        while MAX_PARTS >> (D * (levels + 1)) > 0 && n >> (D * levels) > self.max_leaf_points {
            levels += 1;
        }
        let counts = sort_by_part(&bounds, levels, points.reborrow(), other.reborrow(), part_of);
        let location = match location {
            Location::Output => Location::Spare,
            Location::Spare => Location::Output,
        };
        self.group(bounds, start, other, points, location, part_of, &counts[..1 << (D * levels)])
    }

    /// The branch of a box whose points are sorted by its parts of some level below, with
    /// `counts` points in each.
    #[allow(clippy::too_many_arguments)]
    fn group<const D: usize>(
        &self,
        bounds: Aabb<D>,
        start: usize,
        mut points: Points<D>,
        mut other: Points<D>,
        location: Location,
        mut part_of: &mut [u8],
        counts: &[usize],
    ) -> Branch<D> {
        let n = points.len();
        if counts.len() == 1 {
            return self.divide(bounds, start, points, other, location, part_of);
        }
        if self.is_leaf(&bounds, n) {
            return leaf(bounds, start, points, other, location);
        }
        let mut first = start;
        let mut parts = Vec::with_capacity(1 << D);
        for (child, counts) in counts.chunks_exact(counts.len() >> D).enumerate() {
            let count = counts.iter().sum();
            if count > 0 {
                let part_of = part_of.split_off_mut(..count).unwrap();
                let points = (points.take_front(count), other.take_front(count));
                parts.push((bounds.child(child), first, points, part_of, counts));
                first += count;
            }
        }
        let group = |(bounds, start, (points, other), part_of, counts): (_, _, _, &mut [u8], &[usize])| {
            self.group(bounds, start, points, other, location, part_of, counts)
        };
        let children = if n >= TASK_POINTS {
            parts.into_par_iter().with_max_len(1).map(group).collect()
        } else {
            parts.into_iter().map(group).collect()
        };
        Branch { bounds, points: start..start + n, children }
    }
}

fn leaf<const D: usize>(
    bounds: Aabb<D>,
    start: usize,
    points: Points<D>,
    mut other: Points<D>,
    location: Location,
) -> Branch<D> {
    if location == Location::Spare {
        other.copy_from(&points);
    }
    Branch { bounds, points: start..start + points.len(), children: Vec::new() }
}

/// Move the points of a box to `to`, sorted by its parts `levels` levels below: those of its
/// first child first, and among these those of the first child of that. The points of a part
/// keep their order. Returns how many each part has.
fn sort_by_part<const D: usize>(
    bounds: &Aabb<D>,
    levels: usize,
    from: Points<D>,
    to: Points<D>,
    part_of: &mut [u8],
) -> [usize; MAX_PARTS] {
    let n = from.len();
    let chunk =
        if n < PARALLEL_POINTS { n } else { n.div_ceil(rayon::current_num_threads()).max(CHUNK_POINTS) };
    let coords = from.coords.each_ref().map(|x| &**x);
    let order = &*from.order;

    // The points of each part in each chunk
    let count = |(i, part_of): (usize, &mut [u8])| {
        let points = i * chunk..i * chunk + part_of.len();
        part_of.fill(0);
        for (j, x) in coords.iter().enumerate() {
            let (corner, scale) = (bounds.corner[j], (1 << levels) as f64 / bounds.width[j]);
            let last = (1 << levels) - 1;
            for (part, x) in part_of.iter_mut().zip(&x[points.clone()]) {
                let place = (((x - corner) * scale) as u32).min(last);
                // Bit l of the place is bit D l + j of the part
                let place = match D {
                    1 => place,
                    _ => (place & 1) | (place & 2) << (D - 1) | (place & 4) << (2 * (D - 1)),
                };
                *part |= (place << j) as u8;
            }
        }
        let mut counts = [0; MAX_PARTS];
        for &part in &*part_of {
            counts[part as usize] += 1;
        }
        counts
    };
    let counts: Vec<[usize; MAX_PARTS]> = if chunk == n {
        vec![count((0, &mut *part_of))]
    } else {
        part_of.par_chunks_mut(chunk).enumerate().map(count).collect()
    };

    // Where the points of each chunk go: part by part, and in each part chunk by chunk
    let parts = 1 << (D * levels);
    let mut rest = to;
    let mut targets: Vec<Vec<Points<D>>> = counts.iter().map(|_| Vec::with_capacity(parts)).collect();
    for part in 0..parts {
        for (targets, counts) in targets.iter_mut().zip(&counts) {
            targets.push(rest.take_front(counts[part]));
        }
    }

    let scatter = |(i, (mut targets, part_of)): (usize, (Vec<Points<D>>, &[u8]))| {
        let mut next = [0; MAX_PARTS];
        for (k, &part) in part_of.iter().enumerate() {
            let part = part as usize;
            let (from, to) = (i * chunk + k, next[part]);
            let target = &mut targets[part];
            for j in 0..D {
                target.coords[j][to] = coords[j][from];
            }
            target.order[to] = order[from];
            next[part] += 1;
        }
    };
    if chunk == n {
        scatter((0, (targets.pop().unwrap(), &*part_of)));
    } else {
        targets.into_par_iter().zip(part_of.par_chunks(chunk)).enumerate().for_each(scatter);
    }

    array::from_fn(|part| counts.iter().map(|c| c[part]).sum())
}

/// The pairs of nodes whose blocks are compressed, and those whose blocks are dense.
fn blocks<const D: usize>(nodes: &[Node<D>]) -> [Vec<[usize; 2]>; 2] {
    let root = nodes.len() - 1;
    let small = (nodes[root].points.len() / 64).max(TASK_POINTS);
    let new = |small| Blocks { nodes, small, far: Vec::new(), near: Vec::new(), later: Vec::new() };
    let mut top = new(small);
    top.within(root);
    let divide = |pairs: &[[usize; 2]]| {
        let mut blocks = new(0);
        for &[a, b] in pairs {
            if a == b { blocks.within(a) } else { blocks.between(a, b) }
        }
        [blocks.far, blocks.near]
    };
    let mut parts = vec![[top.far, top.near]];
    parts.par_extend(top.later.par_chunks(16).map(divide));
    let all = |kind: usize| parts.iter().map(|part| &part[kind][..]).collect::<Vec<_>>().concat();
    rayon::join(|| all(0), || all(1)).into()
}

/// Sorts the blocks of the matrix into compressed and dense ones.
struct Blocks<'a, const D: usize> {
    nodes: &'a [Node<D>],
    /// Blocks of fewer rows and columns than this are left for later
    small: usize,
    far: Vec<[usize; 2]>,
    near: Vec<[usize; 2]>,
    /// Pairs that are not divided any further yet, those of a node and itself for `within`
    later: Vec<[usize; 2]>,
}

impl<const D: usize> Blocks<'_, D> {
    fn is_small(&self, a: usize, b: usize) -> bool {
        self.nodes[a].points.len() + self.nodes[b].points.len() < self.small
    }

    /// The blocks between different nodes below `node`.
    fn within(&mut self, node: usize) {
        if self.is_small(node, node) {
            return self.later.push([node; 2]);
        }
        let children = &self.nodes[node].children;
        for &child in children {
            self.within(child);
        }
        for (i, &a) in children.iter().enumerate() {
            for &b in &children[i + 1..] {
                self.between(a, b);
            }
        }
    }

    /// The blocks between `a` and `b`, or those of their children where the two are near.
    fn between(&mut self, a: usize, b: usize) {
        if self.is_small(a, b) {
            return self.later.push([a, b]);
        }
        let (node_a, node_b) = (&self.nodes[a], &self.nodes[b]);
        if node_a.bounds.is_far_from(&node_b.bounds) {
            self.far.push([a, b]);
        } else if node_a.children.is_empty() && node_b.children.is_empty() {
            self.near.push([a, b]);
        } else {
            // A leaf stays whole next to the children of the other node
            let (whole_a, whole_b) = ([a], [b]);
            let parts_a = if node_a.children.is_empty() { &whole_a } else { &node_a.children[..] };
            let parts_b = if node_b.children.is_empty() { &whole_b } else { &node_b.children[..] };
            for &a in parts_a {
                for &b in parts_b {
                    self.between(a, b);
                }
            }
        }
    }
}
