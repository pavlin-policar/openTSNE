//! The sums over all pairs of points, from a tree and its bases.

use std::array;
use std::ops::Range;

use rayon::prelude::*;

use crate::basis::Bases;
use crate::kernel::Kernel;
use crate::level::Level;
use crate::moments::{Columns, add_field, add_points, products};
use crate::pairs::{
    Buffer, Leaf, Totals, flat_leaves, leaf_leaf, leaf_skeleton, padded, within_flat_leaf, within_leaf,
};
use crate::panels::Panels;
use crate::real::Real;
use crate::tree::Tree;

/// The pairs of nodes are divided into this many tasks at most, whatever the number of
/// threads: the order in which blocks are added up decides the rounding of the result.
const TASKS: usize = 128;
/// The cost of a task at least, in pairs of points
const TASK_COST: usize = 1 << 16;

/// Going up and down, a subtree of no more than this part of the points, or of no more than so
/// many, is up to one thread
const SUBTREES: usize = 128;
const SUBTREE_POINTS: usize = 512;

/// The coordinates of the points of each leaf relative to the center of its box, as `Leaf`
/// takes them.
pub(crate) struct Local<T> {
    values: Vec<T>,
    /// Where each leaf starts, by node, in units of the columns of a leaf
    start: Vec<usize>,
    /// The width of the layout at most. A single box may be much wider than its points
    extent: f64,
}

impl<T: Real> Local<T> {
    pub(crate) fn new<const D: usize>(tree: &Tree<D>) -> Self {
        let mut start = vec![0; tree.nodes.len()];
        let mut end = 0;
        for &leaf in &tree.leaves {
            start[leaf] = end;
            end += padded(tree.nodes[leaf].points.len());
        }
        let mut values = vec![T::ZERO; D * end];
        by_leaf(tree, D, padded, &mut values).into_par_iter().with_min_len(16).for_each(|(leaf, out)| {
            let node = &tree.nodes[leaf];
            let center = node.bounds.center();
            for (k, column) in out.chunks_exact_mut(padded(node.points.len())).enumerate() {
                let points = &tree.coords[k][node.points.clone()];
                Leaf::<T, D>::fill(column, points.iter().map(|x| T::of(x - center[k])));
            }
        });
        let extent = match tree.leaves[..] {
            [_] => 2.0 * tree.coords.iter().flatten().fold(0.0, |max: f64, x| max.max(x.abs())),
            _ => tree.width(0),
        };
        Self { values, start, extent }
    }

    pub(crate) fn leaf<const D: usize>(&self, tree: &Tree<D>, leaf: usize) -> Leaf<'_, T, D> {
        let n = tree.nodes[leaf].points.len();
        Leaf::new(&self.values[D * self.start[leaf]..][..D * padded(n)], n)
    }
}

/// Whether K is 1 between all points of two leaves, which may be the same. There may be any
/// number of points.
pub(crate) fn are_flat<const D: usize>(tree: &Tree<D>, flat_width: f64, a: usize, b: usize) -> bool {
    // The flat width is for points that lie at most three such boxes apart in each dimension.
    // Two leaves next to each other do. Far pairs may not, least of all those of a lowered tree
    let [a, b] = [a, b].map(|leaf| &tree.nodes[leaf].bounds);
    let widths = [a.width[0], b.width[0]];
    let between = 0.5 * (widths[0] + widths[1]);
    let (a, b) = (a.center(), b.center());
    widths.iter().all(|&width| width <= flat_width)
        && (0..D).all(|k| (a[k] - b[k]).abs() + between <= 3.0 * flat_width)
}

/// The parts of `values` that belong to each leaf: `columns` columns with `size` values for a
/// number of points.
pub(crate) fn by_leaf<'a, T, const D: usize>(
    tree: &Tree<D>,
    columns: usize,
    size: impl Fn(usize) -> usize,
    mut values: &'a mut [T],
) -> Vec<(usize, &'a mut [T])> {
    // Leaves are numbered in the order of their points
    let size = |leaf: usize| columns * size(tree.nodes[leaf].points.len());
    tree.leaves.iter().map(|&i| (i, values.split_off_mut(..size(i)).unwrap())).collect()
}

/// Σ_j K_ij (x_i - x_j) for each point, and Σ_ij K_ij over i ≠ j and Σ_ij M_ij, the latter only if
/// `with_dof`. `N` is `D` + 1.
///
/// The sums are divided by leaf, with D columns of `padded` values for each. Returns also what
/// `of_leaf` makes of each leaf and its sums.
///
/// Leaves of up to `flat_width` count as points in one place, with K = 1 between them.
///
/// Blocks between points are evaluated when they are needed and not kept, since a layout moves
/// after one product.
///
/// What stands for a node in the far field are coefficients, of polynomials or at its skeleton:
/// going up the tree Σ 1 and Σ x, and going down Σ K and Σ K x. Here, too, x is relative to the
/// center of the box of the node, since the sums over K (x - y) are differences of these: relative
/// to anything far away, they would lose the accuracy of their terms.
pub(crate) fn product<T: Real, const D: usize, const N: usize, R: Send>(
    tree: &Tree<D>,
    bases: &Bases<T, D>,
    kernel: Kernel,
    local: &Local<T>,
    flat_width: f64,
    with_dof: bool,
    of_leaf: impl Fn(usize, &[T]) -> R + Sync,
) -> (Vec<T>, Totals, Vec<R>) {
    assert_eq!(N, D + 1);
    let layout = Layout::<T, D, N>::new(tree, bases, kernel, local, flat_width, with_dof);
    let scratch = || Scratch {
        place: vec![usize::MAX; 3 * tree.nodes.len()],
        k: Vec::new(),
        m: Vec::new(),
        panels: Default::default(),
        sums: Vec::new(),
        buffer: Box::default(),
    };
    let up = layout.upward();
    let sweep = |scratch: &mut Scratch<T>, task: &Task| layout.sweep(&up, task, scratch);
    let parts: Vec<Part<T>> = layout.tasks().par_iter().with_max_len(1).map_init(scratch, sweep).collect();
    let (y, of_leaves) = layout.downward(&up, &Contributions::new(&parts, 3 * tree.nodes.len()), of_leaf);
    let sum = parts.iter().fold(Totals::default(), |sum, part| sum.plus(part.sum));
    let (far_sums, of_leaves): (Vec<f64>, Vec<R>) = of_leaves.into_iter().unzip();
    // So far, each pair has been counted once
    let totals = Totals { k: 2.0 * sum.k + far_sums.iter().sum::<f64>(), m: 2.0 * sum.m, ..sum };
    (y, totals, of_leaves)
}

/// Consecutive pairs of one kind.
enum Task {
    Far(Range<usize>),
    /// Leaves with themselves
    Leaves(Range<usize>),
    Near(Range<usize>),
}

/// How a far pair of nodes is taken.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    /// Point by point
    Points,
    /// The points of the first one, a leaf, and the skeleton of the second
    First,
    Second,
    /// The skeletons of both
    Skeletons,
    /// The modes of both, which the level has blocks for
    Modes,
}

/// A call and its loops cost about as much as this many pairs of points.
const CALL: u32 = 32;

/// What the blocks of a task add to the result. The vectors they add to are the coefficients
/// of a node, which `slot` counts first, the sums of the points of a leaf, or the coefficients of
/// the modes of a node.
struct Part<T> {
    values: Vec<T>,
    /// Slots, and where each starts in `values`
    places: Vec<(usize, usize)>,
    /// Over pairs that each count once, except for what the coefficients hold of Σ K
    sum: Totals,
}

/// The parts that add to each slot.
struct Contributions<'a, T> {
    parts: &'a [Part<T>],
    /// Where those of a slot start in `places`
    first: Vec<usize>,
    /// Parts, in their order, and places in their values
    places: Vec<(usize, usize)>,
}

impl<'a, T: Real> Contributions<'a, T> {
    fn new(parts: &'a [Part<T>], slots: usize) -> Self {
        let mut first = vec![0; slots + 1];
        for (slot, _) in parts.iter().flat_map(|part| &part.places) {
            first[slot + 1] += 1;
        }
        for i in 0..slots {
            first[i + 1] += first[i];
        }
        let mut next = first.clone();
        let mut places = vec![(0, 0); first[slots]];
        for (i, part) in parts.iter().enumerate() {
            for &(slot, start) in &part.places {
                places[next[slot]] = (i, start);
                next[slot] += 1;
            }
        }
        Self { parts, first, places }
    }

    fn of(&self, slot: usize) -> &[(usize, usize)] {
        &self.places[self.first[slot]..self.first[slot + 1]]
    }

    fn add_up(&self, slot: usize, out: &mut [T]) {
        for &(part, start) in self.of(slot) {
            for (out, v) in out.iter_mut().zip(&self.parts[part].values[start..]) {
                *out += *v;
            }
        }
    }
}

/// What stands for the nodes.
struct Coefficients<T> {
    /// By level, at the skeletons of those nodes that need them
    skeletons: Vec<Vec<T>>,
    /// By level, of the polynomials that nodes share with it
    polynomials: Vec<Vec<Columns<T>>>,
    /// Of the modes of all nodes. Not in use going down
    modes: Vec<T>,
}

/// The coefficients of consecutive nodes, and the sums of their points.
struct Section<'a, T> {
    /// By level, those of its nodes that are among them
    levels: Vec<Slices<'a, T>>,
    modes: Slice<'a, T>,
    sums: Slice<'a, T>,
}

#[derive(Default)]
struct Slices<'a, T> {
    skeletons: Slice<'a, T>,
    polynomials: Slice<'a, Columns<T>>,
}

/// A part of a longer slice, by the places in that.
struct Slice<'a, T> {
    start: usize,
    values: &'a mut [T],
}

impl<T> Default for Slice<'_, T> {
    fn default() -> Self {
        Self { start: 0, values: &mut [] }
    }
}

impl<T> Section<'_, T> {
    fn reborrow(&mut self) -> Section<'_, T> {
        let levels = self.levels.iter_mut().map(|slices| Slices {
            skeletons: slices.skeletons.reborrow(),
            polynomials: slices.polynomials.reborrow(),
        });
        Section { levels: levels.collect(), modes: self.modes.reborrow(), sums: self.sums.reborrow() }
    }
}

impl<'a, T> Slice<'a, T> {
    fn new(values: &'a mut [T]) -> Self {
        Self { start: 0, values }
    }

    fn reborrow(&mut self) -> Slice<'_, T> {
        Slice { start: self.start, values: self.values }
    }

    /// Split off the part with these places. `self` keeps what is after it.
    fn take(&mut self, places: Range<usize>) -> Slice<'a, T> {
        self.values.split_off_mut(..places.start - self.start).unwrap();
        self.start = places.end;
        Slice { start: places.start, values: self.values.split_off_mut(..places.len()).unwrap() }
    }

    fn at(&self, places: Range<usize>) -> &[T] {
        &self.values[places.start - self.start..places.end - self.start]
    }

    fn at_mut(&mut self, places: Range<usize>) -> &mut [T] {
        &mut self.values[places.start - self.start..places.end - self.start]
    }
}

#[derive(Default)]
struct Buffers<T> {
    values: Vec<T>,
    columns: Vec<Columns<T>>,
}

struct Scratch<T> {
    /// Where a slot starts in the values of the current part, or `usize::MAX`
    place: Vec<usize>,
    k: Vec<T>,
    m: Vec<T>,
    /// K, its transpose, and M
    panels: [Panels<T>; 3],
    sums: Vec<T>,
    buffer: Box<Buffer<T>>,
}

struct Layout<'a, T, const D: usize, const N: usize> {
    tree: &'a Tree<D>,
    bases: &'a Bases<T, D>,
    kernel: Kernel,
    local: &'a Local<T>,
    with_dof: bool,
    flat_width: f64,
    /// What a pair of points costs, relative to the cheapest kernel
    weight: f32,
    /// The size of the skeleton of each node
    rank: Vec<usize>,
    /// How each far pair is taken, and what that costs
    ways: Vec<(Way, u32)>,
    /// Where the coefficients of a node at its skeleton start among those of its level, and
    /// their number, 0 if nothing needs them
    skeletons: Vec<(usize, usize)>,
    /// The number of a node among those of its level
    number: Vec<usize>,
    /// By level, the number of polynomials that its nodes share, if they do
    polynomials: Vec<usize>,
    /// Where the coefficients of the modes of each node start, and how many modes there are
    modes: Vec<(usize, usize)>,
}

impl<'a, T: Real, const D: usize, const N: usize> Layout<'a, T, D, N> {
    fn new(
        tree: &'a Tree<D>,
        bases: &'a Bases<T, D>,
        kernel: Kernel,
        local: &'a Local<T>,
        flat_width: f64,
        with_dof: bool,
    ) -> Self {
        let rank: Vec<usize> = (0..tree.nodes.len()).map(|i| bases.places(tree, i)[0].len()).collect();
        let mut number = vec![0; tree.nodes.len()];
        for level in &tree.levels {
            level.iter().enumerate().for_each(|(i, &node)| number[node] = i);
        }
        let mut next = 0;
        let modes = (0..tree.nodes.len())
            .map(|i| {
                let (start, modes) = (next, bases.level(tree, i).map_or(0, |level| level.modes.modes()));
                next += N * modes;
                (start, modes)
            })
            .collect();
        let polynomials =
            |level: &Vec<usize>| bases.level(tree, level[0]).map_or(0, |level| products(D, level.order));
        let polynomials = tree.levels.iter().map(polynomials).collect();
        let weight = if kernel.dof() == 1.0 && !with_dof { 1.0 } else { 5.0 };
        let (ways, skeletons) = (Vec::new(), Vec::new());
        let mut new = Self {
            tree,
            bases,
            kernel,
            local,
            with_dof,
            flat_width,
            weight,
            rank,
            ways,
            skeletons,
            number,
            polynomials,
            modes,
        };
        new.ways = new.ways();
        new.skeletons = new.skeletons();
        new
    }

    fn far_levels(&self) -> Range<usize> {
        self.tree.min_far_level..self.tree.levels.len()
    }

    /// Where the coefficients at the skeletons go, with nothing for nodes that need none: those
    /// that share polynomials, unless a leaf is next to the skeleton or a parent has a basis of
    /// its own.
    fn skeletons(&self) -> Vec<(usize, usize)> {
        let nodes = &self.tree.nodes;
        let mut needed: Vec<bool> =
            (0..nodes.len()).map(|i| self.bases.level(self.tree, i).is_none()).collect();
        for i in 0..nodes.len() {
            if let Some(parent) = nodes[i].parent {
                needed[i] |= self.bases.level(self.tree, parent).is_none();
            }
        }
        for (&[a, b], (way, _)) in self.tree.far.iter().zip(&self.ways) {
            match way {
                Way::First => needed[b] = true,
                Way::Second => needed[a] = true,
                Way::Skeletons => (needed[a], needed[b]) = (true, true),
                Way::Points | Way::Modes => {}
            }
        }
        let mut places = vec![(0, 0); nodes.len()];
        for level in &self.tree.levels[self.far_levels()] {
            let mut next = 0;
            for &node in level {
                let size = if needed[node] { N * self.rank[node] } else { 0 };
                places[node] = (next, size);
                next += size;
            }
        }
        places
    }

    /// Where the coefficients of a node at its skeleton are among those of its level.
    fn at_skeleton(&self, node: usize) -> Range<usize> {
        let (start, size) = self.skeletons[node];
        start..start + size
    }

    /// Where the coefficients of `count` nodes in polynomials are among those of their level.
    fn in_polynomials(&self, node: usize, count: usize) -> Range<usize> {
        let (number, size) = (self.number[node], self.polynomials[self.tree.nodes[node].level]);
        number * size..(number + count) * size
    }

    fn in_modes(&self, node: usize) -> Range<usize> {
        let (start, modes) = self.modes[node];
        start..start + N * modes
    }

    /// Where the sums of the points of a leaf are.
    fn of_points(&self, leaf: usize) -> Range<usize> {
        let start = D * self.local.start[leaf];
        start..start + D * padded(self.tree.nodes[leaf].points.len())
    }

    fn skeleton<'b>(&self, levels: &'b [Vec<T>], node: usize) -> &'b [T] {
        &levels[self.tree.nodes[node].level][self.at_skeleton(node)]
    }

    fn new_coefficients(&self) -> Coefficients<T> {
        let far = |level: usize| self.far_levels().contains(&level);
        let levels = || (0..self.tree.levels.len()).map(|level| (level, &self.tree.levels[level]));
        let skeletons = levels().map(|(level, nodes)| {
            let size = nodes.last().filter(|_| far(level)).map_or(0, |&i| self.at_skeleton(i).end);
            vec![T::ZERO; size]
        });
        let polynomials = levels().map(|(level, nodes)| {
            vec![[T::ZERO; 4]; if far(level) { nodes.len() * self.polynomials[level] } else { 0 }]
        });
        Coefficients { skeletons: skeletons.collect(), polynomials: polynomials.collect(), modes: Vec::new() }
    }

    /// The nodes from the first one below a node to itself: they are numbered in post-order.
    fn subtree(&self, node: usize) -> Range<usize> {
        let mut first = node;
        while let Some(&child) = self.tree.nodes[first].children.first() {
            first = child;
        }
        first..node + 1
    }

    /// Whether one thread takes all nodes below this one. Threads then do not wait for each other at
    /// each level, and find coefficients still in their caches when they need them again.
    fn is_undivided(&self, node: usize) -> bool {
        let largest = (self.tree.coords[0].len() / SUBTREES).max(SUBTREE_POINTS);
        let node = &self.tree.nodes[node];
        node.points.len() <= largest || node.children.is_empty()
    }

    fn whole<'b>(&self, coefficients: &'b mut Coefficients<T>, sums: &'b mut [T]) -> Section<'b, T> {
        let Coefficients { skeletons, polynomials, modes } = coefficients;
        let slices = |(skeletons, polynomials): (&'b mut Vec<T>, &'b mut Vec<Columns<T>>)| Slices {
            skeletons: Slice::new(skeletons),
            polynomials: Slice::new(polynomials),
        };
        Section {
            levels: skeletons.iter_mut().zip(polynomials).map(slices).collect(),
            modes: Slice::new(modes),
            sums: Slice::new(sums),
        }
    }

    /// The children of a node, and what the section has for the subtree of each.
    fn divided<'b>(&self, node: usize, section: &'b mut Section<T>) -> Vec<(usize, Section<'b, T>)> {
        let mut rest = section.reborrow();
        let (has_modes, has_sums) = (!rest.modes.values.is_empty(), !rest.sums.values.is_empty());
        let of_child = |&child: &usize| {
            let nodes = self.subtree(child);
            let of_level = |(slices, level): (&mut Slices<'b, T>, usize)| {
                let all = &self.tree.levels[level];
                let [first, end] = [nodes.start, nodes.end].map(|end| all.partition_point(|&i| i < end));
                if first == end || level < self.tree.min_far_level {
                    return Slices::default();
                }
                let skeletons = self.at_skeleton(all[first]).start..self.at_skeleton(all[end - 1]).end;
                Slices {
                    skeletons: slices.skeletons.take(skeletons),
                    polynomials: slices.polynomials.take(self.in_polynomials(all[first], end - first)),
                }
            };
            let leaves = &self.tree.leaves;
            let last_leaf = leaves[leaves.partition_point(|&i| i < nodes.end) - 1];
            let modes = self.in_modes(nodes.start).start..self.in_modes(nodes.end - 1).end;
            let sums = self.of_points(nodes.start).start..self.of_points(last_leaf).end;
            let section = Section {
                levels: rest.levels.iter_mut().zip(0..).map(of_level).collect(),
                modes: if has_modes { rest.modes.take(modes) } else { Slice::default() },
                sums: if has_sums { rest.sums.take(sums) } else { Slice::default() },
            };
            (child, section)
        };
        self.tree.nodes[node].children.iter().map(of_child).collect()
    }

    fn leaf(&self, leaf: usize) -> Leaf<'a, T, D> {
        self.local.leaf(self.tree, leaf)
    }

    /// The center of the box of `a` less that of `b`.
    fn offset(&self, a: usize, b: usize) -> [f64; D] {
        let [a, b] = [a, b].map(|i| self.tree.nodes[i].bounds.center());
        array::from_fn(|k| a[k] - b[k])
    }

    /// The coefficients of all nodes.
    fn upward(&self) -> Coefficients<T> {
        let mut up = self.new_coefficients();
        up.modes = vec![T::ZERO; self.modes.last().map_or(0, |(start, modes)| start + N * modes)];
        self.subtree_upward(self.tree.root(), &mut self.whole(&mut up, &mut []));
        up
    }

    fn subtree_upward(&self, i: usize, section: &mut Section<T>) {
        let mut scratch = Buffers::default();
        if self.is_undivided(i) {
            return self.subtree(i).for_each(|i| self.node_upward(i, section, &mut scratch));
        }
        let children = self.divided(i, section).into_par_iter().with_max_len(1);
        children.for_each(|(child, mut section)| self.subtree_upward(child, &mut section));
        self.node_upward(i, section, &mut scratch);
    }

    /// The coefficients of a node from its points, or those of its children.
    fn node_upward(&self, i: usize, section: &mut Section<T>, scratch: &mut Buffers<T>) {
        let node = &self.tree.nodes[i];
        if node.level < self.tree.min_far_level {
            return;
        }
        let (own, below) = section.levels.split_at_mut(node.level + 1);
        let own = &mut own[node.level];
        let at_skeleton = own.skeletons.at_mut(self.at_skeleton(i));
        let Some(shared) = self.bases.level(self.tree, i) else {
            if node.children.is_empty() {
                let points = self.leaf(i).points();
                self.bases.leaf_to_skeleton::<N>(i, points, at_skeleton, &mut scratch.values);
            }
            for (number, &child) in node.children.iter().enumerate() {
                let step = self.bases.child(self.tree, i, number);
                let from = below[0].skeletons.at(self.at_skeleton(child));
                step.up.add_product::<N>(from, shift(self.offset(child, i)), at_skeleton);
            }
            return;
        };
        let moments = own.polynomials.at_mut(self.in_polynomials(i, 1));
        if let Some(&first) = node.children.first() {
            let next = self.bases.level(self.tree, first).expect("levels below a shared one are, too");
            let mut children = [None; 8];
            for &child in &node.children {
                let of_child = below[0].polynomials.at(self.in_polynomials(child, 1));
                children[node.bounds.part(&self.tree.nodes[child].bounds)] =
                    Some((of_child, shift(self.offset(child, i))));
            }
            shared.family(next).gather(&children[..1 << D], moments, &mut scratch.columns);
        } else {
            let leaf = self.leaf(i);
            add_points::<T, D>(leaf.places, leaf.n, shared.scale(), shared.order, moments);
        }
        if !at_skeleton.is_empty() {
            shared.to_skeleton::<N>(moments, at_skeleton, &mut scratch.values);
        }
        shared.modes.to_modes::<N>(moments, section.modes.at_mut(self.in_modes(i)));
    }

    fn are_flat(&self, a: usize, b: usize) -> bool {
        are_flat(self.tree, self.flat_width, a, b)
    }

    /// The fastest way to take each far pair, and what it costs, in pairs of points.
    fn ways(&self) -> Vec<(Way, u32)> {
        let nodes = &self.tree.nodes;
        let way = |&[a, b]: &[usize; 2]| {
            let [n_a, n_b] = [a, b].map(|i| nodes[i].points.len() as f32);
            let [leaf_a, leaf_b] = [a, b].map(|i| nodes[i].children.is_empty());
            let [level_a, level_b] = [a, b].map(|i| nodes[i].level);
            // The basis of a node is for places at least its width away
            let [rank_a, rank_b] = [(a, level_a < level_b), (b, level_b < level_a)]
                .map(|(i, near)| if near { f32::INFINITY } else { self.rank[i] as f32 });
            let mixed = 1.3 * self.weight;
            let points = if leaf_a && leaf_b { self.weight * n_a * n_b } else { f32::INFINITY };
            let mut best = (Way::Points, points);
            let mut consider = |way, cost| {
                if cost < best.1 {
                    best = (way, cost);
                }
            };
            if leaf_a {
                consider(Way::First, mixed * n_a * rank_b);
            }
            if leaf_b {
                consider(Way::Second, mixed * n_b * rank_a);
            }
            if level_a == level_b {
                let offset = self.offset(a, b);
                match self.bases.level(self.tree, a).filter(|level| level.reaches(offset)) {
                    Some(level) => {
                        let [k, m] = level.block(offset).each_ref().map(|a| a.size() as f32);
                        consider(Way::Modes, 0.3 * (N as f32 * k + 0.5 * m) + 80.0);
                    }
                    None => consider(Way::Skeletons, (self.weight + N as f32) * rank_a * rank_b),
                }
            }
            (best.0, best.1.min(1e9) as u32 + CALL)
        };
        self.tree.far.par_iter().with_min_len(1024).map(way).collect()
    }

    fn tasks(&self) -> Vec<Task> {
        let tree = self.tree;
        let points = |i: usize| tree.nodes[i].points.len();
        let near = |[a, b]: [usize; 2]| {
            if self.are_flat(a, b) {
                points(a) + points(b)
            } else {
                (self.weight * (points(a) * points(b)) as f32) as usize
            }
        };
        const CALL: usize = self::CALL as usize;
        let costs = [
            self.ways.iter().map(|way| way.1 as usize).collect::<Vec<_>>(),
            tree.leaves.iter().map(|&i| near([i, i]) / 2 + CALL).collect(),
            tree.near.iter().map(|&pair| near(pair) + CALL).collect(),
        ];
        let share = (costs.iter().flatten().sum::<usize>() / TASKS).max(TASK_COST);
        let mut tasks = Vec::new();
        for (costs, kind) in costs.iter().zip([Task::Far, Task::Leaves, Task::Near]) {
            let (mut start, mut cost) = (0, 0);
            for (i, c) in costs.iter().enumerate() {
                cost += c;
                if cost >= share || i + 1 == costs.len() {
                    tasks.push(kind(start..i + 1));
                    (start, cost) = (i + 1, 0);
                }
            }
        }
        tasks
    }

    /// Evaluate and apply the blocks of a task.
    fn sweep(&self, up: &Coefficients<T>, task: &Task, scratch: &mut Scratch<T>) -> Part<T> {
        let mut part = Part { values: Vec::new(), places: Vec::new(), sum: Totals::default() };
        match task {
            Task::Far(range) => {
                let pairs = self.tree.far[range.clone()].iter().zip(&self.ways[range.clone()]);
                for (&[a, b], (way, _)) in pairs {
                    match way {
                        Way::Points => self.near([a, b], &mut part, scratch),
                        Way::First => self.leaf_far(&up.skeletons, a, b, &mut part, scratch),
                        Way::Second => self.leaf_far(&up.skeletons, b, a, &mut part, scratch),
                        Way::Skeletons => self.skeletons_far(&up.skeletons, a, b, &mut part, scratch),
                        Way::Modes => {
                            let level = self.bases.level(self.tree, a).expect("modes are those of a level");
                            self.modes_far(level, &up.modes, a, b, &mut part, scratch);
                        }
                    }
                }
            }
            Task::Near(range) => {
                for &pair in &self.tree.near[range.clone()] {
                    self.near(pair, &mut part, scratch);
                }
            }
            Task::Leaves(range) => {
                for &leaf in &self.tree.leaves[range.clone()] {
                    let place = self.leaf_place(leaf, &mut part, scratch);
                    let (points, out) = (self.leaf(leaf), &mut part.values[place]);
                    let sum = if self.are_flat(leaf, leaf) {
                        within_flat_leaf(points, out)
                    } else {
                        within_leaf(self.kernel, points, out, self.with_dof, &mut scratch.buffer)
                    };
                    part.sum = part.sum.plus(sum.rounded(points.n, self.rounding([leaf, leaf])));
                }
            }
        }
        for &(slot, _) in &part.places {
            scratch.place[slot] = usize::MAX;
        }
        part
    }

    /// Where a node or leaf adds to in a part.
    fn place(slot: usize, size: usize, part: &mut Part<T>, scratch: &mut Scratch<T>) -> Range<usize> {
        let start = &mut scratch.place[slot];
        if *start == usize::MAX {
            *start = part.values.len();
            part.places.push((slot, *start));
            part.values.resize(*start + size, T::ZERO);
        }
        *start..*start + size
    }

    fn node_place(&self, node: usize, part: &mut Part<T>, scratch: &mut Scratch<T>) -> Range<usize> {
        Self::place(node, N * self.rank[node], part, scratch)
    }

    fn leaf_place(&self, leaf: usize, part: &mut Part<T>, scratch: &mut Scratch<T>) -> Range<usize> {
        let size = D * padded(self.tree.nodes[leaf].points.len());
        Self::place(self.tree.nodes.len() + leaf, size, part, scratch)
    }

    fn near(&self, [a, b]: [usize; 2], part: &mut Part<T>, scratch: &mut Scratch<T>) {
        let places = [self.leaf_place(a, part, scratch), self.leaf_place(b, part, scratch)];
        let out = part.values.get_disjoint_mut(places).expect("a pair has two different sides");
        let shift = self.offset(a, b).map(T::of);
        let rounding = self.rounding([a, b]);
        let n = [a, b].map(|leaf| self.tree.nodes[leaf].points.len());
        let sum = if self.are_flat(a, b) {
            flat_leaves(self.leaf(a), shift, self.leaf(b), out)
        } else {
            let (a, b, buffer) = (self.leaf(a), self.leaf(b), &mut scratch.buffer);
            leaf_leaf::<T, D>(self.kernel, a, shift, b, out, self.with_dof, buffer)
        };
        part.sum = part.sum.plus(sum.rounded(n[0].max(n[1]), rounding));
    }

    /// How far the difference of two points of these leaves is off, about. Their coordinates are
    /// up to half a box from its center, and have been relative to that of the root in double
    /// precision. A leaf with few points may be a large box.
    fn rounding(&self, leaves: [usize; 2]) -> f64 {
        let widths = leaves.map(|leaf| self.tree.nodes[leaf].bounds.width[0]);
        let extent = self.local.extent;
        T::EPSILON * widths[0].max(widths[1]).min(extent) + f64::EPSILON * extent
    }

    fn leaf_far(
        &self,
        up: &[Vec<T>],
        leaf: usize,
        node: usize,
        part: &mut Part<T>,
        scratch: &mut Scratch<T>,
    ) {
        if self.rank[node] == 0 {
            return;
        }
        let places = [self.leaf_place(leaf, part, scratch), self.node_place(node, part, scratch)];
        let out = part.values.get_disjoint_mut(places).expect("a pair has two different sides");
        let sum = leaf_skeleton::<T, D>(
            self.kernel,
            self.leaf(leaf),
            self.offset(leaf, node).map(T::of),
            self.bases.places(self.tree, node),
            self.skeleton(up, node),
            out,
            self.with_dof,
            &mut scratch.buffer,
        );
        // The other half comes down to the points of the node
        part.sum = part.sum.plus(Totals { k: 0.5 * sum.k, ..sum });
    }

    /// Two nodes of a level that share its modes.
    fn modes_far(
        &self,
        level: &Level<T, D>,
        up: &[T],
        a: usize,
        b: usize,
        part: &mut Part<T>,
        scratch: &mut Scratch<T>,
    ) {
        let size = level.modes.modes();
        let first = 2 * self.tree.nodes.len();
        let places = [a, b].map(|i| Self::place(first + i, N * size, part, scratch));
        let offset = self.offset(a, b);
        let back = offset.map(|v| -v);
        let [from_a, from_b] = [a, b].map(|i| &up[self.modes[i].0..][..N * size]);
        let [k, m] = level.block(offset);
        if self.with_dof {
            let sums = &mut scratch.sums;
            sums.clear();
            sums.resize(size, T::ZERO);
            m.add_product::<1>(&from_b[..size], [T::ZERO], sums);
            part.sum.m += sums.iter().zip(from_a).map(|(v, w)| v.wide() * w.wide()).sum::<f64>();
        }
        // Each side takes the sums relative to its own center
        let [y, z] = part.values.get_disjoint_mut(places).expect("a pair has two different sides");
        k.add_product::<N>(from_b, shift(back), y);
        level.block(back)[0].add_product::<N>(from_a, shift(offset), z);
    }

    /// Two nodes with bases of their own, or farther apart than the blocks of their level.
    fn skeletons_far(&self, up: &[Vec<T>], a: usize, b: usize, part: &mut Part<T>, scratch: &mut Scratch<T>) {
        let (rows, columns) = (self.rank[a], self.rank[b]);
        if rows == 0 || columns == 0 {
            return;
        }
        let places = [self.node_place(a, part, scratch), self.node_place(b, part, scratch)];
        let offset = self.offset(a, b);
        let Scratch { k, m, panels, sums, .. } = scratch;
        k.resize(rows * columns, T::ZERO);
        m.resize(if self.with_dof { k.len() } else { 0 }, T::ZERO);
        let places_of = [a, b].map(|i| self.bases.places(self.tree, i));
        self.kernel.shifted_block(places_of[0], offset.map(T::of), places_of[1], k, m);
        panels[0].fill(rows, columns, |i, j| k[i * columns + j]);
        panels[1].fill(columns, rows, |i, j| k[j * columns + i]);
        if self.with_dof {
            panels[2].fill(rows, columns, |i, j| m[i * columns + j]);
        }
        let [k, transposed, m] = &*panels;
        let [from_a, from_b] = [a, b].map(|i| self.skeleton(up, i));
        if self.with_dof {
            sums.clear();
            sums.resize(rows, T::ZERO);
            m.add_product::<1>(&from_b[..columns], [T::ZERO], sums);
            let sum: f64 = sums.iter().zip(from_a).map(|(v, w)| v.wide() * w.wide()).sum();
            part.sum.m += sum;
        }
        // Each side takes the sums relative to its own center
        let [y, z] = part.values.get_disjoint_mut(places).expect("a pair has two different sides");
        k.add_product::<N>(from_b, shift(offset.map(|v| -v)), y);
        transposed.add_product::<N>(from_a, shift(offset), z);
    }

    /// Take what the parts add to the coefficients down to the points. Returns the sums of the points,
    /// and for each leaf what the coefficients have of Σ K, and the result of `of_leaf` with its
    /// sums.
    fn downward<R: Send>(
        &self,
        up: &Coefficients<T>,
        parts: &Contributions<T>,
        of_leaf: impl Fn(usize, &[T]) -> R + Sync,
    ) -> (Vec<T>, Vec<(f64, R)>) {
        let mut down = self.new_coefficients();
        let mut sums = vec![T::ZERO; self.local.values.len()];
        let section = &mut self.whole(&mut down, &mut sums);
        let of_leaves = self.subtree_downward(self.tree.root(), up, parts, section, &of_leaf);
        (sums, of_leaves)
    }

    fn subtree_downward<R: Send>(
        &self,
        i: usize,
        up: &Coefficients<T>,
        parts: &Contributions<T>,
        section: &mut Section<T>,
        of_leaf: &(impl Fn(usize, &[T]) -> R + Sync),
    ) -> Vec<(f64, R)> {
        let mut scratch = Buffers::default();
        if self.is_undivided(i) {
            let node = |i: usize| {
                self.node_downward(i, parts, section, &mut scratch);
                self.tree.nodes[i].children.is_empty().then(|| {
                    let far = self.leaf_downward(i, up, parts, section, &mut scratch);
                    (far, of_leaf(i, section.sums.at(self.of_points(i))))
                })
            };
            return self.subtree(i).rev().filter_map(node).collect();
        }
        self.node_downward(i, parts, section, &mut scratch);
        let children = self.divided(i, section).into_par_iter().with_max_len(1);
        let child = |(child, mut section)| self.subtree_downward(child, up, parts, &mut section, of_leaf);
        children.map(child).collect::<Vec<_>>().into_iter().flatten().collect()
    }

    /// Complete the coefficients of a node, which have those of its parent, by what the parts add,
    /// and add them to those of its children.
    fn node_downward(
        &self,
        i: usize,
        parts: &Contributions<T>,
        section: &mut Section<T>,
        scratch: &mut Buffers<T>,
    ) {
        let node = &self.tree.nodes[i];
        if node.level < self.tree.min_far_level {
            return;
        }
        let (own, below) = section.levels.split_at_mut(node.level + 1);
        let own = &mut own[node.level];
        let at_skeleton = own.skeletons.at_mut(self.at_skeleton(i));
        parts.add_up(i, at_skeleton);
        let Some(shared) = self.bases.level(self.tree, i) else {
            for (number, &child) in node.children.iter().enumerate() {
                let step = self.bases.child(self.tree, i, number);
                let to = below[0].skeletons.at_mut(self.at_skeleton(child));
                step.down.add_product::<N>(at_skeleton, shift(self.offset(i, child)), to);
            }
            return;
        };
        let field = own.polynomials.at_mut(self.in_polynomials(i, 1));
        if !at_skeleton.is_empty() {
            shared.add_skeleton::<N>(at_skeleton, field, &mut scratch.values);
        }
        let slot = 2 * self.tree.nodes.len() + i;
        if !parts.of(slot).is_empty() {
            scratch.values.clear();
            scratch.values.resize(self.in_modes(i).len(), T::ZERO);
            parts.add_up(slot, &mut scratch.values);
            shared.modes.add_field::<N>(&scratch.values, field);
        }
        let Some(&first) = node.children.first() else { return };
        let next = self.bases.level(self.tree, first).expect("levels below a shared one are, too");
        // The children of a node are next to each other in their level
        let places = self.in_polynomials(first, node.children.len());
        let size = places.len() / node.children.len();
        let mut children = [const { None }; 8];
        for (&child, field) in
            node.children.iter().zip(below[0].polynomials.at_mut(places).chunks_exact_mut(size))
        {
            children[node.bounds.part(&self.tree.nodes[child].bounds)] =
                Some((field, shift(self.offset(i, child))));
        }
        shared.family(next).spread(field, &mut children[..1 << D], &mut scratch.columns);
    }

    /// The sums of the points of a leaf, from its coefficients and what the parts add. Returns what the
    /// coefficients have of Σ K.
    fn leaf_downward(
        &self,
        i: usize,
        up: &Coefficients<T>,
        parts: &Contributions<T>,
        section: &mut Section<T>,
        scratch: &mut Buffers<T>,
    ) -> f64 {
        let (leaf, level) = (self.leaf(i), self.tree.nodes[i].level);
        let own = &section.levels[level];
        let out = section.sums.at_mut(self.of_points(i));
        parts.add_up(self.tree.nodes.len() + i, out);
        if level < self.tree.min_far_level {
            0.0
        } else if let Some(shared) = self.bases.level(self.tree, i) {
            let places = self.in_polynomials(i, 1);
            let (moments, field) = (&up.polynomials[level][places.clone()], own.polynomials.at(places));
            add_field::<T, D>(leaf.places, leaf.n, shared.scale(), shared.order, field, out);
            moments.iter().zip(field).map(|(x, y)| x[0].wide() * y[0].wide()).sum()
        } else {
            let (x, y) = (self.skeleton(&up.skeletons, i), own.skeletons.at(self.at_skeleton(i)));
            self.bases.skeleton_to_leaf::<N>(i, leaf.points(), y, out, &mut scratch.values);
            x.iter().zip(y).take(self.rank[i]).map(|(x, y)| x.wide() * y.wide()).sum()
        }
    }
}

/// The shift that makes coordinates relative to a point `offset` before the current one, with 0
/// for the sums that have no coordinate for a weight.
fn shift<T: Real, const D: usize, const N: usize>(offset: [f64; D]) -> [T; N] {
    let mut shift = [T::ZERO; N];
    shift[1..].iter_mut().zip(offset).for_each(|(shift, v)| *shift = T::of(v));
    shift
}
