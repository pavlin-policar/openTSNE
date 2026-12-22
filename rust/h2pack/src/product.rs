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

/// The coordinates of the points of each leaf relative to the center of its box, as `Leaf`
/// takes them.
pub(crate) struct Local<T> {
    values: Vec<T>,
    /// Where each leaf starts, by node, in units of the columns of a leaf
    start: Vec<usize>,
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
        Self { values, start }
    }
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
/// The sums are divided by leaf, with D columns of `padded` values for each.
///
/// Leaves of up to `flat_width` count as points in one place, with K = 1 between them.
///
/// Blocks between points are evaluated when they are needed and not kept, since a layout moves
/// after one product.
///
/// What stands for a node in the far field are coefficients, of polynomials or at its skeleton:
/// going up the tree Σ 1 and Σ x, and going down Σ K and Σ K x. Here, too, x is relative to the center of the box
/// of the node, since the sums over K (x - y) are differences of these: relative to anything
/// far away, they would lose the accuracy of their terms.
pub(crate) fn product<T: Real, const D: usize, const N: usize>(
    tree: &Tree<D>,
    bases: &Bases<T, D>,
    kernel: Kernel,
    local: &Local<T>,
    flat_width: f64,
    with_dof: bool,
) -> (Vec<T>, Totals) {
    assert_eq!(N, D + 1);
    let layout = Layout::<T, D, N>::new(tree, bases, kernel, local, flat_width, with_dof);
    let up = layout.upward();
    let scratch = || Scratch {
        place: vec![usize::MAX; 3 * tree.nodes.len()],
        k: Vec::new(),
        m: Vec::new(),
        panels: Default::default(),
        sums: Vec::new(),
        buffer: Box::default(),
    };
    let task = |scratch: &mut Scratch<T>, task: &Task| layout.sweep(&up, task, scratch);
    let tasks = layout.tasks();
    let parts: Vec<Part<T>> = tasks.par_iter().with_max_len(1).map_init(scratch, task).collect();
    let near = parts.iter().fold(Totals::default(), |sum, part| sum.plus(part.sum));
    let (y, far) = layout.downward(&up, &parts);
    // So far, each pair has been counted once
    (y, Totals { k: 2.0 * near.k + far, m: 2.0 * near.m })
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
    Nodes,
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

/// What stands for the nodes, by level.
struct Coefficients<T> {
    /// At the skeletons, of those nodes that need them
    skeletons: Vec<Vec<T>>,
    /// Of the polynomials that nodes share with their level
    polynomials: Vec<Vec<Columns<T>>>,
    /// Of the modes of all nodes. Not in use going down
    modes: Vec<T>,
}

impl<T> Coefficients<T> {
    fn new(levels: usize) -> Self {
        let new = || (0..levels).map(|_| Vec::new());
        Self {
            skeletons: new().collect(),
            polynomials: (0..levels).map(|_| Vec::new()).collect(),
            modes: Vec::new(),
        }
    }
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
                Way::Points | Way::Nodes => {}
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

    fn skeleton<'b>(&self, levels: &'b [Vec<T>], node: usize) -> &'b [T] {
        let (start, size) = self.skeletons[node];
        &levels[self.tree.nodes[node].level][start..][..size]
    }

    /// The coefficients of the nodes of a level at their skeletons, each a slice of its own.
    fn skeletons_mut<'b>(&self, level: usize, mut values: &'b mut [T]) -> Vec<(usize, &'b mut [T])> {
        let nodes = self.tree.levels[level].iter();
        nodes
            .map(|&i| (i, values.split_off_mut(..self.skeletons[i].1).unwrap()))
            .filter(|(_, values)| !values.is_empty())
            .collect()
    }

    fn new_skeletons(&self, level: usize) -> Vec<T> {
        vec![T::ZERO; self.tree.levels[level].iter().map(|&i| self.skeletons[i].1).sum()]
    }

    /// The coefficients of a node in polynomials of this order.
    fn polynomials<'b>(&self, levels: &'b [Vec<Columns<T>>], node: usize, order: usize) -> &'b [Columns<T>] {
        let size = products(D, order);
        &levels[self.tree.nodes[node].level][self.number[node] * size..][..size]
    }

    fn leaf(&self, leaf: usize) -> Leaf<'a, T, D> {
        let n = self.tree.nodes[leaf].points.len();
        Leaf::new(&self.local.values[D * self.local.start[leaf]..][..D * padded(n)], n)
    }

    /// The center of the box of `a` less that of `b`.
    fn offset(&self, a: usize, b: usize) -> [f64; D] {
        let [a, b] = [a, b].map(|i| self.tree.nodes[i].bounds.center());
        array::from_fn(|k| a[k] - b[k])
    }

    /// The coefficients of all nodes.
    fn upward(&self) -> Coefficients<T> {
        let mut up = Coefficients::new(self.tree.levels.len());
        for level in self.far_levels().rev() {
            let mut skeletons = self.new_skeletons(level);
            let nodes = self.skeletons_mut(level, &mut skeletons).into_par_iter().with_min_len(16);
            if let Some(shared) = self.bases.level(self.tree, self.tree.levels[level][0]) {
                let polynomials = self.moments(shared, level, &up.polynomials);
                up.polynomials[level] = polynomials;
                nodes.for_each_init(Vec::new, |scratch, (i, out)| {
                    let moments = self.polynomials(&up.polynomials, i, shared.order);
                    shared.to_skeleton::<N>(moments, out, scratch);
                });
            } else {
                nodes.for_each_init(Vec::new, |scratch, (i, out)| {
                    let node = &self.tree.nodes[i];
                    if node.children.is_empty() {
                        self.bases.leaf_to_skeleton::<N>(i, self.leaf(i).points(), out, scratch);
                    }
                    for (number, &child) in node.children.iter().enumerate() {
                        let step = self.bases.child(self.tree, i, number);
                        let shift = shift(self.offset(child, i));
                        step.up.add_product::<N>(self.skeleton(&up.skeletons, child), shift, out);
                    }
                });
            }
            up.skeletons[level] = skeletons;
        }
        up.modes = self.modes(&up.polynomials);
        up
    }

    /// The moments of the nodes of a level from their points, or those of the next level.
    fn moments(&self, shared: &Level<T, D>, level: usize, below: &[Vec<Columns<T>>]) -> Vec<Columns<T>> {
        let nodes = &self.tree.levels[level];
        let size = products(D, shared.order);
        let mut moments = vec![[T::ZERO; 4]; nodes.len() * size];
        let gather = |scratch: &mut Vec<Columns<T>>, (out, &i): (&mut [Columns<T>], &usize)| {
            let node = &self.tree.nodes[i];
            let Some(&first) = node.children.first() else {
                let leaf = self.leaf(i);
                add_points::<T, D>(leaf.places, leaf.n, shared.scale(), shared.order, out);
                return;
            };
            let next = self.bases.level(self.tree, first).expect("levels below a shared one are, too");
            let mut children = [None; 8];
            for &child in &node.children {
                let moments = self.polynomials(below, child, next.order);
                children[node.bounds.part(&self.tree.nodes[child].bounds)] =
                    Some((moments, shift(self.offset(child, i))));
            }
            shared.family(next).gather(&children[..1 << D], out, scratch);
        };
        moments.par_chunks_exact_mut(size).zip(nodes).with_min_len(16).for_each_init(Vec::new, gather);
        moments
    }

    /// The fields of the nodes of a level from those of their parents, where these have
    /// polynomials.
    fn fields(&self, shared: &Level<T, D>, level: usize, above: &[Vec<Columns<T>>]) -> Vec<Columns<T>> {
        let size = products(D, shared.order);
        let mut fields = vec![[T::ZERO; 4]; self.tree.levels[level].len() * size];
        if level == self.tree.min_far_level {
            return fields;
        }
        let parents = &self.tree.levels[level - 1];
        let Some(parent) = self.bases.level(self.tree, parents[0]) else {
            return fields;
        };
        // The children of a node are next to each other in their level
        let mut rest = &mut fields[..];
        let families: Vec<_> = parents
            .iter()
            .map(|&i| (i, rest.split_off_mut(..self.tree.nodes[i].children.len() * size).unwrap()))
            .filter(|(_, fields)| !fields.is_empty())
            .collect();
        let spread = |scratch: &mut Vec<Columns<T>>, (i, fields): (usize, &mut [Columns<T>])| {
            let node = &self.tree.nodes[i];
            let mut children = [const { None }; 8];
            for (&child, field) in node.children.iter().zip(fields.chunks_exact_mut(size)) {
                children[node.bounds.part(&self.tree.nodes[child].bounds)] =
                    Some((field, shift(self.offset(i, child))));
            }
            let field = self.polynomials(above, i, parent.order);
            parent.family(shared).spread(field, &mut children[..1 << D], scratch);
        };
        families.into_par_iter().with_min_len(4).for_each_init(Vec::new, spread);
        fields
    }

    /// The coefficients of the modes of all nodes.
    fn modes(&self, polynomials: &[Vec<Columns<T>>]) -> Vec<T> {
        let mut all = vec![T::ZERO; self.modes.last().map_or(0, |(start, modes)| start + N * modes)];
        let mut values = &mut all[..];
        let parts: Vec<_> =
            self.modes.iter().map(|(_, modes)| values.split_off_mut(..N * modes).unwrap()).collect();
        parts.into_par_iter().enumerate().with_min_len(16).for_each(|(node, out)| {
            if let Some(level) = self.bases.level(self.tree, node).filter(|_| !out.is_empty()) {
                level.modes.to_modes::<N>(self.polynomials(polynomials, node, level.order), out);
            }
        });
        all
    }

    /// Whether K is 1 between any points of the leaf, and to those of another such leaf next to
    /// it. There may be any number of points.
    fn is_flat(&self, leaf: usize) -> bool {
        self.tree.nodes[leaf].bounds.width[0] <= self.flat_width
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
                consider(
                    Way::Nodes,
                    match self.bases.level(self.tree, a) {
                        Some(level) => {
                            let [k, m] = level.block(self.offset(a, b)).each_ref().map(|a| a.size() as f32);
                            0.3 * (N as f32 * k + 0.5 * m) + 80.0
                        }
                        None => (self.weight + N as f32) * rank_a * rank_b,
                    },
                );
            }
            (best.0, best.1.min(1e9) as u32 + CALL)
        };
        self.tree.far.par_iter().with_min_len(1024).map(way).collect()
    }

    fn tasks(&self) -> Vec<Task> {
        let tree = self.tree;
        let points = |i: usize| tree.nodes[i].points.len();
        let near = |[a, b]: [usize; 2]| {
            if self.is_flat(a) && self.is_flat(b) {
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
                        Way::Nodes => match self.bases.level(self.tree, a) {
                            Some(level) => self.modes_far(level, &up.modes, a, b, &mut part, scratch),
                            None => self.nodes_far(&up.skeletons, a, b, &mut part, scratch),
                        },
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
                    let sum = if self.is_flat(leaf) {
                        within_flat_leaf(points, out)
                    } else {
                        within_leaf(self.kernel, points, out, self.with_dof, &mut scratch.buffer)
                    };
                    part.sum = part.sum.plus(sum);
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
        let sum = if self.is_flat(a) && self.is_flat(b) {
            flat_leaves(self.leaf(a), shift, self.leaf(b), out)
        } else {
            {
                let (a, b, buffer) = (self.leaf(a), self.leaf(b), &mut scratch.buffer);
                leaf_leaf::<T, D>(self.kernel, a, shift, b, out, self.with_dof, buffer)
            }
        };
        part.sum = part.sum.plus(sum);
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
        part.sum = part.sum.plus(Totals { k: 0.5 * sum.k, m: sum.m });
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

    /// Two nodes with bases of their own.
    fn nodes_far(&self, up: &[Vec<T>], a: usize, b: usize, part: &mut Part<T>, scratch: &mut Scratch<T>) {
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

    /// Add up the parts, and take the coefficients down to the points. Returns also what these have
    /// of Σ K.
    fn downward(&self, up: &Coefficients<T>, parts: &[Part<T>]) -> (Vec<T>, f64) {
        let n_nodes = self.tree.nodes.len();
        // The parts that add to each slot, in the order of the tasks
        let mut first = vec![0; 3 * n_nodes + 1];
        for (slot, _) in parts.iter().flat_map(|part| &part.places) {
            first[slot + 1] += 1;
        }
        for i in 0..3 * n_nodes {
            first[i + 1] += first[i];
        }
        let mut next = first.clone();
        let mut contributions = vec![(0, 0); first[3 * n_nodes]];
        for (i, part) in parts.iter().enumerate() {
            for &(slot, start) in &part.places {
                contributions[next[slot]] = (i, start);
                next[slot] += 1;
            }
        }
        let add_up = |slot: usize, out: &mut [T]| {
            for &(part, start) in &contributions[first[slot]..first[slot + 1]] {
                for (out, v) in out.iter_mut().zip(&parts[part].values[start..]) {
                    *out += *v;
                }
            }
        };

        let mut down = Coefficients::new(self.tree.levels.len());
        for level in self.far_levels() {
            let has_parent = level > self.tree.min_far_level;
            // What a parent with a basis of its own gives, and the parts
            let at_skeleton = |i: usize, out: &mut [T]| {
                let parent = self.tree.nodes[i].parent.filter(|_| has_parent);
                if let Some(parent) = parent.filter(|&i| self.bases.level(self.tree, i).is_none()) {
                    let siblings = &self.tree.nodes[parent].children;
                    let number = siblings.iter().position(|&child| child == i).unwrap();
                    let step = self.bases.child(self.tree, parent, number);
                    let shift = shift(self.offset(parent, i));
                    step.down.add_product::<N>(self.skeleton(&down.skeletons, parent), shift, out);
                }
                add_up(i, out);
            };
            let nodes = &self.tree.levels[level];
            let Some(shared) = self.bases.level(self.tree, nodes[0]) else {
                let mut skeletons = self.new_skeletons(level);
                self.skeletons_mut(level, &mut skeletons)
                    .into_par_iter()
                    .with_min_len(16)
                    .for_each(|(i, out)| at_skeleton(i, out));
                down.skeletons[level] = skeletons;
                continue;
            };
            let size = products(D, shared.order);
            let mut fields = self.fields(shared, level, &down.polynomials);
            let spread = |[values, scratch]: &mut [Vec<T>; 2], (out, &i): (&mut [Columns<T>], &usize)| {
                if self.skeletons[i].1 > 0 {
                    values.clear();
                    values.resize(self.skeletons[i].1, T::ZERO);
                    at_skeleton(i, values);
                    shared.add_skeleton::<N>(values, out, scratch);
                }
                let slot = 2 * n_nodes + i;
                if first[slot] < first[slot + 1] {
                    values.clear();
                    values.resize(N * shared.modes.modes(), T::ZERO);
                    add_up(slot, values);
                    shared.modes.add_field::<N>(values, out);
                }
            };
            fields
                .par_chunks_exact_mut(size)
                .zip(nodes)
                .with_min_len(16)
                .for_each_init(Default::default, spread);
            down.polynomials[level] = fields;
        }

        let mut y = vec![T::ZERO; self.local.values.len()];
        let finish = |scratch: &mut Vec<T>, (i, out): (usize, &mut [T])| {
            add_up(n_nodes + i, out);
            let leaf = self.leaf(i);
            if self.tree.nodes[i].level < self.tree.min_far_level {
                0.0
            } else if let Some(shared) = self.bases.level(self.tree, i) {
                let [moments, field] = [up, &down].map(|c| self.polynomials(&c.polynomials, i, shared.order));
                add_field::<T, D>(leaf.places, leaf.n, shared.scale(), shared.order, field, out);
                moments.iter().zip(field).map(|(x, y)| x[0].wide() * y[0].wide()).sum()
            } else {
                let [x, y] = [up, &down].map(|c| self.skeleton(&c.skeletons, i));
                self.bases.skeleton_to_leaf::<N>(i, leaf.points(), y, out, scratch);
                x.iter().zip(y).take(self.rank[i]).map(|(x, y)| x.wide() * y.wide()).sum()
            }
        };
        let sums: Vec<f64> = by_leaf(self.tree, D, padded, &mut y)
            .into_par_iter()
            .with_min_len(16)
            .map_init(Vec::new, finish)
            .collect();
        (y, sums.iter().sum())
    }
}

/// The shift that makes coordinates relative to a point `offset` before the current one, with 0
/// for the sums that have no coordinate for a weight.
fn shift<T: Real, const D: usize, const N: usize>(offset: [f64; D]) -> [T; N] {
    let mut shift = [T::ZERO; N];
    shift[1..].iter_mut().zip(offset).for_each(|(shift, v)| *shift = T::of(v));
    shift
}
