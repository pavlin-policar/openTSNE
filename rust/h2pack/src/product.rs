//! The sums over all pairs of points, from a tree and its bases.

use std::array;
use std::ops::Range;

use rayon::prelude::*;

use crate::basis::Bases;
use crate::kernel::Kernel;
use crate::pairs::{Leaf, flat_leaves, leaf_leaf, leaf_skeleton, padded, within_flat_leaf, within_leaf};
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

/// Σ_j K_ij and Σ_j K_ij (x_i - x_j) over j ≠ i for each point, and Σ_ij M_ij if `with_dof`,
/// otherwise 0. `N` is `D` + 1.
///
/// The sums are divided by leaf, with N columns of `padded` values for each.
///
/// Leaves of up to `flat_width` count as points in one place, with K = 1 between them.
///
/// Blocks between points are evaluated when they are needed and not kept, since a layout moves
/// after one product.
///
/// What stands for a node in the far field are coefficients at its skeleton: going up the tree
/// Σ 1 and Σ x, and going down Σ K and Σ K x. Here, too, x is relative to the center of the box
/// of the node, since the sums over K (x - y) are differences of these: relative to anything
/// far away, they would lose the accuracy of their terms.
pub(crate) fn product<T: Real, const D: usize, const N: usize>(
    tree: &Tree<D>,
    bases: &Bases<T, D>,
    kernel: Kernel,
    local: &Local<T>,
    flat_width: f64,
    with_dof: bool,
) -> (Vec<T>, f64) {
    assert_eq!(N, D + 1);
    let layout = Layout::<T, D, N>::new(tree, bases, kernel, local, flat_width, with_dof);
    let up = layout.upward();
    let scratch = || Scratch { place: vec![usize::MAX; 2 * tree.nodes.len()], ..Scratch::default() };
    let task = |scratch: &mut Scratch<T>, task: &Task| layout.sweep(&up, task, scratch);
    let tasks = layout.tasks();
    let parts: Vec<Part<T>> = tasks.par_iter().with_max_len(1).map_init(scratch, task).collect();
    let sum = parts.iter().map(|part| part.sum).sum();
    (layout.downward(&parts), sum)
}

/// Consecutive pairs of one kind.
enum Task {
    Far(Range<usize>),
    /// Leaves with themselves
    Leaves(Range<usize>),
    Near(Range<usize>),
}

/// What the blocks of a task add to the result. The vectors they add to are the coefficients
/// of a node, which `slot` counts first, or the sums of the points of a leaf.
struct Part<T> {
    values: Vec<T>,
    /// Slots, and where each starts in `values`
    places: Vec<(usize, usize)>,
    sum: f64,
}

#[derive(Default)]
struct Scratch<T> {
    /// Where a slot starts in the values of the current part, or `usize::MAX`
    place: Vec<usize>,
    k: Vec<T>,
    m: Vec<T>,
    /// K, its transpose, and M
    panels: [Panels<T>; 3],
    sums: Vec<T>,
}

struct Layout<'a, T, const D: usize, const N: usize> {
    tree: &'a Tree<D>,
    bases: &'a Bases<T, D>,
    kernel: Kernel,
    local: &'a Local<T>,
    with_dof: bool,
    flat_width: f64,
    /// What a pair of points costs, in entries of the block between two skeletons, relative to
    /// the cheapest kernel
    weight: usize,
    /// Where the coefficients of a node start among those of its level
    start: Vec<usize>,
    /// The size of the skeleton of each node
    rank: Vec<usize>,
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
        let mut start = vec![0; tree.nodes.len()];
        for level in &tree.levels {
            let mut next = 0;
            for &node in level {
                start[node] = next;
                next += N * rank[node];
            }
        }
        let weight = if kernel.dof() == 1.0 && !with_dof { 1 } else { 2 };
        Self { tree, bases, kernel, local, with_dof, flat_width, weight, start, rank }
    }

    fn far_levels(&self) -> Range<usize> {
        self.tree.min_far_level..self.tree.levels.len()
    }

    fn coefficients<'b>(&self, levels: &'b [Vec<T>], node: usize) -> &'b [T] {
        let level = self.tree.nodes[node].level;
        &levels[level][self.start[node]..][..N * self.rank[node]]
    }

    /// The coefficients of the nodes of a level, each a slice of its own.
    fn coefficients_mut<'b>(&self, level: usize, mut values: &'b mut [T]) -> Vec<(usize, &'b mut [T])> {
        let nodes = self.tree.levels[level].iter();
        nodes.map(|&i| (i, values.split_off_mut(..N * self.rank[i]).unwrap())).collect()
    }

    fn level_size(&self, level: usize) -> usize {
        self.tree.levels[level].iter().map(|&i| N * self.rank[i]).sum()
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

    /// The coefficients of all nodes, by level.
    fn upward(&self) -> Vec<Vec<T>> {
        let mut up = vec![Vec::new(); self.tree.levels.len()];
        for level in self.far_levels().rev() {
            let mut values = vec![T::ZERO; self.level_size(level)];
            let below = &up;
            let gather = |scratch: &mut Vec<T>, (i, out): (usize, &mut [T])| {
                let node = &self.tree.nodes[i];
                if node.children.is_empty() {
                    self.bases.leaf_to_skeleton::<N>(self.tree, i, self.leaf(i).points(), out, scratch);
                }
                for (number, &child) in node.children.iter().enumerate() {
                    let step = self.bases.child(self.tree, i, number);
                    let shift = shift(self.offset(child, i));
                    step.up.add_product::<N>(self.coefficients(below, child), shift, out);
                }
            };
            self.coefficients_mut(level, &mut values)
                .into_par_iter()
                .with_min_len(16)
                .for_each_init(Vec::new, gather);
            up[level] = values;
        }
        up
    }

    /// Whether a node is taken point by point next to another one: a leaf that has so few
    /// points that this is faster than its skeleton, or one next to a node of a deeper level, which is too close
    /// for the basis of the leaf.
    fn is_exact(&self, node: usize, other: usize) -> bool {
        let nodes = &self.tree.nodes;
        nodes[node].level < nodes[other].level
            || (nodes[node].children.is_empty() && self.weight * nodes[node].points.len() <= self.rank[node])
    }

    /// Whether K is 1 between any points of the leaf, and to those of another such leaf next to
    /// it. There may be any number of points.
    fn is_flat(&self, leaf: usize) -> bool {
        self.tree.nodes[leaf].bounds.width[0] <= self.flat_width
    }

    fn tasks(&self) -> Vec<Task> {
        let tree = self.tree;
        let points = |i: usize| tree.nodes[i].points.len();
        let far = |&[a, b]: &[usize; 2]| {
            let size = |i, other| if self.is_exact(i, other) { points(i) } else { self.rank[i] };
            size(a, b) * size(b, a)
        };
        let near = |[a, b]: [usize; 2]| {
            if self.is_flat(a) && self.is_flat(b) { points(a) + points(b) } else { points(a) * points(b) }
        };
        // A call and its loops cost about as much as this many pairs
        const CALL: usize = 32;
        let costs = [
            tree.far.iter().map(|pair| far(pair) + CALL).collect::<Vec<_>>(),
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
    fn sweep(&self, up: &[Vec<T>], task: &Task, scratch: &mut Scratch<T>) -> Part<T> {
        let mut part = Part { values: Vec::new(), places: Vec::new(), sum: 0.0 };
        match task {
            Task::Far(range) => {
                for &pair in &self.tree.far[range.clone()] {
                    self.far(up, pair, &mut part, scratch);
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
                    if self.is_flat(leaf) {
                        within_flat_leaf(points, out);
                    } else {
                        part.sum += 2.0 * within_leaf(self.kernel, points, out, self.with_dof);
                    }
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
        let size = N * padded(self.tree.nodes[leaf].points.len());
        Self::place(self.tree.nodes.len() + leaf, size, part, scratch)
    }

    fn near(&self, [a, b]: [usize; 2], part: &mut Part<T>, scratch: &mut Scratch<T>) {
        let places = [self.leaf_place(a, part, scratch), self.leaf_place(b, part, scratch)];
        let out = part.values.get_disjoint_mut(places).expect("a pair has two different sides");
        let shift = self.offset(a, b).map(T::of);
        if self.is_flat(a) && self.is_flat(b) {
            return flat_leaves(self.leaf(a), shift, self.leaf(b), out);
        }
        let sum = leaf_leaf::<T, D>(self.kernel, self.leaf(a), shift, self.leaf(b), out, self.with_dof);
        // A pair stands for its block and the transpose
        part.sum += 2.0 * sum;
    }

    fn far(&self, up: &[Vec<T>], [a, b]: [usize; 2], part: &mut Part<T>, scratch: &mut Scratch<T>) {
        match [self.is_exact(a, b), self.is_exact(b, a)] {
            [true, true] => self.near([a, b], part, scratch),
            [true, false] => self.leaf_far(up, a, b, part, scratch),
            [false, true] => self.leaf_far(up, b, a, part, scratch),
            [false, false] => self.nodes_far(up, a, b, part, scratch),
        }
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
            self.coefficients(up, node),
            out,
            self.with_dof,
        );
        part.sum += 2.0 * sum;
    }

    fn nodes_far(&self, up: &[Vec<T>], a: usize, b: usize, part: &mut Part<T>, scratch: &mut Scratch<T>) {
        let (rows, columns) = (self.rank[a], self.rank[b]);
        if rows == 0 || columns == 0 {
            return;
        }
        let places = [self.node_place(a, part, scratch), self.node_place(b, part, scratch)];
        let offset = self.offset(a, b);
        let Scratch { k, m, panels, sums, .. } = scratch;
        let [k, transposed, m] = if let Some(level) = self.bases.level(self.tree, a) {
            let [k, m] = level.block(offset);
            // All boxes of a level have the same skeleton
            [k, &level.block(offset.map(|v| -v))[0], m]
        } else {
            k.resize(rows * columns, T::ZERO);
            m.resize(if self.with_dof { k.len() } else { 0 }, T::ZERO);
            let [a, b] = [a, b].map(|i| self.bases.places(self.tree, i));
            self.kernel.shifted_block(a, offset.map(T::of), b, k, m);
            panels[0].fill(rows, columns, |i, j| k[i * columns + j]);
            panels[1].fill(columns, rows, |i, j| k[j * columns + i]);
            if self.with_dof {
                panels[2].fill(rows, columns, |i, j| m[i * columns + j]);
            }
            [&panels[0], &panels[1], &panels[2]]
        };
        let [from_a, from_b] = [a, b].map(|i| self.coefficients(up, i));
        if self.with_dof {
            sums.clear();
            sums.resize(rows, T::ZERO);
            m.add_product::<1>(&from_b[..columns], [T::ZERO], sums);
            let sum: f64 = sums.iter().zip(from_a).map(|(v, w)| v.wide() * w.wide()).sum();
            part.sum += 2.0 * sum;
        }
        // Each side takes the sums relative to its own center
        let [y, z] = part.values.get_disjoint_mut(places).expect("a pair has two different sides");
        k.add_product::<N>(from_b, shift(offset.map(|v| -v)), y);
        transposed.add_product::<N>(from_a, shift(offset), z);
    }

    /// Add up the parts, and take the coefficients down to the points.
    fn downward(&self, parts: &[Part<T>]) -> Vec<T> {
        let n_nodes = self.tree.nodes.len();
        // The parts that add to each slot, in the order of the tasks
        let mut first = vec![0; 2 * n_nodes + 1];
        for (slot, _) in parts.iter().flat_map(|part| &part.places) {
            first[slot + 1] += 1;
        }
        for i in 0..2 * n_nodes {
            first[i + 1] += first[i];
        }
        let mut next = first.clone();
        let mut contributions = vec![(0, 0); first[2 * n_nodes]];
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

        let mut down = vec![Vec::new(); self.tree.levels.len()];
        for level in self.far_levels() {
            let mut values = vec![T::ZERO; self.level_size(level)];
            let above = &down;
            let spread = |(i, out): (usize, &mut [T])| {
                if level > self.tree.min_far_level {
                    let parent = self.tree.nodes[i].parent.expect("only the root has none");
                    let siblings = &self.tree.nodes[parent].children;
                    let number = siblings.iter().position(|&child| child == i).unwrap();
                    let step = self.bases.child(self.tree, parent, number);
                    let shift = shift(self.offset(parent, i));
                    step.down.add_product::<N>(self.coefficients(above, parent), shift, out);
                }
                add_up(i, out);
            };
            self.coefficients_mut(level, &mut values).into_par_iter().with_min_len(16).for_each(spread);
            down[level] = values;
        }

        let mut y = vec![T::ZERO; self.local.values.len() / D * N];
        let finish = |scratch: &mut Vec<T>, (i, out): (usize, &mut [T])| {
            add_up(n_nodes + i, out);
            if self.tree.nodes[i].level >= self.tree.min_far_level {
                self.bases.skeleton_to_leaf::<N>(
                    self.tree,
                    i,
                    self.leaf(i).points(),
                    self.coefficients(&down, i),
                    out,
                    scratch,
                );
            }
        };
        by_leaf(self.tree, N, padded, &mut y)
            .into_par_iter()
            .with_min_len(16)
            .for_each_init(Vec::new, finish);
        y
    }
}

/// The shift for `Panels::add_product` that makes coordinates relative to a point `offset`
/// before the current one.
fn shift<T: Real, const D: usize, const N: usize>(offset: [f64; D]) -> [T; N] {
    array::from_fn(|c| if c == 0 { T::ZERO } else { T::of(offset[c - 1]) })
}
