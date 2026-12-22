//! The product of a kernel matrix with a few columns.

use std::array;
use std::ops::Range;

use rayon::prelude::*;

use crate::apply::{apply, apply_both, apply_transposed};
use crate::basis::Basis;
use crate::kernel::{Kernel, Points};
use crate::tree::Tree;

/// The blocks of the matrix are divided into this many tasks at most, whatever the number of
/// threads: the order in which blocks are added up decides the rounding of the result.
const TASKS: usize = 128;
/// Entries that a task evaluates at least
const TASK_ENTRIES: usize = 1 << 16;

/// Y = (K - diag(K)) X for `N` columns, and x₀ᵀ M x₀ for the first of them if `with_dof`,
/// otherwise 0.
///
/// The diagonal is left out rather than subtracted from the result: next to K_ii = 1, the
/// rest of a row of a spread-out layout is below rounding.
///
/// X and Y are divided by leaf: the part of a leaf with the points `a..b` starts at `N * a`
/// and holds its first column, then its second one, and so on.
///
/// Blocks are evaluated when they are needed and not kept, since a layout moves after one
/// product. In the far field, M is taken in the bases of K. That turns its sum into one over
/// the skeletons, weighted with the first column's coefficients.
///
/// # Panics
///
/// If the size of `x` is not that of `N` columns.
pub(crate) fn product<const D: usize, const N: usize>(
    tree: &Tree<D>,
    bases: &[Basis<D>],
    kernel: Kernel,
    x: &[f64],
    with_dof: bool,
) -> (Vec<f64>, f64) {
    assert_eq!(x.len(), N * tree.coords[0].len());
    assert_eq!(bases.len(), tree.nodes.len());
    let layout = Layout::new(tree, bases, N);
    let up = layout.upward::<N>(x);

    let task =
        |scratch: &mut Scratch, task: &Task| layout.sweep::<N>(kernel, x, &up, with_dof, task, scratch);
    let scratch = || Scratch { place: vec![usize::MAX; 2 * tree.nodes.len()], block: Vec::new() };
    let tasks = layout.tasks();
    let parts: Vec<Part> = tasks.par_iter().with_max_len(1).map_init(scratch, task).collect();
    let sum = parts.iter().map(|part| part.sum).sum();
    (layout.downward::<N>(&parts), sum)
}

/// Consecutive blocks of one kind.
enum Task {
    /// Of the far pairs
    Far(Range<usize>),
    /// Of the leaves with themselves
    Leaves(Range<usize>),
    /// Of the near pairs
    Near(Range<usize>),
}

/// What the blocks of a task add to the result. The vectors they add to are the coefficients
/// of a node, which `slot` counts first, or the values at the points of a leaf.
struct Part {
    values: Vec<f64>,
    /// Slots, and where each starts in `values`
    places: Vec<(usize, usize)>,
    sum: f64,
}

struct Scratch {
    /// Where a slot starts in the values of the current part, or `usize::MAX`
    place: Vec<usize>,
    block: Vec<f64>,
}

struct Layout<'a, const D: usize> {
    tree: &'a Tree<D>,
    bases: &'a [Basis<D>],
    n_columns: usize,
    /// Where the coefficients of a node start among those of its level
    start: Vec<usize>,
    /// The first row of its parent's matrix that belongs to a node
    row: Vec<usize>,
}

/// One side of a block: a node's skeleton, or its points.
struct Side<'a, const D: usize> {
    points: Points<'a, D>,
    input: &'a [f64],
    slot: usize,
}

impl<'a, const D: usize> Layout<'a, D> {
    fn new(tree: &'a Tree<D>, bases: &'a [Basis<D>], n_columns: usize) -> Self {
        let mut start = vec![0; tree.nodes.len()];
        for level in &tree.levels {
            let mut next = 0;
            for &node in level {
                start[node] = next;
                next += n_columns * bases[node].rank();
            }
        }
        let mut row = vec![0; tree.nodes.len()];
        for node in &tree.nodes {
            let mut next = 0;
            for &child in &node.children {
                row[child] = next;
                next += bases[child].rank();
            }
        }
        Self { tree, bases, n_columns, start, row }
    }

    fn far_levels(&self) -> Range<usize> {
        self.tree.min_far_level..self.tree.levels.len()
    }

    /// The part of a node's matrix that belongs to one of its children.
    fn child_rows(&self, node: usize, child: usize) -> &'a [f64] {
        let (basis, rank) = (&self.bases[node], self.bases[child].rank());
        &basis.matrix[self.row[child] * basis.rank()..][..rank * basis.rank()]
    }

    fn coefficients<'b>(&self, level: &'b [f64], node: usize) -> &'b [f64] {
        &level[self.start[node]..][..self.n_columns * self.bases[node].rank()]
    }

    fn values<'b>(&self, values: &'b [f64], leaf: usize) -> &'b [f64] {
        let points = &self.tree.nodes[leaf].points;
        &values[self.n_columns * points.start..self.n_columns * points.end]
    }

    /// The coefficients of the nodes of a level, each a slice of its own.
    fn coefficients_mut<'b>(&self, level: usize, mut values: &'b mut [f64]) -> Vec<(usize, &'b mut [f64])> {
        let nodes = self.tree.levels[level].iter();
        nodes.map(|&i| (i, values.split_off_mut(..self.n_columns * self.bases[i].rank()).unwrap())).collect()
    }

    fn level_size(&self, level: usize) -> usize {
        self.tree.levels[level].iter().map(|&i| self.n_columns * self.bases[i].rank()).sum()
    }

    /// The coefficients Uᵀ x of all nodes, by level.
    fn upward<const N: usize>(&self, x: &[f64]) -> Vec<Vec<f64>> {
        let mut up = vec![Vec::new(); self.tree.levels.len() + 1];
        for level in self.far_levels().rev() {
            let mut values = vec![0.0; self.level_size(level)];
            let below = &up[level + 1];
            self.coefficients_mut(level, &mut values).into_par_iter().with_min_len(8).for_each(|(i, out)| {
                let node = &self.tree.nodes[i];
                if node.children.is_empty() {
                    apply_transposed::<N>(&self.bases[i].matrix, self.values(x, i), out);
                }
                for &child in &node.children {
                    apply_transposed::<N>(self.child_rows(i, child), self.coefficients(below, child), out);
                }
            });
            up[level] = values;
        }
        up
    }

    /// The two sides of a far block. A leaf next to a node of a deeper level is taken point
    /// by point: it is too close to the parent of that node for its basis.
    fn far_sides<'b>(&'b self, pair: [usize; 2], x: &'b [f64], up: &'b [Vec<f64>]) -> [Side<'b, D>; 2] {
        let levels = pair.map(|i| self.tree.nodes[i].level);
        array::from_fn(|side| {
            let (i, level) = (pair[side], levels[side]);
            if level < levels[1 - side] {
                return self.near_side(i, x);
            }
            Side {
                points: self.bases[i].coords.each_ref().map(Vec::as_slice),
                input: self.coefficients(&up[level], i),
                slot: i,
            }
        })
    }

    fn near_side<'b>(&'b self, leaf: usize, x: &'b [f64]) -> Side<'b, D> {
        let points = self.tree.nodes[leaf].points.clone();
        Side {
            points: self.tree.coords.each_ref().map(|x| &x[points.clone()]),
            input: self.values(x, leaf),
            slot: self.tree.nodes.len() + leaf,
        }
    }

    fn tasks(&self) -> Vec<Task> {
        let tree = self.tree;
        let points = |i: usize| tree.nodes[i].points.len();
        let far = |&[a, b]: &[usize; 2]| {
            let (level_a, level_b) = (tree.nodes[a].level, tree.nodes[b].level);
            let rows = if level_a < level_b { points(a) } else { self.bases[a].rank() };
            let columns = if level_b < level_a { points(b) } else { self.bases[b].rank() };
            rows * columns
        };
        // A call and its loops cost about as much as this many entries
        const CALL: usize = 32;
        let costs = [
            tree.far.iter().map(|pair| far(pair) + CALL).collect::<Vec<_>>(),
            tree.leaves.iter().map(|&i| points(i) * points(i) + CALL).collect(),
            tree.near.iter().map(|&[a, b]| points(a) * points(b) + CALL).collect(),
        ];
        let share = (costs.iter().flatten().sum::<usize>() / TASKS).max(TASK_ENTRIES);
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
    fn sweep<const N: usize>(
        &self,
        kernel: Kernel,
        x: &[f64],
        up: &[Vec<f64>],
        with_dof: bool,
        task: &Task,
        scratch: &mut Scratch,
    ) -> Part {
        let Scratch { place, block } = scratch;
        let mut part = Part { values: Vec::new(), places: Vec::new(), sum: 0.0 };
        let evaluate = |rows: &Side<D>, columns: &Side<D>, block: &mut Vec<f64>| {
            let (m, n) = (rows.points[0].len(), columns.points[0].len());
            block.resize(m * n, 0.0);
            if with_dof {
                let weights = (&rows.input[..m], &columns.input[..n]);
                kernel.block_with_dof(rows.points, columns.points, weights.0, weights.1, block)
            } else {
                kernel.block(rows.points, columns.points, block);
                0.0
            }
        };
        let mut start = |side: &Side<D>, part: &mut Part| {
            let start = &mut place[side.slot];
            if *start == usize::MAX {
                *start = part.values.len();
                part.places.push((side.slot, *start));
                part.values.resize(*start + side.input.len(), 0.0);
            }
            *start..*start + side.input.len()
        };
        // A pair stands for its block and the transpose
        let mut both = |[a, b]: [Side<D>; 2], part: &mut Part, block: &mut Vec<f64>| {
            if a.input.is_empty() || b.input.is_empty() {
                return;
            }
            part.sum += 2.0 * evaluate(&a, &b, block);
            let places = [start(&a, part), start(&b, part)];
            let [y, z] = part.values.get_disjoint_mut(places).expect("a pair has two different sides");
            apply_both::<N>(block, b.input, a.input, y, z);
        };
        match task {
            Task::Far(range) => {
                for &pair in &self.tree.far[range.clone()] {
                    both(self.far_sides(pair, x, up), &mut part, block);
                }
            }
            Task::Near(range) => {
                for &pair in &self.tree.near[range.clone()] {
                    both(pair.map(|leaf| self.near_side(leaf, x)), &mut part, block);
                }
            }
            Task::Leaves(range) => {
                for &leaf in &self.tree.leaves[range.clone()] {
                    let side = self.near_side(leaf, x);
                    // M is 0 on the diagonal
                    part.sum += evaluate(&side, &side, block);
                    block.iter_mut().step_by(side.points[0].len() + 1).for_each(|v| *v = 0.0);
                    let place = start(&side, &mut part);
                    apply::<N>(block, side.input, &mut part.values[place]);
                }
            }
        }
        for &(slot, _) in &part.places {
            place[slot] = usize::MAX;
        }
        part
    }

    /// Add up the parts, and take the coefficients down to the points.
    fn downward<const N: usize>(&self, parts: &[Part]) -> Vec<f64> {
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
        let add_up = |slot: usize, out: &mut [f64]| {
            for &(part, start) in &contributions[first[slot]..first[slot + 1]] {
                for (out, v) in out.iter_mut().zip(&parts[part].values[start..]) {
                    *out += v;
                }
            }
        };

        let mut down = vec![Vec::new(); self.tree.levels.len()];
        for level in self.far_levels() {
            let mut values = vec![0.0; self.level_size(level)];
            let above = level.checked_sub(1).map(|above| &down[above]);
            self.coefficients_mut(level, &mut values).into_par_iter().with_min_len(8).for_each(|(i, out)| {
                add_up(i, out);
                if let (Some(parent), Some(above)) = (self.tree.nodes[i].parent, above)
                    && self.bases[parent].rank() > 0
                {
                    apply::<N>(self.child_rows(parent, i), self.coefficients(above, parent), out);
                }
            });
            down[level] = values;
        }

        let mut y = vec![0.0; N * self.tree.coords[0].len()];
        let mut rest = &mut y[..];
        // Leaves are numbered in the order of their points
        let leaves: Vec<(usize, &mut [f64])> = (self.tree.leaves.iter())
            .map(|&i| (i, rest.split_off_mut(..N * self.tree.nodes[i].points.len()).unwrap()))
            .collect();
        leaves.into_par_iter().with_min_len(8).for_each(|(i, out)| {
            add_up(n_nodes + i, out);
            if self.bases[i].rank() > 0 {
                let coefficients = self.coefficients(&down[self.tree.nodes[i].level], i);
                apply::<N>(&self.bases[i].matrix, coefficients, out);
            }
        });
        y
    }
}
