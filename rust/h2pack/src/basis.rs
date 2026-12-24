//! Nested bases of the far field.
//!
//! What stands for a box in the far field is its skeleton, a few places in it, and a basis: the
//! functions that take values at these places to values at every point of the box. The basis of
//! a box is a combination of those of its children. Coordinates of a skeleton are relative to
//! the center of its box.
//!
//! All boxes of a level share a [`Level`], as long as the kernel is smooth across a box. With
//! many degrees of freedom or a strict tolerance, it falls too fast across the largest boxes.
//! From the first level up where it does, each box has a basis of its own, on some of the
//! places that stand for its children, or of its points. These take much longer to make.

use std::array;
use std::sync::Arc;

use rayon::prelude::*;

use crate::decomposition::decompose;
use crate::kernel::{Kernel, Places, Points};
use crate::level::{Level, SKELETONS, Step, column_scales, selected_sources, side_by_side};
use crate::pairs::padded;
use crate::real::Real;
use crate::tree::Tree;

/// The bases of all nodes from some level on.
#[derive(Debug)]
pub(crate) struct Bases<T, const D: usize> {
    /// By level. `None` where nodes have their own, or none
    levels: Vec<Option<Arc<Level<T, D>>>>,
    /// Where the levels start that nodes share bases of
    pub(crate) shared: usize,
    /// Those of nodes that have their own, by node. Nothing if no level has any
    own: Vec<Basis<T, D>>,
}

/// The basis of one node.
#[derive(Clone, Debug)]
struct Basis<T, const D: usize> {
    skeleton: [Vec<f64>; D],
    places: [Vec<T>; D],
    /// At the points of a leaf, or at the skeleton of each child
    steps: Vec<Step<T>>,
}

impl<T, const D: usize> Default for Basis<T, D> {
    fn default() -> Self {
        Self {
            skeleton: array::from_fn(|_| Vec::new()),
            places: array::from_fn(|_| Vec::new()),
            steps: Vec::new(),
        }
    }
}

/// What a level has: a basis that its nodes share, or places that those of its nodes are for.
type Found<T, const D: usize> = Result<Arc<Level<T, D>>, Arc<Vec<Vec<f64>>>>;

impl<T: Real, const D: usize> Bases<T, D> {
    /// Those from the level `first` on.
    ///
    /// Without `with_blocks`, those of a level lack modes, which only products need.
    pub(crate) fn new(
        tree: &Tree<D>,
        first: usize,
        kernel: Kernel,
        tolerance: f64,
        with_dof: bool,
        with_blocks: bool,
    ) -> Self {
        let (mut bases, found) = Self::find(tree, first, kernel, tolerance, with_dof, with_blocks);
        if bases.shared <= first {
            return bases;
        }
        bases.own = vec![Basis::default(); tree.nodes.len()];
        for level in (first..bases.shared).rev() {
            let sources = match &found[level] {
                Err(sources) => sources.clone(),
                Ok(_) => {
                    Arc::new(selected_sources::<D>(kernel, tolerance, with_dof, tree.width(level)).to_vec())
                }
            };
            let sources = array::from_fn(|d| sources[d].as_slice());
            let build = |&node: &usize| bases.compress(tree, node, kernel, tolerance, with_dof, sources);
            let built: Vec<_> = tree.levels[level].par_iter().map(build).collect();
            for (&node, basis) in tree.levels[level].iter().zip(built) {
                bases.own[node] = basis;
            }
        }
        bases
    }

    /// Those that nodes share, without any of their own.
    pub(crate) fn shared(
        tree: &Tree<D>,
        first: usize,
        kernel: Kernel,
        tolerance: f64,
        with_dof: bool,
    ) -> Self {
        Self::find(tree, first, kernel, tolerance, with_dof, true).0
    }

    fn find(
        tree: &Tree<D>,
        first: usize,
        kernel: Kernel,
        tolerance: f64,
        with_dof: bool,
        with_blocks: bool,
    ) -> (Self, Vec<Found<T, D>>) {
        let get = |level: usize| {
            if level < first {
                return Err(Arc::default());
            }
            let exponent = tree.width(level).log2().round() as i32;
            Level::get(kernel, tolerance, with_dof, with_blocks, exponent)
        };
        let found: Vec<_> = (0..tree.levels.len()).into_par_iter().map(get).collect();
        let shared = found.iter().rposition(Result::is_err).map_or(0, |last| last + 1);
        let levels =
            found.iter().enumerate().map(|(i, level)| level.clone().ok().filter(|_| i >= shared)).collect();
        (Self { levels, shared, own: Vec::new() }, found)
    }

    /// The basis of a node of its own, from those of its children.
    fn compress(
        &self,
        tree: &Tree<D>,
        node: usize,
        kernel: Kernel,
        tolerance: f64,
        with_dof: bool,
        sources: Points<D>,
    ) -> Basis<T, D> {
        let node = &tree.nodes[node];
        let center = node.bounds.center();
        let mut places: [Vec<f64>; D] = array::from_fn(|_| Vec::new());
        let mut rows = vec![0];
        if node.children.is_empty() {
            for (d, places) in places.iter_mut().enumerate() {
                places.extend(tree.coords[d][node.points.clone()].iter().map(|x| x - center[d]));
            }
            rows.push(places[0].len());
        }
        for &child in &node.children {
            let from = tree.nodes[child].bounds.center();
            for (d, (places, x)) in places.iter_mut().zip(self.skeleton(tree, child)).enumerate() {
                places.extend(x.iter().map(|x| x + (from[d] - center[d])));
            }
            rows.push(places[0].len());
        }

        let mut columns = sources[0].len();
        if columns == 0 {
            // K is 0 a width away, so that nothing has to stand for the box
            let empty = |rows: &[usize]| Step::new(rows[1] - rows[0], 0, &[]);
            return Basis { steps: rows.windows(2).map(empty).collect(), ..Basis::default() };
        }
        let mut block = vec![0.0; places[0].len() * columns];
        let mut terms = vec![0.0; if with_dof { block.len() } else { 0 }];
        let slices = places.each_ref().map(Vec::as_slice);
        kernel.shifted_block(slices, [0.0; D], sources, &mut block, &mut terms);
        if with_dof {
            block = side_by_side(
                &block,
                &terms,
                columns,
                &column_scales(kernel, node.bounds.width[0], &terms, columns),
            );
            columns *= 2;
        }
        let selected = decompose(&mut block, columns, SKELETONS[D - 1] * tolerance);
        let rank = selected.skeleton.len();
        let skeleton: [Vec<f64>; D] =
            array::from_fn(|d| selected.skeleton.iter().map(|&i| places[d][i]).collect());
        let step = |rows: &[usize]| {
            Step::new(rows[1] - rows[0], rank, &selected.basis[rows[0] * rank..rows[1] * rank])
        };
        Basis {
            places: skeleton.each_ref().map(|x| x.iter().map(|&v| T::of(v)).collect()),
            skeleton,
            steps: rows.windows(2).map(step).collect(),
        }
    }

    /// The basis that a node shares with those of its level.
    pub(crate) fn level(&self, tree: &Tree<D>, node: usize) -> Option<&Level<T, D>> {
        self.levels[tree.nodes[node].level].as_deref()
    }

    /// The skeleton of a node.
    pub(crate) fn skeleton(&self, tree: &Tree<D>, node: usize) -> Points<'_, D> {
        let skeleton = match self.level(tree, node) {
            Some(level) => &level.skeleton,
            None if self.own.is_empty() => return [&[]; D],
            None => &self.own[node].skeleton,
        };
        skeleton.each_ref().map(Vec::as_slice)
    }

    pub(crate) fn places(&self, tree: &Tree<D>, node: usize) -> Places<'_, T, D> {
        let places = match self.level(tree, node) {
            Some(level) => &level.places,
            None if self.own.is_empty() => return [&[]; D],
            None => &self.own[node].places,
        };
        places.each_ref().map(Vec::as_slice)
    }

    /// The basis of a node at the skeleton of its child number `i`.
    pub(crate) fn child(&self, tree: &Tree<D>, node: usize, i: usize) -> &Step<T> {
        let child = tree.nodes[node].children[i];
        match (self.level(tree, node), self.level(tree, child)) {
            (Some(level), Some(next)) => {
                level.child(next, tree.nodes[node].bounds.part(&tree.nodes[child].bounds))
            }
            _ => &self.own[node].steps[i],
        }
    }

    /// The coefficients of a leaf with a basis of its own: [Σ 1, Σ x] over its points x, each
    /// spread over the skeleton.
    pub(crate) fn leaf_to_skeleton<const N: usize>(
        &self,
        leaf: usize,
        points: Places<T, D>,
        out: &mut [T],
        scratch: &mut Vec<T>,
    ) {
        scratch.clear();
        scratch.resize(points[0].len(), T::ONE);
        points.iter().for_each(|x| scratch.extend_from_slice(x));
        self.own[leaf].steps[0].up.add_product::<N>(scratch, [T::ZERO; N], out);
    }

    /// Add to the sums Σ K (x - y) for the points x of such a leaf what the coefficients
    /// [Σ K, Σ K y] at its skeleton give.
    pub(crate) fn skeleton_to_leaf<const N: usize>(
        &self,
        leaf: usize,
        points: Places<T, D>,
        coefficients: &[T],
        out: &mut [T],
        scratch: &mut Vec<T>,
    ) {
        let n = points[0].len();
        scratch.clear();
        scratch.resize(N * n, T::ZERO);
        self.own[leaf].steps[0].down.add_product::<N>(coefficients, [T::ZERO; N], scratch);
        for d in 0..D {
            for (i, out) in out[d * padded(n)..][..n].iter_mut().enumerate() {
                *out += points[d][i] * scratch[i] - scratch[(d + 1) * n + i];
            }
        }
    }

    /// The basis of a leaf at its points, row-major.
    pub(crate) fn leaf(&self, tree: &Tree<D>, leaf: usize, points: &[Vec<f64>; D]) -> Vec<f64> {
        match self.level(tree, leaf) {
            Some(level) => level.at(points),
            None => self.own[leaf].steps[0].entries(),
        }
    }
}
