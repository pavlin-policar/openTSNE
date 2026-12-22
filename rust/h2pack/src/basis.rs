//! Nested bases of the far field.

use std::array;

use rayon::prelude::*;

use crate::decomposition::decompose;
use crate::kernel::{Kernel, Points};
use crate::tree::Tree;

/// What stands for a node in the far field: a few of its points, its skeleton, and the
/// matrix U that takes values at these to values at all of its points.
#[derive(Clone, Debug)]
pub(crate) struct Basis<const D: usize> {
    /// Places of the skeleton in tree order
    pub(crate) skeleton: Vec<usize>,
    pub(crate) coords: [Vec<f64>; D],
    /// U, row-major, one column per point of the skeleton. The rows are the points of a
    /// leaf, or the skeletons of the children one after the other.
    pub(crate) matrix: Vec<f64>,
}

impl<const D: usize> Basis<D> {
    fn empty() -> Self {
        Self { skeleton: Vec::new(), coords: array::from_fn(|_| Vec::new()), matrix: Vec::new() }
    }

    pub(crate) fn rank(&self) -> usize {
        self.skeleton.len()
    }
}

/// The bases of all nodes, those above the tree's first far level empty.
///
/// `proxies` has the proxy points of each level around the origin; none are needed above
/// the first far level.
pub(crate) fn bases<const D: usize>(
    tree: &Tree<D>,
    kernel: Kernel,
    tolerance: f64,
    proxies: &[Points<D>],
) -> Vec<Basis<D>> {
    let mut bases: Vec<Basis<D>> = tree.nodes.iter().map(|_| Basis::empty()).collect();
    for level in (tree.min_far_level..tree.levels.len()).rev() {
        let build = |scratch: &mut Vec<f64>, &node: &usize| {
            compress(tree, node, kernel, tolerance, proxies[level], &bases, scratch)
        };
        let built: Vec<Basis<D>> = tree.levels[level].par_iter().map_init(Vec::new, build).collect();
        for (&node, basis) in tree.levels[level].iter().zip(built) {
            bases[node] = basis;
        }
    }
    bases
}

fn compress<const D: usize>(
    tree: &Tree<D>,
    node: usize,
    kernel: Kernel,
    tolerance: f64,
    proxies: Points<D>,
    bases: &[Basis<D>],
    block: &mut Vec<f64>,
) -> Basis<D> {
    let node = &tree.nodes[node];
    let places: Vec<usize> = if node.children.is_empty() {
        node.points.clone().collect()
    } else {
        node.children.iter().flat_map(|&child| &bases[child].skeleton).copied().collect()
    };
    if places.is_empty() {
        return Basis::empty();
    }
    let centered: [Vec<f64>; D] = array::from_fn(|k| {
        let center = node.bounds.corner[k] + 0.5 * node.bounds.width[k];
        places.iter().map(|&i| tree.coords[k][i] - center).collect()
    });
    let columns = proxies[0].len();
    // Every entry is about to be written
    block.resize(places.len() * columns, 0.0);
    kernel.block(centered.each_ref().map(Vec::as_slice), proxies, block);
    let decomposition = decompose(block, columns, tolerance);
    let skeleton: Vec<usize> = decomposition.skeleton.iter().map(|&i| places[i]).collect();
    let coords = array::from_fn(|k| skeleton.iter().map(|&i| tree.coords[k][i]).collect());
    Basis { skeleton, coords, matrix: decomposition.basis }
}
