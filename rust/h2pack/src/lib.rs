//! H2 matrices of the kernels that t-SNE sums over, after H2Pack
//! (<https://github.com/xinxing02/H2Pack>, MIT) and tsne-h2pack
//! (<https://github.com/xinxing02/tsne-h2pack-python>, MIT; arXiv:2612.14547).
//!
//! An H2 matrix divides the points into a tree of boxes. Blocks of the kernel between
//! boxes that lie apart are compressed; those between neighboring leaves are dense.
//!
//! H2Pack finds a basis for each box, from its points. Here, all boxes of a level share one
//! wherever the kernel allows it, which does not depend on the points and is kept from one
//! layout to the next. Sums are taken relative to the centers of boxes, and in single precision
//! if the tolerance allows it.
//!
//! Points are dimension-major throughout: one array per dimension.

mod basis;
mod decomposition;
mod expansion;
mod geometry;
mod kernel;
mod level;
mod modes;
mod moments;
mod pairs;
mod panels;
mod product;
mod real;
mod reference;
mod repulsion;
mod simd;
mod tree;

pub use decomposition::{Decomposition, decompose};
pub use geometry::Aabb;
pub use kernel::{Kernel, Points};
pub use reference::Reference;
pub use repulsion::{Error, MIN_COMPRESSED_POINTS, Repulsion, TOLERANCE, repulsion, subtract_repulsion};
pub use tree::{Node, Tree};
