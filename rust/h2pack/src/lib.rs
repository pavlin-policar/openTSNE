//! H2 matrices of the kernels that t-SNE sums over, after H2Pack
//! (<https://github.com/xinxing02/H2Pack>, MIT).
//!
//! An H2 matrix divides the points into a tree of boxes. Blocks of the kernel between
//! boxes that lie apart are compressed; those between neighboring leaves are dense.
//!
//! Points are dimension-major throughout: one array per dimension.

mod apply;
mod basis;
mod decomposition;
mod geometry;
mod kernel;
mod math;
mod product;
mod proxy;
mod reference;
mod repulsion;
mod simd;
mod tree;

pub use basis::{Basis, bases};
pub use decomposition::{Decomposition, decompose};
pub use geometry::{Aabb, MIN_LEAF_WIDTH};
pub use kernel::{Kernel, Points};
pub use product::product;
pub use reference::Reference;
pub use repulsion::{Error, MAX_COINCIDENT_POINTS, MIN_COMPRESSED_POINTS, Repulsion, repulsion};
pub use tree::{Node, Tree};
