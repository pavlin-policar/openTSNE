/// How far a box of a tree reaches past the half of its parent that it covers, on each
/// side, so that rounding leaves no point outside.
const PADDING: f64 = 1e-12;

/// The smallest leaf width a tree can ask for. Halving a box and padding it converges to a
/// width of 4e-12, below which no box ever gets.
pub const MIN_LEAF_WIDTH: f64 = 8e-12;

/// How far apart two boxes must be for the block between them to be compressed, in widths
/// of the smaller one: one, less what rounding may take from it.
pub(crate) const SEPARATION: f64 = 0.999999;

/// An axis-aligned box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb<const D: usize> {
    /// The corner with the smallest coordinates
    pub corner: [f64; D],
    pub width: [f64; D],
}

impl<const D: usize> Aabb<D> {
    /// The part of the box that `child` names: bit j is set for the upper half of
    /// dimension j.
    pub(crate) fn child(&self, child: usize) -> Self {
        Self {
            corner: std::array::from_fn(|j| {
                let upper = ((child >> j) & 1) as f64;
                self.corner[j] + 0.5 * self.width[j] * upper - PADDING
            }),
            width: self.width.map(|w| 0.5 * w + 2.0 * PADDING),
        }
    }

    /// Whether the two boxes lie apart in some dimension by the width of the smaller one,
    /// so that the block between them can be compressed.
    pub(crate) fn is_far_from(&self, other: &Self) -> bool {
        (0..D).any(|j| {
            let (w0, w1) = (self.width[j], other.width[j]);
            let distance = ((self.corner[j] + 0.5 * w0) - (other.corner[j] + 0.5 * w1)).abs();
            distance >= SEPARATION * w0.min(w1) + 0.5 * (w0 + w1)
        })
    }
}
