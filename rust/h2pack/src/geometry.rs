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
    pub(crate) fn center(&self) -> [f64; D] {
        std::array::from_fn(|j| self.corner[j] + 0.5 * self.width[j])
    }

    /// The part of the box that `child` names: bit j is set for the upper half of
    /// dimension j.
    pub(crate) fn child(&self, child: usize) -> Self {
        Self {
            corner: std::array::from_fn(|j| {
                let upper = ((child >> j) & 1) as f64;
                self.corner[j] + 0.5 * self.width[j] * upper
            }),
            width: self.width.map(|w| 0.5 * w),
        }
    }

    /// Which of its parts `child` is.
    pub(crate) fn part(&self, child: &Self) -> usize {
        (0..D).map(|j| usize::from(child.corner[j] > self.corner[j]) << j).sum()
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

    /// The distance between the two boxes in the dimension where it is largest.
    pub(crate) fn gap(&self, other: &Self) -> f64 {
        let gap = |j: usize| {
            let (a, b) = (self.corner[j], other.corner[j]);
            (b - a - self.width[j]).max(a - b - other.width[j])
        };
        (0..D).map(gap).fold(0.0, f64::max)
    }

    /// The distance between the two boxes.
    pub(crate) fn distance(&self, other: &Self) -> f64 {
        let gap = |j: usize| {
            let (a, b) = (self.corner[j], other.corner[j]);
            (b - a - self.width[j]).max(a - b - other.width[j]).max(0.0)
        };
        (0..D).map(|j| gap(j) * gap(j)).sum::<f64>().sqrt()
    }

    /// Whether `x` is in the box, widened on every side by `margin` of its width.
    pub(crate) fn contains(&self, x: &[f64; D], margin: f64) -> bool {
        (0..D).all(|j| {
            let distance = x[j] - self.corner[j];
            distance >= -margin * self.width[j] && distance <= (1.0 + margin) * self.width[j]
        })
    }
}
