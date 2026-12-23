use std::ops::RangeInclusive;

use crate::real::Real;
use crate::simd::{Simd, dispatch, mul_add};

/// Points, one slice per dimension.
pub type Points<'a, const D: usize> = Places<'a, f64, D>;
/// Points in either precision.
pub(crate) type Places<'a, T, const D: usize> = [&'a [T]; D];

/// Entries that are computed at a time: enough for loops over them to be worth their start,
/// and few enough to stay in the cache.
const CHUNK: usize = 1024;
/// The factor of the forces from [`Kernel::tiny`], 2^900. With it, the smallest normalizations are far from
/// underflow and the largest that need this far from overflow
pub(crate) const SCALE_OF_TINY: f64 = f64::from_bits((1023 + 900) << 52);

/// The kernels of the t-SNE gradient at `dof` degrees of freedom. With x = r² / dof for two
/// points at distance r, these are
///
/// - K = (1 + x)^-(dof + 1), which the forces are sums of, and
/// - M = q (log(1 + x) - x / (1 + x)) with q = (1 + x)^-dof, whose sum is the repulsive
///   term of the gradient of the degrees of freedom, up to normalization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kernel {
    dof: f64,
}

impl Kernel {
    /// The degrees of freedom that sums have been tested for, next to which there is nothing to gain:
    /// q is 1 for all pairs to rounding on the one end, and on the other a normal distribution.
    /// Beyond these, numbers like 1 / dof may overflow.
    pub const DOF: RangeInclusive<f64> = 1e-10..=1e15;

    /// # Panics
    ///
    /// If `dof` is not in [`Kernel::DOF`].
    pub fn new(dof: f64) -> Self {
        assert!(Self::DOF.contains(&dof), "unsupported degrees of freedom: {dof}");
        Self { dof }
    }

    /// A kernel whose bases serve others with nearly the same degrees of freedom, which may lie just
    /// outside of [`Kernel::DOF`].
    pub(crate) fn of_bases(dof: f64) -> Self {
        Self { dof }
    }

    pub fn dof(&self) -> f64 {
        self.dof
    }

    /// K at the squared distance `r2`.
    pub(crate) fn at(&self, r2: f64) -> f64 {
        (-(self.dof + 1.0) * (r2 / self.dof).ln_1p()).exp()
    }

    /// q at the squared distance `r2`.
    pub(crate) fn q_at(&self, r2: f64) -> f64 {
        (-self.dof * (r2 / self.dof).ln_1p()).exp()
    }

    /// What two points this far apart add to the sum of q and to that of K times the difference, for sums that
    /// [`Kernel::underflows`] asks for. The latter comes `SCALE_OF_TINY` times as large, and no
    /// part of it underflows as long as doubles have q.
    pub(crate) fn tiny<const D: usize>(&self, difference: [f64; D]) -> (f64, [f64; D]) {
        let r2 = difference.iter().map(|v| v * v).sum::<f64>();
        let x = (r2 / self.dof).min(f64::MAX);
        let q = (-self.dof * x.ln_1p()).exp();
        // From where r² overflows, the force is nothing next to its normalization
        let weight = if r2.is_finite() { SCALE_OF_TINY * q } else { 0.0 };
        (q, difference.map(|v| if weight > 0.0 { weight * (v / (1.0 + x)) } else { 0.0 }))
    }

    /// Whether the sum `z` of q over some pairs may lack digits if it was made of values of K. These are
    /// 0 below the normal numbers, where q = K^(dof / (dof + 1)) need not be small next to `z`.
    /// `farthest` is at least the largest squared distance of the pairs.
    pub(crate) fn underflows(&self, z: f64, farthest: f64) -> bool {
        // So much more than what is lost that no number of points makes up for it
        const MARGIN: f64 = 1e20;
        z < MARGIN * f64::MIN_POSITIVE.powf(self.dof / (self.dof + 1.0))
            && self.at(farthest) < f64::MIN_POSITIVE
    }

    /// M at the squared distance `r2`.
    pub(crate) fn term_at(&self, r2: f64) -> f64 {
        let x = r2 / self.dof;
        self.at(r2) * (x * x.ln_1p() + (x.ln_1p() - x))
    }

    /// The width of boxes, in up to 3-D, that K does not change across: next to its value at
    /// 0, by less than a small part of the tolerance over a few of them. A power of two.
    pub(crate) fn flat_width(&self, tolerance: f64) -> f64 {
        // Of 1 - K <= (dof + 1) / dof r² with r a diagonal of three boxes, in at most 3-D
        let change = 27.0 * (self.dof + 1.0) / self.dof;
        2f64.powi((1e-3 * tolerance / change).sqrt().log2().floor() as i32)
    }

    /// The block of K on two sets of points, row-major into `k`.
    pub fn block<const D: usize>(&self, rows: Points<D>, columns: Points<D>, k: &mut [f64]) {
        self.shifted_block(rows, [0.0; D], columns, k, &mut []);
    }

    /// The blocks of K and M on two sets of points, row-major into `k` and `m`.
    pub fn blocks<const D: usize>(&self, rows: Points<D>, columns: Points<D>, k: &mut [f64], m: &mut [f64]) {
        assert_eq!(k.len(), m.len());
        self.shifted_block(rows, [0.0; D], columns, k, m);
    }

    /// The same with `shift` added to the points of the rows. M is left out if `m` is empty.
    pub(crate) fn shifted_block<T: Real, const D: usize>(
        &self,
        rows: Places<T, D>,
        shift: [T; D],
        columns: Places<T, D>,
        k: &mut [T],
        m: &mut [T],
    ) {
        let n = columns[0].len();
        assert_eq!(k.len(), rows[0].len() * n);
        if n == 0 {
            return;
        }
        // Whole rows, at least one
        let group = (CHUNK / n).max(1) * n;
        for (i, k) in k.chunks_mut(group).enumerate() {
            let first = i * group / n;
            for (row, k) in k.chunks_exact_mut(n).enumerate() {
                let point = std::array::from_fn(|d| rows[d][first + row] + shift[d]);
                squared_distances(point, columns, k);
            }
            let m = if m.is_empty() { &mut [] } else { &mut m[i * group..][..k.len()] };
            self.values(k, m);
        }
    }

    /// Turn the squared distances in `k` into K, and into M in `m` unless that is empty.
    ///
    /// M is K ((1 + x) log(1 + x) - x), so it takes the logarithm that K's power needs
    /// anyway.
    pub(crate) fn values<T: Real>(&self, k: &mut [T], m: &mut [T]) {
        let unit = self.dof == 1.0;
        let scale = T::of(1.0 / self.dof);
        // Of the base 2
        let power = T::of(-(self.dof + 1.0) * std::f64::consts::LOG2_E);
        match (unit, m.is_empty()) {
            (true, true) => unit_powers(k),
            (false, true) => powers(scale, T::of(-(self.dof + 1.0)), k),
            (_, false) => {
                assert_eq!(k.len(), m.len());
                if unit {
                    unit_powers_and_terms(k, m);
                } else {
                    scaled_logarithms_and_terms(scale, power, k, m);
                    exponentials(k);
                    multiply(k, m);
                }
            }
        }
    }
}

dispatch! {
    fn squared_distances<T, const D: usize>(point: [T; D], columns: Places<T, D>, out: &mut [T])
    = squared_distances_body
}
#[inline(always)]
fn squared_distances_body<S: Simd, const D: usize>(
    point: [S::Real; D],
    columns: Places<S::Real, D>,
    out: &mut [S::Real],
) {
    let columns = columns.map(|x| &x[..out.len()]);
    for (j, out) in out.iter_mut().enumerate() {
        let mut sum = S::Real::ZERO;
        for k in 0..D {
            let difference = point[k] - columns[k][j];
            sum = mul_add::<S>(difference, difference, sum);
        }
        *out = sum.least(S::Real::LARGEST);
    }
}

// Loops of their own, so that each has the registers for its constants
dispatch! {
    #[inline(never)]
    fn unit_powers<T>(values: &mut [T]) = unit_powers_body
}
#[inline(always)]
fn unit_powers_body<S: Simd>(values: &mut [S::Real]) {
    for v in values {
        let b = S::Real::ONE + *v;
        *v = S::Real::ONE / (b * b);
    }
}
dispatch! {
    #[inline(never)]
    fn powers<T>(scale: T, power: T, values: &mut [T]) = powers_body
}
#[inline(always)]
fn powers_body<S: Simd>(scale: S::Real, power: S::Real, values: &mut [S::Real]) {
    // The coefficients of both functions in double precision are more than there are registers
    if size_of::<S::Real>() == 8 {
        for v in &mut *values {
            *v = power * (scale * *v).log2_of_successor::<S>();
        }
        for v in values {
            *v = v.exp2::<S>();
        }
    } else {
        for v in values {
            *v = (power * (scale * *v).log2_of_successor::<S>()).exp2::<S>();
        }
    }
}
dispatch! {
    #[inline(never)]
    fn exponentials<T>(values: &mut [T]) = exponentials_body
}
#[inline(always)]
fn exponentials_body<S: Simd>(values: &mut [S::Real]) {
    for v in values {
        *v = v.exp2::<S>();
    }
}

// Here M is K times (1 + x) log(1 + x) - x
dispatch! {
    #[inline(never)]
    fn unit_powers_and_terms<T>(k: &mut [T], m: &mut [T]) = unit_powers_and_terms_body
}
#[inline(always)]
fn unit_powers_and_terms_body<S: Simd>(k: &mut [S::Real], m: &mut [S::Real]) {
    for (k, m) in k.iter_mut().zip(m) {
        let x = *k;
        let (log, rest) = x.log1p_and_rest::<S>();
        let b = S::Real::ONE + x;
        *k = S::Real::ONE / (b * b);
        *m = *k * mul_add::<S>(x, log, rest);
    }
}
dispatch! {
    #[inline(never)]
    fn scaled_logarithms_and_terms<T>(scale: T, power: T, k: &mut [T], m: &mut [T])
    = scaled_logarithms_and_terms_body
}
#[inline(always)]
fn scaled_logarithms_and_terms_body<S: Simd>(
    scale: S::Real,
    power: S::Real,
    k: &mut [S::Real],
    m: &mut [S::Real],
) {
    for (k, m) in k.iter_mut().zip(m) {
        let x = (scale * *k).least(S::Real::LARGEST);
        let (log, rest) = x.log1p_and_rest::<S>();
        *k = power * log;
        *m = mul_add::<S>(x, log, rest);
    }
}
dispatch! {
    #[inline(never)]
    fn multiply<T>(k: &[T], m: &mut [T]) = multiply_body
}
#[inline(always)]
fn multiply_body<S: Simd>(k: &[S::Real], m: &mut [S::Real]) {
    for (k, m) in k.iter().zip(m) {
        *m = *k * *m;
    }
}
