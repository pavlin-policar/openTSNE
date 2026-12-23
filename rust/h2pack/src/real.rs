//! The two precisions that sums are computed in, and their logarithm and exponential. These
//! have no branches, so that the compiler vectorizes loops over them.

use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

use crate::simd::{Simd, mul_add};

/// `f32` or `f64`.
pub(crate) trait Real:
    Copy
    + Debug
    + Default
    + PartialOrd
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
{
    const ZERO: Self;
    const ONE: Self;
    const EPSILON: f64;
    /// Scaled squared distances are cut here, so that nothing computed from them overflows
    const LARGEST: Self;
    /// The coordinates of points that only fill up vectors. Their squares are less than `LARGEST`.
    const FAR_AWAY: f64;

    /// The vectors that every machine of the target has
    type Baseline: Simd<Real = Self>;
    #[cfg(target_arch = "x86_64")]
    type Avx2: Simd<Real = Self>;
    #[cfg(target_arch = "x86_64")]
    type Avx512: Simd<Real = Self>;

    fn of(value: f64) -> Self;
    fn wide(self) -> f64;
    /// `self * b + c`, rounded once
    fn fused(self, b: Self, c: Self) -> Self;
    fn least(self, other: Self) -> Self;

    /// k and f with 1 + x = 2^k (1 + f), for x >= 0. An infinite x is taken for the first number
    /// that is too large.
    fn reduced(self) -> (Self, Self);
    /// log(1 + x) and log(1 + x) - x for x >= 0, as in FreeBSD's `log1p`. The error is a few units
    /// in the last place, for the difference and a small x of its second-order term x² / 2.
    fn log1p_and_rest<S: Simd<Real = Self>>(self) -> (Self, Self);
    /// The logarithm of 1 + x to the base 2 for x >= 0. The error is a few units in the last place.
    fn log2_of_successor<S: Simd<Real = Self>>(self) -> Self;
    /// 2^x for x <= 0, and 0 where the result is below the normal numbers. The error is a
    /// few units in the last place.
    fn exp2<S: Simd<Real = Self>>(self) -> Self;
}

/// The polynomial in `x` with these coefficients, the highest power's first. A loop over them
/// would be unrolled only after the loops around it have been considered for vectorizing.
macro_rules! polynomial {
    ($simd:ident, $x:expr, $first:expr $(, $rest:expr)*) => {{
        let value = $first;
        $(let value = mul_add::<$simd>(value, $x, $rest);)*
        value
    }};
}

macro_rules! real {
    (
        $real:ident, $bits:ty, $digits:expr, $bias:expr,
        largest: $largest:expr, far_away: $far_away:expr, smallest_exponent: $smallest:expr,
        half_sqrt: $half_sqrt:expr,
        // Fitted to (log(1 + f) - 2 s) / s^3 in s^2, by its Chebyshev series, with s = f / (2 + f)
        log: $($log:expr),*;
        exp: $($exp:expr),*;
        neon: $neon:ty, sse2: $sse2:ty, avx2: $avx2:ty, avx512: $avx512:ty, lanes: $lanes:expr
    ) => {
        impl Real for $real {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const EPSILON: f64 = $real::EPSILON as f64;
            const LARGEST: Self = $largest;
            const FAR_AWAY: f64 = $far_away;

            #[cfg(target_arch = "aarch64")]
            type Baseline = crate::simd::neon::Neon<$neon>;
            #[cfg(target_arch = "x86_64")]
            type Baseline = crate::simd::sse2::Sse2<$sse2>;
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            type Baseline = crate::simd::Portable<$real, $lanes>;
            #[cfg(target_arch = "x86_64")]
            type Avx2 = crate::simd::avx2::Avx2<$avx2>;
            #[cfg(target_arch = "x86_64")]
            type Avx512 = crate::simd::avx512::Avx512<$avx512>;

            #[inline(always)]
            fn of(value: f64) -> Self {
                value as Self
            }
            #[inline(always)]
            fn wide(self) -> f64 {
                self as f64
            }
            #[inline(always)]
            fn fused(self, b: Self, c: Self) -> Self {
                self.mul_add(b, c)
            }
            #[inline(always)]
            fn least(self, other: Self) -> Self {
                self.min(other)
            }

            #[inline(always)]
            fn reduced(self) -> (Self, Self) {
                // The bits of 1 and of a number just below √½: a number x = 2^k m gets m in
                // [√½, √2)
                const ONE: $bits = (1.0 as $real).to_bits();
                const HALF_SQRT: $bits = $half_sqrt;
                const MANTISSA: $bits = (1 << $digits) - 1;
                // Its last bit is worth 1
                const WHOLE: $real = (1u64 << $digits) as $real;
                let bits = (1.0 + self).to_bits() + (ONE - HALF_SQRT);
                let k = $real::from_bits((bits >> $digits) | WHOLE.to_bits()) - (WHOLE + $bias as $real);
                let m = $real::from_bits((bits & MANTISSA) + HALF_SQRT);
                // Where x is small, not what rounding left of it in 1 + x. Elsewhere, that is not
                // much of the logarithm
                (k, if k == 0.0 { self } else { m - 1.0 })
            }

            #[inline(always)]
            fn log2_of_successor<S: Simd<Real = Self>>(self) -> Self {
                // As in `reduced` and `log1p_and_rest`, but to the base 2
                const ONE: $bits = (1.0 as $real).to_bits();
                const HALF_SQRT: $bits = $half_sqrt;
                const MANTISSA: $bits = (1 << $digits) - 1;
                const WHOLE: $real = (1u64 << $digits) as $real;
                const LOG2_E: $real = std::$real::consts::LOG2_E;
                let bits = (1.0 + self).to_bits() + (ONE - HALF_SQRT);
                let k = $real::from_bits((bits >> $digits) | WHOLE.to_bits()) - (WHOLE + $bias as $real);
                let m = $real::from_bits((bits & MANTISSA) + HALF_SQRT);
                let f = if k == 0.0 { self } else { m - 1.0 };
                let s = f / (2.0 + f);
                let z = s * s;
                let p = polynomial!(S, z, $($log * LOG2_E),*, 2.0 * LOG2_E);
                mul_add::<S>(s, p, k)
            }

            #[inline(always)]
            fn log1p_and_rest<S: Simd<Real = Self>>(self) -> (Self, Self) {
                let (k, f) = self.reduced();
                let half_square = 0.5 * f * f;
                let s = f / (2.0 + f);
                let z = s * s;
                let r = polynomial!(S, z, $($log),*) * z;
                // log(1 + f) - f
                let rest = s * (half_square + r) - half_square;
                let log = mul_add::<S>(k, std::$real::consts::LN_2, f + rest);
                (log, if k == 0.0 { rest } else { log - self })
            }

            #[inline(always)]
            fn exp2<S: Simd<Real = Self>>(self) -> Self {
                const SMALLEST: $real = $smallest;
                let clamped = self.max(SMALLEST);
                // The nearest integer, in the last bits of a number without fraction
                const ROUND: $real = 1.5 * (1u64 << $digits) as $real;
                let shifted = clamped + ROUND;
                let r = clamped - (shifted - ROUND);
                // Fitted to (2^r - 1) / r
                let p = mul_add::<S>(polynomial!(S, r, $($exp),*), r, 1.0);
                let power = $real::from_bits(shifted.to_bits().wrapping_add($bias) << $digits);
                if self < SMALLEST { 0.0 } else { p * power }
            }
        }
    };
}

real! {
    f64, u64, 52, 1023,
    largest: 1e300, far_away: 1e140, smallest_exponent: -1022.0,
    half_sqrt: 0x3fe6_a09e_0000_0000,
    log: 0.14616585424888623, 0.15331710618210773, 0.18182889455674947, 0.22222211130259878,
        0.2857142862600327, 0.39999999999899444, 0.666666666666667;
    exp: 2.5729324177362305e-11, 4.4558179083360645e-10, 7.0548973041554995e-09, 1.0178057087733941e-07,
        1.3215486808705563e-06, 1.5252733841556773e-05, 0.00015403530393370734, 0.001333355814640647,
        0.00961812910762848, 0.055504108664821625, 0.24022650695910072, std::f64::consts::LN_2;
    neon: std::arch::aarch64::float64x2_t, sse2: std::arch::x86_64::__m128d, avx2: std::arch::x86_64::__m256d,
    avx512: std::arch::x86_64::__m512d, lanes: 2
}
real! {
    f32, u32, 23, 127,
    largest: 1e37, far_away: 1e18, smallest_exponent: -126.0,
    half_sqrt: 0x3f35_04f3,
    log: 0.222_222_22, 0.285_714_3, 0.4, 0.666_666_7;
    exp: 0.000_154_531_63, 0.001_339_086_3, 0.009_618_083, 0.055_503_57, 0.240_226_5,
        std::f32::consts::LN_2;
    neon: std::arch::aarch64::float32x4_t, sse2: std::arch::x86_64::__m128, avx2: std::arch::x86_64::__m256,
    avx512: std::arch::x86_64::__m512, lanes: 4
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::Portable;

    /// The largest error in units of the last place of `T`. The standard functions of doubles
    /// are taken as exact: they are within a unit themselves.
    fn worst<T: Real>(arguments: impl Iterator<Item = f64>, ours: fn(T) -> T, exact: fn(f64) -> f64) -> f64 {
        let error = |x: f64| {
            let expected = exact(T::of(x).wide());
            ((ours(T::of(x)).wide() - expected) / (expected * T::EPSILON)).abs()
        };
        arguments.map(error).fold(0.0, f64::max)
    }

    /// Evenly in the logarithm
    fn spread(from: f64, to: f64) -> impl Iterator<Item = f64> {
        (0..1_000_000).map(move |i| 10f64.powf(from + (to - from) * f64::from(i) / 1e6))
    }

    fn check<T: Real, P: Simd<Real = T>>(largest: f64, smallest: f64) {
        let near_one = || (1..1_000_000).map(|i| f64::from(i) * 4e-6);
        let (log, exp) = (|x: T| x.log1p_and_rest::<T::Baseline>().0, |x: T| x.exp2::<T::Baseline>());
        for (name, error) in [
            ("log1p", worst(spread(-18.0, largest), log, f64::ln_1p)),
            ("log1p", worst(spread(-18.0, largest), |x: T| x.log1p_and_rest::<P>().0, f64::ln_1p)),
            ("log1p near 1", worst(near_one(), log, f64::ln_1p)),
            ("log1p near 1", worst(near_one(), |x: T| x.log1p_and_rest::<P>().0, f64::ln_1p)),
            (
                "log2",
                worst(
                    spread(-18.0, largest),
                    |x: T| x.log2_of_successor::<T::Baseline>(),
                    |x| x.ln_1p() * std::f64::consts::LOG2_E,
                ),
            ),
            (
                "power",
                worst(
                    spread(-18.0, 2.0),
                    |x: T| (T::of(-1.5) * x.log2_of_successor::<T::Baseline>()).exp2::<T::Baseline>(),
                    |x| (1.0 + x).powf(-1.5),
                ) / 5.0,
            ),
            ("exp2", worst(spread(-18.0, smallest).map(|x| -x), exp, f64::exp2)),
            ("exp2", worst(spread(-18.0, smallest).map(|x| -x), |x: T| x.exp2::<P>(), f64::exp2)),
        ] {
            println!("{name}: {error:.2}");
            assert!(error < 3.0, "{name}: {error}");
        }
        // The difference to x, where doubles have enough digits for a reference
        for x in spread(-3.0, 3.0).step_by(1000).map(T::of) {
            let expected = x.wide().ln_1p() - x.wide();
            let error = (x.log1p_and_rest::<P>().1.wide() / expected - 1.0).abs();
            assert!(error < 1e-12 + 8.0 * T::EPSILON, "{x:?}: {error}");
        }
        for x in [T::ZERO, T::of(1e-9)] {
            assert!((x.log1p_and_rest::<P>().1.wide() + 0.5 * x.wide() * x.wide()).abs() <= 1e-25);
        }
        assert_eq!(log(T::ZERO), T::ZERO);
        assert_eq!(exp(T::ZERO), T::ONE);
        assert_eq!(exp(T::of(-1023.0)), T::ZERO);
        assert_eq!(exp(T::of(f64::NEG_INFINITY)), T::ZERO);
    }

    #[test]
    fn functions_are_accurate_to_rounding() {
        check::<f64, Portable<f64, 2>>(299.0, 3.009);
        check::<f32, Portable<f32, 4>>(37.0, 2.1);
    }
}
