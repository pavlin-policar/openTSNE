//! Logarithm and exponential without branches, for loops that the compiler vectorizes.

use crate::simd::{Simd, mul_add};

/// The bits of 1 and of a double just below √½: a number x = 2^k m gets m in [√½, √2).
const ONE: u64 = 0x3ff0_0000_0000_0000;
const HALF_SQRT: u64 = 0x3fe6_a09e_0000_0000;
const MANTISSA: u64 = (1 << 52) - 1;
/// 2^52, whose last bit is worth 1
const TWO_52: f64 = 4503599627370496.0;

/// ln 2 in two parts, the first with trailing zeros, so that its multiples by a binary
/// exponent are exact.
const LN2_HIGH: f64 = 6.931471803691238e-1;
const LN2_LOW: f64 = 1.9082149292705877e-10;

/// The polynomial in `x` with these coefficients, the highest power's first. A loop over them
/// would be unrolled only after the loops around it have been considered for vectorizing.
macro_rules! polynomial {
    ($simd:ident, $x:expr, $first:expr $(, $rest:expr)*) => {{
        let value = $first;
        $(let value = mul_add::<$simd>(value, $x, $rest);)*
        value
    }};
}

/// log(1 + x) for x >= 0, with the reduction of FreeBSD's `log1p`. The
/// error is below 1 unit in the last place of the result.
#[inline(always)]
pub(crate) fn log1p<S: Simd>(x: f64) -> f64 {
    let b = 1.0 + x;
    // What rounding took from b, exactly
    let lost = x - (b - 1.0);
    let bits = b.to_bits() + (ONE - HALF_SQRT);
    let exponent = bits >> 52;
    let k = f64::from_bits(exponent | TWO_52.to_bits()) - (TWO_52 + 1023.0);
    let m = f64::from_bits((bits & MANTISSA) + HALF_SQRT);
    let scale = f64::from_bits(2046u64.wrapping_sub(exponent) << 52);
    let f = (m - 1.0) + lost * scale;

    let half_square = 0.5 * f * f;
    let s = f / (2.0 + f);
    let z = s * s;
    // Fitted to (log(1 + f) - 2 s) / s^3 by its Chebyshev series
    let r = polynomial!(
        S,
        z,
        0.14616585424888623,
        0.15331710618210773,
        0.18182889455674947,
        0.22222211130259878,
        0.2857142862600327,
        0.39999999999899444,
        0.666666666666667
    );
    let r = r * z;
    k * LN2_HIGH + (f - (half_square - (s * (half_square + r) + k * LN2_LOW)))
}

/// exp(x) for x <= 0, and 0 where the result is below the normal numbers. The error is
/// below 1 unit in the last place.
#[inline(always)]
pub(crate) fn exp<S: Simd>(x: f64) -> f64 {
    const SMALLEST: f64 = -708.0;
    let clamped = x.max(SMALLEST);
    // The nearest integer to x / ln 2, in the last bits of a double that has no fraction
    const ROUND: f64 = 1.5 * TWO_52;
    let shifted = clamped * std::f64::consts::LOG2_E + ROUND;
    let k = shifted - ROUND;
    let r = mul_add::<S>(k, -LN2_LOW, mul_add::<S>(k, -LN2_HIGH, clamped));
    // Fitted to (exp(r) - 1 - r) / r^2 by its Chebyshev series
    let p = polynomial!(
        S,
        r,
        2.510038549551032e-08,
        2.7620088445409746e-07,
        2.7557268459997064e-06,
        2.4801521295954376e-05,
        0.00019841269863053618,
        0.0013888888917213717,
        0.008333333333330062,
        0.04166666666662413,
        0.16666666666666669,
        0.5000000000000001
    );
    let p = 1.0 + (r + r * r * p);
    let power = f64::from_bits(shifted.to_bits().wrapping_add(1023) << 52);
    if x < SMALLEST { 0.0 } else { p * power }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{Baseline, Portable};

    /// The largest error in units of the last place. The standard functions are taken as
    /// exact: they are within a unit themselves.
    fn worst(arguments: impl Iterator<Item = f64>, ours: fn(f64) -> f64, exact: fn(f64) -> f64) -> f64 {
        arguments.map(|x| ((ours(x) - exact(x)) / (exact(x) * f64::EPSILON)).abs()).fold(0.0, f64::max)
    }

    #[test]
    fn functions_are_accurate_to_rounding() {
        // From 1e-18 to 1e300 and from -1e-18 to -700, evenly in the logarithm
        let logs = || (0..2_000_000).map(|i| 10f64.powf(-18.0 + 318.0 * f64::from(i) / 2e6));
        let near_one = || (0..2_000_000).map(|i| f64::from(i) * 2e-6);
        let powers = || (0..2_000_000).map(|i| -(10f64.powf(-18.0 + 20.845 * f64::from(i) / 2e6)));
        for (name, error) in [
            ("log1p", worst(logs(), log1p::<Baseline>, f64::ln_1p)),
            ("log1p", worst(logs(), log1p::<Portable>, f64::ln_1p)),
            ("log1p near 1", worst(near_one().skip(1), log1p::<Baseline>, f64::ln_1p)),
            ("exp", worst(powers(), exp::<Baseline>, f64::exp)),
            ("exp", worst(powers(), exp::<Portable>, f64::exp)),
        ] {
            println!("{name}: {error:.2}");
            assert!(error < 2.0, "{name}: {error}");
        }
    }

    #[test]
    fn functions_at_the_ends_of_their_range() {
        assert_eq!((log1p::<Baseline>(0.0), log1p::<Portable>(0.0)), (0.0, 0.0));
        assert_eq!((exp::<Baseline>(0.0), exp::<Portable>(-0.0)), (1.0, 1.0));
        assert_eq!(
            (exp::<Baseline>(-709.0), exp::<Baseline>(-1e300), exp::<Baseline>(f64::NEG_INFINITY)),
            (0.0, 0.0, 0.0)
        );
        assert!(exp::<Baseline>(-708.0) > 0.0);
    }
}
