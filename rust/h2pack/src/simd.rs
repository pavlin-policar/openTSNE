//! Compiling the inner loops for the instruction sets that a machine turns out to have.
//!
//! The loops are plain Rust that the compiler vectorizes. A wheel is built for the oldest
//! processor it supports, so each loop is compiled a second time for AVX2 and FMA, and the
//! better one is picked at run time.

/// `a * b + c`, fused where the target has the instruction. Elsewhere `mul_add` would be a
/// call per element.
#[inline(always)]
pub(crate) fn mul_add<const FUSED: bool>(a: f64, b: f64, c: f64) -> f64 {
    if FUSED { a.mul_add(b, c) } else { a * b + c }
}

/// Defines `fn name(args)` that calls `body::<FUSED, ..>(args)`, compiled for the best
/// instruction set of the machine. `body` has to be `#[inline(always)]`.
macro_rules! dispatch {
    (
        $(#[$meta:meta])*
        $vis:vis fn $name:ident<$(const $param:ident: $kind:ty),*>($($arg:ident: $type:ty),* $(,)?) $(-> $ret:ty)?
        = $body:ident
    ) => {
        $(#[$meta])*
        #[allow(clippy::too_many_arguments)]
        #[inline]
        $vis fn $name<$(const $param: $kind),*>($($arg: $type),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                fn avx2<$(const $param: $kind),*>($($arg: $type),*) $(-> $ret)? {
                    $body::<true, $($param),*>($($arg),*)
                }
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    // SAFETY: the features are there
                    return unsafe { avx2::<$($param),*>($($arg),*) };
                }
            }
            $body::<{ cfg!(any(target_arch = "aarch64", target_feature = "fma")) }, $($param),*>($($arg),*)
        }
    };
}
pub(crate) use dispatch;

/// A dot product in eight running sums, which the compiler may not introduce by itself:
/// they change the rounding.
#[inline(always)]
pub(crate) fn dot<const FUSED: bool>(a: &[f64], b: &[f64]) -> f64 {
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut sums = [0.0; 8];
    for (a, b) in a.iter().zip(b) {
        for l in 0..8 {
            sums[l] = mul_add::<FUSED>(a[l], b[l], sums[l]);
        }
    }
    let mut rest = 0.0;
    for (a, b) in a_rest.iter().zip(b_rest) {
        rest = mul_add::<FUSED>(*a, *b, rest);
    }
    let [s0, s1, s2, s3, s4, s5, s6, s7] = sums;
    ((s0 + s4) + (s1 + s5)) + ((s2 + s6) + (s3 + s7)) + rest
}
