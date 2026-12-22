//! Vectors of doubles, and loops compiled for the instruction sets that a machine turns out
//! to have.
//!
//! A wheel is built for the oldest processor it supports. On x86-64, the inner loops are
//! therefore compiled a second time for AVX2 and FMA, and the better version is picked at run
//! time. Simple loops are left to the compiler to vectorize. It may not do so with sums, since
//! that changes their rounding; these use [`Simd`].

/// A vector of doubles, and with it an instruction set.
pub(crate) trait Simd: Copy {
    const LANES: usize;
    /// Whether the target has an instruction for `a * b + c`
    const FUSED: bool;

    fn splat(value: f64) -> Self;
    /// # Safety
    ///
    /// `from` has to be valid for reading `LANES` values.
    unsafe fn load(from: *const f64) -> Self;
    /// # Safety
    ///
    /// `to` has to be valid for writing `LANES` values.
    unsafe fn store(self, to: *mut f64);
    /// `self * b + c`
    fn mul_add(self, b: Self, c: Self) -> Self;
    fn plus(self, other: Self) -> Self;
    fn times(self, other: Self) -> Self;
    fn sum(self) -> f64;
}

/// Without instructions of its own.
#[cfg(any(test, not(target_arch = "aarch64")))]
#[derive(Clone, Copy)]
pub(crate) struct Portable([f64; 2]);

#[cfg(any(test, not(target_arch = "aarch64")))]
impl Simd for Portable {
    const LANES: usize = 2;
    const FUSED: bool = false;

    #[inline(always)]
    fn splat(value: f64) -> Self {
        Self([value; 2])
    }
    #[inline(always)]
    unsafe fn load(from: *const f64) -> Self {
        // SAFETY: the caller's
        Self(unsafe { from.cast::<[f64; 2]>().read() })
    }
    #[inline(always)]
    unsafe fn store(self, to: *mut f64) {
        // SAFETY: the caller's
        unsafe { to.cast::<[f64; 2]>().write(self.0) }
    }
    #[inline(always)]
    fn mul_add(self, b: Self, c: Self) -> Self {
        Self([self.0[0] * b.0[0] + c.0[0], self.0[1] * b.0[1] + c.0[1]])
    }
    #[inline(always)]
    fn plus(self, other: Self) -> Self {
        Self([self.0[0] + other.0[0], self.0[1] + other.0[1]])
    }
    #[inline(always)]
    fn times(self, other: Self) -> Self {
        Self([self.0[0] * other.0[0], self.0[1] * other.0[1]])
    }
    #[inline(always)]
    fn sum(self) -> f64 {
        self.0[0] + self.0[1]
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    /// NEON, which every AArch64 processor has.
    #[derive(Clone, Copy)]
    pub(crate) struct Neon(float64x2_t);

    // SAFETY of the intrinsics: the target always has them. Loads and stores are the caller's
    impl super::Simd for Neon {
        const LANES: usize = 2;
        const FUSED: bool = true;

        #[inline(always)]
        fn splat(value: f64) -> Self {
            Self(unsafe { vdupq_n_f64(value) })
        }
        #[inline(always)]
        unsafe fn load(from: *const f64) -> Self {
            Self(unsafe { vld1q_f64(from) })
        }
        #[inline(always)]
        unsafe fn store(self, to: *mut f64) {
            unsafe { vst1q_f64(to, self.0) }
        }
        #[inline(always)]
        fn mul_add(self, b: Self, c: Self) -> Self {
            Self(unsafe { vfmaq_f64(c.0, self.0, b.0) })
        }
        #[inline(always)]
        fn plus(self, other: Self) -> Self {
            Self(unsafe { vaddq_f64(self.0, other.0) })
        }
        #[inline(always)]
        fn times(self, other: Self) -> Self {
            Self(unsafe { vmulq_f64(self.0, other.0) })
        }
        #[inline(always)]
        fn sum(self) -> f64 {
            unsafe { vaddvq_f64(self.0) }
        }
    }
}
#[cfg(not(target_arch = "aarch64"))]
pub(crate) use Portable as Baseline;
#[cfg(target_arch = "aarch64")]
pub(crate) use neon::Neon as Baseline;

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    /// AVX2 and FMA. Only code that [`super::dispatch`] compiles for these may use it.
    #[derive(Clone, Copy)]
    pub(crate) struct Avx2(__m256d);

    // SAFETY of the intrinsics: `dispatch` has checked that the processor has them. Loads and
    // stores are the caller's
    impl super::Simd for Avx2 {
        const LANES: usize = 4;
        const FUSED: bool = true;

        #[inline(always)]
        fn splat(value: f64) -> Self {
            Self(unsafe { _mm256_set1_pd(value) })
        }
        #[inline(always)]
        unsafe fn load(from: *const f64) -> Self {
            Self(unsafe { _mm256_loadu_pd(from) })
        }
        #[inline(always)]
        unsafe fn store(self, to: *mut f64) {
            unsafe { _mm256_storeu_pd(to, self.0) }
        }
        #[inline(always)]
        fn mul_add(self, b: Self, c: Self) -> Self {
            Self(unsafe { _mm256_fmadd_pd(self.0, b.0, c.0) })
        }
        #[inline(always)]
        fn plus(self, other: Self) -> Self {
            Self(unsafe { _mm256_add_pd(self.0, other.0) })
        }
        #[inline(always)]
        fn times(self, other: Self) -> Self {
            Self(unsafe { _mm256_mul_pd(self.0, other.0) })
        }
        #[inline(always)]
        fn sum(self) -> f64 {
            unsafe {
                let half = _mm_add_pd(_mm256_castpd256_pd128(self.0), _mm256_extractf128_pd::<1>(self.0));
                _mm_cvtsd_f64(_mm_add_sd(half, _mm_unpackhi_pd(half, half)))
            }
        }
    }
}
#[cfg(target_arch = "x86_64")]
pub(crate) use avx2::Avx2;

/// `a * b + c`, fused where there is an instruction for it. Elsewhere `f64::mul_add` would be
/// a call per element.
#[inline(always)]
pub(crate) fn mul_add<S: Simd>(a: f64, b: f64, c: f64) -> f64 {
    if S::FUSED { a.mul_add(b, c) } else { a * b + c }
}

/// Defines `fn name(args)` that calls `body::<S, ..>(args)`, compiled for the best instruction
/// set `S` of the machine. `body` has to be `#[inline(always)]`.
macro_rules! dispatch {
    (
        $(#[$meta:meta])*
        $vis:vis fn $name:ident<$(const $param:ident: $kind:ty),*>($($arg:ident: $type:ty),* $(,)?) $(-> $ret:ty)?
        = $body:ident
    ) => {
        $(#[$meta])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name<$(const $param: $kind),*>($($arg: $type),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                fn avx2<$(const $param: $kind),*>($($arg: $type),*) $(-> $ret)? {
                    $body::<$crate::simd::Avx2, $($param),*>($($arg),*)
                }
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    // SAFETY: the features are there
                    return unsafe { avx2::<$($param),*>($($arg),*) };
                }
            }
            $body::<$crate::simd::Baseline, $($param),*>($($arg),*)
        }
    };
}
pub(crate) use dispatch;

/// The dot product of two slices of equal length.
#[inline(always)]
pub(crate) fn dot<S: Simd>(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (n, stride) = (a.len(), 4 * S::LANES);
    let (a, b) = (a.as_ptr(), b.as_ptr());
    let mut i = 0;
    // SAFETY: both slices hold `n` values
    unsafe {
        let mut sums = [S::splat(0.0); 4];
        while i + stride <= n {
            for (l, sum) in sums.iter_mut().enumerate() {
                let at = i + l * S::LANES;
                *sum = S::load(a.add(at)).mul_add(S::load(b.add(at)), *sum);
            }
            i += stride;
        }
        let mut sum = sums[0].plus(sums[1]).plus(sums[2].plus(sums[3]));
        while i + S::LANES <= n {
            sum = S::load(a.add(i)).mul_add(S::load(b.add(i)), sum);
            i += S::LANES;
        }
        let mut total = sum.sum();
        while i < n {
            total = mul_add::<S>(*a.add(i), *b.add(i), total);
            i += 1;
        }
        total
    }
}
