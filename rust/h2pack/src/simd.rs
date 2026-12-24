//! Vectors of floating-point numbers, and loops compiled for the instruction sets that a
//! machine turns out to have.
//!
//! A wheel is built for the oldest processor it supports. On x86-64, the inner loops are
//! therefore compiled again for AVX2 with FMA and for AVX-512, and the best version is picked at
//! run time. Simple loops are left to the compiler to vectorize. It may not do so with sums, since
//! that changes their rounding; these use [`Simd`].

use crate::real::Real;

/// A vector of numbers, and with it an instruction set.
pub(crate) trait Simd: Copy {
    type Real: Real;
    /// The longest vector with these instructions of at most eight numbers
    type Middle: Simd<Real = Self::Real>;
    /// The same of at most four
    type Short: Simd<Real = Self::Real>;
    const LANES: usize;
    /// Whether the target has an instruction for `a * b + c`
    const FUSED: bool;

    fn splat(value: Self::Real) -> Self;
    /// # Safety
    ///
    /// `from` has to be valid for reading `LANES` values.
    unsafe fn load(from: *const Self::Real) -> Self;
    /// # Safety
    ///
    /// `to` has to be valid for writing `LANES` values.
    unsafe fn store(self, to: *mut Self::Real);
    /// `self * b + c`
    fn mul_add(self, b: Self, c: Self) -> Self;
    /// `c - self * b`
    fn mul_sub_from(self, b: Self, c: Self) -> Self;
    fn plus(self, other: Self) -> Self;
    fn minus(self, other: Self) -> Self;
    fn times(self, other: Self) -> Self;
    fn over(self, other: Self) -> Self;
    /// `1 / self`, to rounding or almost
    #[inline(always)]
    fn reciprocal(self) -> Self {
        Self::splat(Self::Real::ONE).over(self)
    }
    fn sum(self) -> Self::Real;
}

/// The methods of [`Simd`] that call one intrinsic each.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
macro_rules! intrinsics {
    ($splat:ident $load:ident $store:ident $add:ident $sub:ident $mul:ident $div:ident) => {
        #[inline(always)]
        fn splat(value: Self::Real) -> Self {
            Self(unsafe { $splat(value) })
        }
        #[inline(always)]
        unsafe fn load(from: *const Self::Real) -> Self {
            Self(unsafe { $load(from) })
        }
        #[inline(always)]
        unsafe fn store(self, to: *mut Self::Real) {
            unsafe { $store(to, self.0) }
        }
        #[inline(always)]
        fn plus(self, other: Self) -> Self {
            Self(unsafe { $add(self.0, other.0) })
        }
        #[inline(always)]
        fn minus(self, other: Self) -> Self {
            Self(unsafe { $sub(self.0, other.0) })
        }
        #[inline(always)]
        fn times(self, other: Self) -> Self {
            Self(unsafe { $mul(self.0, other.0) })
        }
        #[inline(always)]
        fn over(self, other: Self) -> Self {
            Self(unsafe { $div(self.0, other.0) })
        }
    };
}

/// 16 bytes without instructions of their own, which the compiler turns into those of the
/// target.
#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
mod portable {
    #[derive(Clone, Copy)]
    pub(crate) struct Portable<T, const N: usize>([T; N]);

    impl<T: super::Real, const N: usize> super::Simd for Portable<T, N> {
        type Real = T;
        type Middle = Self;
        type Short = Self;
        const LANES: usize = N;
        const FUSED: bool = false;

        #[inline(always)]
        fn splat(value: T) -> Self {
            Self([value; N])
        }
        #[inline(always)]
        unsafe fn load(from: *const T) -> Self {
            // SAFETY: the caller's
            Self(unsafe { from.cast::<[T; N]>().read() })
        }
        #[inline(always)]
        unsafe fn store(self, to: *mut T) {
            // SAFETY: the caller's
            unsafe { to.cast::<[T; N]>().write(self.0) }
        }
        #[inline(always)]
        fn mul_add(self, b: Self, c: Self) -> Self {
            Self(std::array::from_fn(|i| self.0[i] * b.0[i] + c.0[i]))
        }
        #[inline(always)]
        fn mul_sub_from(self, b: Self, c: Self) -> Self {
            Self(std::array::from_fn(|i| c.0[i] - self.0[i] * b.0[i]))
        }
        #[inline(always)]
        fn plus(self, other: Self) -> Self {
            Self(std::array::from_fn(|i| self.0[i] + other.0[i]))
        }
        #[inline(always)]
        fn minus(self, other: Self) -> Self {
            Self(std::array::from_fn(|i| self.0[i] - other.0[i]))
        }
        #[inline(always)]
        fn times(self, other: Self) -> Self {
            Self(std::array::from_fn(|i| self.0[i] * other.0[i]))
        }
        #[inline(always)]
        fn over(self, other: Self) -> Self {
            Self(std::array::from_fn(|i| self.0[i] / other.0[i]))
        }
        #[inline(always)]
        fn sum(self) -> T {
            self.0.into_iter().fold(T::ZERO, |sum, v| sum + v)
        }
    }
}
#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
pub(crate) use portable::Portable;

/// NEON, which every AArch64 processor has.
#[cfg(target_arch = "aarch64")]
pub(crate) mod neon {
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub(crate) struct Neon<V>(V);

    // SAFETY of the intrinsics: the target always has them. Loads and stores are the caller's
    macro_rules! neon {
        ($real:ty, $vector:ty, $lanes:expr, $fma:ident $fms:ident $sum:ident, $($rest:ident)*) => {
            impl super::Simd for Neon<$vector> {
                type Real = $real;
                type Middle = Self;
                type Short = Self;
                const LANES: usize = $lanes;
                const FUSED: bool = true;

                intrinsics!($($rest)*);
                #[inline(always)]
                fn mul_add(self, b: Self, c: Self) -> Self {
                    Self(unsafe { $fma(c.0, self.0, b.0) })
                }
                #[inline(always)]
                fn mul_sub_from(self, b: Self, c: Self) -> Self {
                    Self(unsafe { $fms(c.0, self.0, b.0) })
                }
                #[inline(always)]
                fn sum(self) -> $real {
                    unsafe { $sum(self.0) }
                }
            }
        };
    }
    neon!(f64, float64x2_t, 2, vfmaq_f64 vfmsq_f64 vaddvq_f64,
        vdupq_n_f64 vld1q_f64 vst1q_f64 vaddq_f64 vsubq_f64 vmulq_f64 vdivq_f64);
    neon!(f32, float32x4_t, 4, vfmaq_f32 vfmsq_f32 vaddvq_f32,
        vdupq_n_f32 vld1q_f32 vst1q_f32 vaddq_f32 vsubq_f32 vmulq_f32 vdivq_f32);
}

/// SSE2, which every x86-64 processor has.
#[cfg(target_arch = "x86_64")]
pub(crate) mod sse2 {
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub(crate) struct Sse2<V>(V);

    // SAFETY of the intrinsics: the target always has them. Loads and stores are the caller's
    macro_rules! sse2 {
        ($real:ty, $vector:ty, $lanes:expr, $sum:expr, $($rest:ident)*) => {
            impl super::Simd for Sse2<$vector> {
                type Real = $real;
                type Middle = Self;
                type Short = Self;
                const LANES: usize = $lanes;
                const FUSED: bool = false;

                intrinsics!($($rest)*);
                #[inline(always)]
                fn mul_add(self, b: Self, c: Self) -> Self {
                    self.times(b).plus(c)
                }
                #[inline(always)]
                fn mul_sub_from(self, b: Self, c: Self) -> Self {
                    c.minus(self.times(b))
                }
                #[inline(always)]
                fn sum(self) -> $real {
                    #[allow(clippy::redundant_closure_call)]
                    unsafe { $sum(self.0) }
                }
            }
        };
    }
    sse2!(f64, __m128d, 2, |v| _mm_cvtsd_f64(_mm_add_sd(v, _mm_unpackhi_pd(v, v))),
        _mm_set1_pd _mm_loadu_pd _mm_storeu_pd _mm_add_pd _mm_sub_pd _mm_mul_pd _mm_div_pd);
    sse2!(f32, __m128, 4, |v| {
        let half = _mm_add_ps(v, _mm_movehl_ps(v, v));
        _mm_cvtss_f32(_mm_add_ss(half, _mm_shuffle_ps::<1>(half, half)))
    }, _mm_set1_ps _mm_loadu_ps _mm_storeu_ps _mm_add_ps _mm_sub_ps _mm_mul_ps _mm_div_ps);
}

/// AVX2 and FMA. Only code that `dispatch` compiles for these may use it.
#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2 {
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub(crate) struct Avx2<V>(V);

    // SAFETY of the intrinsics: `dispatch` has checked that the processor has them. Loads and
    // stores are the caller's
    macro_rules! avx2 {
        ($real:ty, $vector:ty, $short:ty, $lanes:expr, $fma:ident $fms:ident $sum:expr, $($rest:ident)*) => {
            impl super::Simd for Avx2<$vector> {
                type Real = $real;
                type Middle = Self;
                type Short = Avx2<$short>;
                const LANES: usize = $lanes;
                const FUSED: bool = true;

                intrinsics!($($rest)*);
                #[inline(always)]
                fn mul_add(self, b: Self, c: Self) -> Self {
                    Self(unsafe { $fma(self.0, b.0, c.0) })
                }
                #[inline(always)]
                fn mul_sub_from(self, b: Self, c: Self) -> Self {
                    Self(unsafe { $fms(self.0, b.0, c.0) })
                }
                #[inline(always)]
                fn sum(self) -> $real {
                    #[allow(clippy::redundant_closure_call)]
                    unsafe { $sum(self.0) }
                }
            }
        };
    }
    avx2!(f64, __m256d, __m256d, 4, _mm256_fmadd_pd _mm256_fnmadd_pd |v| {
        let half = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd::<1>(v));
        _mm_cvtsd_f64(_mm_add_sd(half, _mm_unpackhi_pd(half, half)))
    }, _mm256_set1_pd _mm256_loadu_pd _mm256_storeu_pd _mm256_add_pd _mm256_sub_pd _mm256_mul_pd _mm256_div_pd);
    avx2!(f32, __m256, __m128, 8, _mm256_fmadd_ps _mm256_fnmadd_ps |v| {
        let half = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let quarter = _mm_add_ps(half, _mm_movehl_ps(half, half));
        _mm_cvtss_f32(_mm_add_ss(quarter, _mm_shuffle_ps::<1>(quarter, quarter)))
    }, _mm256_set1_ps _mm256_loadu_ps _mm256_storeu_ps _mm256_add_ps _mm256_sub_ps _mm256_mul_ps _mm256_div_ps);
    avx2!(f32, __m128, __m128, 4, _mm_fmadd_ps _mm_fnmadd_ps |v| {
        let half = _mm_add_ps(v, _mm_movehl_ps(v, v));
        _mm_cvtss_f32(_mm_add_ss(half, _mm_shuffle_ps::<1>(half, half)))
    }, _mm_set1_ps _mm_loadu_ps _mm_storeu_ps _mm_add_ps _mm_sub_ps _mm_mul_ps _mm_div_ps);
}

/// AVX-512. Only code that `dispatch` compiles for it may use it.
#[cfg(target_arch = "x86_64")]
pub(crate) mod avx512 {
    use std::arch::x86_64::*;

    use super::avx2::Avx2;

    #[derive(Clone, Copy)]
    pub(crate) struct Avx512<V>(V);

    // SAFETY of the intrinsics: `dispatch` has checked that the processor has them. Loads and
    // stores are the caller's
    macro_rules! avx512 {
        ($real:ty, $vector:ty, $middle:ty, $short:ty, $lanes:expr, $fma:ident $fms:ident $sum:ident, $($rest:ident)*) => {
            impl super::Simd for Avx512<$vector> {
                type Real = $real;
                type Middle = $middle;
                type Short = Avx2<$short>;
                const LANES: usize = $lanes;
                const FUSED: bool = true;

                intrinsics!($($rest)*);
                #[inline(always)]
                fn mul_add(self, b: Self, c: Self) -> Self {
                    Self(unsafe { $fma(self.0, b.0, c.0) })
                }
                #[inline(always)]
                fn mul_sub_from(self, b: Self, c: Self) -> Self {
                    Self(unsafe { $fms(self.0, b.0, c.0) })
                }
                #[inline(always)]
                fn sum(self) -> $real {
                    unsafe { $sum(self.0) }
                }
            }
        };
    }
    avx512!(f64, __m512d, Self, __m256d, 8, _mm512_fmadd_pd _mm512_fnmadd_pd _mm512_reduce_add_pd,
        _mm512_set1_pd _mm512_loadu_pd _mm512_storeu_pd _mm512_add_pd _mm512_sub_pd _mm512_mul_pd _mm512_div_pd);
    avx512!(f32, __m512, Avx2<__m256>, __m128, 16, _mm512_fmadd_ps _mm512_fnmadd_ps _mm512_reduce_add_ps,
        _mm512_set1_ps _mm512_loadu_ps _mm512_storeu_ps _mm512_add_ps _mm512_sub_ps _mm512_mul_ps _mm512_div_ps);
}

/// Whether the processor has what code for AVX2 is compiled for.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// The same for AVX-512.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn has_avx512() -> bool {
    has_avx2()
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512bw")
}

/// `a * b + c`, fused where there is an instruction for it. Elsewhere `mul_add` of the
/// standard library would be a call per element.
#[inline(always)]
pub(crate) fn mul_add<S: Simd>(a: S::Real, b: S::Real, c: S::Real) -> S::Real {
    if S::FUSED { a.fused(b, c) } else { a * b + c }
}

/// Defines `fn name(args)` that calls `body::<S, ..>(args)`, compiled for the best instruction
/// set `S` of the machine. `body` has to be `#[inline(always)]`. The number type of `S` is `T`
/// where the function is generic in it, and is named otherwise.
macro_rules! dispatch {
    (
        $(#[$meta:meta])*
        $vis:vis fn $name:ident<T $(, const $param:ident: $kind:ty)*>
        ($($arg:ident: $type:ty),* $(,)?) $(-> $ret:ty)? = $body:ident
    ) => {
        $(#[$meta])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name<T: $crate::real::Real, $(const $param: $kind),*>($($arg: $type),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                fn avx2<T: $crate::real::Real, $(const $param: $kind),*>($($arg: $type),*) $(-> $ret)? {
                    $body::<T::Avx2, $($param),*>($($arg),*)
                }
                #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq,avx512bw")]
                #[allow(clippy::too_many_arguments)]
                fn avx512<T: $crate::real::Real, $(const $param: $kind),*>($($arg: $type),*) $(-> $ret)? {
                    $body::<T::Avx512, $($param),*>($($arg),*)
                }
                if $crate::simd::has_avx512() {
                    // SAFETY: the features are there
                    return unsafe { avx512::<T, $($param),*>($($arg),*) };
                }
                if $crate::simd::has_avx2() {
                    // SAFETY: the features are there
                    return unsafe { avx2::<T, $($param),*>($($arg),*) };
                }
            }
            $body::<T::Baseline, $($param),*>($($arg),*)
        }
    };
    (
        $(#[$meta:meta])*
        $vis:vis fn $name:ident<$real:ident: $(const $param:ident: $kind:ty),*>
        ($($arg:ident: $type:ty),* $(,)?) $(-> $ret:ty)? = $body:ident
    ) => {
        $(#[$meta])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name<$(const $param: $kind),*>($($arg: $type),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                fn avx2<$(const $param: $kind),*>($($arg: $type),*) $(-> $ret)? {
                    $body::<<$real as $crate::real::Real>::Avx2, $($param),*>($($arg),*)
                }
                #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq,avx512bw")]
                #[allow(clippy::too_many_arguments)]
                fn avx512<$(const $param: $kind),*>($($arg: $type),*) $(-> $ret)? {
                    $body::<<$real as $crate::real::Real>::Avx512, $($param),*>($($arg),*)
                }
                if $crate::simd::has_avx512() {
                    // SAFETY: the features are there
                    return unsafe { avx512::<$($param),*>($($arg),*) };
                }
                if $crate::simd::has_avx2() {
                    // SAFETY: the features are there
                    return unsafe { avx2::<$($param),*>($($arg),*) };
                }
            }
            $body::<<$real as $crate::real::Real>::Baseline, $($param),*>($($arg),*)
        }
    };
}
pub(crate) use dispatch;

/// The dot product of two slices of equal length.
#[inline(always)]
pub(crate) fn dot<S: Simd>(a: &[S::Real], b: &[S::Real]) -> S::Real {
    assert_eq!(a.len(), b.len());
    let (n, stride) = (a.len(), 4 * S::LANES);
    let (a, b) = (a.as_ptr(), b.as_ptr());
    let mut i = 0;
    // SAFETY: both slices hold `n` values
    unsafe {
        let mut sums = [S::splat(S::Real::ZERO); 4];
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

dispatch! {
    /// The same for any caller
    pub(crate) fn dot_product<f64:>(a: &[f64], b: &[f64]) -> f64 = dot
}

/// Four numbers, in one vector or two.
#[derive(Clone, Copy)]
pub(crate) struct Four<S: Simd>([S::Short; 2]);

impl<S: Simd> Four<S> {
    /// The second of two vectors, or for one the same again, which costs nothing.
    #[inline(always)]
    fn new(vector: impl Fn(usize) -> S::Short) -> Self {
        let first = vector(0);
        Self([first, if S::Short::LANES < 4 { vector(1) } else { first }])
    }
    #[inline(always)]
    pub(crate) fn splat(value: S::Real) -> Self {
        Self([S::Short::splat(value); 2])
    }
    #[inline(always)]
    pub(crate) fn load(from: &[S::Real; 4]) -> Self {
        const { assert!(S::Short::LANES == 4 || S::Short::LANES == 2) };
        // SAFETY: the vectors hold four numbers in all, or both the same four
        Self::new(|i| unsafe { S::Short::load(from.as_ptr().add(i * S::Short::LANES)) })
    }
    #[inline(always)]
    pub(crate) fn store(self, to: &mut [S::Real; 4]) {
        // SAFETY: as for `load`
        unsafe {
            self.0[0].store(to.as_mut_ptr());
            if S::Short::LANES < 4 {
                self.0[1].store(to.as_mut_ptr().add(2));
            }
        }
    }
    /// `self * b + c`
    #[inline(always)]
    pub(crate) fn mul_add(self, b: Self, c: Self) -> Self {
        Self::new(|i| self.0[i].mul_add(b.0[i], c.0[i]))
    }
    #[inline(always)]
    pub(crate) fn plus(self, other: Self) -> Self {
        Self::new(|i| self.0[i].plus(other.0[i]))
    }
}

/// The sum of a slice.
#[inline(always)]
pub(crate) fn sum<S: Simd>(values: &[S::Real]) -> S::Real {
    let mut sums = [S::splat(S::Real::ZERO); 4];
    let mut chunks = values.chunks_exact(4 * S::LANES);
    for chunk in &mut chunks {
        for (l, sum) in sums.iter_mut().enumerate() {
            // SAFETY: a chunk holds four vectors
            *sum = sum.plus(unsafe { S::load(chunk.as_ptr().add(l * S::LANES)) });
        }
    }
    let sum = sums[0].plus(sums[1]).plus(sums[2].plus(sums[3])).sum();
    chunks.remainder().iter().fold(sum, |sum, &v| sum + v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::real::Real;

    /// The results are exact, so that every vector gives the same.
    fn check<S: Simd>(name: &str) {
        println!("{name}: {} lanes", S::LANES);
        let numbers = |first: usize| -> [S::Real; 16] {
            std::array::from_fn(|i| S::Real::of(((first + i * 5) % 13) as f64 - 6.0))
        };
        let of = |values: &[S::Real; 16]| unsafe { S::load(values.as_ptr()) };
        let [x, y, z] = [numbers(1), numbers(4), numbers(9)];
        let powers = y.map(|v| S::Real::of(v.wide().exp2()));
        let is = |vector: S, expected: &dyn Fn(usize) -> S::Real| {
            let mut values = [S::Real::of(-99.0); 17];
            // Not aligned
            unsafe { vector.store(values.as_mut_ptr().add(1)) };
            for (i, v) in values.iter().enumerate() {
                let is_lane = (1..=S::LANES).contains(&i);
                assert_eq!(*v, if is_lane { expected(i - 1) } else { S::Real::of(-99.0) }, "{name}");
            }
        };
        let (a, b, c) = (of(&x), of(&y), of(&z));
        is(a, &|i| x[i]);
        is(S::splat(x[2]), &|_| x[2]);
        is(a.plus(b), &|i| x[i] + y[i]);
        is(a.minus(b), &|i| x[i] - y[i]);
        is(a.times(b), &|i| x[i] * y[i]);
        is(a.over(of(&powers)), &|i| x[i] / powers[i]);
        is(of(&powers).reciprocal(), &|i| S::Real::ONE / powers[i]);
        is(a.mul_add(b, c), &|i| x[i] * y[i] + z[i]);
        is(a.mul_sub_from(b, c), &|i| z[i] - x[i] * y[i]);
        assert_eq!(a.sum(), x[..S::LANES].iter().fold(S::Real::ZERO, |sum, &v| sum + v));
        assert!(S::Middle::LANES <= 8 && S::Short::LANES <= 4 && 16 % S::LANES == 0);
    }

    fn check_all<T: Real>() {
        check::<Portable<T, 4>>("portable");
        check::<T::Baseline>("baseline");
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2() {
                check::<T::Avx2>("AVX2");
            }
            if has_avx512() {
                check::<T::Avx512>("AVX-512");
                check::<<T::Avx512 as Simd>::Middle>("the middle vector of AVX-512");
            }
        }
        check::<<T::Baseline as Simd>::Short>("a short vector");
    }

    #[test]
    fn vectors_do_what_they_are_for() {
        check_all::<f64>();
        check_all::<f32>();
    }
}
