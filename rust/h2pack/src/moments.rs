//! Sums over the points of a box with products of Chebyshev polynomials for weights, and fields
//! that are such polynomials.
//!
//! The products T_k(x) = Π_d T_k_d(x_d) have a total degree below some order, and lie in the
//! order of their degrees, the last dimension's first. Each has one coefficient for every
//! column: the moments Σ T_k(x) and Σ T_k(x) x over points x, or fields Σ K and Σ K y.
//!
//! A polynomial on a box is one on each half of it. This takes moments of children to their
//! parent, and fields of a parent to its children, a dimension at a time and without an error.

use std::array;
use std::mem::MaybeUninit;

use crate::kernel::Places;
use crate::pairs::padded;
use crate::real::Real;
use crate::simd::{Four, Simd, dispatch};

/// Polynomials in a dimension at most
pub(crate) const MAX_ORDER: usize = 17;
/// The coefficients of a product. The last ones are only in use in 2-D or 3-D
pub(crate) type Columns<T> = [T; 4];

/// The coefficients of a child, if there is one, and a shift of its coordinates
pub(crate) type Child<'a, T> = Option<(&'a [Columns<T>], Columns<T>)>;
pub(crate) type ChildMut<'a, T> = Option<(&'a mut [Columns<T>], Columns<T>)>;

/// The number of products in `dimensions` dimensions with a total degree below `order`.
pub(crate) const fn products(dimensions: usize, order: usize) -> usize {
    match dimensions {
        1 => order,
        2 => order * (order + 1) / 2,
        _ => order * (order + 1) * (order + 2) / 6,
    }
}

/// The coefficients h_kj of T_k((x + 1) / 2) = Σ_j h_kj T_j(x). Those of T_k((x - 1) / 2) have
/// the opposite sign where k + j is odd.
fn halves() -> [[f64; MAX_ORDER + 1]; MAX_ORDER] {
    let mut rows = [[0.0; MAX_ORDER + 1]; MAX_ORDER];
    rows[0][0] = 1.0;
    (rows[1][0], rows[1][1]) = (0.5, 0.5);
    for k in 2..MAX_ORDER {
        // 2 u T_(k-1) - T_(k-2) with u = (x + 1) / 2, and x T_j = (T_(j+1) + T_|j-1|) / 2
        for j in 0..k {
            let v: f64 = rows[k - 1][j];
            rows[k][j] += v - rows[k - 2][j];
            rows[k][j + 1] += 0.5 * v;
            rows[k][j.abs_diff(1)] += 0.5 * v;
        }
    }
    rows
}

/// Takes moments of the children of a box to it, and fields of the box to them.
///
/// Children that are mirror images of each other share the products: for the upper half of a
/// dimension, the lower one, and coefficients m and n of theirs, the result has h_kj (m_j + n_j)
/// where k + j is even and h_kj (m_j - n_j) elsewhere. The products are a list, since loops over
/// so few of them are slow to leave.
#[derive(Clone, Debug)]
pub(crate) struct Family<T> {
    /// The number of products of polynomials of a child and of the box
    sizes: [usize; 2],
    /// For each dimension
    steps: Vec<Step<T>>,
}

/// Terms that follow each other in both places, in runs of three lengths.
#[derive(Clone, Debug)]
struct Step<T> {
    fours: Vec<Run<T, 4>>,
    twos: Vec<Run<T, 2>>,
    ones: Vec<Run<T, 1>>,
}

/// Values that are added to others, each with a factor.
#[derive(Clone, Copy, Debug)]
struct Run<T, const R: usize> {
    factors: [T; R],
    /// The first among the products of the box
    k: u16,
    /// The first among the sums, which come first, and the differences
    j: u16,
}

impl<T: Real> Family<T> {
    /// For children and a box with polynomials of these orders.
    pub(crate) fn new<const D: usize>([child, order]: [usize; 2]) -> Self {
        let halves = halves();
        let degrees = |order: usize| {
            let all = (0..order.pow(D as u32)).map(move |i| -> [usize; D] {
                array::from_fn(|d| i / order.pow((D - 1 - d) as u32) % order)
            });
            all.filter(move |k| k.iter().sum::<usize>() < order)
        };
        let place =
            |order: usize, k: [usize; D]| start::<D>(order, k[0], if D == 3 { k[1] } else { 0 }) + k[D - 1];
        let sizes = [products(D, child), products(D, order)];
        let step = |d: usize| {
            // The dimensions up to this one are still those of the child
            let (from, size) = if d == D - 1 { (child, sizes[0]) } else { (order, sizes[1]) };
            let mut terms: Vec<(f64, usize, usize)> = Vec::new();
            // Next to each other are terms of different results, which do not wait for each other
            for less in 0..order {
                for k in degrees(order).filter(|k| k[d] >= less) {
                    let mut j = k;
                    j[d] -= less;
                    if j[..=d].iter().sum::<usize>() < child {
                        let half = if less % 2 == 0 { 0 } else { size };
                        terms.push((halves[k[d]][j[d]], place(order, k), half + place(from, j)));
                    }
                }
            }
            Step::new(&terms)
        };
        Self { sizes, steps: (0..D).map(step).collect() }
    }

    /// Add the moments of children to those of the box. Bit d of the number of a child is set for
    /// the upper half of dimension d. With each child comes 0, and its center less that of the
    /// box.
    pub(crate) fn gather(
        &self,
        children: &[Child<T>],
        out: &mut [Columns<T>],
        scratch: &mut Vec<Columns<T>>,
    ) {
        let dimensions = self.steps.len();
        assert!(children.len() == 1 << dimensions && out.len() == self.sizes[1]);
        assert!(children.iter().flatten().all(|(moments, _)| moments.len() == self.sizes[0]));
        let [small, large] = self.sizes;
        // Pairs of boxes, and the results in the last dimension and in the one before
        scratch.clear();
        scratch.resize(2 * small.max(large) + 6 * large, [T::ZERO; 4]);
        let (pair, results) = scratch.split_at_mut(2 * small.max(large));
        let mut last: [Child<T>; 8] = [None; 8];
        last[..children.len()].copy_from_slice(children);
        let mut rest = results;
        for d in (0..dimensions).rev() {
            let mut next = [None; 8];
            for i in 0..1 << d {
                let sides = [last[i], last[i | 1 << d]];
                if sides.iter().all(Option::is_none) {
                    continue;
                }
                let size = if d == dimensions - 1 { small } else { large };
                pair_up::<T>(sides, &mut pair[..2 * size]);
                if d == 0 {
                    add_terms::<T>(&self.steps[0], &pair[..2 * size], out);
                } else {
                    let to = rest.split_off_mut(..large).expect("there is one for each");
                    add_terms::<T>(&self.steps[d], &pair[..2 * size], to);
                    next[i] = Some((&*to, [T::ZERO; 4]));
                }
            }
            last = next;
        }
    }

    /// Add the field of the box to those of its children, by their numbers. With each comes 0, and
    /// the center of the box less that of the child.
    pub(crate) fn spread(
        &self,
        field: &[Columns<T>],
        children: &mut [ChildMut<T>],
        scratch: &mut Vec<Columns<T>>,
    ) {
        let dimensions = self.steps.len();
        assert!(children.len() == 1 << dimensions && field.len() == self.sizes[1]);
        assert!(children.iter().flatten().all(|(field, _)| field.len() == self.sizes[0]));
        let [small, large] = self.sizes;
        let has = |d: usize, i: usize, children: &[Option<_>]| {
            children.iter().enumerate().any(|(child, v)| v.is_some() && child % (1 << d) == i)
        };
        // The fields of 1, 2 and 4 parts, and a pair
        scratch.clear();
        scratch.resize(7 * large + 2 * small.max(large), [T::ZERO; 4]);
        let (fields, pair) = scratch.split_at_mut(7 * large);
        fields[..large].copy_from_slice(field);
        for d in 0..dimensions {
            let (above, below) = fields.split_at_mut(((1 << d) - 1 + (1 << d)) * large);
            let above = &above[((1 << d) - 1) * large..];
            for (i, field) in above.chunks_exact(large).enumerate() {
                if !has(d, i, children) {
                    continue;
                }
                let size = if d == dimensions - 1 { small } else { large };
                let pair = &mut pair[..2 * size];
                pair.fill([T::ZERO; 4]);
                add_terms_back::<T>(&self.steps[d], field, pair);
                for (side, i) in [i, i | 1 << d].into_iter().enumerate() {
                    if d == dimensions - 1 {
                        if let Some((out, shift)) = &mut children[i] {
                            take_side::<T>(pair, side == 1, *shift, out);
                        }
                    } else if has(d + 1, i, children) {
                        take_side::<T>(pair, side == 1, [T::ZERO; 4], &mut below[i * large..][..large]);
                    }
                }
            }
        }
    }
}

impl<T: Real> Step<T> {
    fn new(terms: &[(f64, usize, usize)]) -> Self {
        let mut new = Self { fours: Vec::new(), twos: Vec::new(), ones: Vec::new() };
        for run in terms.chunk_by(|a, b| (a.1 + 1, a.2 + 1) == (b.1, b.2)) {
            let (fours, rest) = run.as_chunks::<4>();
            let (twos, ones) = rest.as_chunks::<2>();
            new.fours.extend(fours.iter().map(Run::new));
            new.twos.extend(twos.iter().map(Run::new));
            new.ones.extend(ones.as_chunks::<1>().0.iter().map(Run::new));
        }
        new
    }
}

impl<T: Real, const R: usize> Run<T, R> {
    fn new(terms: &[(f64, usize, usize); R]) -> Self {
        Self { factors: terms.map(|(factor, ..)| T::of(factor)), k: terms[0].1 as u16, j: terms[0].2 as u16 }
    }
}

/// The first `n` elements of a buffer, which is not cleared beyond: that would take longer than
/// most of what these are for.
#[inline(always)]
fn filled<T: Copy, const N: usize>(buffer: &mut [MaybeUninit<T>; N], n: usize, value: T) -> &mut [T] {
    let part = &mut buffer[..n];
    part.iter_mut().for_each(|v| _ = v.write(value));
    // SAFETY: these have just been written, and a `MaybeUninit` has the layout of its content
    unsafe { &mut *(part as *mut [MaybeUninit<T>] as *mut [T]) }
}

/// The start of the products whose first dimensions have the degrees `k`.
#[inline(always)]
fn start<const D: usize>(order: usize, k0: usize, k1: usize) -> usize {
    if D == 1 {
        return 0;
    }
    let skipped = products(D, order) - products(D, order - k0);
    if D == 2 { skipped } else { skipped + products(2, order - k0) - products(2, order - k0 - k1) }
}

dispatch! {
    /// The sums and the differences of the moments of the upper and the lower box, which come
    /// second and first, with coordinates shifted.
    fn pair_up<T>(sides: [Child<T>; 2], out: &mut [Columns<T>]) = pair_up_body
}
#[inline(always)]
fn pair_up_body<S: Simd>(sides: [Child<S::Real>; 2], out: &mut [Columns<S::Real>]) {
    let (sums, differences) = out.split_at_mut(out.len() / 2);
    let shifted = |v: &Columns<S::Real>, shift| Four::<S>::splat(v[0]).mul_add(shift, Four::load(v));
    let minus = Four::<S>::splat(-S::Real::ONE);
    let out = sums.iter_mut().zip(differences);
    match sides {
        [Some((lower, a)), Some((upper, b))] => {
            let [a, b] = [Four::load(&a), Four::load(&b)];
            for ((sum, difference), (lower, upper)) in out.zip(lower.iter().zip(upper)) {
                let [lower, upper] = [shifted(lower, a), shifted(upper, b)];
                lower.plus(upper).store(sum);
                lower.mul_add(minus, upper).store(difference);
            }
        }
        [Some((lower, a)), None] => {
            let a = Four::load(&a);
            for ((sum, difference), lower) in out.zip(lower) {
                let lower = shifted(lower, a);
                lower.store(sum);
                lower.mul_add(minus, Four::splat(S::Real::ZERO)).store(difference);
            }
        }
        [_, Some((upper, b))] => {
            let b = Four::load(&b);
            for ((sum, difference), upper) in out.zip(upper) {
                let upper = shifted(upper, b);
                upper.store(sum);
                upper.store(difference);
            }
        }
        [None, None] => {}
    }
}

dispatch! {
    /// Add to a field the sum of the two halves of `pair`, or their difference for the lower box.
    fn take_side<T>(pair: &[Columns<T>], upper: bool, shift: Columns<T>, out: &mut [Columns<T>])
    = take_side_body
}
#[inline(always)]
fn take_side_body<S: Simd>(
    pair: &[Columns<S::Real>],
    upper: bool,
    shift: Columns<S::Real>,
    out: &mut [Columns<S::Real>],
) {
    let (sums, differences) = pair.split_at(pair.len() / 2);
    let (sign, shift) = (if upper { S::Real::ONE } else { -S::Real::ONE }, Four::<S>::load(&shift));
    let signs = Four::<S>::splat(sign);
    for (out, (sum, difference)) in out.iter_mut().zip(sums.iter().zip(differences)) {
        let first = Four::splat(sum[0] + sign * difference[0]);
        let value = Four::load(difference).mul_add(signs, Four::load(sum));
        first.mul_add(shift, value).plus(Four::load(out)).store(out);
    }
}

dispatch! {
    fn add_terms<T>(step: &Step<T>, from: &[Columns<T>], to: &mut [Columns<T>]) = add_terms_body
}
#[inline(always)]
fn add_terms_body<S: Simd>(step: &Step<S::Real>, from: &[Columns<S::Real>], to: &mut [Columns<S::Real>]) {
    add_runs::<S, 4>(&step.fours, |run| [run.j, run.k], from, to);
    add_runs::<S, 2>(&step.twos, |run| [run.j, run.k], from, to);
    add_runs::<S, 1>(&step.ones, |run| [run.j, run.k], from, to);
}

dispatch! {
    /// The transpose of `add_terms`
    fn add_terms_back<T>(step: &Step<T>, from: &[Columns<T>], to: &mut [Columns<T>]) = add_terms_back_body
}
#[inline(always)]
fn add_terms_back_body<S: Simd>(
    step: &Step<S::Real>,
    from: &[Columns<S::Real>],
    to: &mut [Columns<S::Real>],
) {
    add_runs::<S, 4>(&step.fours, |run| [run.k, run.j], from, to);
    add_runs::<S, 2>(&step.twos, |run| [run.k, run.j], from, to);
    add_runs::<S, 1>(&step.ones, |run| [run.k, run.j], from, to);
}

/// `places` has where a run starts in `from` and in `to`.
#[inline(always)]
fn add_runs<S: Simd, const R: usize>(
    runs: &[Run<S::Real, R>],
    places: impl Fn(&Run<S::Real, R>) -> [u16; 2],
    from: &[Columns<S::Real>],
    to: &mut [Columns<S::Real>],
) {
    for run in runs {
        let [i, j] = places(run).map(usize::from);
        let (from, to) = (&from[i..][..R], &mut to[j..][..R]);
        for r in 0..R {
            let factor = Four::<S>::splat(run.factors[r]);
            Four::load(&from[r]).mul_add(factor, Four::load(&to[r])).store(&mut to[r]);
        }
    }
}

/// Points that are taken at a time
const POINTS: usize = 128;
/// Their number in the smallest vectors
const VECTORS: usize = POINTS / 2;

dispatch! {
    /// Add the moments of the points of a leaf. `points` are columns of `padded(n)` coordinates
    /// relative to the center of its box, and `scale` takes them to [-1, 1].
    pub(crate) fn add_points<T, const D: usize>(
        points: Places<T, D>, n: usize, scale: T, order: usize, out: &mut [Columns<T>],
    ) = add_points_body
}
#[inline(always)]
fn add_points_body<S: Simd, const D: usize>(
    points: Places<S::Real, D>,
    n: usize,
    scale: S::Real,
    order: usize,
    out: &mut [Columns<S::Real>],
) {
    assert!(points.iter().all(|x| x.len() == padded(n)) && out.len() == products(D, order));
    assert!((2..=MAX_ORDER).contains(&order));
    // Those with coordinates for weights follow from Σ T_k(x) with one degree more:
    // x T_k = (T_(k+1) + T_|k-1|) / 2
    let mut sums = [const { MaybeUninit::uninit() }; products(3, MAX_ORDER + 1)];
    let sums = filled(&mut sums, products(D, order + 1), S::Real::ZERO);
    add_values::<S, D>(points, n, scale, order + 1, sums);
    let half = S::Real::of(0.5 / scale.wide());
    let mut at = 0;
    for k0 in 0..if D == 1 { 1 } else { order } {
        for k1 in 0..if D == 3 { order - k0 } else { 1 } {
            let size = order - k0 - k1;
            let row = |k0: usize, k1: usize| &sums[start::<D>(order + 1, k0, k1)..][..size];
            // Along the last dimension, and along the others
            let line = &sums[start::<D>(order + 1, k0, k1)..][..size + 1];
            let first = [row(k0 + 1, k1), row(k0.abs_diff(1), k1)];
            let second = if D == 3 { [row(k0, k1 + 1), row(k0, k1.abs_diff(1))] } else { first };
            for (k, out) in out[at..][..size].iter_mut().enumerate() {
                out[0] += line[k];
                if D >= 2 {
                    out[1] += half * (first[0][k] + first[1][k]);
                }
                if D == 3 {
                    out[2] += half * (second[0][k] + second[1][k]);
                }
                out[D] += half * (line[k + 1] + line[k.abs_diff(1)]);
            }
            at += size;
        }
    }
}

/// Add Σ T_k(x) over points x for each k of a total degree below `order`.
#[inline(always)]
fn add_values<S: Simd, const D: usize>(
    points: Places<S::Real, D>,
    n: usize,
    scale: S::Real,
    order: usize,
    out: &mut [S::Real],
) {
    let zero = S::splat(S::Real::ZERO);
    // The polynomials at each vector of points, those of one dimension after the other
    let mut buffer = [const { MaybeUninit::uninit() }; VECTORS * 3 * (MAX_ORDER + 1)];
    // The products of those of the first dimensions
    let mut buffers = [const { [const { MaybeUninit::uninit() }; VECTORS] }; 2];
    let stride = D * order;
    for first in (0..n).step_by(POINTS) {
        let size = POINTS.min(n - first);
        let vectors = size.div_ceil(S::LANES);
        let values = filled(&mut buffer, vectors * stride, zero);
        let [planes, lines] = buffers.each_mut().map(|buffer| filled(buffer, vectors, zero));
        for (i, values) in values.chunks_exact_mut(stride).enumerate() {
            let at = first + i * S::LANES;
            // 0 for the points that fill up the last vector
            let is_point: [S::Real; 16] =
                array::from_fn(|l| if at + l < n { S::Real::ONE } else { S::Real::ZERO });
            // SAFETY: columns are padded to whole vectors, which have 16 lanes at most
            let mask = unsafe { S::load(is_point.as_ptr()) };
            for (d, values) in values.chunks_exact_mut(order).enumerate() {
                let x = unsafe { S::load(points[d][at..].as_ptr()) }.times(mask).times(S::splat(scale));
                let twice = x.plus(x);
                let one = if d == 0 { mask } else { S::splat(S::Real::ONE) };
                let mut last = [one, x];
                for value in values {
                    *value = last[0];
                    last = [last[1], twice.times(last[1]).minus(last[0])];
                }
            }
        }
        let mut to = 0;
        // In 1-D, the only one is T_0, which leaves out what fills up the last vector
        for k0 in 0..if D == 1 { 1 } else { order } {
            for (plane, values) in planes.iter_mut().zip(values.chunks_exact(stride)) {
                *plane = values[k0];
            }
            if D <= 2 {
                add_lines::<S>(planes, values, [stride, stride - order], &mut out[to..][..order - k0]);
                to += order - k0;
                continue;
            }
            for k1 in 0..order - k0 {
                for ((line, plane), values) in lines.iter_mut().zip(&*planes).zip(values.chunks_exact(stride))
                {
                    *line = plane.times(values[order + k1]);
                }
                add_lines::<S>(lines, values, [stride, 2 * order], &mut out[to..][..order - k0 - k1]);
                to += order - k0 - k1;
            }
        }
    }
}

/// Add Σ_i w_i T_k(x_i) for each k. The values of each vector of points are `stride` apart and
/// start at `first`. There are so many sums at a time that additions do not wait for each other.
#[inline(always)]
fn add_lines<S: Simd>(weights: &[S], values: &[S], [stride, first]: [usize; 2], out: &mut [S::Real]) {
    let (groups, out) = out.as_chunks_mut::<6>();
    let mut at = [stride, first];
    for out in groups {
        add_group::<S, 6, 2>(weights, values, at, out);
        at[1] += 6;
    }
    match out.len() {
        5 => add_group::<S, 5, 2>(weights, values, at, out),
        4 => add_group::<S, 4, 2>(weights, values, at, out),
        3 => add_group::<S, 3, 4>(weights, values, at, out),
        2 => add_group::<S, 2, 4>(weights, values, at, out),
        1 => add_group::<S, 1, 4>(weights, values, at, out),
        _ => {}
    }
}

/// The same for `K` polynomials, with `U` sums for each.
#[inline(always)]
fn add_group<S: Simd, const K: usize, const U: usize>(
    weights: &[S],
    values: &[S],
    [stride, first]: [usize; 2],
    out: &mut [S::Real],
) {
    let vectors = weights.len();
    assert!(values.len() == vectors * stride && first + K <= stride && out.len() == K);
    let mut sums = [[S::splat(S::Real::ZERO); K]; U];
    let whole = vectors - vectors % U;
    for i in (0..whole).step_by(U) {
        for (u, sums) in sums.iter_mut().enumerate() {
            // SAFETY: i + u is below the number of vectors, and the rest is checked above
            unsafe { add_vector(weights, values, i + u, [stride, first], sums) };
        }
    }
    for (i, sums) in (whole..vectors).zip(&mut sums) {
        // SAFETY: as above
        unsafe { add_vector(weights, values, i, [stride, first], sums) };
    }
    for (k, out) in out.iter_mut().enumerate() {
        *out += (1..U).fold(sums[0][k], |sum, u| sum.plus(sums[u][k])).sum();
    }
}

/// Add the terms of vector `i` of the points. Not a closure: on x86, the compiler left that as a
/// function without the instruction set of its caller.
///
/// # Safety
///
/// `weights` has to have a value `i`, and `values` the `K` from `i * stride + first` on.
#[inline(always)]
unsafe fn add_vector<S: Simd, const K: usize>(
    weights: &[S],
    values: &[S],
    i: usize,
    [stride, first]: [usize; 2],
    sums: &mut [S; K],
) {
    // SAFETY: the caller's
    let weight = unsafe { *weights.get_unchecked(i) };
    for (k, sum) in sums.iter_mut().enumerate() {
        let value = unsafe { *values.get_unchecked(i * stride + first + k) };
        *sum = weight.mul_add(value, *sum);
    }
}

dispatch! {
    /// Add the field [Σ K, Σ K y] to the sums Σ K (x - y) of the points x of a leaf, a column of
    /// `padded(n)` for each dimension.
    pub(crate) fn add_field<T, const D: usize>(
        points: Places<T, D>, n: usize, scale: T, order: usize, field: &[Columns<T>], out: &mut [T],
    ) = add_field_body
}
#[inline(always)]
fn add_field_body<S: Simd, const D: usize>(
    points: Places<S::Real, D>,
    n: usize,
    scale: S::Real,
    order: usize,
    field: &[Columns<S::Real>],
    out: &mut [S::Real],
) {
    let stride = padded(n);
    assert!(points.iter().all(|x| x.len() == stride) && out.len() == D * stride);
    assert!(field.len() == products(D, order) && (2..=MAX_ORDER).contains(&order));
    let zero = S::splat(S::Real::ZERO);
    let field = |k: usize| field[k].map(S::splat);
    for at in (0..n).step_by(2 * S::LANES) {
        // Two vectors at a time. The second one can lie after the last point, and is then the first
        let starts = [at, if at + S::LANES < n { at + S::LANES } else { at }];
        let x: [[S; D]; 2] = starts.map(|at| {
            // SAFETY: columns are padded to whole vectors
            array::from_fn(|d| unsafe { S::load(points[d][at..][..S::LANES].as_ptr()) })
        });
        let mut values = [[[zero; 2]; MAX_ORDER]; D];
        for (d, values) in values.iter_mut().enumerate() {
            let x = [0, 1].map(|v| x[v][d].times(S::splat(scale)));
            let twice = x.map(|x| x.plus(x));
            (values[0], values[1]) = ([S::splat(S::Real::ONE); 2], x);
            for k in 2..order {
                values[k] = array::from_fn(|v| twice[v].times(values[k - 1][v]).minus(values[k - 2][v]));
            }
        }
        let mut from = 0;
        let line = |from: &mut usize, count: usize, values: &[[S; 2]; MAX_ORDER]| -> [[S; 2]; 4] {
            let mut sums = field(*from).map(|v| [v; 2]);
            for (k, value) in values[..count].iter().enumerate().skip(1) {
                let coefficients = field(*from + k);
                for c in 0..D + 1 {
                    for v in 0..2 {
                        sums[c][v] = value[v].mul_add(coefficients[c], sums[c][v]);
                    }
                }
            }
            *from += count;
            sums
        };
        let mut sums = [[zero; 2]; 4];
        let add = |values: &[S; 2], from: [[S; 2]; 4], to: &mut [[S; 2]; 4]| {
            for c in 0..D + 1 {
                for v in 0..2 {
                    to[c][v] = values[v].mul_add(from[c][v], to[c][v]);
                }
            }
        };
        if D == 1 {
            sums = line(&mut from, order, &values[0]);
        }
        for k0 in 0..if D == 1 { 0 } else { order } {
            let plane = if D == 2 {
                line(&mut from, order - k0, &values[1])
            } else {
                let mut plane = [[zero; 2]; 4];
                for k1 in 0..order - k0 {
                    let line = line(&mut from, order - k0 - k1, &values[D - 1]);
                    add(&values[1][k1], line, &mut plane);
                }
                plane
            };
            add(&values[0][k0], plane, &mut sums);
        }
        for v in 0..if starts[1] > at { 2 } else { 1 } {
            for d in 0..D {
                let to = &mut out[d * stride + starts[v]..][..S::LANES];
                let value = x[v][d].times(sums[0][v]).minus(sums[d + 1][v]);
                // SAFETY: the slice has the size of a vector
                unsafe { value.plus(S::load(to.as_ptr())).store(to.as_mut_ptr()) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn place(i: usize, d: usize) -> f64 {
        (((i * 7 + d * 13 + 3) * 7919) % 1000) as f64 / 500.0 - 1.0
    }

    /// The moments of a few points by their definition
    fn expected<const D: usize>(points: &[Vec<f64>; D], scale: f64, order: usize) -> Vec<Columns<f64>> {
        let mut out = Vec::new();
        for i in 0..order.pow(D as u32) {
            let k: [usize; D] = array::from_fn(|d| i / order.pow((D - 1 - d) as u32) % order);
            if k.iter().sum::<usize>() < order {
                let mut sums = [0.0; 4];
                for i in 0..points[0].len() {
                    let value: f64 =
                        (0..D).map(|d| (k[d] as f64 * (points[d][i] * scale).acos()).cos()).product();
                    sums[0] += value;
                    (0..D).for_each(|d| sums[d + 1] += value * points[d][i]);
                }
                out.push(sums);
            }
        }
        out
    }

    fn padded_columns<const D: usize>(points: &[Vec<f64>; D]) -> [Vec<f64>; D] {
        points.each_ref().map(|x| {
            let mut x = x.clone();
            x.resize(padded(x.len()), 1e18);
            x
        })
    }

    fn near(a: &[Columns<f64>], b: &[Columns<f64>]) {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.as_flattened().iter().zip(b.as_flattened()) {
            assert!((a - b).abs() < 1e-11, "{a} {b}");
        }
    }

    fn check<const D: usize>() {
        for (n, orders) in [(1, [2, 3]), (7, [5, 5]), (150, [9, 9]), (3, [MAX_ORDER, 9]), (40, [6, 9])] {
            // A box of width 2 around 0, and some of its children
            let [order, above] = orders;
            let family = Family::<f64>::new::<D>(orders);
            let center = |child: usize| -> [f64; D] {
                array::from_fn(|d| if child >> d & 1 == 1 { 0.5 } else { -0.5 })
            };
            let has = |child: usize| n != 7 || child == 2 || child.is_multiple_of(3);
            let local: [Vec<f64>; D] = array::from_fn(|d| (0..n).map(|i| 0.5 * place(i, d)).collect());
            let columns = padded_columns(&local);
            let places = columns.each_ref().map(Vec::as_slice);
            let mut moments = vec![[0.0; 4]; products(D, order)];
            add_points::<f64, D>(places, n, 2.0, order, &mut moments);
            near(&moments, &expected(&local, 2.0, order));

            // The same points in each child, up to the parent
            let shift = |sign: f64, child: usize| -> Columns<f64> {
                array::from_fn(|c| if c == 0 || c > D { 0.0 } else { sign * center(child)[c - 1] })
            };
            let children: Vec<_> =
                (0..1 << D).map(|i| has(i).then_some((&moments[..], shift(1.0, i)))).collect();
            let mut scratch = Vec::new();
            let mut parent = vec![[0.0; 4]; products(D, above)];
            family.gather(&children, &mut parent, &mut scratch);
            if above <= order {
                let global: [Vec<f64>; D] = array::from_fn(|d| {
                    let of_child = |i: usize| local[d].iter().map(move |x| x + center(i)[d]);
                    (0..1 << D).filter(|&i| has(i)).flat_map(of_child).collect()
                });
                near(&parent, &expected(&global, 1.0, above));
            }

            // A field is the transpose of moments
            let mut parent = vec![[0.0; 4]; products(D, above)];
            let children: Vec<_> = (0..1 << D).map(|i| has(i).then_some((&moments[..], [0.0; 4]))).collect();
            family.gather(&children, &mut parent, &mut scratch);
            let field: Vec<Columns<f64>> = (0..parent.len())
                .map(|k| array::from_fn(|c| if c <= D { place(k, c) } else { 0.0 }))
                .collect();
            let spread = |shift: &dyn Fn(usize) -> Columns<f64>, scratch: &mut Vec<_>| {
                let mut inside = vec![vec![[0.0; 4]; moments.len()]; 1 << D];
                let mut children: Vec<_> = inside
                    .iter_mut()
                    .enumerate()
                    .map(|(i, out)| has(i).then_some((&mut out[..], shift(i))))
                    .collect();
                family.spread(&field, &mut children, scratch);
                inside
            };
            let dot = |a: &[Columns<f64>], b: &[Columns<f64>]| -> f64 {
                a.as_flattened().iter().zip(b.as_flattened()).map(|(a, b)| a * b).sum()
            };
            let inside = spread(&|_| [0.0; 4], &mut scratch);
            let sum: f64 = inside.iter().map(|inside| dot(inside, &moments)).sum();
            assert!((dot(&field, &parent) - sum).abs() < 1e-9);
            let shifted = spread(&|i| shift(-1.0, i), &mut scratch);
            for (child, (inside, shifted)) in inside.iter().zip(&shifted).enumerate() {
                let expected: Vec<Columns<f64>> =
                    inside.iter().map(|v| array::from_fn(|c| v[c] + shift(-1.0, child)[c] * v[0])).collect();
                near(shifted, &expected);
            }

            let inside = &inside[0];
            let mut out = vec![0.0; D * padded(n)];
            add_field::<f64, D>(places, n, 2.0, order, inside, &mut out);
            for i in 0..n {
                let point = local.each_ref().map(|x| vec![x[i]]);
                let values = expected(&point, 2.0, order);
                let at: [f64; 4] =
                    array::from_fn(|c| inside.iter().zip(&values).map(|(a, v)| a[c] * v[0]).sum());
                for d in 0..D {
                    let expected = local[d][i] * at[0] - at[d + 1];
                    assert!((out[d * padded(n) + i] - expected).abs() < 1e-11);
                }
            }
        }
    }

    #[test]
    fn moments_and_fields_are_those_of_the_definition() {
        check::<1>();
        check::<2>();
        check::<3>();
    }
}
