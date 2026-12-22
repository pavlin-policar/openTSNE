//! The kernel between two boxes of a level, in a basis where most of it is negligible.
//!
//! The field of a box in another one of its size is a polynomial in both places: K at the offset o
//! between the centers and the places s and t is Σ_kl A_kl T_k(t) T_l(s), with products T of
//! Chebyshev polynomials. The *modes* of a level are the combinations of these that its boxes see
//! most of each other in: the eigenvectors of Σ A Aᵀ over all offsets, the largest eigenvalue's
//! first. In modes, A has its large entries in one corner. What is left out are entries below a
//! part of the tolerance, and with them most of the matrix.
//!
//! K depends on t - s alone. Its Chebyshev series in that has few coefficients, and T_m((t - s) / 2)
//! is a sum of products T_k(t) T_l(s) whose coefficients are the same for every kernel. A mirrored
//! offset changes the signs of odd polynomials, a mode has either odd or even ones in each
//! dimension, and offsets with their dimensions exchanged exchange those of the degrees. So a few
//! offsets give all others.

use std::array;

use rayon::prelude::*;

use crate::kernel::Kernel;
use crate::level::{LARGEST_OFFSET, OFFSETS};
use crate::moments::Columns;
use crate::panels::Staircase;
use crate::real::Real;
use crate::simd::{Four, Simd, dispatch};

/// Terms of the series of the kernel in each dimension. The nearest boxes are a width apart: the
/// terms fall by a factor of 3.7 each at least.
const TERMS: usize = 16;
/// Entries that are left out are smaller than this, relative to the tolerance and to the kernel at
/// the distance of the nearest boxes. A strict tolerance takes matrices with more of them.
fn negligible(tolerance: f64) -> f64 {
    if tolerance < 1e-4 { 0.025 } else { 0.05 }
}
/// Rotations of all pairs that the eigenvalues of a matrix take at most
const SWEEPS: usize = 30;

/// A_kl of one kernel, row-major.
type Entries = Vec<f64>;

/// The offsets whose steps do not rise from one dimension to the next. All others are mirror images
/// of these.
fn first_offsets<const D: usize>() -> Vec<[i32; D]> {
    positive_offsets::<D>().into_iter().filter(|o| o.is_sorted_by(|a, b| a >= b)).collect()
}

/// The offsets between boxes that lie apart without negative steps.
fn positive_offsets<const D: usize>() -> Vec<[i32; D]> {
    let n = LARGEST_OFFSET as usize + 1;
    (0..n.pow(D as u32))
        .map(|i| array::from_fn(|d| (i / n.pow(d as u32) % n) as i32))
        .filter(|o: &[i32; D]| o.iter().any(|&v| v > 1))
        .collect()
}

/// The number of an offset below `OFFSETS`^D.
pub(crate) fn offset_index<const D: usize>(steps: [i32; D]) -> usize {
    steps.iter().fold(0, |index, v| index * OFFSETS + (v + LARGEST_OFFSET) as usize)
}

/// The dimensions of `steps` in the order that makes it one of `first_offsets`.
fn descending<const D: usize>(steps: [i32; D]) -> [usize; D] {
    let mut order: [usize; D] = array::from_fn(|d| d);
    order.sort_by_key(|&d| -steps[d]);
    order
}

/// Products of Chebyshev polynomials by their degrees in each dimension.
#[derive(Debug)]
struct Degrees<'a, const D: usize> {
    degrees: &'a [[u8; D]],
    order: usize,
    /// The number of a product, by the degrees as digits
    index: Vec<u32>,
}

impl<'a, const D: usize> Degrees<'a, D> {
    fn new(degrees: &'a [[u8; D]]) -> Self {
        let order = degrees.iter().map(|k| k[0] as usize + 1).max().unwrap_or(0);
        let mut new = Self { degrees, order, index: vec![u32::MAX; order.pow(D as u32)] };
        for (i, k) in degrees.iter().enumerate() {
            let place = new.place(k.map(usize::from));
            new.index[place] = i as u32;
        }
        new
    }

    fn place(&self, k: [usize; D]) -> usize {
        k.iter().fold(0, |place, k| place * self.order + k)
    }

    /// Where each product goes when its dimension d is taken from `order[d]`.
    fn exchanged(&self, order: [usize; D]) -> Vec<usize> {
        let place = |k: &[u8; D]| self.index[self.place(order.map(|d| k[d] as usize))] as usize;
        self.degrees.iter().map(place).collect()
    }

    /// Bit d is set where the degree in dimension d is odd.
    fn parity(k: &[u8; D]) -> usize {
        (0..D).map(|d| (k[d] as usize & 1) << d).sum()
    }
}

/// The coefficients of T_k(t) T_l(s) in T_m((t - s) / 2) that are not 0: for each k and l below
/// `order`, those of m = k + l, k + l + 2, ...
struct Differences {
    order: usize,
    values: Vec<[f64; TERMS]>,
}

impl Differences {
    fn new(order: usize) -> Self {
        // T_m(u) with u = (t - s) / 2, by T_(m+1) = 2 u T_m - T_(m-1) and t T_k = (T_(k+1) + T_|k-1|) / 2
        let n = TERMS + 1;
        let mut series = vec![vec![0.0; n * n]; TERMS];
        series[0][0] = 1.0;
        let times_difference = |from: &[f64]| {
            let mut to = vec![0.0; n * n];
            for k in 0..n - 1 {
                for l in 0..n - 1 {
                    let v = 0.25 * from[k * n + l];
                    if v != 0.0 {
                        to[(k + 1) * n + l] += v;
                        to[k.abs_diff(1) * n + l] += v;
                        to[k * n + l + 1] -= v;
                        to[k * n + l.abs_diff(1)] -= v;
                    }
                }
            }
            to
        };
        series[1] = times_difference(&series[0]);
        for m in 2..TERMS {
            let mut next = times_difference(&series[m - 1]);
            next.iter_mut().zip(&series[m - 2]).for_each(|(v, last)| *v = 2.0 * *v - last);
            series[m] = next;
        }
        let value = |k: usize, l: usize| {
            array::from_fn(|i| if k + l + 2 * i < TERMS { series[k + l + 2 * i][k * n + l] } else { 0.0 })
        };
        Self { order, values: (0..order * order).map(|i| value(i / order, i % order)).collect() }
    }

    /// Σ_m of these times `c`, whose first index is m and the rest runs over `out`.
    fn combine(&self, k: usize, l: usize, c: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        let rows = c.chunks_exact(out.len()).skip(k + l).step_by(2);
        for (row, b) in rows.zip(&self.values[k * self.order + l]) {
            out.iter_mut().zip(row).for_each(|(out, c)| *out += b * c);
        }
    }
}

/// Chebyshev nodes in [-1, 1], and the weight of the value at node j in coefficient k.
fn chebyshev_fit() -> ([f64; TERMS], [[f64; TERMS]; TERMS]) {
    let angle = |j: usize| std::f64::consts::PI * (j as f64 + 0.5) / TERMS as f64;
    let weight =
        |k: usize, j: usize| (if k == 0 { 1.0 } else { 2.0 }) / TERMS as f64 * (k as f64 * angle(j)).cos();
    (array::from_fn(|j| angle(j).cos()), array::from_fn(|k| array::from_fn(|j| weight(k, j))))
}

/// The coefficients of K and M in products of Chebyshev polynomials of (t - s) / 2 around these
/// offsets, for boxes of this width.
fn series<const D: usize>(
    kernel: Kernel,
    width: f64,
    with_dof: bool,
    offsets: &[[i32; D]],
) -> Vec<Vec<Vec<f64>>> {
    let (nodes, fit) = chebyshev_fit();
    let size = TERMS.pow(D as u32);
    let transform = |mut values: Vec<f64>| {
        for _ in 0..D {
            // The last dimension becomes the first: D times restores the order
            let mut next = Vec::with_capacity(size);
            for weights in &fit {
                let row = |row: &[f64; TERMS]| row.iter().zip(weights).map(|(v, w)| v * w).sum::<f64>();
                next.extend(values.as_chunks::<TERMS>().0.iter().map(row));
            }
            values = next;
        }
        values
    };
    let of_offset = |offset: &[i32; D]| {
        let r2 = |i: usize| -> f64 {
            let steps =
                (0..D).map(|d| f64::from(offset[d]) + nodes[i / TERMS.pow((D - 1 - d) as u32) % TERMS]);
            steps.map(|v| (v * width) * (v * width)).sum()
        };
        let mut k: Vec<f64> = (0..size).map(r2).collect();
        let mut m = vec![0.0; if with_dof { size } else { 0 }];
        kernel.values(&mut k, &mut m);
        if with_dof { vec![transform(k), transform(m)] } else { vec![transform(k)] }
    };
    offsets.par_iter().map(of_offset).collect()
}

/// A_kl from the series of a kernel.
fn entries<const D: usize>(degrees: &Degrees<D>, differences: &Differences, series: &[f64]) -> Entries {
    let (n, order) = (degrees.degrees.len(), degrees.order);
    let mut out = vec![0.0; n * n];
    // One dimension after the other. Of a total degree below `order`, the first ones leave less
    // for the others
    let mut plane = vec![0.0; TERMS.pow(D as u32 - 1)];
    let mut line = [0.0; TERMS];
    let last = |line: &[f64; TERMS], k: [usize; D], l: [usize; D], out: &mut [f64]| {
        let left = |k: [usize; D]| order - k.iter().sum::<usize>();
        let [first_k, first_l] = [k, l].map(|k| degrees.index[degrees.place(k)] as usize);
        for i in 0..left(k) {
            for j in 0..left(l) {
                let values = &differences.values[i * order + j];
                let terms = line.iter().skip(i + j).step_by(2).zip(values);
                out[(first_k + i) * n + first_l + j] = terms.map(|(c, b)| c * b).sum();
            }
        }
    };
    for k0 in 0..order {
        for l0 in 0..order {
            differences.combine(k0, l0, series, &mut plane);
            let start = |v: usize| -> [usize; D] { array::from_fn(|d| if d == 0 { v } else { 0 }) };
            if D == 2 {
                line.copy_from_slice(&plane);
                last(&line, start(k0), start(l0), &mut out);
                continue;
            }
            for k1 in 0..order - k0 {
                for l1 in 0..order - l0 {
                    differences.combine(k1, l1, &plane, &mut line);
                    let second = |mut k: [usize; D], v| {
                        k[1] = v;
                        k
                    };
                    last(&line, second(start(k0), k1), second(start(l0), l1), &mut out);
                }
            }
        }
    }
    out
}

/// The eigenvalues and eigenvectors of a symmetric matrix, by rotations. The vectors are the rows
/// of the result.
fn eigenvectors(matrix: &mut [f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut vectors = vec![0.0; n * n];
    (0..n).for_each(|i| vectors[i * n + i] = 1.0);
    let trace: f64 = (0..n).map(|i| matrix[i * n + i]).sum();
    let rotate = |rows: &mut [f64], p: usize, q: usize, c: f64, s: f64| {
        let (head, tail) = rows.split_at_mut(q * n);
        for (a, b) in head[p * n..][..n].iter_mut().zip(&mut tail[..n]) {
            (*a, *b) = (c * *a - s * *b, s * *a + c * *b);
        }
    };
    for _ in 0..SWEEPS {
        let mut largest: f64 = 0.0;
        for q in 1..n {
            for p in 0..q {
                let (a, b, off) = (matrix[p * n + p], matrix[q * n + q], matrix[p * n + q]);
                largest = largest.max(off.abs());
                if off.abs() <= 1e-18 * trace {
                    continue;
                }
                let theta = 0.5 * (b - a) / off;
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                rotate(matrix, p, q, c, s);
                for row in matrix.chunks_exact_mut(n) {
                    (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
                }
                rotate(&mut vectors, p, q, c, s);
            }
        }
        if largest <= 1e-16 * trace {
            break;
        }
    }
    ((0..n).map(|i| matrix[i * n + i]).collect(), vectors)
}

/// The modes of a level.
#[derive(Debug)]
pub(crate) struct Modes<const D: usize> {
    /// Each a combination of the products of one parity: its number, and the coefficients of all
    /// products of that parity
    modes: Vec<(usize, Vec<f64>)>,
    /// The products of each parity
    products: Vec<Vec<usize>>,
}

impl<const D: usize> Modes<D> {
    /// Those of boxes of this width, as many as it takes to leave out no more than what is
    /// negligible at the tolerance.
    pub(crate) fn new(
        kernel: Kernel,
        tolerance: f64,
        with_dof: bool,
        width: f64,
        degrees: &[[u8; D]],
    ) -> Self {
        let degrees = Degrees::new(degrees);
        let differences = Differences::new(degrees.order);
        let products: Vec<Vec<usize>> = (0..1 << D)
            .map(|parity| {
                let has = |&i: &usize| Degrees::parity(&degrees.degrees[i]) == parity;
                (0..degrees.degrees.len()).filter(has).collect()
            })
            .collect();
        let offsets = first_offsets::<D>();
        let n = degrees.degrees.len();
        let orders: Vec<Vec<usize>> = permutations::<D>().into_iter().map(|o| degrees.exchanged(o)).collect();
        // Σ A Aᵀ over the offsets, those with a mirror image each once for all. A mirror image in an
        // axis has the same product within a parity
        let series = series(kernel, width, with_dof, &offsets);
        let add = |(offset, series): (&[i32; D], &Vec<Vec<f64>>)| -> Vec<Vec<f64>> {
            let mirrored = offset.iter().map(|&v| if v == 0 || v == LARGEST_OFFSET { 1.0 } else { 2.0 });
            let mut same = orders.len();
            for (i, a) in offset.iter().enumerate() {
                // Exchanging equal steps gives the same offset
                same /= 1 + offset[..i].iter().filter(|&b| a == b).count();
            }
            let weight = mirrored.product::<f64>() * same as f64 / orders.len() as f64;
            let mut sums: Vec<Vec<f64>> = products.iter().map(|p| vec![0.0; p.len() * p.len()]).collect();
            for (series, limit) in series.iter().zip(limits(kernel, tolerance, width, *offset)) {
                let a = entries(&degrees, &differences, series);
                for (sums, products) in sums.iter_mut().zip(&products) {
                    let rows: Vec<&[f64]> = products.iter().map(|&i| &a[i * n..][..n]).collect();
                    for (i, a) in rows.iter().enumerate() {
                        for (j, b) in rows[..=i].iter().enumerate() {
                            let product = crate::simd::dot_product(a, b) * weight / (limit * limit);
                            sums[i * products.len() + j] += product;
                            if i != j {
                                sums[j * products.len() + i] += product;
                            }
                        }
                    }
                }
            }
            sums
        };
        let parts: Vec<Vec<Vec<f64>>> = offsets.par_iter().zip(&series).map(add).collect();
        let mut place = vec![(0, 0); n];
        for (parity, products) in products.iter().enumerate() {
            products.iter().enumerate().for_each(|(i, &product)| place[product] = (parity, i));
        }
        let of_parity = |parity: usize| {
            let own = &products[parity];
            let size = own.len();
            let mut sum = vec![0.0; size * size];
            for order in &orders {
                for (i, &a) in own.iter().enumerate() {
                    for (j, &b) in own.iter().enumerate() {
                        let ((other, a), (_, b)) = (place[order[a]], place[order[b]]);
                        for part in &parts {
                            sum[i * size + j] += part[other][a * products[other].len() + b];
                        }
                    }
                }
            }
            let (values, vectors) = eigenvectors(&mut sum, size);
            let modes = values.into_iter().zip(vectors.chunks_exact(size.max(1)));
            // A row of A has the length √λ over all offsets, so that none of its entries is larger
            modes
                .filter(|(value, _)| *value > 1.0)
                .map(|(value, vector)| (value, (parity, vector.to_vec())))
                .collect::<Vec<_>>()
        };
        let mut modes: Vec<_> = (0..1 << D).into_par_iter().flat_map_iter(of_parity).collect();
        modes.sort_by(|a, b| b.0.total_cmp(&a.0));
        Self { modes: modes.into_iter().map(|(_, mode)| mode).collect(), products }
    }

    pub(crate) fn len(&self) -> usize {
        self.modes.len()
    }

    /// What takes moments to modes, and modes to fields.
    pub(crate) fn combinations<T: Real>(&self) -> Combinations<T> {
        let mut groups = Vec::new();
        for (parity, products) in self.products.iter().enumerate() {
            let of_parity: Vec<usize> = (0..self.len()).filter(|&i| self.modes[i].0 == parity).collect();
            for modes in of_parity.chunks(GROUP) {
                let entries = (0..products.len())
                    .map(|i| {
                        array::from_fn(|g| T::of(modes.get(g).map_or(0.0, |&mode| self.modes[mode].1[i])))
                    })
                    .collect();
                groups.push(Group { modes: modes.to_vec(), products: products.clone(), entries });
            }
        }
        Combinations { modes: self.len(), products: self.products.iter().map(Vec::len).sum(), groups }
    }

    /// K, and M with `with_dof`, between two boxes of this width in modes, by the number of their
    /// offset. The rows are the modes of the first box.
    pub(crate) fn blocks<T: Real>(
        &self,
        kernel: Kernel,
        tolerance: f64,
        with_dof: bool,
        width: f64,
        degrees: &[[u8; D]],
    ) -> Vec<[Staircase<T>; 2]> {
        let degrees = Degrees::new(degrees);
        let (n, size) = (degrees.degrees.len(), self.len());
        let differences = Differences::new(degrees.order);
        let firsts = first_offsets::<D>();
        let series = series(kernel, width, with_dof, &firsts);
        let firsts_entries: Vec<Vec<Entries>> = series
            .par_iter()
            .map(|series| series.iter().map(|s| entries(&degrees, &differences, s)).collect())
            .collect();

        let of_offset = |offset: [i32; D]| -> Vec<(usize, [Staircase<T>; 2])> {
            let order = descending(offset);
            let first =
                firsts.iter().position(|&o| o == order.map(|d| offset[d])).expect("it is one of these");
            // The polynomial with degree k[d] in dimension d has degree k[order[d]] in dimension d
            // of the first offset
            let exchanged = degrees.exchanged(order);
            let limits = limits(kernel, tolerance, width, offset);
            let in_modes: Vec<Vec<f64>> = firsts_entries[first]
                .iter()
                .map(|a| {
                    let mut half = vec![0.0; size * n];
                    for ((parity, vector), row) in self.modes.iter().zip(half.chunks_exact_mut(n)) {
                        for (&k, v) in self.products[*parity].iter().zip(vector) {
                            let from = &a[exchanged[k] * n..][..n];
                            row.iter_mut().zip(from).for_each(|(row, a)| *row += v * a);
                        }
                    }
                    let entry = |i: usize, j: usize| -> f64 {
                        let (parity, vector) = &self.modes[j];
                        let row = &half[i * n..][..n];
                        self.products[*parity].iter().zip(vector).map(|(&l, v)| row[exchanged[l]] * v).sum()
                    };
                    // The opposite offset has the transpose. This takes it exactly: the forces
                    // between two boxes have to cancel each other. Σ K r² has them times the
                    // coordinates, which can be large
                    let is_odd = |i: usize| self.modes[i].0.count_ones() % 2 == 1;
                    let mut a: Vec<f64> = (0..size * size).map(|i| entry(i / size, i % size)).collect();
                    for i in 0..size {
                        for j in 0..i {
                            let v = a[j * size + i];
                            a[i * size + j] = if is_odd(i) != is_odd(j) { -v } else { v };
                        }
                    }
                    a
                })
                .collect();
            let mirrored = (0..1 << D).filter(|signs| (0..D).all(|d| signs >> d & 1 == 0 || offset[d] != 0));
            mirrored
                .map(|signs: usize| {
                    let steps: [i32; D] =
                        array::from_fn(|d| if signs >> d & 1 == 1 { -offset[d] } else { offset[d] });
                    let is_odd: Vec<bool> =
                        self.modes.iter().map(|(parity, _)| (parity & signs).count_ones() % 2 == 1).collect();
                    let block = |which: usize| {
                        let Some(a) = in_modes.get(which) else { return Staircase::default() };
                        Staircase::new(size, size, limits[which], |i, j| {
                            let v = a[i * size + j];
                            if is_odd[i] != is_odd[j] { -v } else { v }
                        })
                    };
                    (offset_index(steps), [block(0), block(1)])
                })
                .collect()
        };
        let built: Vec<_> = positive_offsets::<D>().into_par_iter().flat_map_iter(of_offset).collect();
        let mut blocks: Vec<[Staircase<T>; 2]> =
            (0..OFFSETS.pow(D as u32)).map(|_| Default::default()).collect();
        for (index, block) in built {
            blocks[index] = block;
        }
        blocks
    }
}

/// Modes that are summed up together
const GROUP: usize = 8;

/// The modes of a level as combinations of products of polynomials.
#[derive(Debug, Default)]
pub(crate) struct Combinations<T> {
    modes: usize,
    products: usize,
    groups: Vec<Group<T>>,
}

/// Some modes of a parity, by the products of this parity.
#[derive(Debug)]
struct Group<T> {
    modes: Vec<usize>,
    products: Vec<usize>,
    /// For each of the products
    entries: Vec<[T; GROUP]>,
}

impl<T: Real> Combinations<T> {
    /// The number of modes
    pub(crate) fn modes(&self) -> usize {
        self.modes
    }

    /// The coefficients of the modes from the moments of a box, in a column for each of `N`.
    pub(crate) fn to_modes<const N: usize>(&self, moments: &[Columns<T>], out: &mut [T]) {
        assert!(moments.len() == self.products && out.len() == N * self.modes);
        for group in &self.groups {
            let sums = sum_group(group, moments);
            for (&mode, sums) in group.modes.iter().zip(&sums) {
                (0..N).for_each(|c| out[c * self.modes + mode] = sums[c]);
            }
        }
    }

    /// Add to the field of a box what comes in modes, in a column for each of `N`.
    pub(crate) fn add_field<const N: usize>(&self, modes: &[T], field: &mut [Columns<T>]) {
        assert!(field.len() == self.products && modes.len() == N * self.modes);
        for group in &self.groups {
            let mut values = [[T::ZERO; 4]; GROUP];
            for (&mode, values) in group.modes.iter().zip(&mut values) {
                (0..N).for_each(|c| values[c] = modes[c * self.modes + mode]);
            }
            spread_group(group, &values, field);
        }
    }
}

dispatch! {
    fn sum_group<T>(group: &Group<T>, moments: &[Columns<T>]) -> [Columns<T>; GROUP] = sum_group_body
}
#[inline(always)]
#[allow(clippy::needless_range_loop)]
fn sum_group_body<S: Simd>(
    group: &Group<S::Real>,
    moments: &[Columns<S::Real>],
) -> [Columns<S::Real>; GROUP] {
    let mut sums = [Four::<S>::splat(S::Real::ZERO); GROUP];
    for (&product, entries) in group.products.iter().zip(&group.entries) {
        let moments = Four::load(&moments[product]);
        for g in 0..GROUP {
            sums[g] = moments.mul_add(Four::splat(entries[g]), sums[g]);
        }
    }
    let mut out = [[S::Real::ZERO; 4]; GROUP];
    out.iter_mut().zip(sums).for_each(|(out, sum)| sum.store(out));
    out
}

dispatch! {
    fn spread_group<T>(group: &Group<T>, modes: &[Columns<T>; GROUP], field: &mut [Columns<T>])
    = spread_group_body
}
#[inline(always)]
#[allow(clippy::needless_range_loop)]
fn spread_group_body<S: Simd>(
    group: &Group<S::Real>,
    modes: &[Columns<S::Real>; GROUP],
    field: &mut [Columns<S::Real>],
) {
    let modes = modes.each_ref().map(Four::<S>::load);
    for (&product, entries) in group.products.iter().zip(&group.entries) {
        let mut sum = Four::load(&field[product]);
        for g in 0..GROUP {
            sum = modes[g].mul_add(Four::splat(entries[g]), sum);
        }
        sum.store(&mut field[product]);
    }
}

/// The largest entries of K and of M that are left out between boxes at this offset. The sum of M
/// can come from far pairs alone, while near ones always matter to the forces.
fn limits<const D: usize>(kernel: Kernel, tolerance: f64, width: f64, offset: [i32; D]) -> [f64; 2] {
    let gap = |v: i32| f64::from((v.abs() - 1).max(0)) * width;
    let r2 = offset.iter().map(|&v| gap(v) * gap(v)).sum();
    let limit = |value: f64, part: f64| part * negligible(tolerance) * tolerance * value;
    [limit(kernel.at(width * width), 1.0), limit(kernel.term_at(r2).max(1e-200), 0.05)]
}

fn permutations<const D: usize>() -> Vec<[usize; D]> {
    (0..D.pow(D as u32))
        .map(|i| array::from_fn(|d| i / D.pow(d as u32) % D))
        .filter(|order: &[usize; D]| (0..D).all(|d| order.contains(&d)))
        .collect()
}
