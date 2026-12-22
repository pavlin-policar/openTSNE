//! Proxy points: a few points outside a box that stand for everything far from it. A basis
//! that compresses the block between the points of the box and the proxy points compresses
//! the blocks with all far boxes.

use std::array;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use rayon::prelude::*;

use crate::decomposition::skeleton;
use crate::geometry::SEPARATION;
use crate::kernel::{Kernel, Points};

/// Candidate points in the box, and in each layer around it.
const INNER_CANDIDATES: usize = 2000;
const LAYER_CANDIDATES: usize = 4000;
/// Layers of candidates, each half a box wide on either side. What lies beyond them looks
/// like what lies in the last one.
const LAYERS: usize = 6;
/// Entries of the matrix that each column of its random projection combines.
const COMBINED: usize = 32;
/// How much more accurately than to the tolerance points are selected
const MARGIN: f64 = 1e-2;
/// Coarser proxy points would save next to nothing.
const LARGEST_TOLERANCE: f64 = 1e-2;

/// Points around the origin, by dimension.
pub(crate) type Cloud<const D: usize> = [Vec<f64>; D];

/// A dimension, the bits of a tolerance, and the binary logarithm of a box width.
type Key = (usize, u64, i32);
static SELECTED: Mutex<Option<HashMap<Key, Arc<Vec<f64>>>>> = Mutex::new(None);

/// The proxy points of a box of width 2^`exponent` around the origin, all first coordinates,
/// then all second ones. They are selected once per process.
///
/// They belong to the kernel at one degree of freedom and serve all others: the errors are
/// those of proxy points selected for the degrees of freedom at hand.
pub(crate) fn proxy_points<const D: usize>(exponent: i32, tolerance: f64) -> Arc<Vec<f64>> {
    let tolerance = tolerance.min(LARGEST_TOLERANCE);
    let key = (D, tolerance.to_bits(), exponent);
    let lock = || SELECTED.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(points) = lock().get_or_insert_default().get(&key) {
        return points.clone();
    }
    // Not under the lock: a thread waiting for it could be one that the selection needs. Two
    // threads that both get here select the same points
    let points = select::<D>(2f64.powi(exponent), tolerance, &mut Lcg48::new(1112));
    lock().get_or_insert_default().entry(key).or_insert(Arc::new(points.concat())).clone()
}

/// Random numbers that a selection starts from.
pub(crate) trait Draws {
    /// Uniform in [0, 1)
    fn uniform(&mut self) -> f64;
    /// A non-negative integer of at least 31 bits
    fn integer(&mut self) -> u32;
}

/// The generator of POSIX's `drand48`.
struct Lcg48(u64);

impl Lcg48 {
    fn new(seed: u32) -> Self {
        Self((u64::from(seed) << 16) + 0x330e)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(0x5deece66d).wrapping_add(0xb) & ((1 << 48) - 1);
        self.0
    }
}

impl Draws for Lcg48 {
    fn uniform(&mut self) -> f64 {
        self.next() as f64 / (1u64 << 48) as f64
    }

    fn integer(&mut self) -> u32 {
        (self.next() >> 17) as u32
    }
}

fn select<const D: usize>(width: f64, tolerance: f64, draws: &mut impl Draws) -> Cloud<D> {
    let kernel = Kernel::new(1.0);
    let tolerance = tolerance * MARGIN;
    let inner = in_ring::<D>(INNER_CANDIDATES, 0.0, width, draws);
    let layers: [Cloud<D>; LAYERS] = array::from_fn(|i| {
        // Far boxes begin at `SEPARATION` widths on either side
        let edge = |i: usize| (1.0 + (2 + i) as f64 * SEPARATION) * width;
        in_ring(LAYER_CANDIDATES, edge(i), edge(i + 1), draws)
    });

    // Points of the box that stand for all of it, seen from the candidates outside. A random
    // projection of the rows onto as many columns as there are rows keeps what matters
    let outer: Cloud<D> = array::from_fn(|k| layers.iter().flat_map(|layer| &layer[k]).copied().collect());
    let columns = INNER_CANDIDATES * COMBINED;
    let signs: Vec<f64> = (0..columns).map(|_| if draws.integer() & 1 == 1 { 1.0 } else { -1.0 }).collect();
    let mut combined = Vec::with_capacity(columns);
    let mut taken = vec![usize::MAX; outer[0].len()];
    for column in 0..INNER_CANDIDATES {
        for _ in 0..COMBINED {
            let place = loop {
                let place = draws.integer() as usize % taken.len();
                if taken[place] != column {
                    break place;
                }
            };
            taken[place] = column;
            combined.push(place);
        }
    }
    let mut projected = vec![0.0; INNER_CANDIDATES * INNER_CANDIDATES];
    projected.par_chunks_exact_mut(INNER_CANDIDATES).enumerate().for_each_init(
        || vec![0.0; outer[0].len()],
        |row, (i, projected)| {
            kernel.block(array::from_fn(|k| &inner[k][i..=i]), slices(&outer), row);
            let places = combined.as_chunks::<COMBINED>().0.iter().zip(signs.as_chunks::<COMBINED>().0);
            for (value, (places, signs)) in projected.iter_mut().zip(places) {
                *value = places.iter().zip(signs).map(|(&place, sign)| sign * row[place]).sum();
            }
        },
    );
    let inner = pick(&inner, &skeleton(&mut projected, INNER_CANDIDATES, tolerance));

    // Layer by layer, the points outside that stand for those selected so far and the layer
    let mut selected: Cloud<D> = array::from_fn(|_| Vec::new());
    for layer in &layers {
        for (selected, layer) in selected.iter_mut().zip(layer) {
            selected.extend(layer);
        }
        let columns = inner[0].len();
        let mut block = vec![0.0; selected[0].len() * columns];
        kernel.block(slices(&selected), slices(&inner), &mut block);
        selected = pick(&selected, &skeleton(&mut block, columns, tolerance));
    }
    selected
}

pub(crate) fn slices<const D: usize>(cloud: &Cloud<D>) -> Points<'_, D> {
    cloud.each_ref().map(Vec::as_slice)
}

fn pick<const D: usize>(cloud: &Cloud<D>, points: &[usize]) -> Cloud<D> {
    cloud.each_ref().map(|x| points.iter().map(|&i| x[i]).collect())
}

/// Points spread evenly over the box of width `outer` less that of width `inner`.
fn in_ring<const D: usize>(n: usize, inner: f64, outer: f64, draws: &mut impl Draws) -> Cloud<D> {
    let mut cloud = array::from_fn(|_| Vec::with_capacity(n));
    while cloud[0].len() < n {
        let point: [f64; D] = array::from_fn(|_| draws.uniform() * outer - 0.5 * outer);
        if point.iter().any(|v| v.abs() > 0.5 * inner) {
            for (x, v) in cloud.iter_mut().zip(point) {
                x.push(v);
            }
        }
    }
    cloud
}

#[cfg(test)]
mod tests {
    use super::*;
    use h2pack_reference::{Reference, Settings, generate_proxy_file};

    /// The C draws from `drand48` and, where it needs an integer, from the C library.
    struct CDraws(Lcg48);

    unsafe extern "C" {
        fn srand(seed: u32);
        fn rand() -> i32;
    }

    impl Draws for CDraws {
        fn uniform(&mut self) -> f64 {
            self.0.uniform()
        }

        fn integer(&mut self) -> u32 {
            unsafe { rand() as u32 }
        }
    }

    fn compare<const D: usize>(tolerance: f64) {
        let directory = std::env::temp_dir().join(format!("h2pack-proxy-{D}-{}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        let path = directory.join("proxy");
        // The levels of a tree of width 8 that proxy points are needed for
        generate_proxy_file(D, tolerance, 0.5..8.0, 4, &path);
        let mut draws = Lcg48::new(7);
        let points: Vec<f64> = (0..20_000 * D).map(|_| 8.0 * draws.uniform() - 4.0).collect();
        let root = [vec![-4.0; D], vec![8.0; D]].concat();
        let settings = Settings { max_points: 1500 >> D, min_width: 1e-6, dof: 1.0, tolerance, threads: 4 };
        let mut c = Reference::partition(D, &points, &root, settings);
        c.proxies(&path);
        std::fs::remove_dir_all(&directory).unwrap();
        for level in 2..=c.sizes().max_level {
            let expected = c.proxy_points(level);
            unsafe { srand(1924) };
            let ours =
                select::<D>(8.0 / 2f64.powi(level as i32), tolerance, &mut CDraws(Lcg48::new(1112))).concat();
            println!("{D}-D level {level}: {} proxy points, {} in C", ours.len() / D, expected.ncol);
            assert_eq!(ours.len(), expected.data.len());
            // The C keeps 12 decimals
            assert!(ours.iter().zip(&expected.data).all(|(a, b)| (a - b).abs() < 1e-12));
        }
    }

    // One test: the C library's generator is shared by the process
    #[test]
    fn points_are_those_of_the_c_for_the_same_draws() {
        compare::<2>(1e-3);
        compare::<3>(1e-3);
        compare::<2>(1e-5);
    }
}
