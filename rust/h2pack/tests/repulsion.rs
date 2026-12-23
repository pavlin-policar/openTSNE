//! The repulsion against sums over all pairs. A tolerance bounds the error of each block of
//! the matrix; a force, which is a small difference of large sums, may be off by a few times
//! as much.
use h2pack::{Error, Kernel, Reference, Repulsion, repulsion};

mod common;
use common::{Random, relative_error};

fn points<const D: usize>(seed: u64, n: usize, extent: f64) -> Vec<[f64; D]> {
    let values = Random(seed).clusters(n, D, 6, extent, extent / 3.0);
    (0..n).map(|i| std::array::from_fn(|k| values[k * n + i])).collect()
}

/// The force, Z and the dof term, term by term.
fn exact<const D: usize>(points: &[[f64; D]], dof: f64) -> Repulsion<D> {
    let row = |a: &[f64; D]| {
        let (mut g, mut z, mut dof_term) = ([0.0; D], 0.0, 0.0);
        for b in points {
            if std::ptr::eq(a, b) {
                continue;
            }
            let x = a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / dof;
            let log = x.ln_1p();
            let q = (-dof * log).exp();
            z += q;
            // Of a small x, the difference leaves x² / 2
            let term = if x < 1e-5 { x * x * (0.5 - x * 2.0 / 3.0) } else { log - x / (1.0 + x) };
            dof_term += q * term;
            for k in 0..D {
                g[k] += q / (1.0 + x) * (a[k] - b[k]);
            }
        }
        (g, z, dof_term)
    };
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let rows: Vec<([f64; D], f64, f64)> = std::thread::scope(|scope| {
        let parts = points.chunks(points.len().div_ceil(threads));
        let parts: Vec<_> =
            parts.map(|part| scope.spawn(|| part.iter().map(row).collect::<Vec<_>>())).collect();
        parts.into_iter().flat_map(|part| part.join().unwrap()).collect()
    });
    let z: f64 = rows.iter().map(|row| row.1).sum();
    let dof_term = rows.iter().map(|row| row.2).sum::<f64>() / z;
    Repulsion { force: rows.iter().map(|row| row.0.map(|g| g / z)).collect(), z, dof_term, compressed: false }
}

fn check<const D: usize>(points: &[[f64; D]], dof: f64, tolerance: f64, limit: f64) {
    let actual = repulsion(points, Kernel::new(dof), tolerance, true).unwrap();
    let alone = repulsion(points, Kernel::new(dof), tolerance, false).unwrap();
    let expected = exact(points, dof);
    assert_eq!(alone.dof_term, 0.0);
    let errors = [
        relative_error(actual.force.as_flattened(), expected.force.as_flattened()),
        relative_error(alone.force.as_flattened(), expected.force.as_flattened()),
        (actual.z / expected.z - 1.0).abs(),
        (alone.z / expected.z - 1.0).abs(),
    ];
    // The matrix is compressed for the force. The dof term's kernel decays more slowly and is
    // accurate to a tolerance of the largest entries, not of its own sum where that is tiny
    let dof_error = (actual.dof_term - expected.dof_term).abs() / expected.dof_term.max(0.1);
    println!(
        "{D}-D n {} dof {dof} at {tolerance:e}: {}, dof term {dof_error:.1e}",
        points.len(),
        errors.map(|e| format!("{e:.1e}")).join(" ")
    );
    assert!(errors.iter().all(|&e| e < limit) && dof_error < 5.0 * limit, "{errors:?} {dof_error}");
}

#[test]
fn repulsions_are_those_of_all_pairs() {
    for dof in [1.0, 0.6, 3.0] {
        for (n, limit) in [(999, 1e-11), (4000, 1e-3)] {
            check(&points::<1>(1, n, 100.0), dof, 1e-3, limit);
            check(&points::<2>(1, n, 20.0), dof, 1e-3, limit);
            check(&points::<3>(2, n, 8.0), dof, 1e-3, limit);
        }
    }
    check(&points::<1>(1, 4000, 100.0), 1.0, 1e-6, 5e-6);
    check(&points::<2>(1, 4000, 20.0), 1.0, 1e-6, 5e-6);
    for dof in [1.0, 0.5] {
        // A normal layout, whose forces are small next to their terms
        let tight = points::<3>(3, 4000, 2.0);
        check(&tight, dof, 1e-5, 3e-5);
    }
}

/// The other tests have to cover all three ways to sum.
#[test]
fn boxes_that_lie_apart_are_compressed_where_it_is_faster() {
    fn is_compressed<const D: usize>(points: &[[f64; D]], with_dof: bool) -> bool {
        repulsion(points, Kernel::new(1.0), 1e-3, with_dof).unwrap().compressed
    }
    // All pairs
    assert!(!is_compressed(&points::<2>(1, 999, 20.0), false));
    // Pairs of points in the boxes of a tree: with the dof term, for smaller layouts in 3-D
    assert!(!is_compressed(&points::<3>(2, 4000, 8.0), true));
    assert!(!is_compressed(&[[2.5, -1.0]; 2500], true));
    // Bases
    assert!(is_compressed(&points::<1>(1, 4000, 100.0), true));
    assert!(is_compressed(&points::<2>(1, 4000, 20.0), true));
    assert!(is_compressed(&points::<3>(2, 4000, 8.0), false));
    assert!(is_compressed(&points::<3>(2, 16_000, 12.0), true));
}

/// With the dof term, smaller layouts in 3-D are summed point by point.
#[test]
fn dof_terms_of_large_layouts() {
    check(&points::<3>(2, 12_000, 12.0), 0.55, 1e-3, 1e-3);
}

/// Points in a few places far apart. In 3-D with the dof term, their small boxes meet in sums over
/// pairs of points, where K is 1 only within a box and between boxes next to each other.
#[test]
fn tight_groups_far_apart() {
    fn groups<const D: usize>(n: usize, distance: f64, spread: f64) -> Vec<[f64; D]> {
        let mut layout = points::<D>(15, n, spread);
        layout[n / 2..].iter_mut().for_each(|p| p[0] += distance);
        layout
    }
    for (n, spreads) in [(999, &[1e-7][..]), (1000, &[0.0, 1e-7, 1e-4]), (4000, &[1e-7])] {
        for &spread in spreads {
            for (distance, dof) in [(10.0, 1.0), (10.0, 0.6), (3.0, 5.0), (1e-2, 1.0)] {
                // A box is accurate relative to the largest K next to it, and here all of the force
                // comes from one box farther away, where K has fallen
                let limit = match n {
                    999 => 1e-10,
                    _ if dof > 1.0 => 5e-2,
                    _ => 1e-2,
                };
                check(&groups::<1>(n, distance, spread), dof, 1e-3, limit);
                check(&groups::<2>(n, distance, spread), dof, 1e-3, limit);
                check(&groups::<3>(n, distance, spread), dof, 1e-3, limit);
            }
        }
    }
    check(&groups::<3>(1000, 10.0, 1e-7), 1.0, 1e-6, 1e-5);
}

/// At high dof, x = r² / dof is so small that 1 + x has few of its digits, and K is a high power of
/// that.
#[test]
fn kernels_that_are_almost_normal() {
    for dof in [1e4, 1e6, 1e8, 1e12] {
        for n in [999, 1200] {
            let limit = if n < 1000 { 1e-10 } else { 1e-3 };
            check(&points::<1>(16, n, 2.0), dof, 1e-3, limit);
            check(&points::<2>(16, n, 2.0), dof, 1e-3, limit);
            check(&points::<3>(16, n, 2.0), dof, 1e-3, limit);
        }
    }
}

/// Bases are made for some degrees of freedom and serve those between them.
#[test]
fn kernels_with_the_bases_of_others() {
    for steps in [-24.5f64, -0.5, 0.49, 20.5] {
        let dof = (steps / 16.0).exp2();
        check(&points::<1>(1, 4000, 100.0), dof, 1e-3, 1e-3);
        check(&points::<2>(1, 4000, 20.0), dof, 1e-3, 1e-3);
        check(&points::<3>(2, 4000, 8.0), dof, 1e-3, 1e-3);
    }
    check(&points::<3>(3, 4000, 2.0), (0.49f64 / 16.0).exp2(), 1e-5, 1e-5);
}

#[test]
fn layouts_of_any_extent() {
    for extent in [1e-9, 1e-3, 1e3, 1e6, 1e12] {
        check(&points::<1>(4, 2500, extent), 1.0, 1e-3, 5e-3);
        check(&points::<2>(4, 2500, extent), 1.0, 1e-3, 5e-3);
    }
    // With few degrees of freedom, the kernel falls slowly: what fills up vectors must be far away
    for extent in [1e14, 1e19, 1e30] {
        check(&points::<1>(4, 2500, extent), 0.1, 1e-3, 1e-3);
        check(&points::<2>(4, 2500, extent), 0.1, 1e-3, 1e-3);
        check(&points::<3>(4, 2500, extent), 0.1, 1e-3, 1e-3);
        check(&points::<2>(4, 2500, extent), 0.1, 1e-10, 1e-9);
    }
    // Narrower than any box needs to be, and without any extent
    check(&points::<2>(4, 2500, 1e-13), 1.0, 1e-3, 5e-3);
    let one_place = repulsion(&[[2.5, -1.0]; 2500], Kernel::new(1.0), 1e-3, true).unwrap();
    assert!((one_place.z / (2500.0 * 2499.0) - 1.0).abs() < 1e-12, "{}", one_place.z);
    assert!(
        one_place.dof_term.abs() < 1e-12 && one_place.force.as_flattened().iter().all(|g| g.abs() < 1e-12)
    );
    // Far from the origin
    let shifted: Vec<[f64; 2]> = points::<2>(4, 2500, 20.0).iter().map(|p| p.map(|v| v + 1e6)).collect();
    check(&shifted, 1.0, 1e-3, 5e-3);
}

/// Any number of points in one place, or almost, cost no more than others and no accuracy.
#[test]
fn points_in_one_place() {
    for spread in [0.0, 1e-12, 1e-7, 1e-4] {
        for dof in [1.0, 0.6] {
            let mut layout = points::<2>(5, 4300, 20.0);
            let offsets = points::<2>(6, 3000, spread);
            for (p, offset) in layout.iter_mut().zip(&offsets) {
                *p = [1.0 + offset[0], 2.0 + offset[1]];
            }
            check(&layout, dof, 1e-3, 5e-3);
        }
    }
    let mut layout = points::<1>(5, 4300, 100.0);
    layout[..3000].fill([1.0]);
    check(&layout, 1.0, 1e-3, 5e-3);
    let mut layout = points::<3>(5, 4300, 8.0);
    layout[..3000].fill([1.0, 2.0, -1.0]);
    check(&layout, 1.0, 1e-3, 5e-3);
}

/// The forces within a tight group are small differences of large sums. They have to be
/// accurate on their own, not only next to those of the rest of the layout.
#[test]
fn forces_within_tight_groups() {
    for (tolerance, dof) in [(1e-3, 1.0), (1e-3, 0.6), (1e-5, 1.0)] {
        for distance in [1e3, 1e6, 1e9] {
            let mut layout = points::<2>(6, 3000, 1.0);
            layout[..1500].iter_mut().for_each(|p| *p = p.map(|v| 0.01 * v + distance));
            let actual = repulsion(&layout, Kernel::new(dof), tolerance, true).unwrap();
            let expected = exact(&layout, dof);
            // Forces within a group that do not cancel each other would add to Z with the distance
            // for a factor
            assert!((actual.z / expected.z - 1.0).abs() < tolerance, "{distance:e} {dof}: {}", actual.z);
            for group in [0..1500, 1500..3000] {
                let error = relative_error(
                    actual.force[group.clone()].as_flattened(),
                    expected.force[group.clone()].as_flattened(),
                );
                println!("{distance:e} dof {dof} {group:?} at {tolerance:e}: {error:.1e}");
                assert!(error < 10.0 * tolerance, "{distance:e} {dof} {group:?}: {error:e}");
            }
        }
    }
}

/// Few points far from each other share a leaf that is a large box. Single precision has no digits
/// for the distance of two that lie close together in it, and their repulsion may be most of all.
#[test]
fn close_points_in_large_boxes() {
    fn sparse<const D: usize>(n: usize, extent: f64, close: usize, distance: f64) -> Vec<[f64; D]> {
        let mut layout = points::<D>(17, n, extent);
        for i in 0..close {
            layout[i] = layout[n - 1 - i % 2];
            layout[i][i % D] += distance * (1 + i / 2) as f64;
        }
        layout
    }
    for extent in [1e4, 1e6] {
        // A pair, and two small groups
        for close in [1, 40] {
            for (distance, dof) in [(1e-3, 1.0), (1e-2, 0.6), (0.3, 1.0), (0.1, 5.0)] {
                for tolerance in [1e-3, 1e-5] {
                    check(&sparse::<1>(1500, extent, close, distance), dof, tolerance, 5.0 * tolerance);
                    check(&sparse::<2>(1500, extent, close, distance), dof, tolerance, 5.0 * tolerance);
                }
            }
        }
        // In 3-D, the bases of so many levels take seconds at strict tolerances
        check(&sparse::<3>(1500, extent, 1, 1e-3), 1.0, 1e-3, 5e-3);
    }
}

/// Next to the widest layouts, double precision has no digits for close points either.
#[test]
fn close_points_in_the_widest_layouts() {
    fn group<const D: usize>(extent: f64, close: usize, spread: f64) -> Vec<[f64; D]> {
        let mut layout = points::<D>(17, 1500, extent);
        layout[..close].copy_from_slice(&points::<D>(18, close, spread));
        layout
    }
    // More points than a leaf has, so that some boxes are so small that K is 1 in them, and fewer
    for (extent, close, spread) in [(1e9, 400, 1e-7), (1e9, 400, 1e-5), (1e12, 20, 1e-3)] {
        check(&group::<1>(extent, close, spread), 1.0, 1e-3, 5e-3);
        check(&group::<2>(extent, close, spread), 1.0, 1e-3, 5e-3);
    }
}

/// The dof term's kernel is tiny next to the diagonal on small layouts and at high dof.
#[test]
fn dof_terms_are_accurate_relative_to_themselves() {
    fn check<const D: usize>(extent: f64, dof: f64, tolerance: f64) {
        let layout = points::<D>(11, 2000, extent);
        let actual = repulsion(&layout, Kernel::new(dof), tolerance, true).unwrap().dof_term;
        let expected = exact(&layout, dof).dof_term;
        let error = (actual / expected - 1.0).abs();
        println!("{D}-D extent {extent} dof {dof} at {tolerance:e}: {error:.1e}");
        assert!(error < 5.0 * tolerance, "{D}-D {extent} {dof}: {error:e}");
    }
    for extent in [0.01, 1.0, 20.0] {
        for dof in [0.5, 1.0, 5.0] {
            check::<1>(extent, dof, 1e-3);
            check::<2>(extent, dof, 1e-3);
            check::<3>(extent, dof, 1e-3);
        }
        check::<2>(extent, 1.0, 1e-5);
    }
}

/// The kernel falls too fast across the larger boxes for bases that all boxes of a level share.
#[test]
fn kernels_that_fall_fast() {
    // The last is 0 a box width away from the larger boxes
    for dof in [20.0, 200.0, 1e3] {
        check(&points::<1>(12, 3000, 1e3), dof, 1e-3, 5e-3);
        check(&points::<2>(12, 3000, 60.0), dof, 1e-3, 5e-3);
        check(&points::<3>(12, 3000, 20.0), dof, 1e-3, 5e-3);
    }
}

/// At high dof, forces between the larger boxes are left out where they are nothing next to the
/// rest. In layouts this sparse, or where forces between neighbors cancel, there is less of a rest.
#[test]
fn forces_across_a_distance_count() {
    fn lattice<const D: usize>(side: usize, distance: f64) -> Vec<[f64; D]> {
        let place = |i: usize, k: usize| distance * (i / side.pow(k as u32) % side) as f64;
        (0..side.pow(D as u32)).map(|i| std::array::from_fn(|k| place(i, k))).collect()
    }
    // Next to K of a point and itself, that of neighbors is below single precision
    check(&lattice::<1>(2000, 1e3), 1.0, 1e-3, 1e-3);
    check(&lattice::<2>(45, 1e3), 1.0, 1e-3, 1e-3);
    check(&lattice::<3>(13, 10.0), 5.0, 1e-3, 1e-3);
    for dof in [12.0, 200.0] {
        check(&points::<1>(14, 2000, 1e5), dof, 1e-3, 1e-4);
        check(&points::<2>(14, 2000, 3e3), dof, 1e-3, 1e-4);
        check(&points::<3>(14, 2000, 200.0), dof, 1e-3, 1e-4);
        for distance in [1.0, 4.5, 10.0] {
            check(&lattice::<1>(2000, distance), dof, 1e-3, 1e-3);
            check(&lattice::<2>(45, distance), dof, 1e-3, 1e-3);
            check(&lattice::<3>(13, distance), dof, 1e-3, 1e-3);
        }
    }
    // Dense enough for them to matter
    check(&points::<3>(2, 2000, 14.0), 3.0, 1e-3, 1e-3);
}

/// Threads that wait for the bases of a new kernel must not hold up those that make them.
#[test]
fn new_kernels_on_many_threads() {
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(16).build().unwrap();
        let layout = points::<3>(13, 5000, 8.0);
        pool.install(|| {
            for i in 0..12 {
                repulsion(&layout, Kernel::new(1.0 + 0.01 * i as f64), 1e-3, i % 2 == 0).unwrap();
            }
        });
        done.send(()).unwrap();
    });
    finished.recv_timeout(std::time::Duration::from_secs(120)).expect("no deadlock");
}

#[test]
fn layouts_without_a_repulsion() {
    let run = |points: &[[f64; 2]]| repulsion(points, Kernel::new(1.0), 1e-3, false).unwrap_err();
    assert_eq!(run(&[[0.0; 2], [1e200; 2]]), Error::Normalization);
    let mut wide = points::<2>(6, 2100, 1.0);
    (wide[0], wide[1]) = ([1.7e308; 2], [-1.7e308; 2]);
    assert_eq!(run(&wide), Error::Extent);
    assert_eq!(run(&[[1.7e308; 2]; 2100]), Error::Extent);
    // Wide enough for the squares of the kernel to become 0
    assert_eq!(run(&points::<2>(6, 2100, 1e60)), Error::Extent);
}

#[test]
fn results_do_not_depend_on_the_number_of_threads() {
    let layout = points::<2>(7, 30_000, 60.0);
    let queries = points::<2>(8, 100, 60.0);
    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let kernel = Kernel::new(0.8);
            let reference = Reference::new(&layout, kernel, 1e-3).unwrap();
            (repulsion(&layout, kernel, 1e-3, true).unwrap(), reference.sums(&queries))
        })
    };
    let one = run(1);
    for threads in [2, 3, 8] {
        assert!(run(threads) == one, "{threads}");
    }
}

fn check_reference<const D: usize>(n: usize, dof: f64, tolerance: f64, limit: f64) {
    let mut layout = points::<D>(9, n, 20.0);
    layout[1] = layout[0];
    let mut queries = points::<D>(10, 40, 20.0);
    // On a point of the reference, and outside its box
    queries[0] = layout[0];
    queries[1] = queries[1].map(|v| 100.0 + v);
    let kernel = Kernel::new(dof);
    let reference = Reference::new(&layout, kernel, tolerance).unwrap();
    let (mut worst_z, mut forces, mut expected) = (0.0f64, Vec::new(), Vec::new());
    for (x, (z, g)) in queries.iter().zip(reference.sums(&queries)) {
        let (mut exact_z, mut exact_g) = (0.0, [0.0; D]);
        for y in &layout {
            let r2 = x.iter().zip(y).map(|(x, y)| (x - y) * (x - y)).sum::<f64>() / dof;
            let q = (1.0 + r2).powf(-dof);
            exact_z += q;
            for k in 0..D {
                exact_g[k] += q / (1.0 + r2) * (x[k] - y[k]);
            }
        }
        worst_z = worst_z.max((z / exact_z - 1.0).abs());
        forces.extend(g);
        expected.extend(exact_g.map(|g| g / exact_z));
    }
    let error = relative_error(&forces, &expected);
    println!("{D}-D n {n} dof {dof} at {tolerance:e}: force {error:.1e}, Z {worst_z:.1e}");
    assert!(error < limit && worst_z < limit);

    assert!(reference.matches(&layout, kernel, tolerance));
    assert!(!reference.matches(&layout, Kernel::new(dof + 0.1), tolerance));
    assert!(!reference.matches(&layout, kernel, 0.5 * tolerance));
    assert!(!reference.matches(&layout[1..], kernel, tolerance));
    layout[7][D - 1] += 1e-9;
    assert!(!reference.matches(&layout, kernel, tolerance));
}

#[test]
fn a_reference_repels_other_points() {
    for dof in [1.0, 0.6, 1.5] {
        check_reference::<1>(120, dof, 1e-3, 1e-11);
        check_reference::<1>(6000, dof, 1e-3, 1e-2);
        check_reference::<2>(120, dof, 1e-3, 1e-11);
        check_reference::<2>(6000, dof, 1e-3, 1e-2);
        check_reference::<3>(6000, dof, 1e-3, 1e-2);
    }
    check_reference::<1>(6000, 1.0, 1e-5, 1e-4);
    check_reference::<2>(6000, 1.0, 1e-5, 1e-4);
}

/// Between two groups, a kernel that falls fast has fallen by many orders of magnitude from both. What
/// is left still has a direction, and the errors of boxes that are accurate next to them do not.
#[test]
fn a_reference_repels_points_far_from_everything() {
    fn check<const D: usize>(dof: f64) {
        let mut layout = points::<D>(11, 3000, 1.0);
        layout[1500..].iter_mut().for_each(|p| *p = p.map(|v| v + 30.0));
        let queries: Vec<[f64; D]> = (0..60).map(|i| [i as f64 * 0.5; D]).collect();
        let sums = Reference::new(&layout, Kernel::new(dof), 1e-3).unwrap().sums(&queries);
        for (x, (z, g)) in queries.iter().zip(sums) {
            let (mut exact_z, mut exact_g) = (0.0, [0.0; D]);
            for y in &layout {
                let r2 = x.iter().zip(y).map(|(x, y)| (x - y) * (x - y)).sum::<f64>() / dof;
                let q = (-dof * r2.ln_1p()).exp();
                exact_z += q;
                (0..D).for_each(|k| exact_g[k] += q / (1.0 + r2) * (x[k] - y[k]));
            }
            let exact_g = exact_g.map(|g| g / exact_z);
            let size = exact_g.iter().map(|v| v * v).sum::<f64>().sqrt();
            let error = g.iter().zip(exact_g).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt();
            assert!((z / exact_z - 1.0).abs() < 1e-2, "{D}-D {dof} {x:?}: {z:e} {exact_z:e}");
            // Where the forces of all points cancel, they have no size to compare with
            assert!(error < 2e-2 * size.max(0.1), "{D}-D {dof} {x:?}: {error:e} {size:e} {z:e}");
        }
    }
    for dof in [1.0, 3.0, 10.0, 100.0] {
        check::<1>(dof);
        check::<2>(dof);
        check::<3>(dof);
    }
}
