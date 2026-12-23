//! What a tree has to be for products over it to count every pair of points once.
use h2pack::{Aabb, Tree};

mod common;
use common::{Random, split};

/// The cube around the origin whose width is the power of two that fits all points.
fn root_box<const D: usize>(points: &[f64]) -> Aabb<D> {
    let extent = points.iter().fold(0.0f64, |extent, v| extent.max(v.abs()));
    let width = 2.0 * 2f64.powi(extent.log2().floor() as i32 + 1);
    Aabb { corner: [-0.5 * width; D], width: [width; D] }
}

/// Returns the number of levels below the root, and of far and near pairs.
fn check<const D: usize>(
    name: &str,
    points: &[f64],
    max_points: usize,
    min_width: f64,
) -> (usize, usize, usize) {
    let n = points.len() / D;
    let tree = Tree::<D>::new(split(points).map(<[f64]>::to_vec), root_box(points), max_points, min_width);

    let mut order = tree.order().to_vec();
    let original = split::<D>(points);
    for k in 0..D {
        assert!(order.iter().zip(&tree.coords[k]).all(|(&i, &v)| original[k][i as usize] == v), "{name}");
    }
    order.sort_unstable();
    assert!(order.into_iter().eq(0..n as u32), "{name}");

    let root = &tree.nodes[tree.root()];
    assert_eq!((root.points.clone(), root.parent, root.level), (0..n, None, 0), "{name}");
    for (i, node) in tree.nodes.iter().enumerate() {
        for k in 0..D {
            let (low, high) = (node.bounds.corner[k], node.bounds.corner[k] + node.bounds.width[k]);
            assert!(
                tree.coords[k][node.points.clone()].iter().all(|v| (low..=high).contains(v)),
                "{name} {i}"
            );
        }
        assert!(!node.points.is_empty() && tree.levels[node.level].contains(&i), "{name} {i}");
        // The children divide the points among them
        let mut start = node.points.start;
        for &c in &node.children {
            let child = &tree.nodes[c];
            assert_eq!((child.parent, child.level, child.points.start), (Some(i), node.level + 1, start));
            start = child.points.end;
        }
        let height = node.children.iter().map(|&c| tree.nodes[c].height + 1).max().unwrap_or(0);
        assert_eq!(node.height, height, "{name} {i}");
        if node.children.is_empty() {
            let small = node.points.len() <= max_points || node.bounds.width[0] <= 2.0 * min_width;
            assert!(small && tree.leaves.contains(&i), "{name} {i}");
        } else {
            assert_eq!(start, node.points.end, "{name} {i}");
        }
    }
    assert_eq!(tree.levels.iter().map(Vec::len).sum::<usize>(), tree.nodes.len(), "{name}");

    // Far pairs are apart by a box, up to the rounding that `SEPARATION` leaves room for
    for &[a, b] in &tree.far {
        let (a, b) = (&tree.nodes[a].bounds, &tree.nodes[b].bounds);
        let gap =
            |k: usize| (a.corner[k] - b.corner[k] - b.width[k]).max(b.corner[k] - a.corner[k] - a.width[k]);
        let gap = (0..D).map(gap).fold(f64::NEG_INFINITY, f64::max);
        assert!(gap >= 0.9999 * a.width[0].min(b.width[0]), "{name}: {gap}");
    }

    // Every pair of points is in exactly one pair of boxes, or within one leaf. Weights that
    // are random integers make a pair counted twice in place of another show
    let mut random = Random(11);
    let weights: Vec<u128> = (0..n).map(|_| (random.uniform() * 1e9) as u128).collect();
    let sums: Vec<u128> = tree.nodes.iter().map(|node| weights[node.points.clone()].iter().sum()).collect();
    let squares: u128 = weights.iter().map(|w| w * w).sum();
    let pairs: u128 = tree.far.iter().chain(&tree.near).map(|&[a, b]| 2 * sums[a] * sums[b]).sum();
    let within: u128 = tree.leaves.iter().map(|&leaf| sums[leaf] * sums[leaf]).sum();
    let total: u128 = weights.iter().sum();
    assert_eq!(pairs + within - squares, total * total - squares, "{name}");
    println!("{name}: {} nodes, {} far, {} near", tree.nodes.len(), tree.far.len(), tree.near.len());
    (tree.levels.len() - 1, tree.far.len(), tree.near.len())
}

#[test]
fn trees_count_every_pair_once() {
    let mut random = Random(42);
    for n in [101, 2_047, 5_000, 50_000] {
        let (levels, far, near) =
            check::<1>("clusters 1-D", &random.clusters(n, 1, 20, 80.0, 6.0), 100, 1e-6);
        assert!(n < 5_000 || (levels > 2 && far > n / 200 && near > n / 200));
        let (levels, far, near) =
            check::<2>("clusters 2-D", &random.clusters(n, 2, 20, 80.0, 6.0), 100, 1e-6);
        // Trees without far pairs would say little
        assert!(n < 5_000 || (levels > 2 && far > n / 200 && near > n / 200));
        let (levels, far, near) =
            check::<3>("clusters 3-D", &random.clusters(n, 3, 20, 80.0, 6.0), 100, 1e-6);
        assert!(n < 5_000 || (levels > 2 && far > n / 200 && near > n / 200));
    }
}

#[test]
fn trees_of_hard_layouts() {
    let mut random = Random(7);
    let wide = random.clusters(20_000, 2, 5, 1e6, 1.0);
    check::<2>("tight clusters far apart", &wide, 100, 1e-6);
    let narrow: Vec<f64> = wide.iter().map(|x| x * 1e-13).collect();
    check::<2>("tiny", &narrow, 100, 1e-20);
    // On the boundaries of boxes, where a point goes to the upper half
    let grid: Vec<f64> =
        (0..2 * 65 * 65).map(|i| (if i < 65 * 65 { i % 65 } else { i / 65 % 65 }) as f64 - 32.0).collect();
    check::<2>("grid", &grid, 3, 1e-6);
    // Leaves that the smallest width stops
    let mut repeated = random.clusters(3_000, 2, 3, 10.0, 1.0);
    for i in 0..500 {
        repeated[i] = 1.25;
        repeated[3_000 + i] = -2.5;
    }
    check::<2>("coincident points", &repeated, 100, 1e-6);
    let line: Vec<f64> = (0..6_000).map(|i| if i < 2_000 { i as f64 } else { 0.5 }).collect();
    check::<3>("line", &line, 100, 1e-6);
}

#[test]
fn a_single_box_is_a_leaf_without_pairs() {
    let points = Random(5).clusters(100, 2, 1, 1.0, 1.0);
    let root = root_box::<2>(&points);
    for tree in [
        Tree::new(split(&points).map(<[f64]>::to_vec), root, 100, 1e-6),
        Tree::new(split(&points).map(<[f64]>::to_vec), root, 1, root.width[0]),
    ] {
        assert_eq!((tree.nodes.len(), &tree.leaves[..], tree.root()), (1, &[0][..], 0));
        assert_eq!((tree.nodes[0].points.clone(), tree.nodes[0].parent), (0..100, None));
        assert!(tree.far.is_empty() && tree.near.is_empty() && tree.min_far_level == 0);
        assert_eq!(tree.coords.concat(), points);
    }
}

#[test]
fn trees_do_not_depend_on_the_number_of_threads() {
    let points = Random(3).clusters(100_000, 2, 10, 50.0, 8.0);
    let root = root_box::<2>(&points);
    let build = |threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| Tree::new(split::<2>(&points).map(<[f64]>::to_vec), root, 100, 1e-6))
    };
    let one = build(1);
    for threads in [2, 3, 8] {
        let many = build(threads);
        assert_eq!(one.order(), many.order());
        assert_eq!(one.coords, many.coords);
        assert_eq!((&one.far, &one.near), (&many.far, &many.near));
    }
}
