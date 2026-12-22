//! The tree against the C, exactly: both compute it by the same floating-point operations.
use h2pack::{Aabb, MIN_LEAF_WIDTH, Tree, root_box};
use h2pack_reference::{Ints, Reference, Settings, root_box as c_root_box};

const TREE: Settings = Settings { max_points: 100, min_width: 1e-6, dof: 1.0, tolerance: 1e-3, threads: 4 };

/// Uniform numbers in [0, 1) from a linear congruential generator.
struct Random(u64);

impl Random {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Dimension-major points around `clusters` centers in [-extent, extent]^dim.
    fn clusters(&mut self, n: usize, dim: usize, clusters: usize, extent: f64, spread: f64) -> Vec<f64> {
        let centers: Vec<f64> = (0..clusters * dim).map(|_| extent * (2.0 * self.uniform() - 1.0)).collect();
        let mut points = vec![0.0; n * dim];
        for i in 0..n {
            let c = (self.uniform() * clusters as f64) as usize;
            for j in 0..dim {
                let offset: f64 = (0..4).map(|_| self.uniform() - 0.5).sum();
                points[j * n + i] = centers[c * dim + j] + spread * offset;
            }
        }
        points
    }
}

fn split<const D: usize>(points: &[f64]) -> [&[f64]; D] {
    let n = points.len() / D;
    std::array::from_fn(|j| &points[j * n..][..n])
}

fn bounds<const D: usize>(values: &[f64]) -> Aabb<D> {
    Aabb { corner: values[..D].try_into().unwrap(), width: values[D..].try_into().unwrap() }
}

fn pairs(values: &[i32]) -> Vec<[usize; 2]> {
    values.as_chunks().0.iter().map(|&[a, b]| [a as usize, b as usize]).collect()
}

/// Returns the number of levels below the root, and of far and near pairs.
fn compare<const D: usize>(name: &str, points: &[f64], settings: Settings) -> (usize, usize, usize) {
    let root = c_root_box(D, points, None);
    let c = Reference::partition(D, points, &root, settings);
    let tree = Tree::<D>::new(split(points), bounds(&root), settings.max_points, settings.min_width);

    let sizes = c.sizes();
    assert_eq!(tree.nodes.len(), sizes.n_node, "{name}");
    assert_eq!(tree.leaves.len(), sizes.n_leaf, "{name}");
    assert_eq!(tree.levels.len() - 1, sizes.max_level, "{name}");
    assert_eq!(tree.min_far_level, sizes.min_far_level, "{name}");
    assert_eq!(tree.coords.concat(), c.coords(), "{name}");
    assert!(tree.order.iter().map(|&i| i as i32).eq(c.ints(Ints::CoordIdx).iter().copied()), "{name}");
    assert_eq!(tree.far, pairs(c.ints(Ints::FarPairs)), "{name}");
    assert_eq!(tree.near, pairs(c.ints(Ints::NearPairs)), "{name}");

    let [parent, children, n_child, clusters, levels, heights] =
        [Ints::Parent, Ints::Children, Ints::NChild, Ints::PtCluster, Ints::NodeLevel, Ints::NodeHeight]
            .map(|which| c.ints(which));
    for (i, node) in tree.nodes.iter().enumerate() {
        assert_eq!(node.bounds, bounds(&c.boxes()[2 * D * i..][..2 * D]), "{name} {i}");
        assert_eq!(node.parent.map_or(-1, |p| p as i32), parent[i], "{name} {i}");
        assert_eq!(node.level as i32, levels[i], "{name} {i}");
        assert_eq!(node.height as i32, heights[i], "{name} {i}");
        assert_eq!(node.children.len() as i32, n_child[i], "{name} {i}");
        let expected = &children[i << D..][..node.children.len()];
        assert!(node.children.iter().map(|&c| c as i32).eq(expected.iter().copied()), "{name} {i}");
        assert_eq!(
            [node.points.start as i32, node.points.end as i32 - 1],
            clusters[2 * i..][..2],
            "{name} {i}"
        );
    }
    let (counts, by_level) = (c.ints(Ints::LevelNNode), c.ints(Ints::LevelNodes));
    for (level, nodes) in tree.levels.iter().enumerate() {
        let expected = &by_level[level * sizes.n_leaf..][..counts[level] as usize];
        assert!(nodes.iter().map(|&i| i as i32).eq(expected.iter().copied()), "{name} level {level}");
    }
    let leaves = &c.ints(Ints::HeightNodes)[..sizes.n_leaf];
    assert!(tree.leaves.iter().map(|&i| i as i32).eq(leaves.iter().copied()), "{name}");
    println!(
        "{name}: {} nodes, {} levels, {} far, {} near",
        sizes.n_node,
        sizes.max_level,
        tree.far.len(),
        tree.near.len()
    );
    (sizes.max_level, tree.far.len(), tree.near.len())
}

#[test]
fn trees_are_those_of_the_c() {
    let mut random = Random(42);
    for n in [101, 2_047, 5_000, 200_000] {
        let (levels, far, near) = compare::<2>("clusters 2-D", &random.clusters(n, 2, 20, 80.0, 6.0), TREE);
        // Trees without far pairs would say little
        assert!(n < 5_000 || (levels > 2 && far > n / 200 && near > n / 200));
        let (levels, far, near) = compare::<3>("clusters 3-D", &random.clusters(n, 3, 20, 80.0, 6.0), TREE);
        assert!(n < 5_000 || (levels > 2 && far > n / 200 && near > n / 200));
    }
}

#[test]
fn trees_of_hard_layouts_are_those_of_the_c() {
    let mut random = Random(7);
    let wide = random.clusters(20_000, 2, 5, 1e6, 1.0);
    compare::<2>("tight clusters far apart", &wide, TREE);
    let narrow: Vec<f64> = wide.iter().map(|x| x * 1e-13).collect();
    compare::<2>("tiny", &narrow, Settings { min_width: MIN_LEAF_WIDTH, ..TREE });
    // On the boundaries of boxes, where a point goes to the upper half
    let grid: Vec<f64> =
        (0..2 * 65 * 65).map(|i| (if i < 65 * 65 { i % 65 } else { i / 65 % 65 }) as f64 - 32.0).collect();
    compare::<2>("grid", &grid, Settings { max_points: 3, ..TREE });
    // Leaves that the smallest width stops
    let mut repeated = random.clusters(3_000, 2, 3, 10.0, 1.0);
    for i in 0..500 {
        repeated[i] = 1.25;
        repeated[3_000 + i] = -2.5;
    }
    compare::<2>("coincident points", &repeated, TREE);
    let line: Vec<f64> = (0..6_000).map(|i| if i < 2_000 { i as f64 } else { 0.5 }).collect();
    compare::<3>("line", &line, TREE);
}

#[test]
fn a_single_box_is_a_leaf_without_pairs() {
    let points = Random(5).clusters(100, 2, 1, 1.0, 1.0);
    let root = root_box(split::<2>(&points), 1.0);
    for tree in
        [Tree::new(split(&points), root, 100, 1e-6), Tree::new(split(&points), root, 1, root.width[0])]
    {
        assert_eq!((tree.nodes.len(), &tree.leaves[..], tree.root()), (1, &[0][..], 0));
        assert_eq!((tree.nodes[0].points.clone(), tree.nodes[0].parent), (0..100, None));
        assert!(tree.far.is_empty() && tree.near.is_empty() && tree.min_far_level == 0);
        assert_eq!(tree.coords.concat(), points);
    }
}

#[test]
fn trees_do_not_depend_on_the_number_of_threads() {
    let points = Random(3).clusters(100_000, 2, 10, 50.0, 8.0);
    let root = root_box(split::<2>(&points), 1.0);
    let build = |threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| Tree::new(split::<2>(&points), root, 100, 1e-6))
    };
    let one = build(1);
    for threads in [2, 3, 8] {
        let many = build(threads);
        assert_eq!(one.order, many.order);
        assert_eq!(one.coords, many.coords);
        assert_eq!((&one.far, &one.near), (&many.far, &many.near));
    }
}

#[test]
fn root_boxes_are_those_of_the_c() {
    let mut random = Random(11);
    let path = std::env::temp_dir().join(format!("h2pack-root-{}", std::process::id()));
    let unit = 0.000014901161;
    // The line of a proxy file that the C takes its unit from
    std::fs::write(&path, format!("2 1.000e-03 8 {unit:16.12} 26\n")).unwrap();
    for extent in [1e-3, 1.0, 77.0, 1e5] {
        for n in [1_000, 1_001] {
            let points = random.clusters(n, 2, 7, extent, extent / 9.0);
            let c = c_root_box(2, &points, Some(&path));
            assert_eq!(root_box(split::<2>(&points), unit), bounds(&c), "{extent}");
        }
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn root_boxes_of_degenerate_points() {
    assert_eq!(root_box([&[3.0; 5], &[-1.0; 5]], 1.0), Aabb { corner: [3.0, -1.0], width: [0.0; 2] });
    for bad in [f64::NAN, f64::INFINITY] {
        let bounds = root_box([&[0.0, bad, 1.0], &[0.0, 1.0, 2.0]], 1.0);
        assert!(!bounds.width[0].is_finite());
    }
}
