//! The product against the C's on the same bases, and against sums over all pairs.
use h2pack::{Aabb, Basis, Kernel, Tree, product};
use h2pack_reference::{Reference, Settings, generate_proxy_file, root_box};

mod common;
use common::{Random, relative_error, split};

const N: usize = 5_000;

/// Columns in tree order, divided by leaf as `product` has them, or back.
fn by_leaf<const D: usize>(tree: &Tree<D>, values: &[f64], back: bool) -> Vec<f64> {
    let (n, columns) = (tree.coords[0].len(), values.len() / tree.coords[0].len());
    let mut out = vec![0.0; values.len()];
    for &leaf in &tree.leaves {
        let points = tree.nodes[leaf].points.clone();
        for c in 0..columns {
            for i in points.clone() {
                let (whole, divided) =
                    (c * n + i, columns * points.start + c * points.len() + i - points.start);
                let (from, to) = if back { (divided, whole) } else { (whole, divided) };
                out[to] = values[from];
            }
        }
    }
    out
}

fn compare<const D: usize, const C: usize>(dof: f64, tolerance: f64, path: &std::path::Path) {
    let points = Random(5).clusters(N, D, 10, 24.0, 6.0);
    let root = root_box(D, &points, Some(path));
    let settings = Settings { max_points: 100, min_width: 1e-6, dof, tolerance, threads: 4 };
    let mut c = Reference::partition(D, &points, &root, settings);
    c.proxies(path);
    c.build();
    let bounds = Aabb { corner: root[..D].try_into().unwrap(), width: root[D..].try_into().unwrap() };
    let tree = Tree::<D>::new(split(&points), bounds, 100, 1e-6);
    let bases: Vec<Basis<D>> = (0..tree.nodes.len())
        .map(|i| {
            let skeleton: Vec<usize> = match c.basis(i).ncol {
                0 => Vec::new(),
                _ => c.skeleton(i).iter().map(|&j| j as usize).collect(),
            };
            let coords = std::array::from_fn(|k| skeleton.iter().map(|&j| tree.coords[k][j]).collect());
            Basis { skeleton, coords, matrix: c.basis(i).data }
        })
        .collect();

    // The ones and the coordinates, as the repulsion has them
    let x = [vec![1.0; N], points.clone()].concat();
    let ordered = |x: &[f64]| -> Vec<f64> {
        x.chunks_exact(N).flat_map(|x| tree.order().iter().map(|&i| x[i as usize])).collect()
    };
    let kernel = Kernel::new(dof);
    let divided = by_leaf(&tree, &ordered(&x), false);
    let run = |with_dof, threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| product::<D, C>(&tree, &bases, kernel, &divided, with_dof))
    };
    let (ours, no_sum) = run(false, 4);
    let (with_dof, sum) = run(true, 4);
    assert_eq!(no_sum, 0.0);
    for threads in [1, 3, 8] {
        assert_eq!((ours.clone(), 0.0), run(false, threads));
        assert_eq!((with_dof.clone(), sum), run(true, threads));
    }

    let (expected, expected_sum) = c.product_with_dof(&x);
    let error = relative_error(&by_leaf(&tree, &ours, true), &ordered(&expected));
    let dof_error = relative_error(&with_dof, &ours);
    let sum_error = (sum / expected_sum - 1.0).abs();
    assert!(error < 1e-13 && dof_error < 1e-13 && sum_error < 1e-12, "{error:e} {dof_error:e} {sum_error:e}");

    let all = split::<D>(&points);
    let mut matrix = vec![0.0; N * N];
    let ones = vec![1.0; N];
    let exact_sum = kernel.block_with_dof(all, all, &ones, &ones, &mut matrix);
    let exact: Vec<f64> = x
        .chunks_exact(N)
        .flat_map(|x| {
            matrix
                .chunks_exact(N)
                .enumerate()
                .map(|(i, row)| row.iter().zip(x).map(|(k, x)| k * x).sum::<f64>() - x[i])
                .collect::<Vec<f64>>()
        })
        .collect();
    let distance = relative_error(&by_leaf(&tree, &ours, true), &ordered(&exact));
    let sum_distance = (sum / exact_sum - 1.0).abs();
    println!(
        "{D}-D dof {dof} at {tolerance:e}: {error:.1e} from the C, {distance:.1e} from the sums over all pairs; \
         M {sum_error:.1e} and {sum_distance:.1e}"
    );
    // The bases are those of K. M decays more slowly, and its sum is less accurate for it
    assert!(distance < tolerance && sum_distance < 20.0 * tolerance);
}

#[test]
fn products_are_those_of_the_c() {
    let directory = std::env::temp_dir().join(format!("h2pack-product-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let (two, three) = (directory.join("2"), directory.join("3"));
    generate_proxy_file(2, 1e-3, 0.5..64.0, 4, &two);
    generate_proxy_file(3, 1e-3, 1.0..64.0, 4, &three);
    for dof in [1.0, 0.6, 5.0] {
        compare::<2, 3>(dof, 1e-3, &two);
        compare::<3, 4>(dof, 1e-3, &three);
    }
    std::fs::remove_dir_all(&directory).unwrap();
}
