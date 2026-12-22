//! The reference repeats exactly and its product is that of K, so that it can judge the port.
use h2pack_reference::{Ints, Reference, Settings, generate_proxy_file, kernel, kernel_with_dof, root_box};

/// Points in [-16, 16)^dim from a linear congruential generator.
fn points(n: usize, dim: usize) -> Vec<f64> {
    let mut state = 42u64;
    (0..n * dim)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 44) as f64 / 32768.0 - 16.0
        })
        .collect()
}

#[test]
fn stages_repeat_and_the_product_is_that_of_the_kernel() {
    let directory = std::env::temp_dir().join(format!("h2pack-reference-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    // The widths of the boxes that the layouts below are divided into
    let widths = 1.0..64.0;
    let file = |name: &str, dim| {
        let path = directory.join(name);
        generate_proxy_file(dim, 1e-4, widths.clone(), 4, &path);
        path
    };
    let files = [file("2", 2), file("3", 3)];
    let again = file("2-again", 2);
    assert!(std::fs::read(&files[0]).unwrap() == std::fs::read(again).unwrap(), "proxy points repeat");

    for (dim, dof) in [(2, 1.0), (2, 0.6), (3, 1.0)] {
        let n = 4000;
        let coords = points(n, dim);
        let path = &files[dim - 2];

        let run = || {
            let root = root_box(dim, &coords, Some(path));
            let settings = Settings { max_points: 100, min_width: 1e-7, dof, tolerance: 1e-4, threads: 2 };
            let mut h2 = Reference::partition(dim, &coords, &root, settings);
            h2.proxies(path);
            h2.build();
            h2
        };
        let (a, b) = (run(), run());
        let sizes = a.sizes();
        assert_eq!(sizes, b.sizes());
        assert!(sizes.max_level > 2 && !a.ints(Ints::FarPairs).is_empty());
        for which in [Ints::Parent, Ints::Children, Ints::CoordIdx, Ints::FarPairs, Ints::NearPairs] {
            assert_eq!(a.ints(which), b.ints(which));
        }
        let mut rank = 0;
        for node in 0..sizes.n_node {
            assert_eq!(a.skeleton(node), b.skeleton(node));
            assert_eq!(a.basis(node), b.basis(node));
            rank += a.basis(node).ncol;
        }
        assert!(rank > 0);
        for level in 0..=sizes.max_level {
            assert_eq!(a.proxy_points(level), b.proxy_points(level));
        }

        let ones = vec![1.0; n];
        let (y, m) = a.product_with_dof(&ones);
        assert_eq!((y.clone(), m), b.product_with_dof(&ones));
        let (k, exact_m) = kernel_with_dof(dim, dof, &coords, &coords, &ones, &ones);
        let exact: Vec<f64> = k.chunks_exact(n).map(|row| row.iter().sum::<f64>() - 1.0).collect();
        let norm = |v: &mut dyn Iterator<Item = f64>| v.map(|x| x * x).sum::<f64>().sqrt();
        let error = norm(&mut y.iter().zip(&exact).map(|(a, b)| a - b)) / norm(&mut exact.iter().copied());
        println!("dim {dim} dof {dof}: K·1 {error:.1e}, sum of M {:.1e}", (m / exact_m - 1.0).abs());
        assert!(error < 1e-3 && (m / exact_m - 1.0).abs() < 1e-3);
        // Two routines of the C evaluate K
        let alone = kernel(dim, dof, &coords[..], &coords[..]);
        assert!(alone.iter().zip(&k).all(|(a, b)| (a / b - 1.0).abs() < 1e-14));
    }
    std::fs::remove_dir_all(&directory).unwrap();
}
