//! Time the stages of the port and of the C in turns: `compare POINTS DIM DOF THREADS REPEATS`,
//! with POINTS a file of f64 coordinates, all first ones, then all second ones. Prints the
//! milliseconds of each repeat after a first one that does not count.
//!
//! Both run on the C's root box and proxy points. The C's tree includes the per-thread
//! buffers that it sets up for its later stages.
use std::hint::black_box;
use std::time::Instant;
use std::{array, env, fs};

use h2pack::{Aabb, Kernel, Tree, bases, product};
use h2pack_reference::{Reference, Settings, generate_proxy_file, root_box};

const TOLERANCE: f64 = 1e-3;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let [points, dim, dof, threads, repeats] = &args[..] else {
        panic!("usage: compare POINTS DIM DOF THREADS REPEATS")
    };
    let bytes = fs::read(points).unwrap();
    let coords: Vec<f64> = bytes.as_chunks().0.iter().map(|b| f64::from_le_bytes(*b)).collect();
    let (dof, threads, repeats) = (dof.parse().unwrap(), threads.parse().unwrap(), repeats.parse().unwrap());
    match dim.as_str() {
        "2" => run::<2, 3>(&coords, dof, threads, repeats),
        "3" => run::<3, 4>(&coords, dof, threads, repeats),
        _ => panic!("2 or 3 dimensions"),
    }
}

fn run<const D: usize, const N: usize>(coords: &[f64], dof: f64, threads: usize, repeats: usize) {
    let n = coords.len() / D;
    let path = env::temp_dir().join(format!("h2pack-compare-{}", std::process::id()));
    let extent = root_box(D, coords, None)[D];
    generate_proxy_file(D, TOLERANCE, extent / 64.0..2.0 * extent, threads, &path);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    let x = [vec![1.0; n], coords.to_vec()].concat();
    let points: [&[f64]; D] = array::from_fn(|k| &coords[k * n..][..n]);

    println!("c_tree,rust_tree,c_bases,rust_bases,c_product,rust_product,c_total,rust_total");
    for repeat in 0..=repeats {
        let root = root_box(D, coords, Some(&path));
        let min_width = root[D] / f64::from(1 << 30);
        let settings = Settings { max_points: 100, min_width, dof, tolerance: TOLERANCE, threads };
        let mut times = Vec::new();
        let mut start = Instant::now();
        let mut lap = || {
            let time = start.elapsed().as_secs_f64() * 1e3;
            start = Instant::now();
            time
        };

        lap();
        let mut c = Reference::partition(D, coords, &root, settings);
        times.push(lap());
        c.proxies(&path);
        lap();
        c.build();
        times.push(lap());
        black_box(c.product(&x));
        times.push(lap());

        let proxies: Vec<Vec<f64>> = (0..=c.sizes().max_level).map(|l| c.proxy_points(l).data).collect();
        let proxies: Vec<[&[f64]; D]> =
            proxies.iter().map(|p| array::from_fn(|k| &p[k * p.len() / D..][..p.len() / D])).collect();
        let bounds = Aabb { corner: array::from_fn(|k| root[k]), width: array::from_fn(|k| root[D + k]) };
        let kernel = Kernel::new(dof);
        pool.install(|| {
            lap();
            let tree = Tree::new(points, bounds, 100, min_width);
            times.push(lap());
            let bases = bases(&tree, kernel, TOLERANCE, &proxies);
            times.push(lap());
            // The order of its rows is not the product's business: any values do for X
            black_box(product::<D, N>(&tree, &bases, kernel, &x, false));
            times.push(lap());
        });
        if repeat > 0 {
            let [c_tree, c_bases, c_product, tree, bases, product] = times[..] else { unreachable!() };
            let (c_total, total) = (c_tree + c_bases + c_product, tree + bases + product);
            println!(
                "{c_tree:.3},{tree:.3},{c_bases:.3},{bases:.3},{c_product:.3},{product:.3},{c_total:.3},{total:.3}"
            );
        }
    }
    fs::remove_file(&path).unwrap();
}
