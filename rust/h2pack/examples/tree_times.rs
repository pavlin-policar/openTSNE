//! Time the tree of the port and of the C in turns: `tree_times POINTS THREADS REPEATS`,
//! with POINTS a file of 2-D f64 coordinates, all first ones, then all second ones.
//!
//! The C's time includes the per-thread buffers and the task queue that it sets up for
//! its later stages.
use std::hint::black_box;
use std::time::Instant;
use std::{env, fs};

use h2pack::{Aabb, Tree};
use h2pack_reference::{Reference, Settings, root_box};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let [points, threads, repeats] = &args[..] else { panic!("usage: tree_times POINTS THREADS REPEATS") };
    let bytes = fs::read(points).unwrap();
    let coords: Vec<f64> = bytes.as_chunks().0.iter().map(|b| f64::from_le_bytes(*b)).collect();
    let (x, y) = coords.split_at(coords.len() / 2);
    let root = root_box(2, &coords, None);
    let bounds = Aabb { corner: [root[0], root[1]], width: [root[2], root[3]] };
    let min_width = root[2] / f64::from(1 << 30);
    let threads = threads.parse().unwrap();
    let settings = Settings { max_points: 100, min_width, dof: 1.0, tolerance: 1e-3, threads };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();

    println!("c,rust");
    for repeat in 0..=repeats.parse().unwrap() {
        let start = Instant::now();
        let c = black_box(Reference::partition(2, &coords, &root, settings));
        let c_time = start.elapsed();
        let start = Instant::now();
        let tree = black_box(pool.install(|| Tree::new([x, y], bounds, 100, min_width)));
        let rust_time = start.elapsed();
        assert_eq!(c.sizes().n_node, tree.nodes.len());
        if repeat > 0 {
            println!("{:.6},{:.6}", c_time.as_secs_f64(), rust_time.as_secs_f64());
        }
    }
}
