//! Time the stages of the C evaluation on a layout.
//!
//! `stages POINTS DIM DOF TOLERANCE THREADS REPEATS [SUMS]`, with POINTS a file of f64
//! coordinates, all first ones, then all second ones. Prints one line of seconds per
//! repeat, after one that is not counted. SUMS receives K·1 without the diagonal.
use std::path::{Path, PathBuf};
use std::time::Instant;
use std::{env, fs};

use h2pack_reference::{Reference, Settings, WIDTHS, generate_proxy_file, root_box};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let [points, dim, dof, tolerance, threads, repeats, rest @ ..] = &args[..] else {
        panic!("usage: stages POINTS DIM DOF TOLERANCE THREADS REPEATS [SUMS]");
    };
    let dim: usize = dim.parse().unwrap();
    let bytes = fs::read(points).unwrap();
    let mut coords: Vec<f64> = bytes.as_chunks().0.iter().map(|b| f64::from_le_bytes(*b)).collect();
    let n = coords.len() / dim;
    for x in coords.chunks_exact_mut(n) {
        let mean = x.iter().sum::<f64>() / n as f64;
        x.iter_mut().for_each(|v| *v -= mean);
    }
    let tolerance: f64 = tolerance.parse().unwrap();
    let threads = threads.parse().unwrap();
    let proxies = Proxies::generate(dim, tolerance, threads);

    let mut x = vec![1.0; n];
    x.extend_from_slice(&coords);
    println!("root_box,tree,proxies,bases,product,total");
    for repeat in 0..=repeats.parse().unwrap() {
        let mut marks = vec![Instant::now()];
        let root = root_box(dim, &coords, Some(&proxies.0));
        marks.push(Instant::now());
        let min_width = (root[dim] / f64::from(1 << 30)).max(8e-12);
        let settings = Settings { max_points: 100, min_width, dof: dof.parse().unwrap(), tolerance, threads };
        let mut h2 = Reference::partition(dim, &coords, &root, settings);
        marks.push(Instant::now());
        h2.proxies(&proxies.0);
        marks.push(Instant::now());
        h2.build();
        marks.push(Instant::now());
        let y = h2.product(&x);
        marks.push(Instant::now());
        if repeat > 0 {
            let stages = marks.windows(2).map(|w| w[1] - w[0]).chain([marks[5] - marks[0]]);
            let line: Vec<_> = stages.map(|t| format!("{:.6}", t.as_secs_f64())).collect();
            println!("{}", line.join(","));
        }
        if let [out] = rest {
            fs::write(out, y[..n].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        }
    }
}

/// A file of proxy points that goes when it is dropped.
struct Proxies(PathBuf);

impl Proxies {
    fn generate(dim: usize, tolerance: f64, threads: usize) -> Self {
        let path: &Path = &env::temp_dir().join(format!("h2pack-stages-{}", std::process::id()));
        generate_proxy_file(dim, tolerance, WIDTHS, threads, path);
        Self(path.to_owned())
    }
}

impl Drop for Proxies {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
