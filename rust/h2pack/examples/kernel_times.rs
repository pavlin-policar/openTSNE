//! Time the kernels of the port and of the C in turns, on one thread and blocks of 60 x 60
//! points, as leaves have them. Nanoseconds per entry, medians.
use std::hint::black_box;
use std::time::Instant;

use h2pack::Kernel;
use h2pack_reference as c;

fn median(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn main() {
    const N: usize = 60;
    let points: Vec<f64> = (0..4 * N).map(|i| ((i * 7919) % 1009) as f64 / 100.0).collect();
    let (a, b) = points.split_at(2 * N);
    let (rows, columns) = ([&a[..N], &a[N..]], [&b[..N], &b[N..]]);
    let ones = [1.0; N];
    let time = |f: &mut dyn FnMut()| {
        let start = Instant::now();
        (0..500).for_each(|_| f());
        start.elapsed().as_secs_f64() * 1e9 / (500 * N * N) as f64
    };
    for dof in [1.0, 0.6] {
        let kernel = Kernel::new(dof);
        let mut out = vec![0.0; N * N];
        let mut times = [const { Vec::new() }; 4];
        for _ in 0..50 {
            times[0].push(time(&mut || drop(black_box(c::kernel(2, dof, a, b)))));
            times[1].push(time(&mut || kernel.block(black_box(rows), columns, black_box(&mut out))));
            times[2].push(time(&mut || drop(black_box(c::kernel_with_dof(2, dof, a, b, &ones, &ones)))));
            times[3].push(time(&mut || {
                black_box(kernel.block_with_dof(black_box(rows), columns, &ones, &ones, &mut out));
            }));
        }
        let [c, rust, c_dof, rust_dof] = times.map(median);
        println!("dof {dof}: K {c:.2} C, {rust:.2} Rust; K and M {c_dof:.2} C, {rust_dof:.2} Rust");
    }
}
