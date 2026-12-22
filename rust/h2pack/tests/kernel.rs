//! The kernels against their definitions, by the functions of the standard library.
use h2pack::Kernel;

mod common;
use common::{Random, split};

const DOFS: [f64; 7] = [1.0, 0.1, 0.6, 0.99, 1.5, 10.0, 50.0];

/// (1 + x)^-(dof + 1) and (1 + x) log(1 + x) - x, for x the squared distance by the dof.
fn exact<const D: usize>(dof: f64, a: [f64; D], b: [f64; D]) -> (f64, f64) {
    let x = a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / dof;
    let k = (-(dof + 1.0) * x.ln_1p()).exp();
    // Of a small x, the difference leaves x² / 2
    let m = if x < 1e-4 {
        x * x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 12.0 - x / 20.0)))
    } else {
        (1.0 + x) * x.ln_1p() - x
    };
    (k, m)
}

fn largest_error(ours: &[f64], exact: &[f64]) -> f64 {
    // Below the normal numbers, the port has 0
    let error = |(a, b): (&f64, &f64)| if *b < 1e-307 { (a - b).abs() / 1e-307 } else { (a / b - 1.0).abs() };
    ours.iter().zip(exact).map(error).fold(0.0, f64::max)
}

fn compare<const D: usize>(rows: &[f64], columns: &[f64]) {
    let (m, n) = (rows.len() / D, columns.len() / D);
    let mut random = Random(9);
    let weights: Vec<f64> = (0..m + n).map(|_| random.uniform()).collect();
    let (row_weights, column_weights) = weights.split_at(m);
    for dof in DOFS {
        let kernel = Kernel::new(dof);
        let mut block = vec![f64::NAN; m * n];
        kernel.block::<D>(split(rows), split(columns), &mut block);
        let point = |values: &[f64], i| split::<D>(values).map(|x| x[i]);
        let (mut expected, mut expected_sum) = (Vec::new(), 0.0);
        for (i, row_weight) in row_weights.iter().enumerate() {
            for (j, column_weight) in column_weights.iter().enumerate() {
                let (k, m) = exact(dof, point(rows, i), point(columns, j));
                expected.push(k);
                expected_sum += row_weight * column_weight * k * m;
            }
        }
        let error = largest_error(&block, &expected);
        // exp turns an error of its argument, a rounding of (dof + 1) log(1 + x), into a
        // relative one of the result
        let limit = 1e-15 * (4.0 + (dof + 1.0) * 14.0);
        assert!(error < limit, "{D}-D dof {dof}: {error:e} {limit:e}");

        let mut both = vec![f64::NAN; m * n];
        let sum =
            kernel.block_with_dof::<D>(split(rows), split(columns), row_weights, column_weights, &mut both);
        let error = largest_error(&both, &expected);
        assert!(error < limit, "{D}-D dof {dof} with M: {error:e}");
        let sum_error = (sum / expected_sum - 1.0).abs();
        assert!(sum_error < 1e-11, "{D}-D dof {dof} M: {sum_error:e}");
        println!("{D}-D dof {dof}: K {error:.1e}, sum of M {sum_error:.1e}");
    }
}

#[test]
fn blocks_are_those_of_the_definition() {
    let mut random = Random(1);
    for extent in [1e-6, 1e-2, 1.0, 1e3] {
        // Longer than a chunk, with every remainder of a vector
        for n in [1, 7, 100, 259, 773] {
            compare::<2>(
                &random.clusters(23, 2, 4, extent, extent),
                &random.clusters(n, 2, 4, extent, extent),
            );
            compare::<3>(
                &random.clusters(23, 3, 4, extent, extent),
                &random.clusters(n, 3, 4, extent, extent),
            );
        }
    }
}

#[test]
fn distances_that_overflow_give_zero() {
    let (rows, columns) = ([0.0, 0.0], [1e200, 0.0]);
    for dof in DOFS {
        let mut block = [f64::NAN];
        let sum =
            Kernel::new(dof).block_with_dof::<2>(split(&rows), split(&columns), &[1.0], &[1.0], &mut block);
        assert!((0.0..1e-300).contains(&block[0]) && (0.0..1e-20).contains(&sum), "{dof}: {block:?} {sum}");
        Kernel::new(dof).block::<2>(split(&rows), split(&columns), &mut block);
        assert!((0.0..1e-300).contains(&block[0]), "{dof}: {block:?}");
    }
}
