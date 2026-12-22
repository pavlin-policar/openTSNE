//! The properties of a decomposition. Those of the matrices that occur are compared with the
//! C's in `basis.rs`.
use h2pack::{Kernel, decompose};

mod common;
use common::{Random, relative_error, split};

fn product(basis: &[f64], rows: &[Vec<f64>]) -> Vec<f64> {
    let columns = rows[0].len();
    let combine = |u: &[f64]| {
        (0..columns).map(|j| u.iter().zip(rows).map(|(u, r)| u * r[j]).sum::<f64>()).collect::<Vec<_>>()
    };
    basis.chunks_exact(rows.len()).flat_map(combine).collect()
}

fn check(matrix: &[f64], columns: usize, tolerance: f64) -> usize {
    let d = decompose(&mut matrix.to_vec(), columns, tolerance);
    let rank = d.skeleton.len();
    assert!(d.skeleton.is_sorted() && d.basis.len() == rank * (matrix.len() / columns));
    for (j, &i) in d.skeleton.iter().enumerate() {
        let row = &d.basis[i * rank..][..rank];
        assert!(row.iter().enumerate().all(|(k, &v)| v == f64::from(u8::from(k == j))));
    }
    let rows: Vec<Vec<f64>> = d.skeleton.iter().map(|&i| matrix[i * columns..][..columns].to_vec()).collect();
    let error = relative_error(&product(&d.basis, &rows), matrix);
    assert!(error < 5.0 * tolerance, "{error:e} for {tolerance:e}");
    rank
}

#[test]
fn a_few_rows_give_the_matrix_to_the_tolerance() {
    let mut random = Random(3);
    // The second size is reduced by several threads
    for (rows, columns) in [(80, 60), (900, 400)] {
        let near: Vec<f64> = (0..2 * rows).map(|_| random.uniform()).collect();
        let far: Vec<f64> = (0..2 * columns).map(|_| 2.0 + random.uniform()).collect();
        let mut block = vec![0.0; rows * columns];
        Kernel::new(1.0).block::<2>(split(&near), split(&far), &mut block);
        let ranks = [1e-2, 1e-4, 1e-8].map(|tolerance| check(&block, columns, tolerance));
        assert!(0 < ranks[0] && ranks[0] < ranks[1] && ranks[1] < ranks[2] && ranks[2] < 60, "{ranks:?}");
    }
}

#[test]
fn matrices_of_known_rank() {
    let mut random = Random(4);
    let noise: Vec<f64> = (0..20 * 7).map(|_| random.uniform()).collect();
    assert_eq!(check(&noise, 7, 1e-12), 7);
    assert_eq!(check(&noise, 20, 1e-12), 7);
    assert_eq!(check(&[1.0; 12], 4, 1e-12), 1);
    assert_eq!(check(&[2.0], 1, 1e-3), 1);
    let none = decompose(&mut [0.0; 12], 4, 1e-3);
    assert!(none.skeleton.is_empty() && none.basis.is_empty());
}
