//! Polynomials in place of a smooth field over a box, by their coefficients in the Chebyshev
//! basis.

use std::array;
use std::f64::consts::PI;

use crate::simd::{Simd, dispatch, mul_add};

/// The largest order that is tried in 1-D, in 2-D and in 3-D, where it takes a power of it in values
const LARGEST_ORDERS: [usize; 3] = [16, 10, 10];
const LARGEST_ORDER: usize = LARGEST_ORDERS[0];
/// The errors at most, relative to the tolerance. In 1-D, those of different boxes cancel less
const ERRORS: [f64; 3] = [0.1, 1.0, 1.0];
/// Fields that share one polynomial: Σ q and the up to 3 components of a force.
pub(crate) const FIELDS: usize = 4;
type Values = [f64; FIELDS];

/// Polynomials of degree below `order` in each of `D` dimensions. The last dimension of their
/// values and coefficients runs fastest.
#[derive(Debug)]
pub(crate) struct Expansion<const D: usize> {
    pub(crate) order: usize,
    /// The Chebyshev nodes in [-1, 1]
    nodes: Vec<f64>,
    /// Row-major: the weight of the value at node j in coefficient k
    fit: Vec<f64>,
}

impl<const D: usize> Expansion<D> {
    pub(crate) fn new(order: usize) -> Self {
        let angle = |j: usize| PI * (j as f64 + 0.5) / order as f64;
        let weight = |k: usize, j: usize| {
            let first = if k == 0 { 1.0 } else { 2.0 };
            first / order as f64 * (k as f64 * angle(j)).cos()
        };
        Self {
            order,
            nodes: (0..order).map(|j| angle(j).cos()).collect(),
            fit: (0..order * order).map(|i| weight(i / order, i % order)).collect(),
        }
    }

    /// Polynomials of the lowest order that has q and the force of a point one box width away
    /// to the tolerance, relative to their size where the polynomial is evaluated. `None` if
    /// none has: at high degrees of freedom q falls by orders of magnitude across a box.
    pub(crate) fn for_box(width: f64, dof: f64, tolerance: f64) -> Option<Self> {
        // The nearest points that repel lie at 3 half widths from the center of the box
        let sources = (0..5usize.pow(D as u32 - 1)).map(|i| -> [f64; D] {
            array::from_fn(|k| {
                if k == 0 { 3.0 } else { [0.0, 0.5, 1.0, 2.0, 3.0][i / 5usize.pow(k as u32 - 1) % 5] }
            })
        });
        let n = [33usize, 9, 9][D - 1];
        let place = |i: usize| 2.0 * (i % n) as f64 / (n - 1) as f64 - 1.0;
        let tests: Vec<[f64; D]> =
            (0..n.pow(D as u32)).map(|i| array::from_fn(|k| place(i / n.pow(k as u32)))).collect();
        let tolerance = ERRORS[D - 1] * tolerance;
        (3..=LARGEST_ORDERS[D - 1]).map(Self::new).find(|expansion| {
            sources.clone().all(|source| {
                // The logarithm of q and the difference to the source
                let at = |x: [f64; D]| {
                    let delta: [f64; D] = array::from_fn(|k| (x[k] - source[k]) * 0.5 * width);
                    let r2 = delta.iter().map(|v| v * v).sum::<f64>();
                    (-dof * (r2 / dof).ln_1p(), r2, delta)
                };
                let largest = tests.iter().map(|&x| at(x).0).fold(f64::NEG_INFINITY, f64::max);
                // q relative to its largest value over the box, which keeps clear of underflow
                let field = |x: [f64; D]| {
                    let (log_q, r2, delta) = at(x);
                    let q = (log_q - largest).exp();
                    let k = q / (1.0 + r2 / dof);
                    let values: Values = array::from_fn(|i| match i {
                        0 => q,
                        i if i <= D => k * delta[i - 1],
                        _ => 0.0,
                    });
                    (values, k * r2.sqrt())
                };
                let mut coefficients: Vec<Values> =
                    (0..expansion.size()).map(|i| field(expansion.node(i)).0).collect();
                expansion.fit(&mut coefficients);
                tests.iter().all(|&x| {
                    let (expected, force) = field(x);
                    let actual = expansion.evaluate(&coefficients, x);
                    (0..=D).all(|i| {
                        let scale = if i == 0 { expected[0] } else { force };
                        // Not `>`: where everything underflows, there is nothing to compare
                        (actual[i] - expected[i]).abs() <= tolerance * scale && scale > 0.0
                    })
                })
            })
        })
    }

    /// The number of nodes and of coefficients.
    pub(crate) fn size(&self) -> usize {
        self.order.pow(D as u32)
    }

    /// Node `i` in the box [-1, 1].
    pub(crate) fn node(&self, i: usize) -> [f64; D] {
        array::from_fn(|k| self.nodes[i / self.order.pow((D - 1 - k) as u32) % self.order])
    }

    /// Turn values at the nodes into coefficients.
    pub(crate) fn fit(&self, values: &mut Vec<Values>) {
        let (order, rest) = (self.order, self.size() / self.order);
        for _ in 0..D {
            // Transform the last dimension and make it the first: D times restores the order
            let mut next = Vec::with_capacity(values.len());
            for weights in self.fit.chunks_exact(order) {
                next.extend((0..rest).map(|i| -> Values {
                    let row = &values[i * order..][..order];
                    array::from_fn(|f| row.iter().zip(weights).map(|(v, w)| v[f] * w).sum())
                }));
            }
            *values = next;
        }
    }

    /// The polynomials with these coefficients at `x` in [-1, 1].
    pub(crate) fn evaluate(&self, coefficients: &[Values], x: [f64; D]) -> Values {
        assert_eq!(coefficients.len(), self.size());
        evaluate(coefficients, self.order, x)
    }
}

dispatch! {
    fn evaluate<f64: const D: usize>(coefficients: &[Values], order: usize, x: [f64; D]) -> Values = evaluate_body
}
#[inline(always)]
fn evaluate_body<S: Simd<Real = f64>, const D: usize>(
    coefficients: &[Values],
    order: usize,
    x: [f64; D],
) -> Values {
    let mut basis = [[1.0; LARGEST_ORDER]; D];
    for (basis, x) in basis.iter_mut().zip(x) {
        basis[1] = x;
        for k in 2..order {
            basis[k] = 2.0 * x * basis[k - 1] - basis[k - 2];
        }
    }
    let combine = |values: &[Values], basis: &[f64; LARGEST_ORDER]| {
        let mut sums = [0.0; FIELDS];
        for (values, b) in values.iter().zip(basis) {
            for (sum, v) in sums.iter_mut().zip(values) {
                *sum = mul_add::<S>(*v, *b, *sum);
            }
        }
        sums
    };
    let mut reduced = [[0.0; FIELDS]; LARGEST_ORDERS[1] * LARGEST_ORDERS[2]];
    let mut n = coefficients.len() / order;
    for (to, row) in reduced.iter_mut().zip(coefficients.chunks_exact(order)) {
        *to = combine(row, &basis[D - 1]);
    }
    for basis in basis[..D - 1].iter().rev() {
        n /= order;
        for i in 0..n {
            reduced[i] = combine(&reduced[i * order..][..order], basis);
        }
    }
    reduced[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polynomials_are_reproduced() {
        let expansion = Expansion::<3>::new(4);
        let field = |[x, y, z]: [f64; 3]| -> Values {
            [1.0, x * x * x - y, x * y * z * z * z, z * z - 3.0 * y * y * y * x * x]
        };
        let mut values: Vec<Values> = (0..expansion.size()).map(|i| field(expansion.node(i))).collect();
        expansion.fit(&mut values);
        for x in [[0.3, -0.7, 0.1], [1.0, -1.0, 1.0], [0.0; 3]] {
            for (a, b) in expansion.evaluate(&values, x).iter().zip(field(x)) {
                assert!((a - b).abs() < 1e-14, "{a} {b}");
            }
        }
    }

    #[test]
    fn orders_follow_the_tolerance_and_the_kernel() {
        let order = |width, dof, tolerance| Expansion::<2>::for_box(width, dof, tolerance).map(|e| e.order);
        let (coarse, fine) = (order(16.0, 1.0, 1e-3).unwrap(), order(16.0, 1.0, 1e-5).unwrap());
        assert!(coarse < fine, "{coarse} {fine}");
        assert_eq!(order(16.0, 30.0, 1e-3), None);
        assert_eq!(order(1e300, 1.0, 1e-3), None);
    }
}
