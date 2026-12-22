#![allow(dead_code)] // each test file uses some of these

/// Uniform numbers in [0, 1) from a linear congruential generator.
pub struct Random(pub u64);

impl Random {
    pub fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Dimension-major points around `clusters` centers in [-extent, extent]^dim.
    pub fn clusters(&mut self, n: usize, dim: usize, clusters: usize, extent: f64, spread: f64) -> Vec<f64> {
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

pub fn split<const D: usize>(points: &[f64]) -> [&[f64]; D] {
    let n = points.len() / D;
    std::array::from_fn(|j| &points[j * n..][..n])
}

pub fn norm(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// |a - b| / |b|
pub fn relative_error(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    norm(a.iter().zip(b).map(|(a, b)| a - b)) / norm(b.iter().copied())
}
