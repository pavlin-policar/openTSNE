//! `openTSNE._h2`: the repulsion of t-SNE from H2 matrices.

use std::collections::HashMap;
use std::ffi::CString;
use std::sync::{Arc, Mutex, PoisonError};

use h2pack::{Error, Kernel, MAX_COINCIDENT_POINTS, MIN_COMPRESSED_POINTS, Reference};
use numpy::{
    PyArray2, PyArrayMethods, PyReadonlyArray2, PyReadwriteArray2, PyUntypedArrayMethods, ToPyArray,
};
use pyo3::exceptions::{PyOverflowError, PyRuntimeError, PyRuntimeWarning, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

/// Points whose results a task handles at least
const CHUNK: usize = 4096;

fn invalid(message: &'static str) -> PyErr {
    PyValueError::new_err(message)
}

fn failed(error: Error) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

type Pools = HashMap<usize, Arc<ThreadPool>>;
/// The pools of threads that calls have asked for, by size, and the process they belong to.
static POOLS: Mutex<Option<(u32, Pools)>> = Mutex::new(None);

fn pool(threads: usize) -> PyResult<Arc<ThreadPool>> {
    if threads < 1 {
        return Err(invalid("H2 requires at least one thread."));
    }
    let mut pools = POOLS.lock().unwrap_or_else(PoisonError::into_inner);
    let process = std::process::id();
    if !matches!(&*pools, Some((owner, _)) if *owner == process) {
        // A fork has copied the pools but not their threads, and dropping a pool waits for
        // them
        std::mem::forget(pools.replace((process, HashMap::new())));
    }
    let (_, pools) = pools.as_mut().unwrap();
    if let Some(pool) = pools.get(&threads) {
        return Ok(pool.clone());
    }
    let pool = ThreadPoolBuilder::new().num_threads(threads).thread_name(|i| format!("h2-{i}")).build();
    let pool =
        Arc::new(pool.map_err(|e| PyRuntimeError::new_err(format!("H2 could not start its threads: {e}")))?);
    pools.insert(threads, pool.clone());
    Ok(pool)
}

fn check_dimension(n_dim: usize) -> PyResult<()> {
    match n_dim {
        2 | 3 => Ok(()),
        _ => Err(invalid("H2 requires a 2-D or 3-D embedding.")),
    }
}

fn check_tolerance(tolerance: f64) -> PyResult<()> {
    match tolerance > 0.0 && tolerance < 1.0 {
        true => Ok(()),
        false => Err(invalid("H2 tolerance must be between 0 and 1.")),
    }
}

fn kernel(dof: f64) -> PyResult<Kernel> {
    match dof > 0.0 && dof.is_finite() {
        true => Ok(Kernel::new(dof)),
        false => Err(invalid("H2 requires finite, positive degrees of freedom.")),
    }
}

/// The coordinates, one point after the other.
fn coordinates<'a>(points: &'a PyReadonlyArray2<f64>) -> PyResult<&'a [f64]> {
    if points.shape()[0] >= u32::MAX as usize {
        return Err(PyOverflowError::new_err("H2 numbers points with 32 bits."));
    }
    points.as_slice().map_err(|_| invalid("H2 requires C-contiguous coordinates."))
}

fn as_points<const D: usize>(values: &[f64]) -> &[[f64; D]] {
    values.as_chunks().0
}

fn check_finite(values: &[f64]) -> PyResult<()> {
    match values.par_iter().with_min_len(CHUNK).all(|v| v.is_finite()) {
        true => Ok(()),
        false => Err(invalid("H2 requires finite coordinates.")),
    }
}

fn check_gradient(gradient: &PyReadwriteArray2<f64>, embedding: &PyReadonlyArray2<f64>) -> PyResult<()> {
    match gradient.shape() == embedding.shape() {
        true => Ok(()),
        false => Err(invalid("The gradient must have the shape of the embedding.")),
    }
}

fn contiguous<'a>(gradient: &'a mut PyReadwriteArray2<f64>) -> PyResult<&'a mut [f64]> {
    gradient.as_slice_mut().map_err(|_| invalid("H2 requires a C-contiguous gradient."))
}

/// What an evaluation returns, with the forces one after the other.
struct Repulsion {
    force: Vec<f64>,
    z: f64,
    dof_term: f64,
    compressed: bool,
}

fn evaluate(
    py: Python,
    embedding: &PyReadonlyArray2<f64>,
    dof: f64,
    tolerance: f64,
    num_threads: usize,
    compute_dof_grad: bool,
) -> PyResult<Repulsion> {
    let &[n, n_dim] = embedding.shape() else { unreachable!("two dimensions") };
    check_dimension(n_dim)?;
    check_tolerance(tolerance)?;
    let kernel = kernel(dof)?;
    if n < 2 {
        return Err(invalid("Invalid H2 embedding shape: a repulsion takes two points."));
    }
    let values = coordinates(embedding)?;
    let pool = pool(num_threads)?;

    fn run<const D: usize>(
        values: &[f64],
        kernel: Kernel,
        tolerance: f64,
        with_dof: bool,
    ) -> PyResult<Repulsion> {
        let h2pack::Repulsion { force, z, dof_term, compressed } =
            h2pack::repulsion(as_points::<D>(values), kernel, tolerance, with_dof).map_err(failed)?;
        Ok(Repulsion { force: force.into_flattened(), z, dof_term, compressed })
    }
    let result = py.detach(|| {
        pool.install(|| {
            check_finite(values)?;
            match n_dim {
                2 => run::<2>(values, kernel, tolerance, compute_dof_grad),
                _ => run::<3>(values, kernel, tolerance, compute_dof_grad),
            }
        })
    })?;
    if n >= MIN_COMPRESSED_POINTS && !result.compressed {
        let message = format!(
            "H2 summed over all pairs of points, which takes time quadratic in their number: the embedding \
             has no extent, or more than {MAX_COINCIDENT_POINTS} points in one place."
        );
        PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), &CString::new(message)?, 1)?;
    }
    Ok(result)
}

/// Raise a ValueError if H2 does not support embeddings of `n_dim` dimensions or this
/// tolerance.
#[pyfunction]
fn check_settings(n_dim: usize, tolerance: f64) -> PyResult<()> {
    check_dimension(n_dim)?;
    check_tolerance(tolerance)
}

/// The repulsion on each point divided by the normalization Z, Z, the repulsive term of the
/// gradient of the degrees of freedom, which is 0 unless `compute_dof_grad`, and whether the
/// sums came from an H2 matrix.
///
/// The result does not depend on the number of threads.
#[pyfunction]
#[pyo3(signature = (embedding, dof=1.0, tolerance=1e-3, num_threads=1, compute_dof_grad=false))]
fn repulsion<'py>(
    py: Python<'py>,
    embedding: PyReadonlyArray2<'py, f64>,
    dof: f64,
    tolerance: f64,
    num_threads: usize,
    compute_dof_grad: bool,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64, f64, bool)> {
    let r = evaluate(py, &embedding, dof, tolerance, num_threads, compute_dof_grad)?;
    let force = r.force.to_pyarray(py).reshape([embedding.shape()[0], embedding.shape()[1]])?;
    Ok((force, r.z, r.dof_term, r.compressed))
}

/// Subtract the repulsion on each point divided by Z from `gradient`, as the other
/// negative-gradient estimates of openTSNE do. Return Z and the repulsive term of the gradient
/// of the degrees of freedom, which is 0 unless `compute_dof_grad`.
#[pyfunction]
#[pyo3(signature = (embedding, gradient, dof=1.0, tolerance=1e-3, num_threads=1, compute_dof_grad=false))]
fn estimate_negative_gradient_h2(
    py: Python,
    embedding: PyReadonlyArray2<f64>,
    mut gradient: PyReadwriteArray2<f64>,
    dof: f64,
    tolerance: f64,
    num_threads: usize,
    compute_dof_grad: bool,
) -> PyResult<(f64, f64)> {
    check_gradient(&gradient, &embedding)?;
    let gradient = contiguous(&mut gradient)?;
    let r = evaluate(py, &embedding, dof, tolerance, num_threads, compute_dof_grad)?;
    for (gradient, force) in gradient.iter_mut().zip(&r.force) {
        *gradient -= force;
    }
    Ok((r.z, r.dof_term))
}

enum AnyReference {
    Two(Reference<2>),
    Three(Reference<3>),
}

/// An embedding that new points are optimized against, and its H2 tree. It holds its own copy
/// of the points and never changes, so that evaluations, threads and copies of an embedding
/// can share it.
#[pyclass(frozen, module = "openTSNE._h2")]
struct H2Reference(AnyReference);

#[pymethods]
impl H2Reference {
    #[new]
    #[pyo3(signature = (reference, dof, tolerance=1e-3, num_threads=1))]
    fn new(
        py: Python,
        reference: PyReadonlyArray2<f64>,
        dof: f64,
        tolerance: f64,
        num_threads: usize,
    ) -> PyResult<Self> {
        let n_dim = reference.shape()[1];
        check_dimension(n_dim)?;
        check_tolerance(tolerance)?;
        let kernel = kernel(dof)?;
        if reference.shape()[0] == 0 {
            return Err(invalid("Invalid H2 reference shape: no points."));
        }
        let values = coordinates(&reference)?;
        let pool = pool(num_threads)?;
        py.detach(|| {
            pool.install(|| {
                check_finite(values)?;
                Ok(Self(match n_dim {
                    2 => AnyReference::Two(
                        Reference::new(as_points(values), kernel, tolerance).map_err(failed)?,
                    ),
                    _ => AnyReference::Three(
                        Reference::new(as_points(values), kernel, tolerance).map_err(failed)?,
                    ),
                }))
            })
        })
    }

    fn __deepcopy__<'py>(slf: PyRef<'py, Self>, _memo: Bound<'py, PyAny>) -> PyRef<'py, Self> {
        slf
    }

    /// Whether the far field is compressed. Otherwise sums run over all points.
    #[getter]
    fn compressed(&self) -> bool {
        match &self.0 {
            AnyReference::Two(r) => r.is_compressed(),
            AnyReference::Three(r) => r.is_compressed(),
        }
    }

    /// The order of the polynomials that stand for the far field in each box, or 0 where the
    /// kernel falls too fast for any.
    #[getter]
    fn order(&self) -> usize {
        match &self.0 {
            AnyReference::Two(r) => r.order(),
            AnyReference::Three(r) => r.order(),
        }
    }

    /// Whether this was built from exactly these coordinates and settings.
    fn matches(&self, reference: PyReadonlyArray2<f64>, dof: f64, tolerance: f64) -> PyResult<bool> {
        let (values, kernel) = (coordinates(&reference)?, kernel(dof)?);
        Ok(match (&self.0, reference.shape()[1]) {
            (AnyReference::Two(r), 2) => r.matches(as_points(values), kernel, tolerance),
            (AnyReference::Three(r), 3) => r.matches(as_points(values), kernel, tolerance),
            _ => false,
        })
    }

    /// Subtract the repulsion of the reference on each point of `embedding` from `gradient`,
    /// each divided by the point's own normalization. Return the sum of these.
    #[pyo3(signature = (embedding, gradient, num_threads=1))]
    fn subtract(
        &self,
        py: Python,
        embedding: PyReadonlyArray2<f64>,
        mut gradient: PyReadwriteArray2<f64>,
        num_threads: usize,
    ) -> PyResult<f64> {
        check_gradient(&gradient, &embedding)?;
        let n_dim = match self.0 {
            AnyReference::Two(_) => 2,
            AnyReference::Three(_) => 3,
        };
        if embedding.shape()[1] != n_dim {
            return Err(invalid("Invalid H2 query shape: its dimensions are not those of the reference."));
        }
        let values = coordinates(&embedding)?;
        let gradient = contiguous(&mut gradient)?;
        let pool = pool(num_threads)?;

        fn run<const D: usize>(
            reference: &Reference<D>,
            values: &[f64],
            gradient: &mut [f64],
        ) -> PyResult<f64> {
            let sums = reference.sums(as_points(values));
            // A point so far out that all its kernel values underflow has no Z and no force
            if !sums.iter().all(|(z, _)| z.is_finite() && *z >= 0.0) {
                return Err(PyRuntimeError::new_err("H2 requires finite query normalizations."));
            }
            for (gradient, (z, force)) in gradient.as_chunks_mut::<D>().0.iter_mut().zip(&sums) {
                for (gradient, force) in gradient.iter_mut().zip(force) {
                    *gradient -= force / (z + f64::EPSILON);
                }
            }
            Ok(sums.iter().map(|(z, _)| z).sum())
        }
        py.detach(|| {
            pool.install(|| {
                check_finite(values)?;
                match &self.0 {
                    AnyReference::Two(r) => run(r, values, gradient),
                    AnyReference::Three(r) => run(r, values, gradient),
                }
            })
        })
    }
}

#[pymodule]
mod _h2 {
    #[pymodule_export]
    use super::{H2Reference, check_settings, estimate_negative_gradient_h2, repulsion};
}
