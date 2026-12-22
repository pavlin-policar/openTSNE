//! The C H2Pack that openTSNE vendors, stage by stage, to check the Rust port against.
//!
//! Each stage takes its input as an argument or from the stage before it and exposes what
//! it leaves behind, so that a stage of the port can be compared on the C's own input.
//! Points are dimension-major throughout: all first coordinates, then all second ones.

use std::ffi::{CString, c_char, c_int};
use std::ops::Range;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, PoisonError};

#[repr(C)]
struct Raw {
    _opaque: [u8; 0],
}

unsafe extern "C" {
    fn ref_kernel(
        dim: c_int,
        dof: f64,
        c0: *const f64,
        n0: c_int,
        c1: *const f64,
        n1: c_int,
        w0: *const f64,
        w1: *const f64,
        mat: *mut f64,
    ) -> f64;
    fn ref_root_box(dim: c_int, n: c_int, coord: *const f64, file: *const c_char, out: *mut f64);
    fn ref_generate_proxy_file(
        dim: c_int,
        tol: f64,
        min_width: f64,
        max_width: f64,
        threads: c_int,
        path: *const c_char,
    );
    fn ref_partition(
        dim: c_int,
        n: c_int,
        coord: *const f64,
        root_box: *const f64,
        max_points: c_int,
        min_width: f64,
        dof: f64,
        tol: f64,
        threads: c_int,
    ) -> *mut Raw;
    fn ref_proxies(r: *mut Raw, path: *const c_char, threads: c_int);
    fn ref_build(r: *mut Raw, threads: c_int);
    fn ref_product(
        r: *mut Raw,
        nv: c_int,
        x: *const f64,
        y: *mut f64,
        sum: *mut f64,
        threads: c_int,
    ) -> c_int;
    fn ref_free(r: *mut Raw);
    fn ref_sizes(r: *const Raw, out: *mut c_int);
    fn ref_ints(r: *const Raw, which: c_int, len: *mut usize) -> *const c_int;
    fn ref_coords(r: *const Raw, len: *mut usize) -> *const f64;
    fn ref_boxes(r: *const Raw, len: *mut usize) -> *const f64;
    fn ref_skeleton(r: *const Raw, node: c_int, len: *mut usize) -> *const c_int;
    fn ref_matrix(
        r: *const Raw,
        which: c_int,
        i: c_int,
        nrow: *mut c_int,
        ncol: *mut c_int,
        ld: *mut c_int,
    ) -> *const f64;
}

/// H2Pack keeps process-global random and scratch state.
static LOCK: Mutex<()> = Mutex::new(());

fn lock() -> MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn c_path(path: &Path) -> CString {
    CString::new(path.to_str().expect("a UTF-8 path")).unwrap()
}

fn int(value: usize) -> c_int {
    value.try_into().expect("H2Pack indexes with int")
}

/// The block of K on two sets of points, row-major.
pub fn kernel(dim: usize, dof: f64, c0: &[f64], c1: &[f64]) -> Vec<f64> {
    let (n0, n1) = (c0.len() / dim, c1.len() / dim);
    let mut mat = vec![0.0; n0 * n1];
    let null = std::ptr::null();
    unsafe {
        ref_kernel(int(dim), dof, c0.as_ptr(), int(n0), c1.as_ptr(), int(n1), null, null, mat.as_mut_ptr())
    };
    mat
}

/// The block of K, and `w0ᵀ M w1` for the kernel M of the gradient of the degrees of freedom.
pub fn kernel_with_dof(
    dim: usize,
    dof: f64,
    c0: &[f64],
    c1: &[f64],
    w0: &[f64],
    w1: &[f64],
) -> (Vec<f64>, f64) {
    let (n0, n1) = (c0.len() / dim, c1.len() / dim);
    assert!(w0.len() == n0 && w1.len() == n1);
    let mut mat = vec![0.0; n0 * n1];
    let sum = unsafe {
        ref_kernel(
            int(dim),
            dof,
            c0.as_ptr(),
            int(n0),
            c1.as_ptr(),
            int(n1),
            w0.as_ptr(),
            w1.as_ptr(),
            mat.as_mut_ptr(),
        )
    };
    (mat, sum)
}

/// The root box: its lower corner, then its widths. With a proxy file, its half-width is
/// the file's smallest one times a power of two.
pub fn root_box(dim: usize, coords: &[f64], proxy_file: Option<&Path>) -> Vec<f64> {
    let mut out = vec![0.0; 2 * dim];
    let path = proxy_file.map(c_path);
    let file = path.as_ref().map_or(std::ptr::null(), |p| p.as_ptr());
    unsafe { ref_root_box(int(dim), int(coords.len() / dim), coords.as_ptr(), file, out.as_mut_ptr()) };
    out
}

/// The box widths that `_h2.pyx` generates proxy points for.
pub const WIDTHS: Range<f64> = 1e-4..1e3;

/// Write the proxy points of dof 1 for boxes of these widths to a new file.
pub fn generate_proxy_file(dim: usize, tolerance: f64, widths: Range<f64>, threads: usize, path: &Path) {
    // The C would take what an existing file holds
    assert!(!path.exists(), "{} exists", path.display());
    let _guard = lock();
    let path = c_path(path);
    unsafe {
        ref_generate_proxy_file(int(dim), tolerance, widths.start, widths.end, int(threads), path.as_ptr())
    };
}

/// The integer arrays of the tree, in the order of `ref_ints` in reference.c.
#[derive(Clone, Copy, Debug)]
pub enum Ints {
    Parent,
    /// 2^dim per node, -1 where there is no child
    Children,
    NChild,
    /// First and last point of each node, both included
    PtCluster,
    NodeLevel,
    NodeHeight,
    LevelNNode,
    /// `n_leaf` entries per level, of which the first `LevelNNode` are set
    LevelNodes,
    HeightNNode,
    HeightNodes,
    /// The original index of each point in tree order
    CoordIdx,
    /// Pairs of nodes whose block is compressed
    FarPairs,
    /// Pairs of leaves whose block is dense
    NearPairs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub n_node: usize,
    pub n_leaf: usize,
    pub max_level: usize,
    pub min_far_level: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub max_points: usize,
    pub min_width: f64,
    pub dof: f64,
    pub tolerance: f64,
    pub threads: usize,
}

/// A row-major matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub nrow: usize,
    pub ncol: usize,
    pub data: Vec<f64>,
}

#[derive(Clone, Copy, PartialEq, PartialOrd, Debug)]
enum Stage {
    Tree,
    Proxies,
    Bases,
}

/// An H2 matrix, as far as its stages have run.
pub struct Reference {
    raw: *mut Raw,
    dim: usize,
    n: usize,
    threads: c_int,
    stage: Stage,
}

impl Reference {
    /// # Panics
    ///
    /// If the tree would be a single box. H2Pack then counts the root's missing parent as
    /// node -1 and writes before the start of an array (`indeg[dst]++` in
    /// `DAG_task_queue_init`). openTSNE sums such layouts directly.
    pub fn partition(dim: usize, coords: &[f64], root_box: &[f64], settings: Settings) -> Self {
        assert!(coords.len().is_multiple_of(dim) && root_box.len() == 2 * dim);
        let n = coords.len() / dim;
        assert!(n > settings.max_points && root_box[dim] > settings.min_width, "a single box");
        let threads = int(settings.threads);
        let _guard = lock();
        let raw = unsafe {
            ref_partition(
                int(dim),
                int(n),
                coords.as_ptr(),
                root_box.as_ptr(),
                int(settings.max_points),
                settings.min_width,
                settings.dof,
                settings.tolerance,
                threads,
            )
        };
        Self { raw, dim, n, threads, stage: Stage::Tree }
    }

    /// Read the proxy points of this tree's levels from the file, and generate and add
    /// those that it lacks.
    pub fn proxies(&mut self, path: &Path) {
        assert_eq!(self.stage, Stage::Tree);
        let _guard = lock();
        unsafe { ref_proxies(self.raw, c_path(path).as_ptr(), self.threads) };
        self.stage = Stage::Proxies;
    }

    pub fn build(&mut self) {
        assert_eq!(self.stage, Stage::Proxies);
        let _guard = lock();
        unsafe { ref_build(self.raw, self.threads) };
        self.stage = Stage::Bases;
    }

    /// K without its diagonal times the columns of `x`, one after the other, in the
    /// original order of the points.
    pub fn product(&self, x: &[f64]) -> Vec<f64> {
        self.multiply(x, std::ptr::null_mut())
    }

    /// The product, and `x₀ᵀ M x₀` for its first column.
    pub fn product_with_dof(&self, x: &[f64]) -> (Vec<f64>, f64) {
        let mut sum = 0.0;
        let y = self.multiply(x, &mut sum);
        (y, sum)
    }

    fn multiply(&self, x: &[f64], sum: *mut f64) -> Vec<f64> {
        assert_eq!(self.stage, Stage::Bases);
        let nv = x.len() / self.n;
        assert!(x.len() == nv * self.n && (1..=4).contains(&nv));
        let mut y = vec![0.0; x.len()];
        let _guard = lock();
        let status = unsafe { ref_product(self.raw, int(nv), x.as_ptr(), y.as_mut_ptr(), sum, self.threads) };
        assert_eq!(status, 0, "the C product failed");
        y
    }

    pub fn sizes(&self) -> Sizes {
        let mut out = [0; 4];
        unsafe { ref_sizes(self.raw, out.as_mut_ptr()) };
        let [n_node, n_leaf, max_level, min_far_level] = out.map(|v| v as usize);
        Sizes { n_node, n_leaf, max_level, min_far_level }
    }

    pub fn ints(&self, which: Ints) -> &[i32] {
        let mut len = 0;
        unsafe {
            let data = ref_ints(self.raw, which as c_int, &mut len);
            slice(data, len)
        }
    }

    /// The points in tree order.
    pub fn coords(&self) -> &[f64] {
        let mut len = 0;
        unsafe {
            let data = ref_coords(self.raw, &mut len);
            slice(data, len)
        }
    }

    /// The lower corner and the widths of each node's box.
    pub fn boxes(&self) -> &[f64] {
        let mut len = 0;
        unsafe {
            let data = ref_boxes(self.raw, &mut len);
            slice(data, len)
        }
    }

    /// The points, in tree order, that stand for a node in the far field.
    pub fn skeleton(&self, node: usize) -> &[i32] {
        assert!(self.stage == Stage::Bases && node < self.sizes().n_node);
        let mut len = 0;
        unsafe {
            let data = ref_skeleton(self.raw, int(node), &mut len);
            slice(data, len)
        }
    }

    pub fn basis(&self, node: usize) -> Matrix {
        assert!(self.stage == Stage::Bases && node < self.sizes().n_node);
        self.matrix(0, node)
    }

    /// The proxy points of a level, relative to the center of a box: dim rows.
    pub fn proxy_points(&self, level: usize) -> Matrix {
        assert!(self.stage >= Stage::Proxies && level <= self.sizes().max_level);
        let m = self.matrix(1, level);
        assert!(m.ncol == 0 || m.nrow == self.dim);
        m
    }

    fn matrix(&self, which: c_int, i: usize) -> Matrix {
        let (mut nrow, mut ncol, mut ld) = (0, 0, 0);
        let data = unsafe { ref_matrix(self.raw, which, int(i), &mut nrow, &mut ncol, &mut ld) };
        let (nrow, ncol, ld) = (nrow as usize, ncol as usize, ld as usize);
        let mut out = Vec::with_capacity(nrow * ncol);
        if ncol > 0 {
            for row in 0..nrow {
                out.extend_from_slice(unsafe { std::slice::from_raw_parts(data.add(row * ld), ncol) });
            }
        }
        Matrix { nrow, ncol, data: out }
    }
}

impl Drop for Reference {
    fn drop(&mut self) {
        let _guard = lock();
        unsafe { ref_free(self.raw) };
    }
}

unsafe fn slice<'a, T>(data: *const T, len: usize) -> &'a [T] {
    if len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(data, len) } }
}
