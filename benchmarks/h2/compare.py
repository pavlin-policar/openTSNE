"""Compare a built openTSNE with a recursive tsne-h2pack-python checkout.

Run `python benchmarks/h2/compare.py PATH_TO_CHECKOUT` with openTSNE installed.
The reference needs a BLAS, Accelerate or OpenBLAS, and runs in a separate process with
strict floating point arithmetic. The comparison covers fresh forces, not optimizer
schedules.

Run it from the root of the openTSNE checkout, or with openTSNE installed. Where both
sum over all pairs, they agree to rounding. Through an H2 matrix they agree to 3 times
its tolerance, as two approximations that each keep to it: openTSNE draws the candidates
for the proxy points from a generator of its own, which selects other proxy points. Up to
that change (openTSNE 42966fb) the two agreed to rounding there as well.
"""
import ctypes as ct
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
PIN = "4afb89c281bef048f1452b943c07ed4cc43ab374"
REPEATS = 3
# Largest relative difference from the reference without an H2 matrix. Z and the force get
# more room: the reference subtracts two nearly equal sums.
ROUNDING = {'s': 1e-9, 'z': 1e-6, 'force': 1e-6}


# In place of H2Pack's own wrapper, which knows neither Accelerate nor a BLAS of which the
# thread count is left alone
BLAS_ADAPTER = """
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
typedef enum CBLAS_TRANSPOSE CBLAS_TRANSPOSE;
typedef enum CBLAS_ORDER CBLAS_LAYOUT;
#else
#include <cblas.h>
#endif
#define BLAS_SET_NUM_THREADS(n) ((void)(n))
#define sparse_matrix_destroy tsne_sparse_matrix_destroy
"""


def build(root, library):
    def git(*args):
        return subprocess.check_output(['git', '-C', root, *args], text=True).strip()

    if git('rev-parse', 'HEAD') != PIN or git('status', '--porcelain', '-uno'):
        raise ValueError(f'Expected an unmodified recursive checkout of {PIN}')
    h2 = root / 'H2Pack/src'
    sources = [h2 / (name + '.c') for name in (
        'DAG_task_queue', 'H2Pack_ID_compress', 'H2Pack_aux_structs', 'H2Pack_build',
        'H2Pack_gen_proxy_point', 'H2Pack_matvec', 'H2Pack_partition', 'H2Pack_typedef',
        'H2Pack_utils', 'utils')]
    sources += [root / 'src' / (name + '.c') for name in (
        'tsne_h2_matmul', 'tsne_kernels', 'tsne_utils', 'tsne_reorder')]
    # Accelerate and tsne_utils.c both declare sparse_matrix_destroy.
    adapter = library.with_suffix('.h')
    adapter.write_text(BLAS_ADAPTER)
    flags = ['-std=gnu11', '-O3', '-fno-fast-math', '-ffp-contract=off', '-fPIC',
             '-I' + str(root / 'include'), '-I' + str(root / 'src'), '-I' + str(h2),
             '-D__LINALG_LIB_WRAPPER_H__', '-include', str(adapter)]
    if platform.system() == 'Darwin':
        omp = subprocess.check_output(['brew', '--prefix', 'libomp'], text=True).strip()
        flags += ['-Xpreprocessor', '-fopenmp', '-I' + omp + '/include']
        libs = ['-L' + omp + '/lib', '-Wl,-rpath,' + omp + '/lib', '-lomp', '-framework', 'Accelerate']
    else:
        flags += ['-fopenmp', '-I/usr/include/openblas']
        libs = ['-lopenblas', '-lm']
    if not ('AZURE_BUILD' in os.environ or 'CONDA_BUILD' in os.environ):
        flags.append('-mcpu=native' if platform.machine() in ('arm64', 'aarch64') else '-march=native')
    subprocess.run([os.environ.get('CC', 'cc'), '-shared', *flags, HERE / 'reference.c',
                    *sources, *libs, '-o', library], check=True, timeout=120)


def cases():
    for n, d, tol, scale in [(127, 3, .03, 1), (1999, 2, .01, 1), (2000, 2, .01, 1),
                              (3000, 3, .03, 1), (4097, 2, .01, 1), (4097, 2, .0001, 1),
                              (4097, 2, .01, 1024), (2401, 2, .01, 2**-16)]:
        y = np.random.default_rng(42).integers(-1024, 1024, (n, d)) * (scale / 128)
        yield f'{n}_{d}_{tol}_{scale}', y, tol
    from sklearn.datasets import load_digits
    x = load_digits().data
    projection = np.random.default_rng(42).integers(-8, 9, (x.shape[1], 2))
    yield 'digits', np.vstack((x, x[:300])) @ projection / 128, .01


def reference(directory):
    lib = ct.CDLL(str(directory / 'ref.so'))
    arr = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    lib.reference.argtypes = [ct.c_int, ct.c_int, ct.c_double, arr, arr, arr, arr, arr,
                              np.ctypeslib.ndpointer(np.int32), ct.c_int]
    for name, y, tol in cases():
        n, d = y.shape
        f = np.zeros((REPEATS, d, n))
        z = np.empty(REPEATS)
        s = np.empty((REPEATS, n))
        v = np.empty_like(f)
        used = np.empty(REPEATS, dtype=np.int32)
        if lib.reference(n, d, tol, y.T.copy(), f, z, s, v, used, REPEATS):
            raise RuntimeError(name)
        np.savez(directory / name, s=s, v=v.transpose(0, 2, 1), z=z,
                 force=f.transpose(0, 2, 1), used=used.astype(bool))


def compare(directory):
    from openTSNE import _h2
    print('openTSNE', _h2.__file__, 'reference', PIN, flush=True)
    count = failures = 0
    largest = 0.0
    for name, y, tol in cases():
        evaluator = _h2.H2Repulsion(y.shape[1], tolerance=tol)
        with np.load(directory / (name + '.npz')) as ref:
            worst = 0.0
            for i in range(REPEATS):
                f, z, s, used = evaluator.repulsion(y)
                if used != (len(y) >= 2000) or used != ref['used'][i]:
                    raise AssertionError(f'{name}: wrong evaluation path')
                for key, actual in [('s', s), ('z', z), ('force', f)]:
                    expected = ref[key][i]
                    if not np.isfinite(actual).all() or np.shape(actual) != expected.shape:
                        raise AssertionError((name, key))
                    difference = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
                    if not difference <= (3 * tol if used else ROUNDING[key]):
                        print(name, i, key, 'relative difference', difference)
                        failures += 1
                    worst = max(worst, difference)
                    count += 1
        largest = max(largest, worst)
        print(f"{name} {'H2' if used else 'direct'}: largest relative difference {worst:.1e}", flush=True)
    print(f'{count} comparisons, {failures} failures, largest relative difference {largest:.1e}')
    if not count or failures:
        raise SystemExit(1)


if __name__ == '__main__':
    if sys.argv[1] == '--reference':
        reference(Path(sys.argv[2]))
    else:
        with tempfile.TemporaryDirectory() as work:
            build(Path(sys.argv[1]).resolve(), Path(work) / 'ref.so')
            subprocess.run([sys.executable, __file__, '--reference', work], check=True,
                           env=dict(os.environ, TMPDIR=work, TSNE_H2PACK_CACHE_DIR=work,
                                    OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'), timeout=180)
            compare(Path(work))
