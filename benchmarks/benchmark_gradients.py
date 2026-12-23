"""Time and error of one evaluation of the repulsive forces by each method.

The layouts are clusters as in a converged embedding. Errors are those of all forces
together, relative to sums over all pairs for a sample of the points. A fit also takes
time for the affinities and the attractive forces, which are the same for all methods, so
its speedup is smaller than that of the evaluations here.

    python benchmarks/benchmark_gradients.py --n-samples 10000 100000 --n-jobs 8
"""
import argparse
from time import perf_counter

import numpy as np

from openTSNE import _h2, _tsne
from openTSNE.quad_tree import QuadTree

FFT_PARAMS = {
    "n_interpolation_points": 3,
    "min_num_intervals": 50,
    "ints_in_interval": 1,
    "max_num_intervals": 1000,
}


def layout(n_samples, n_dims, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=25, size=(30, n_dims))
    return centers[rng.integers(30, size=n_samples)] + rng.normal(scale=3, size=(n_samples, n_dims))


def exact_forces(y, rows, dof):
    """The forces on some points before normalization."""
    forces = np.empty((len(rows), y.shape[1]))
    for i, row in enumerate(rows):
        difference = y[row] - y
        base = 1 + (difference**2).sum(axis=1) / dof
        forces[i] = base ** -(dof + 1) @ difference
    return forces


def run_bh(y, gradient, dof, n_jobs):
    return _tsne.estimate_negative_gradient_bh(
        QuadTree(y), y, gradient, theta=0.5, dof=dof, num_threads=n_jobs
    )[0]


def run_fft(y, gradient, dof, n_jobs):
    if y.shape[1] == 1:
        return _tsne.estimate_negative_gradient_fft_1d(
            y.ravel(), gradient.ravel(), **FFT_PARAMS, dof=dof, num_threads=n_jobs
        )[0]
    return _tsne.estimate_negative_gradient_fft_2d(
        y, gradient, **FFT_PARAMS, dof=dof, num_threads=n_jobs
    )[0]


def run_h2(y, gradient, dof, n_jobs):
    return _h2.estimate_negative_gradient_h2(y, gradient, dof=dof, num_threads=n_jobs)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-samples", type=int, nargs="+", default=[10_000, 50_000])
    parser.add_argument("--n-dims", type=int, nargs="+", default=[1, 2, 3], choices=[1, 2, 3])
    parser.add_argument("--dof", type=float, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    print(f"{'points':>9} {'dims':>4}  {'method':6} {'median':>10} {'fastest':>10} {'error':>9}")
    for n_dims in args.n_dims:
        methods = {"bh": run_bh, "fft": run_fft, "h2": run_h2}
        if n_dims == 3:
            del methods["fft"]
        for n_samples in args.n_samples:
            y = layout(n_samples, n_dims)
            rows = np.random.default_rng(1).choice(n_samples, min(n_samples, 1000), replace=False)
            expected = exact_forces(y, rows, args.dof)
            times = {name: [] for name in methods}
            errors = {}
            # In turns, so that other load on the machine hits all methods. The first
            # round is a warm-up
            for repeat in range(args.repeats + 1):
                for name, run in methods.items():
                    gradient = np.zeros_like(y)
                    start = perf_counter()
                    z = run(y, gradient, args.dof, args.n_jobs)
                    if repeat > 0:
                        times[name].append(perf_counter() - start)
                    # The gradient is the negative force divided by the normalization
                    errors[name] = np.linalg.norm(gradient[rows] * z + expected)
            for name, seconds in times.items():
                error = errors[name] / np.linalg.norm(expected)
                print(
                    f"{n_samples:9} {n_dims:4}  {name:6} {np.median(seconds) * 1e3:7.1f} ms"
                    f" {min(seconds) * 1e3:7.1f} ms {error:9.4%}"
                )


if __name__ == "__main__":
    main()
