import os
import subprocess
import sys
import unittest

import numpy as np

import openTSNE
from openTSNE import _tsne
from openTSNE.quad_tree import QuadTree


class TestBarnesHutAgainstAllPairs(unittest.TestCase):
    """At theta 0 Barnes-Hut opens every internal node, so the repulsive force
    it returns is the sum over the leaves. Every point inserted into the tree
    must reach a leaf and stay counted there, also when it lies within the
    tree's duplicate threshold of other points or of a node's center of mass.

    Z must leave out each point's pairing with itself, also when other points
    share its leaf, and count every other pair.

    """

    @staticmethod
    def all_pairs(y, dof):
        """The force sum_j w_ij / b_ij (y_i - y_j) and Z = sum_{i != j} w_ij,
        where b_ij = 1 + |y_i - y_j|^2 / dof and w_ij = b_ij^-dof."""
        diff = y[:, None, :] - y[None, :, :]
        b = 1 + (diff ** 2).sum(axis=2) / dof
        w = b ** -dof
        # The diagonal entries of w are exactly 1
        return np.einsum("ij,ijd->id", w / b, diff), w.sum() - len(y)

    @staticmethod
    def bh(y, dof):
        gradient = np.zeros_like(y)
        sum_q, _ = _tsne.estimate_negative_gradient_bh(
            QuadTree(y), y, gradient, theta=0, dof=dof
        )
        return gradient, sum_q

    def cases(self):
        for n_dims in (1, 2, 3):
            for name, y in self.layouts(n_dims):
                y = np.ascontiguousarray(y)
                for dof in (1, 0.7):
                    yield dict(n_dims=n_dims, layout=name, dof=dof), y, dof

    def layouts(self, n_dims):
        rs = np.random.RandomState(0)
        # The spread of the PCA initialization: neighbors are closer than 1e-6
        yield "tiny", rs.normal(0, 1e-4, (2000, n_dims))
        # Exact duplicates at an ordinary scale, in random order
        sites = rs.normal(0, 5, (300, n_dims))
        duplicates = np.repeat(sites, rs.randint(1, 5, 300), axis=0)
        yield "duplicates", rs.permutation(duplicates)

    def test_theta_zero_force_matches_all_pairs(self):
        for params, y, dof in self.cases():
            with self.subTest(**params):
                expected, _ = self.all_pairs(y, dof)
                gradient, sum_q = self.bh(y, dof)
                # The gradient is the negative of the force, divided by sum_q
                actual = -gradient * sum_q
                error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
                self.assertLess(error, 1e-10)

    def test_theta_zero_z_and_gradient_match_all_pairs(self):
        for params, y, dof in self.cases():
            with self.subTest(**params):
                force, z = self.all_pairs(y, dof)
                gradient, sum_q = self.bh(y, dof)
                self.assertLess(abs(sum_q / z - 1), 1e-10)
                expected = -force / z
                error = np.linalg.norm(gradient - expected) / np.linalg.norm(expected)
                self.assertLess(error, 1e-10)


def reference_barnes_hut(y, theta, dof):
    """Barnes-Hut written from its definition, over sets of points instead of a
    stored tree. Returns the normalized negative gradient and Z."""
    center = (y.max(axis=0) + y.min(axis=0)) / 2
    side = np.ptp(y, axis=0).max()
    tolerance = max(1e-9 * side, 64 * np.finfo(float).eps * np.abs(y).max())
    force, z = np.zeros_like(y), np.zeros(len(y))

    def visit(members, queries, center, side):
        """Add the forces of a box, with its member points, on the queries."""
        center_of_mass = y[members].mean(axis=0)
        is_leaf = np.all(np.abs(y[members] - center_of_mass) < tolerance)
        diff = y[queries] - center_of_mass
        # The implementation adds the machine epsilon to all squared distances
        sq_distance = np.finfo(float).eps + (diff ** 2).sum(axis=1)

        summarized = is_leaf | (side < theta * np.sqrt(sq_distance))
        i, diff = queries[summarized], diff[summarized]
        b = 1 + sq_distance[summarized] / dof
        force[i] -= len(members) * (b ** (-dof - 1))[:, None] * diff
        # A leaf the point is in counts all of its points but the point itself
        is_own = is_leaf & np.all(np.abs(diff) < tolerance, axis=1)
        z[i] += (len(members) - is_own) * b ** -dof

        opened = queries[~summarized]
        if len(opened) == 0:
            return
        upper = y[members] > center
        for corner in np.unique(upper, axis=0):
            child = members[np.all(upper == corner, axis=1)]
            visit(child, opened, center + np.where(corner, side, -side) / 4, side / 2)

    everything = np.arange(len(y))
    visit(everything, everything, center, side)
    return force / z.sum(), z.sum()


class TestBarnesHut(unittest.TestCase):
    """The tree is built by sorting the points, and the gradient visits them in
    that order. Neither may show in the results.

    """

    def layouts(self):
        for n_dims in (1, 2, 3, 4):
            rs = np.random.RandomState(0)
            y = rs.normal(0, 3, (300, n_dims))
            for scale in (1e-8, 1, 1e8):
                yield f"scale {scale} {n_dims}d", y * scale
            yield f"duplicates {n_dims}d", np.vstack([y, y[rs.permutation(300)]])
            near = y + rs.uniform(-1e-10, 1e-10, y.shape)
            yield f"near duplicates {n_dims}d", np.vstack([y, near])
            narrow = y.copy()
            narrow[:, 0] *= 1e-3
            yield f"narrow {n_dims}d", narrow
            yield f"identical {n_dims}d", np.full((300, n_dims), 0.7)
            yield f"single {n_dims}d", y[:1]

    @staticmethod
    def bh(tree, y, num_threads=1, **kwargs):
        gradient = np.zeros_like(y)
        sum_q, _ = _tsne.estimate_negative_gradient_bh(
            tree, y, gradient, dof=0.7, num_threads=num_threads, **kwargs
        )
        return gradient, sum_q

    def test_matches_reference_implementation(self):
        for name, y in self.layouts():
            if len(y) == 1:
                continue  # Z is zero
            y = np.ascontiguousarray(y)
            for theta in (0.2, 0.5, 1):
                with self.subTest(layout=name, theta=theta):
                    expected, expected_z = reference_barnes_hut(y, theta, dof=0.7)
                    gradient, z = self.bh(QuadTree(y), y, theta=theta)
                    self.assertLess(abs(z / expected_z - 1), 1e-10)
                    # The force between identical points is zero up to rounding
                    scale = np.linalg.norm(expected) + 1e-6
                    error = np.linalg.norm(gradient - expected)
                    self.assertLess(error / scale, 1e-9)

    def test_each_point_gets_its_own_result(self):
        """Evaluating one point at a time leaves nothing to reorder."""
        for name, y in self.layouts():
            y = np.ascontiguousarray(y)
            tree = QuadTree(y)
            # As many points as in the tree, so they are visited in its order
            # even where they are not the tree's points
            for where, points in [("in tree", y), ("outside", 50 - 2 * y)]:
                singles = [
                    self.bh(tree, points[i:i + 1], pairwise_normalization=False)
                    for i in range(len(points))
                ]
                expected = np.vstack([gradient for gradient, _ in singles])
                for num_threads in (1, 3):
                    with self.subTest(
                        layout=name, points=where, num_threads=num_threads
                    ):
                        gradient, _ = self.bh(
                            tree, points, num_threads, pairwise_normalization=False
                        )
                        np.testing.assert_array_equal(gradient, expected)


class TestParallelBuild(unittest.TestCase):
    """Large trees are built by several threads, which may not show."""

    def test_same_tree_for_any_number_of_threads(self):
        for n_dims in (1, 2, 3, 4):
            rs = np.random.RandomState(0)
            y = rs.normal(0, 3, (6000, n_dims))
            clusters = rs.randint(0, 5, (6000, 1)) * 100 + y * 0.01
            for name, data in [
                ("one cluster", y),
                ("clusters", clusters),
                ("outlier", np.vstack([y, np.full((1, n_dims), 1e6)])),
                ("duplicates", y[rs.randint(0, 100, 6000)]),
                ("identical", np.full((6000, n_dims), 0.7)),
            ]:
                data = np.ascontiguousarray(data)
                points = data[::20].copy()
                results = []
                for num_threads in (1, 2, 3, 8):
                    tree = QuadTree(data, num_threads=num_threads)
                    # A large theta reads the top of the tree, a small one the leaves
                    results.append([
                        TestBarnesHut.bh(tree, points, theta=theta)
                        for theta in (0.1, 0.5, 2)
                    ])
                for num_threads, result in zip((2, 3, 8), results[1:]):
                    with self.subTest(
                        layout=name, n_dims=n_dims, num_threads=num_threads
                    ):
                        for (gradient, z), (expected, expected_z) in zip(
                            result, results[0]
                        ):
                            np.testing.assert_array_equal(gradient, expected)
                            self.assertEqual(z, expected_z)

    def test_no_points(self):
        with self.assertRaises(ValueError):
            QuadTree(np.empty((0, 2)))


class TestQuadTreeCoincidentPoints(unittest.TestCase):
    """Coincident points must end up in one leaf instead of splitting it again
    and again. When all points coincide, the root box has no extent and cannot
    separate anything, so the tree terminates only if each new copy is judged
    close to the center of mass the earlier copies left behind.

    A runaway split overflows the stack and kills the process, so the trees are
    built in a subprocess, which prints each case before building it.

    """

    def test_many_identical_points(self):
        # Enough copies that a running mean of the form (c * n + p) / (n + 1)
        # drifts by thousands of ulps away from p. 1e9 + 0.3 has an ulp above
        # 1e-7, so any absolute threshold of 1e-6 is only a few ulps there.
        code = (
            "import numpy as np\n"
            "from openTSNE.quad_tree import QuadTree\n"
            "for value in (3.7, 12345.678, 1e9 + 0.3):\n"
            "    for n_dims in (1, 2, 3):\n"
            "        print(f'value={value!r}, n_dims={n_dims}', flush=True)\n"
            "        QuadTree(np.full((200_000, n_dims), value))\n"
            "print('done')\n"
        )
        package_root = os.path.dirname(os.path.dirname(openTSNE.__file__))
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (package_root, env.get("PYTHONPATH")) if p
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=env, capture_output=True, text=True, timeout=120,
        )
        output = result.stdout + result.stderr[-2000:]
        self.assertEqual(result.returncode, 0, output)
        self.assertEqual(result.stdout.split()[-1], "done", output)


if __name__ == "__main__":
    unittest.main()
