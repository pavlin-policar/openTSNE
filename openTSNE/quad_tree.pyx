# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: language_level=3
"""Implements a quad/oct-tree space partitioning algorithm primarily used in
efficiently estimating the t-SNE negative gradient. Lowers the time complexity
from the naive O(n^2) to O(n * log(n)).

Notes
-----
I list here several implementation details. Many of these improve efficiency.

  - The tree is built by sorting the points along a Morton (Z-order) curve,
    which visits the children of a node one after the other, at every level.
    The points of every node are then one contiguous run of the sorted points.
    Sorting and building are the same recursion: a node groups its run by child,
    and each child does the same with its part.

  - The nodes are stored in one array, in the order in which a depth-first
    traversal visits them, which is also the order the recursion creates them
    in. Every node knows where its subtree ends, so a traversal is a single loop
    that moves forward through memory: it steps to the next node to open a node,
    and jumps to the end of the subtree to skip it. Empty nodes are not stored.

  - Structs do not support memoryviews, therefore pointers must be used.

  - Prefer pointers over memoryviews where speed is essential. Memoryview
    indexing and slicing is slow compared to raw memory access. We can easily
    convert a memory view to a pointer like so: `&mv[0]` however care must be
    taken to ensure the memoryview is a C contigous array. This can be ensured
    by the type declaration `double[:, ::1]` for 2d arrays.

References
----------
.. [1] Van Der Maaten, Laurens. "Accelerating t-SNE using tree-based
   algorithms." Journal of machine learning research 15.1 (2014): 3221-3245.

"""
cimport numpy as cnp
cnp.import_array()
import numpy as np
from cpython.mem cimport PyMem_Realloc, PyMem_Free
from libc.float cimport DBL_EPSILON, DBL_MIN
from libc.string cimport memcpy


cdef extern from "math.h":
    double fabs(double x) nogil


# The tolerance stops nodes from splitting at a depth of about 30. The limit only
# guards against coordinates that are not finite.
cdef Py_ssize_t MAX_DEPTH = 40


cdef inline bint is_close(
    double * a, double * b, Py_ssize_t n_dims, double eps
) noexcept nogil:
    cdef Py_ssize_t d
    for d in range(n_dims):
        if fabs(a[d] - b[d]) >= eps:
            return False
    return True


cdef inline Py_ssize_t get_child_idx_for(
    double * center, double * point, Py_ssize_t n_dims
) noexcept nogil:
    cdef Py_ssize_t idx = 0, d

    for d in range(n_dims):
        idx |= (point[d] > center[d]) << d

    return idx


cdef class QuadTree:
    def __cinit__(self, double[:, ::1] data):
        cdef:
            Py_ssize_t num_points = data.shape[0], n_dims = data.shape[1]
            double[:] x_min = np.min(data, axis=0)
            double[:] x_max = np.max(data, axis=0)
            double length = 0, max_abs = 0
            Py_ssize_t[::1] buffer = np.empty(num_points, dtype=np.intp)
            # Every level of the recursion keeps the center of its node, and
            # where the points of each child end
            double[:, ::1] centers = np.empty((MAX_DEPTH + 1, n_dims))
            Py_ssize_t[:, ::1] child_ends = np.empty(
                (MAX_DEPTH + 1, 1 << n_dims), dtype=np.intp
            )
            Py_ssize_t d

        for d in range(n_dims):
            centers[0, d] = (x_max[d] + x_min[d]) / 2
            length = max(length, x_max[d] - x_min[d])
            max_abs = max(max_abs, fabs(x_min[d]), fabs(x_max[d]))

        # Points closer than the tolerance in every coordinate share a leaf.
        # It scales with the layout, so the tree resolves a layout spanning
        # 1e-3 as finely as one spanning 1e3, and a leaf splits at most about
        # 30 times before it is narrower than the tolerance. Below 64 ulps of
        # the coordinates the box centers can no longer be computed reliably, so
        # the tolerance never goes below that, and never to zero, which would
        # leave identical points at the origin splitting forever.
        self.tolerance = max(1e-9 * length, 64 * DBL_EPSILON * max_abs, DBL_MIN)

        self.n_dims = n_dims
        self.order = np.arange(num_points, dtype=np.intp)
        self._build_subtree(
            &data[0, 0],
            &self.order[0],
            &buffer[0],
            num_points,
            0,
            length,
            &centers[0, 0],
            &child_ends[0, 0],
        )

    cdef void _build_subtree(
        self,
        double * points,
        Py_ssize_t * order,
        Py_ssize_t * buffer,
        Py_ssize_t num_points,
        Py_ssize_t depth,
        double length,
        double * center,
        Py_ssize_t * child_ends,
    ):
        """Append a node with the given points, followed by its subtree.

        ``order`` holds the indices of the points, and is sorted along the
        Morton curve. ``buffer`` is scratch space of the same size. ``center``
        and ``child_ends`` are followed by the space for the levels below.
        """
        cdef:
            Py_ssize_t n_dims = self.n_dims
            Py_ssize_t num_children = 1 << n_dims
            Py_ssize_t node = self._append_node(length * length)
            Py_ssize_t i, d, child, start, count
            double * child_center = center + n_dims
            double * point

        # Points that lie within the tolerance of the center of mass of those
        # before them share a leaf. A node narrower than the tolerance therefore
        # never splits, which bounds the depth of the tree when points coincide
        for i in range(num_points):
            point = &points[order[i] * n_dims]
            if i > 0 and depth < MAX_DEPTH and not is_close(
                &self.centers_of_mass[node * n_dims], point, n_dims, self.tolerance
            ):
                break
            self._add_to_node(node, point, 1)
        else:
            self.nodes[node].next = self.num_nodes
            return

        # Group the points by child with a counting sort. Filling each child's
        # part of the buffer moves its entry from where the part starts to
        # where it ends
        for child in range(num_children):
            child_ends[child] = 0
        for i in range(num_points):
            child = get_child_idx_for(center, &points[order[i] * n_dims], n_dims)
            child_ends[child] += 1
        start = 0
        for child in range(num_children):
            count = child_ends[child]
            child_ends[child] = start
            start += count
        for i in range(num_points):
            child = get_child_idx_for(center, &points[order[i] * n_dims], n_dims)
            buffer[child_ends[child]] = order[i]
            child_ends[child] += 1
        memcpy(order, buffer, num_points * sizeof(Py_ssize_t))

        start = 0
        for child in range(num_children):
            count = child_ends[child] - start
            if count > 0:
                for d in range(n_dims):
                    if child & (1 << d):
                        child_center[d] = center[d] + length / 4
                    else:
                        child_center[d] = center[d] - length / 4
                self._build_subtree(
                    points,
                    order + start,
                    buffer,
                    count,
                    depth + 1,
                    length / 2,
                    child_center,
                    child_ends + num_children,
                )
            start += count
        self.nodes[node].next = self.num_nodes

        # Summarize the node from its children
        self.nodes[node].num_points = 0
        child = node + 1
        while child < self.num_nodes:
            self._add_to_node(
                node,
                &self.centers_of_mass[child * n_dims],
                self.nodes[child].num_points,
            )
            child = self.nodes[child].next

    cdef Py_ssize_t _append_node(self, double sq_length) except -1:
        cdef:
            Py_ssize_t node = self.num_nodes, capacity, d
            void * nodes
            void * centers_of_mass

        if node == self.capacity:
            # Embeddings typically have just under two nodes per point
            capacity = max(2 * self.capacity, 2 * self.order.shape[0])
            nodes = PyMem_Realloc(self.nodes, capacity * sizeof(Node))
            if not nodes:
                raise MemoryError()
            self.nodes = <Node *>nodes
            centers_of_mass = PyMem_Realloc(
                self.centers_of_mass, capacity * self.n_dims * sizeof(double)
            )
            if not centers_of_mass:
                raise MemoryError()
            self.centers_of_mass = <double *>centers_of_mass
            self.capacity = capacity

        self.nodes[node].sq_length = sq_length
        self.nodes[node].num_points = 0
        for d in range(self.n_dims):
            self.centers_of_mass[node * self.n_dims + d] = 0
        self.num_nodes += 1
        return node

    cdef inline void _add_to_node(
        self, Py_ssize_t node, double * point, Py_ssize_t num_points
    ) noexcept nogil:
        """Add ``num_points`` points, whose center of mass is ``point``."""
        # The running mean moves the center of mass towards the point rather
        # than recomputing it from the sum: the result lies between the old
        # center and the point, give or take an ulp, so the center of mass stays
        # within the range of the points it summarizes instead of drifting with
        # every update. Adding a point equal to the center leaves it unchanged,
        # however many copies arrive.
        cdef:
            double * center_of_mass = &self.centers_of_mass[node * self.n_dims]
            Py_ssize_t total = self.nodes[node].num_points + num_points
            Py_ssize_t d
        for d in range(self.n_dims):
            center_of_mass[d] += (point[d] - center_of_mass[d]) * num_points / total
        self.nodes[node].num_points = total

    def __dealloc__(self):
        PyMem_Free(self.nodes)
        PyMem_Free(self.centers_of_mass)
