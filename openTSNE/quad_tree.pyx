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
    and each child does the same with its part. Points added later are inserted
    one at a time.

  - Allocating memory is slow, especially if it has to be done millions of
    times, therefore the nodes are carved out of large blocks. The blocks are
    allocated with `PyMem_Malloc`. Use this over `libc.stdlib.malloc` because,
    despite requiring the GIL to allocate, it gets tracked in the Python
    virtual environment (which is desirable) and includes some minor
    optimizations. Also, since we need the GIL to allocate, this can warn us of
    any needless memory allocations.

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
from cpython.mem cimport PyMem_Malloc, PyMem_Free
from libc.float cimport DBL_EPSILON, DBL_MIN
from libc.string cimport memcpy


cdef extern from "math.h":
    double fabs(double x) nogil


cdef size_t MEMORY_BLOCK_SIZE = 1 << 18


cdef void * allocate(MemoryBlock ** memory, size_t size) except NULL:
    """Take ``size`` bytes, a multiple of 8, from the tree's current block."""
    cdef MemoryBlock * block = memory[0]

    if block == NULL or block.size - block.used < size:
        block = <MemoryBlock *>PyMem_Malloc(
            sizeof(MemoryBlock) + max(size, MEMORY_BLOCK_SIZE)
        )
        if not block:
            raise MemoryError()
        block.next = memory[0]
        block.used = 0
        block.size = max(size, MEMORY_BLOCK_SIZE)
        memory[0] = block

    block.used += size
    # The data of a block follows its header
    return <char *>(block + 1) + block.used - size


cdef void init_node(
    Node * node, Py_ssize_t n_dim, double * center, double length, MemoryBlock ** memory
):
    node.n_dims = n_dim
    node.center = <double *>allocate(memory, 2 * n_dim * sizeof(double))
    node.center_of_mass = node.center + n_dim

    cdef Py_ssize_t i
    for i in range(node.n_dims):
        node.center[i] = center[i]
        node.center_of_mass[i] = 0

    node.length = length

    node.is_leaf = True
    node.num_points = 0


cdef Py_ssize_t get_child_idx_for(Node * node, double * point) noexcept nogil:
    cdef Py_ssize_t idx = 0, d

    for d in range(node.n_dims):
        idx |= (point[d] > node.center[d]) << d

    return idx


cdef inline void update_center_of_mass(
    Node * node, double * point, Py_ssize_t num_points
) noexcept nogil:
    """Add ``num_points`` points, whose center of mass is ``point``, to the node."""
    # The running mean moves the center of mass towards the point rather than
    # recomputing it from the sum: the result lies between the old center and
    # the point, give or take an ulp, so the center of mass stays within the
    # range of the points it summarizes instead of drifting with every update.
    # Adding a point equal to the center leaves it unchanged, however many
    # copies arrive.
    cdef Py_ssize_t d
    for d in range(node.n_dims):
        node.center_of_mass[d] += (
            (point[d] - node.center_of_mass[d]) * num_points / (node.num_points + num_points)
        )
    node.num_points += num_points


cdef void build_subtree(
    Node * node,
    double * points,
    Py_ssize_t * order,
    Py_ssize_t * buffer,
    Py_ssize_t num_points,
    double tolerance,
    MemoryBlock ** memory,
):
    """Build the subtree under an empty node from its points.

    ``order`` holds the indices of the node's points, and is sorted along the
    Morton curve. ``buffer`` is scratch space of the same size.
    """
    cdef:
        Py_ssize_t n_dims = node.n_dims
        Py_ssize_t num_children = 1 << n_dims
        Py_ssize_t i, start, end
        double * point
        Node * child

    # The node stays a leaf under the same rule as in `add_point_to`: every
    # point lies within the tolerance of the center of mass of those before it
    for i in range(num_points):
        point = &points[order[i] * n_dims]
        if node.num_points > 0 and not is_close(node, point, tolerance):
            break
        update_center_of_mass(node, point, 1)
    else:
        return

    split_node(node, memory)

    # Group the points by child with a counting sort. Until a child is built,
    # its `num_points` counts its points, then tracks where its next one goes
    for i in range(num_points):
        child = &node.children[get_child_idx_for(node, &points[order[i] * n_dims])]
        child.num_points += 1

    start = 0
    for i in range(num_children):
        end = start + node.children[i].num_points
        node.children[i].num_points = start
        start = end

    for i in range(num_points):
        child = &node.children[get_child_idx_for(node, &points[order[i] * n_dims])]
        buffer[child.num_points] = order[i]
        child.num_points += 1
    memcpy(order, buffer, num_points * sizeof(Py_ssize_t))

    # Build the children, and summarize the node from them
    node.num_points = 0
    start = 0
    for i in range(num_children):
        child = &node.children[i]
        end = child.num_points
        child.num_points = 0
        if end > start:
            build_subtree(
                child, points, order + start, buffer, end - start, tolerance, memory
            )
            update_center_of_mass(node, child.center_of_mass, child.num_points)
        start = end


cdef void add_point_to(
    Node * node, double * point, double tolerance, MemoryBlock ** memory
):
    # The point must lie inside the node's bounding box. The descent terminates
    # because each child box is half the size of its parent and still contains
    # the point, so the box eventually shrinks around it. For a point outside
    # the box, every child is equally far from it and the descent never ends.

    # If the node is a leaf node and empty, we're done. A point within the
    # tree's tolerance of a leaf's center of mass joins that leaf instead of
    # splitting it. A leaf narrower than the tolerance therefore never splits,
    # which bounds the depth of the tree when points coincide. Only leaves take
    # points in: an internal node that kept one would count it in its own total
    # but in none of its children, and the point would be lost whenever the
    # node is opened.
    if node.is_leaf and (node.num_points == 0 or is_close(node, point, tolerance)):
        update_center_of_mass(node, point, 1)
        return

    # Otherwise, we have to split the node and sink the existing points, which
    # all share the leaf's center of mass, into the appropriate child node
    cdef Py_ssize_t child_index, d
    cdef Node * child

    if node.is_leaf:
        split_node(node, memory)
        child_index = get_child_idx_for(node, node.center_of_mass)
        child = &node.children[child_index]
        for d in range(node.n_dims):
            child.center_of_mass[d] = node.center_of_mass[d]
        child.num_points = node.num_points

    update_center_of_mass(node, point, 1)

    # Finally, once the node is properly split, insert the new point into the
    # corresponding child
    child_index = get_child_idx_for(node, point)
    add_point_to(&node.children[child_index], point, tolerance, memory)


cdef void split_node(Node * node, MemoryBlock ** memory):
    cdef double new_length = node.length / 2
    cdef Py_ssize_t num_children = 1 << node.n_dims

    node.is_leaf = False
    node.children = <Node *>allocate(memory, num_children * sizeof(Node))

    cdef Py_ssize_t i, d
    cdef double * new_center = <double *>PyMem_Malloc(node.n_dims * sizeof(double))
    if not new_center:
        raise MemoryError()

    for i in range(num_children):
        for d in range(node.n_dims):
            if i & (1 << d):
                new_center[d] = node.center[d] + new_length / 2
            else:
                new_center[d] = node.center[d] - new_length / 2
        init_node(&node.children[i], node.n_dims, new_center, new_length, memory)

    PyMem_Free(new_center)


cdef inline bint is_close(Node * node, double * point, double eps) noexcept nogil:
    cdef Py_ssize_t d
    for d in range(node.n_dims):
        if fabs(node.center_of_mass[d] - point[d]) >= eps:
            return False
    return True


cdef inline bint is_in_bounds(Node * node, double * point) noexcept nogil:
    cdef Py_ssize_t d
    cdef double half_length = node.length / 2
    for d in range(node.n_dims):
        if not node.center[d] - half_length <= point[d] <= node.center[d] + half_length:
            return False
    return True


cdef raise_out_of_bounds(Node * node, double * point):
    cdef Py_ssize_t d
    cdef double half_length = node.length / 2
    raise ValueError(
        "Point %s lies outside the bounding box of the tree, which spans %s to "
        "%s. The bounding box is fixed at construction time by the data the tree "
        "was built from, and cannot grow to accommodate new points."
        % (
            [point[d] for d in range(node.n_dims)],
            [node.center[d] - half_length for d in range(node.n_dims)],
            [node.center[d] + half_length for d in range(node.n_dims)],
        )
    )


cdef class QuadTree:
    def __init__(self, double[:, ::1] data):
        cdef:
            Py_ssize_t n_dim = data.shape[1]
            double[:] x_min = np.min(data, axis=0)
            double[:] x_max = np.max(data, axis=0)

            double[:] center = np.zeros(n_dim)
            double length = 0
            double max_abs = 0
            Py_ssize_t[::1] buffer
            Py_ssize_t d

        for d in range(n_dim):
            center[d] = (x_max[d] + x_min[d]) / 2
            if x_max[d] - x_min[d] > length:
                length = x_max[d] - x_min[d]
            max_abs = max(max_abs, fabs(x_min[d]), fabs(x_max[d]))

        # Points closer than the tolerance in every coordinate share a leaf.
        # It scales with the layout, so the tree resolves a layout spanning
        # 1e-3 as finely as one spanning 1e3, and a leaf splits at most about
        # 30 times before it is narrower than the tolerance. Below 64 ulps of
        # the coordinates the box centers can no longer be computed reliably, so
        # the tolerance never goes below that, and never to zero, which would
        # leave identical points at the origin splitting forever.
        self.tolerance = max(1e-9 * length, 64 * DBL_EPSILON * max_abs, DBL_MIN)

        self.root = Node()
        init_node(&self.root, n_dim, &center[0], length, &self.memory)

        # These points define the bounding box, so they bypass the bounds check
        # the public insertion methods apply. Rounding in the center and side
        # length above can leave an extreme point a fraction of an ulp outside
        # the very box it defines.
        self.order = np.arange(data.shape[0], dtype=np.intp)
        buffer = np.empty(data.shape[0], dtype=np.intp)
        build_subtree(
            &self.root,
            &data[0, 0],
            &self.order[0],
            &buffer[0],
            data.shape[0],
            self.tolerance,
            &self.memory,
        )

    cpdef void add_points(self, double[:, ::1] points):
        """Insert points into the tree.

        Raises
        ------
        ValueError
            If the points do not match the dimension of the tree, or if any
            point lies outside the tree's bounding box. No points are inserted
            in that case.

        """
        # The tree indexes each point up to its own dimension, so a narrower
        # array would be read past the end of its rows
        if points.shape[1] != self.root.n_dims:
            raise ValueError(
                "Points have %d dimension(s), but the tree was built for %d."
                % (points.shape[1], self.root.n_dims)
            )

        cdef Py_ssize_t i
        for i in range(points.shape[0]):
            if not is_in_bounds(&self.root, &points[i, 0]):
                raise_out_of_bounds(&self.root, &points[i, 0])

        for i in range(points.shape[0]):
            add_point_to(&self.root, &points[i, 0], self.tolerance, &self.memory)

    cpdef void add_point(self, double[::1] point):
        """Insert a single point into the tree.

        Raises
        ------
        ValueError
            If the point does not match the dimension of the tree, or if it
            lies outside the tree's bounding box.

        """
        if point.shape[0] != self.root.n_dims:
            raise ValueError(
                "Point has %d dimension(s), but the tree was built for %d."
                % (point.shape[0], self.root.n_dims)
            )

        if not is_in_bounds(&self.root, &point[0]):
            raise_out_of_bounds(&self.root, &point[0])
        add_point_to(&self.root, &point[0], self.tolerance, &self.memory)

    def __dealloc__(self):
        cdef MemoryBlock * block
        while self.memory != NULL:
            block = self.memory
            self.memory = block.next
            PyMem_Free(block)
