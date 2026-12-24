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

  - With several threads, the recursion stops at nodes with few enough points,
    and the threads build the subtrees of those nodes separately. The subtrees
    are then copied into one array. The tree is the same, bit for bit, for any
    number of threads.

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
from cython.parallel cimport prange
from libc.float cimport DBL_EPSILON, DBL_MIN
from libc.stdlib cimport free, malloc, realloc
from libc.string cimport memcpy


cdef extern from "math.h":
    double fabs(double x) nogil


# The tolerance stops nodes from splitting at a depth of about 30. The limit only
# guards against coordinates that are not finite.
cdef Py_ssize_t MAX_DEPTH = 40

# Smaller trees are built faster by one thread
cdef Py_ssize_t MIN_PARALLEL_POINTS = 5000

# Clusters make some subtrees take much longer than others, so there are more of
# them than threads
cdef Py_ssize_t SUBTREES_PER_THREAD = 2


# A growing list of nodes, in the layout of the tree
cdef struct NodeList:
    Node * nodes
    double * centers_of_mass
    Py_ssize_t num_nodes
    Py_ssize_t capacity


# What all the nodes of a tree have in common while it is built
cdef struct Points:
    double * coordinates
    Py_ssize_t n_dims
    double tolerance


# The part of the tree that is under one node
cdef struct Subtree:
    # The node's points, as a range of the order, and its box
    Py_ssize_t start
    Py_ssize_t num_points
    Py_ssize_t depth
    double length
    double * center
    # The nodes once they are built, and where they go in the whole tree
    NodeList nodes
    Py_ssize_t offset


cdef struct SubtreeList:
    Subtree * subtrees
    Py_ssize_t num_subtrees
    Py_ssize_t capacity
    # Nodes with at most this many points are left for later
    Py_ssize_t max_points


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


cdef void add_to_node(
    NodeList * tree, Py_ssize_t node, double * point, Py_ssize_t num_points, Py_ssize_t n_dims
) noexcept nogil:
    """Add ``num_points`` points, whose center of mass is ``point``."""
    # The running mean moves the center of mass towards the point rather than
    # recomputing it from the sum: the result lies between the old center and
    # the point, give or take an ulp, so the center of mass stays within the
    # range of the points it summarizes instead of drifting with every update.
    # Adding a point equal to the center leaves it unchanged, however many
    # copies arrive.
    cdef:
        double * center_of_mass = &tree.centers_of_mass[node * n_dims]
        Py_ssize_t total = tree.nodes[node].num_points + num_points
        Py_ssize_t d
    for d in range(n_dims):
        center_of_mass[d] += (point[d] - center_of_mass[d]) * num_points / total
    tree.nodes[node].num_points = total


cdef void summarize_children(NodeList * tree, Py_ssize_t node, Py_ssize_t n_dims) noexcept nogil:
    cdef Py_ssize_t child = node + 1

    tree.nodes[node].num_points = 0
    while child < tree.nodes[node].next:
        add_to_node(
            tree, node, &tree.centers_of_mass[child * n_dims],
            tree.nodes[child].num_points, n_dims,
        )
        child = tree.nodes[child].next


cdef Py_ssize_t append_node(
    NodeList * tree, double sq_length, Py_ssize_t num_points, Py_ssize_t n_dims
) noexcept nogil:
    """Append an empty node and return its index, or -1 if out of memory.

    ``num_points`` is the number of points that the node will hold.
    """
    cdef:
        Py_ssize_t node = tree.num_nodes, capacity, d
        void * memory

    if node == tree.capacity:
        # Embeddings typically have just under two nodes per point
        capacity = 2 * max(tree.capacity, num_points)
        memory = realloc(tree.nodes, capacity * sizeof(Node))
        if not memory:
            return -1
        tree.nodes = <Node *>memory
        memory = realloc(tree.centers_of_mass, capacity * n_dims * sizeof(double))
        if not memory:
            return -1
        tree.centers_of_mass = <double *>memory
        tree.capacity = capacity

    tree.nodes[node].sq_length = sq_length
    tree.nodes[node].num_points = 0
    for d in range(n_dims):
        tree.centers_of_mass[node * n_dims + d] = 0
    tree.num_nodes += 1
    return node


cdef void sort_by_child(
    Points * points,
    Py_ssize_t * order,
    Py_ssize_t * buffer,
    Py_ssize_t num_points,
    double * center,
    Py_ssize_t * child_ends,
) noexcept nogil:
    """Group a node's points by child with a counting sort."""
    cdef:
        Py_ssize_t n_dims = points.n_dims
        Py_ssize_t num_children = 1 << n_dims
        Py_ssize_t i, child, start, count

    for child in range(num_children):
        child_ends[child] = 0
    for i in range(num_points):
        child = get_child_idx_for(center, &points.coordinates[order[i] * n_dims], n_dims)
        child_ends[child] += 1
    start = 0
    for child in range(num_children):
        count = child_ends[child]
        child_ends[child] = start
        start += count
    # Filling each child's part of the buffer moves its entry from where the
    # part starts to where it ends
    for i in range(num_points):
        child = get_child_idx_for(center, &points.coordinates[order[i] * n_dims], n_dims)
        buffer[child_ends[child]] = order[i]
        child_ends[child] += 1
    memcpy(order, buffer, num_points * sizeof(Py_ssize_t))


cdef int postpone_subtree(
    SubtreeList * postponed,
    Py_ssize_t start,
    Py_ssize_t num_points,
    Py_ssize_t depth,
    double length,
    double * center,
    Py_ssize_t n_dims,
) noexcept nogil:
    cdef:
        Subtree * subtree
        Py_ssize_t capacity
        void * memory

    if postponed.num_subtrees == postponed.capacity:
        capacity = max(64, 2 * postponed.capacity)
        memory = realloc(postponed.subtrees, capacity * sizeof(Subtree))
        if not memory:
            return -1
        postponed.subtrees = <Subtree *>memory
        postponed.capacity = capacity

    subtree = &postponed.subtrees[postponed.num_subtrees]
    subtree.start = start
    subtree.num_points = num_points
    subtree.depth = depth
    subtree.length = length
    subtree.nodes = NodeList(NULL, NULL, 0, 0)
    subtree.center = <double *>malloc(n_dims * sizeof(double))
    if not subtree.center:
        return -1
    memcpy(subtree.center, center, n_dims * sizeof(double))
    postponed.num_subtrees += 1
    return 0


cdef int build_subtree(
    NodeList * tree,
    Points * points,
    Py_ssize_t * order,
    Py_ssize_t * buffer,
    Py_ssize_t start,
    Py_ssize_t num_points,
    Py_ssize_t depth,
    double length,
    double * center,
    Py_ssize_t * child_ends,
    SubtreeList * postponed,
) noexcept nogil:
    """Append a node with the given points, followed by its subtree.

    The points are ``num_points`` entries of ``order`` from ``start`` on, which
    are sorted along the Morton curve. ``buffer`` is scratch space of the same
    size as ``order``. ``center`` and ``child_ends`` are followed by the space
    for the levels below.

    If ``postponed`` is given, subtrees with few points are added to it instead
    of being built. Each leaves an empty node in its place, and the nodes above
    are not summarized.

    Returns -1 if out of memory.
    """
    cdef:
        Py_ssize_t n_dims = points.n_dims
        Py_ssize_t num_children = 1 << n_dims
        Py_ssize_t node = append_node(tree, length * length, num_points, n_dims)
        Py_ssize_t i, d, child, child_start, child_end
        double * child_center = center + n_dims
        double * point

    if node < 0:
        return -1

    if postponed and num_points <= postponed.max_points:
        tree.nodes[node].next = node + 1
        return postpone_subtree(
            postponed, start, num_points, depth, length, center, n_dims
        )

    # Points that lie within the tolerance of the center of mass of those before
    # them share a leaf. A node narrower than the tolerance therefore never
    # splits, which bounds the depth of the tree when points coincide
    for i in range(start, start + num_points):
        point = &points.coordinates[order[i] * n_dims]
        if i > start and depth < MAX_DEPTH and not is_close(
            &tree.centers_of_mass[node * n_dims], point, n_dims, points.tolerance
        ):
            break
        add_to_node(tree, node, point, 1, n_dims)
    else:
        tree.nodes[node].next = node + 1
        return 0

    sort_by_child(
        points, order + start, buffer + start, num_points, center, child_ends
    )

    child_start = start
    for child in range(num_children):
        child_end = start + child_ends[child]
        if child_end > child_start:
            for d in range(n_dims):
                if child & (1 << d):
                    child_center[d] = center[d] + length / 4
                else:
                    child_center[d] = center[d] - length / 4
            if build_subtree(
                tree, points, order, buffer, child_start, child_end - child_start,
                depth + 1, length / 2, child_center, child_ends + num_children,
                postponed,
            ) < 0:
                return -1
        child_start = child_end
    tree.nodes[node].next = tree.num_nodes

    if not postponed:
        summarize_children(tree, node, n_dims)
    return 0


cdef int build_from(
    Subtree * subtree,
    Points * points,
    Py_ssize_t * order,
    Py_ssize_t * buffer,
    SubtreeList * postponed,
) noexcept nogil:
    """Build the nodes of a subtree. Returns -1 if out of memory."""
    cdef:
        Py_ssize_t n_dims = points.n_dims
        Py_ssize_t num_levels = MAX_DEPTH + 1 - subtree.depth
        # Every level of the recursion keeps the center of its node, and where
        # the points of each child end
        double * centers = <double *>malloc(num_levels * n_dims * sizeof(double))
        Py_ssize_t * child_ends = <Py_ssize_t *>malloc(
            num_levels * (1 << n_dims) * sizeof(Py_ssize_t)
        )
        # Local, since threads that update neighbouring entries of the list of
        # subtrees all the time would slow each other down
        NodeList nodes = NodeList(NULL, NULL, 0, 0)
        int status = -1

    if centers and child_ends:
        memcpy(centers, subtree.center, n_dims * sizeof(double))
        status = build_subtree(
            &nodes, points, order, buffer, subtree.start, subtree.num_points,
            subtree.depth, subtree.length, centers, child_ends, postponed,
        )
    subtree.nodes = nodes
    free(centers)
    free(child_ends)
    return status


cdef int join_subtrees(
    NodeList * tree,
    NodeList * top,
    SubtreeList * postponed,
    Py_ssize_t n_dims,
    Py_ssize_t num_threads,
) noexcept nogil:
    """Put the subtrees in place of the empty nodes that they left in ``top``.

    Returns -1 if out of memory.
    """
    cdef:
        Py_ssize_t i, j, node, num_nodes
        Subtree * subtree
        # Where each of the top nodes goes, and where the tree ends
        Py_ssize_t * positions = <Py_ssize_t *>malloc(
            (top.num_nodes + 1) * sizeof(Py_ssize_t)
        )

    if not positions:
        return -1

    num_nodes = 0
    j = 0
    for i in range(top.num_nodes):
        positions[i] = num_nodes
        if top.nodes[i].num_points == 0:
            postponed.subtrees[j].offset = num_nodes
            num_nodes += postponed.subtrees[j].nodes.num_nodes
            j += 1
        else:
            num_nodes += 1
    positions[top.num_nodes] = num_nodes

    tree.nodes = <Node *>malloc(num_nodes * sizeof(Node))
    tree.centers_of_mass = <double *>malloc(num_nodes * n_dims * sizeof(double))
    if not tree.nodes or not tree.centers_of_mass:
        free(positions)
        return -1
    tree.num_nodes = tree.capacity = num_nodes

    for i in prange(
        postponed.num_subtrees, schedule="dynamic", chunksize=1, num_threads=num_threads
    ):
        subtree = &postponed.subtrees[i]
        for j in range(subtree.nodes.num_nodes):
            tree.nodes[subtree.offset + j] = subtree.nodes.nodes[j]
            tree.nodes[subtree.offset + j].next += subtree.offset
        memcpy(
            &tree.centers_of_mass[subtree.offset * n_dims],
            subtree.nodes.centers_of_mass,
            subtree.nodes.num_nodes * n_dims * sizeof(double),
        )

    # Children come after their parents, so going backwards summarizes them first
    for i in range(top.num_nodes - 1, -1, -1):
        if top.nodes[i].num_points == 0:
            continue
        node = positions[i]
        tree.nodes[node] = top.nodes[i]
        tree.nodes[node].next = positions[top.nodes[i].next]
        memcpy(
            &tree.centers_of_mass[node * n_dims],
            &top.centers_of_mass[i * n_dims],
            n_dims * sizeof(double),
        )
        if tree.nodes[node].next > node + 1:
            summarize_children(tree, node, n_dims)

    free(positions)
    return 0


cdef int build_in_parallel(
    NodeList * tree,
    Subtree * whole,
    Points * points,
    Py_ssize_t * order,
    Py_ssize_t * buffer,
    Py_ssize_t num_threads,
) noexcept nogil:
    """Build the same tree as ``build_from``. Returns -1 if out of memory."""
    cdef:
        SubtreeList postponed = SubtreeList(
            NULL, 0, 0, whole.num_points // (SUBTREES_PER_THREAD * num_threads)
        )
        Py_ssize_t i
        int num_failed = 0
        int status = build_from(whole, points, order, buffer, &postponed)

    if status == 0:
        for i in prange(
            postponed.num_subtrees, schedule="dynamic", chunksize=1, num_threads=num_threads
        ):
            num_failed += build_from(
                &postponed.subtrees[i], points, order, buffer, NULL
            ) < 0
        if num_failed > 0:
            status = -1
        else:
            status = join_subtrees(
                tree, &whole.nodes, &postponed, points.n_dims, num_threads
            )

    for i in range(postponed.num_subtrees):
        free(postponed.subtrees[i].center)
        free(postponed.subtrees[i].nodes.nodes)
        free(postponed.subtrees[i].nodes.centers_of_mass)
    free(postponed.subtrees)
    free(whole.nodes.nodes)
    free(whole.nodes.centers_of_mass)
    return status


cdef class QuadTree:
    def __cinit__(self, double[:, ::1] data, Py_ssize_t num_threads=1):
        cdef:
            Py_ssize_t num_points = data.shape[0], n_dims = data.shape[1]
            double[::1] x_min = np.full(n_dims, np.inf)
            double[::1] x_max = np.full(n_dims, -np.inf)
            double[::1] center = np.empty(n_dims)
            double length = 0, max_abs = 0
            Py_ssize_t[::1] buffer = np.empty(num_points, dtype=np.intp)
            NodeList nodes = NodeList(NULL, NULL, 0, 0)
            Points points
            Subtree whole
            int status
            Py_ssize_t i, d

        if num_points == 0:
            raise ValueError("Cannot build a tree without any points.")

        # `np.min` and `np.max` are slow along the first axis of a narrow array
        for i in range(num_points):
            for d in range(n_dims):
                x_min[d] = min(x_min[d], data[i, d])
                x_max[d] = max(x_max[d], data[i, d])

        for d in range(n_dims):
            center[d] = (x_max[d] + x_min[d]) / 2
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

        points = Points(&data[0, 0], n_dims, self.tolerance)
        whole = Subtree(0, num_points, 0, length, &center[0], nodes, 0)
        if num_threads > 1 and num_points >= MIN_PARALLEL_POINTS:
            status = build_in_parallel(
                &nodes, &whole, &points, &self.order[0], &buffer[0], num_threads
            )
        else:
            status = build_from(&whole, &points, &self.order[0], &buffer[0], NULL)
            nodes = whole.nodes

        self.nodes = nodes.nodes
        self.centers_of_mass = nodes.centers_of_mass
        self.num_nodes = nodes.num_nodes
        if status < 0:
            raise MemoryError()

    def __dealloc__(self):
        free(self.nodes)
        free(self.centers_of_mass)
