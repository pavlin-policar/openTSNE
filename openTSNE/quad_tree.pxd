# cython: profile=True
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: language_level=3
cimport numpy as cnp
cnp.import_array()

ctypedef struct Node:
    # The squared side length of the node's box
    double sq_length
    Py_ssize_t num_points
    # The index of the first node after this node's subtree
    Py_ssize_t next


cdef bint is_close(double * a, double * b, Py_ssize_t n_dims, double eps) noexcept nogil


cdef class QuadTree:
    # The non-empty nodes, each followed by its subtree. The first child of a
    # node, if it has any, is therefore the node right after it
    cdef Node *nodes
    cdef double *centers_of_mass
    cdef Py_ssize_t num_nodes
    cdef Py_ssize_t capacity

    cdef Py_ssize_t n_dims
    # Points closer than this in every coordinate share a leaf
    cdef double tolerance

    # The indices of the points the tree was built from, along a Morton curve
    cdef Py_ssize_t[::1] order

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
    )
    cdef Py_ssize_t _append_node(self, double sq_length) except -1
    cdef void _add_to_node(
        self, Py_ssize_t node, double * point, Py_ssize_t num_points
    ) noexcept nogil
