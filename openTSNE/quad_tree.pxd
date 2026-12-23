# cython: profile=True
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: language_level=3
cimport numpy as cnp
cnp.import_array()

ctypedef struct Node:
    Py_ssize_t n_dims
    double *center
    double length

    bint is_leaf
    Node *children

    double *center_of_mass
    Py_ssize_t num_points


# Nodes are never freed one by one, so they are carved out of large blocks, which
# keeps nodes that are created together next to each other in memory
ctypedef struct MemoryBlock:
    MemoryBlock *next
    size_t used
    size_t size


cdef bint is_close(Node * node, double * point, double eps) noexcept nogil


cdef class QuadTree:
    cdef Node root
    # Points closer than this in every coordinate share a leaf
    cdef double tolerance
    cdef MemoryBlock *memory
    # The indices of the points the tree was built from, along a Morton curve
    cdef Py_ssize_t[::1] order
    cpdef void add_points(self, double[:, ::1] points)
    cpdef void add_point(self, double[::1] point)
