#ifndef __H2PACK_UTILS_H__
#define __H2PACK_UTILS_H__

#include "H2Pack_config.h"
#include "H2Pack_typedef.h"
#include "H2Pack_aux_structs.h"
#include "utils.h"

// Functions in this file are used in different H2Pack modules and they are intended
// for H2Pack internal use only, should not be included by any external program.

#ifdef __cplusplus
extern "C" {
#endif

// Check if two boxes are admissible
// Input parameters:
//   box0, box1 : Box data, [0 : pt_dim-1] are coordinates of the box corner which is
//                closest to the original point, [pt_dim : 2*pt_dim-1] are box length
//   pt_dim     : Dimension of point coordinate
//   alpha      : Admissible pair coefficient
// Output parameter:
//   <return>   : If two boxes are admissible
int H2P_check_box_admissible(const DTYPE *box0, const DTYPE *box1, const int pt_dim, const DTYPE alpha);

// Gather some columns from a matrix to another matrix
// Input parameters:
//   src_mat : Source matrix with required columns
//   src_ld  : Leading dimension of the source matrix, should >= max(col_idx(:))+1
//   dst_ld  : Leading dimension of the destination matrix, should >= ncol
//   nrow    : Number of rows in the source and destination matrices
//   col_idx : Indices of required columns
//   ncol    : Number of required columns
// Output parameter:
//   dst_mat : Destination matrix with required columns only
void H2P_gather_matrix_columns(
    const DTYPE *src_mat, const int src_ld, DTYPE *dst_mat, const int dst_ld,
    const int nrow, int *col_idx, const int ncol
);

// Evaluate a kernel matrix with OpenMP parallelization
// Input parameters:
//   krnl_param  : Pointer to kernel function parameter array
//   krnl_eval   : Kernel matrix evaluation function
//   coord{0, 1} : Size pt_dim * ld{0, 1}, point set coordinates, each column is a coordinate
//   ld{0, 1}    : Leading dimension of coord{0, 1}
//   n{0, 1}     : Number of points in coord{0, 1}
//   ldk         : Leading dimension of kmat, >= n1
//   n_thread    : Number of OpenMP threads
// Output parameter:
//   kmat : Size n0 * ldk, row major, kernel matrix
void H2P_eval_kernel_matrix_OMP(
    kernel_eval_fptr krnl_eval, const void *krnl_param,
    const DTYPE *coord0, const int ld0, const int n0,
    const DTYPE *coord1, const int ld1, const int n1,
    DTYPE *kmat, const int ldk, const int n_thread
);

// Check if a coordinate is in box [-L/2, L/2]^pt_dim
// Input parameters:
//   pt_dim : Dimension of point coordinate
//   coord  : Size pt_dim, point coordinate
//   L      : Box size
// Output parameter:
//   <return> : If the coordinate is in the box
int H2P_point_in_box(const int pt_dim, DTYPE *coord, DTYPE L);

// Generate npt uniformly distributed random points in a ring
// [-L1/2, L1/2]^pt_dim excluding [-L0/2, L0/2]^pt_dim
// Input parameters:
//   npt    : Number of random points
//   pt_dim : Dimension of point coordinate
//   L0, L1 : Inner and outer box size of the ring
//   ldc    : Leading dimension of coord
// Output parameter:
//   coord : Size pt_dim-by-ldc, each column is a point coordinate
void H2P_gen_coord_in_ring(const int npt, const int pt_dim, const DTYPE L0, const DTYPE L1, DTYPE *coord, const int ldc, uint64_t *rng);

// Ramdonly sample k different integers in [0, n-1]
// Input parameters:
//   n, k    : Sample k integers in [0, n-1]
//   workbuf : Optional, size n bytes, work buffer, can be NULL
// Output parameter:
//   samples : Size k, sampled integers
void H2P_rand_sample(const int n, const int k, int *samples, void *workbuf, uint64_t *rng);

// Generate a random sparse matrix A for calculating y^T := A^T * x^T,
// where A is a random sparse matrix that has no more than max_nnz_col
// random +1/-1 nonzeros in each column with random position, x and y
// are row-major matrices. Each row of x/y is a column of x^T/y^T. We
// can just use SpMV to calculate y^T(:, i) := A^T * x^T(:, i).
// Input parameters:
//   max_nnz_col : Maximum number of nonzeros in each column of A
//   k, n        : A is k-by-n sparse matrix
// Output parameters:
//   A_valbuf : Buffer for storing nonzeros of A^T
//   A_idxbuf : Buffer for storing CSR row_ptr and col_idx arrays of A^T.
//              A_idxbuf->data[0 : n] stores row_ptr, A_idxbuf->data[n+1 : end]
//              stores col_idx.
void H2P_gen_rand_sparse_mat_trans(
    const int max_nnz_col, const int k, const int n,
    H2P_dense_mat_p A_valbuf, H2P_int_vec_p A_idxbuf, uint64_t *rng
);

// Calculate y^T := A^T * x^T, where A is a sparse matrix,
// x and y are row-major matrices. Since x/y is row-major,
// each of its row is a column of x^T/y^T. We can just use SpMV
// to calculate y^T(:, i) := A^T * x^T(:, i).
// Input parameters:
//   m, n, k  : x is m-by-k matrix, A is k-by-n sparse matrix
//   A_valbuf : Buffer for storing nonzeros of A^T
//   A_idxbuf : Buffer for storing CSR row_ptr and col_idx arrays of A^T.
//              A_idxbuf->data[0 : n] stores row_ptr, A_idxbuf->data[n+1 : end]
//              stores col_idx.
//   x, ldx   : m-by-k row-major dense matrix, leading dimension ldx
//   ldy      : Leading dimension of y
// Output parameter:
//   y : m-by-n row-major dense matrix, leading dimension ldy
void H2P_calc_sparse_mm_trans(
    const int m, const int n, const int k,
    H2P_dense_mat_p A_valbuf, H2P_int_vec_p A_idxbuf,
    DTYPE *x, const int ldx, DTYPE *y, const int ldy
);

// Quick sorting an integer key-value pair array by key
// Input parameters:
//   key, val : Array, size >= r+1, key-value pairs
//   l, r     : Sort range: [l, r-1]
// Output parameters:
//   key, val : Array, size >= r+1, sorted key-value pairs
void H2P_qsort_int_key_val(int *key, int *val, int l, int r);

#ifdef __cplusplus
}
#endif

#endif
