#ifndef __H2PACK_TYPEDEF_H__
#define __H2PACK_TYPEDEF_H__

#include "H2Pack_config.h"
#include "H2Pack_aux_structs.h"
#include "DAG_task_queue.h"

#ifdef __cplusplus
extern "C" {
#endif

// Pointer to function that evaluates a kernel matrix using given sets of points.
// The kernel function must by symmetric.
// Input parameters:
//   coord0     : Matrix, size pt_dim-by-ld0, coordinates of the 1st point set
//   ld0        : Leading dimension of coord0, should be >= n0
//   n0         : Number of points in coord0 (each column in coord0 is a coordinate)
//   coord1     : Matrix, size pt_dim-by-ld1, coordinates of the 2nd point set
//   ld1        : Leading dimension of coord1, should be >= n1
//   n1         : Number of points in coord1 (each column in coord0 is a coordinate)
//   ldm        : Leading dimension of the kernel matrix
//   krnl_param : Pointer to kernel function parameter array
// Output parameter:
//   mat : Obtained kernel matrix, size n0-by-ld1
typedef void (*kernel_eval_fptr) (
    const DTYPE *coord0, const int ld0, const int n0,
    const DTYPE *coord1, const int ld1, const int n1,
    const void *krnl_param, DTYPE * __restrict mat, const int ldm
);

// Structure of H2 matrix tree flatten representation
struct H2Pack
{
    // H2 matrix tree flatten representation
    int    n_thread;                // Number of threads
    int    pt_dim;                  // Dimension of point coordinate
    int    xpt_dim;                 // Dimension of extended point coordinate (== pt_dim)
    int    krnl_dim;                // Dimension of tensor kernel's return
    int    QR_stop_type;            // Partial QR stop criteria
    int    QR_stop_rank;            // Partial QR maximum rank
    int    n_point;                 // Number of points for the kernel matrix
    int    krnl_mat_size;           // Size of the kernel matrix
    int    max_leaf_points;         // Maximum point in a leaf node's box
    int    n_node;                  // Number of nodes in this H2 tree
    int    root_idx;                // Index of the root node (== n_node - 1, save it for convenience)
    int    n_leaf_node;             // Number of leaf nodes in this H2 tree
    int    max_child;               // Maximum number of children per node, == 2^pt_dim
    int    max_level;               // Maximum level of this H2 tree, (root = 0, total max_level + 1 levels)
    int    min_adm_level;           // Minimum level of reduced admissible pair
    int    n_r_inadm_pair;          // Number of reduced inadmissible pairs
    int    n_r_adm_pair;            // Number of reduced admissible pairs
    int    n_UJ;                    // Number of projection matrices & skeleton row sets, == n_node
    int    n_B;                     // Number of generator matrices
    int    n_D;                     // Number of dense blocks
    int    *parent;                 // Size n_node, parent index of each node
    int    *children;               // Size n_node * max_child, indices of a node's children nodes
    int    *pt_cluster;             // Size n_node * 2, start and end (included) indices of points belong to each node
    int    *mat_cluster;            // Size n_node * 2, start and end (included) indices of matvec vector elements belong to each node
    int    *n_child;                // Size n_node, number of children nodes of each node
    int    *node_level;             // Size n_node, level of each node
    int    *node_height;            // Size n_node, height of each node
    int    *level_n_node;           // Size max_level+1, number of nodes in each level
    int    *level_nodes;            // Size (max_level+1) * n_leaf_node, indices of nodes on each level
    int    *height_n_node;          // Size max_level+1, number of nodes of each height
    int    *height_nodes;           // Size (max_level+1) * n_leaf_node, indices of nodes of each height
    int    *r_inadm_pairs;          // Size unknown, reduced inadmissible pairs
    int    *r_adm_pairs;            // Size unknown, reduced admissible pairs
    int    *coord_idx;              // Size n_point, original index of each sorted point
    int    *fwd_pmt_idx;            // Size krnl_mat_size, multiplicand vector/matrix forward permutation indices
    int    *bwd_pmt_idx;            // Size krnl_mat_size, output       vector/matrix forward permutation indices
    int    *B_nrow;                 // Size n_B, numbers of rows of generator matrices
    int    *B_ncol;                 // Size n_B, numbers of columns of generator matrices
    int    *D_nrow;                 // Size n_D, numbers of rows of dense blocks in the original matrix
    int    *D_ncol;                 // Size n_D, numbers of columns of dense blocks in the original matrix
    void   *krnl_param;             // Pointer to kernel function parameter array
    DTYPE  max_leaf_size;           // Maximum size of a leaf node's box
    DTYPE  QR_stop_tol;             // Partial QR stop column norm tolerance
    DTYPE  *coord;                  // Size n_point * xpt_dim, sorted point coordinates
    DTYPE  *enbox;                  // Size n_node * (2*pt_dim), enclosing box data of each node
    DTYPE  *root_enbox;             // Size 2 * pt_dim, enclosing box of the root node
    H2P_int_vec_p     *J;           // Size n_node, skeleton row sets
    H2P_dense_mat_p   *J_coord;     // Size n_node, coordinate of J points
    H2P_dense_mat_p   *pp;          // Size max_level+1, proxy points on each level for generating U and J
    H2P_dense_mat_p   *U;           // Size n_node, Projection matrices
    H2P_thread_buf_p  *tb;          // Size n_thread, thread-local buffer
    kernel_eval_fptr  krnl_eval;    // Pointer to kernel matrix evaluation function
    DAG_task_queue_p  upward_tq;    // Upward sweep DAG task queue
};
typedef struct H2Pack  H2Pack_s;
typedef struct H2Pack* H2Pack_p;

// Initialize an H2Pack structure
// Input parameters:
//   pt_dim        : Dimension of point coordinate
//   krnl_dim      : Dimension of tensor kernel's return
//   QR_stop_rank  : Partial QR stop criteria: QR_RANK, QR_REL_NRM, or QR_ABS_NRM
//   QR_stop_param : Pointer to partial QR stop parameter
// Output parameter:
//   h2pack_ : Initialized H2Pack structure
void H2P_init(
    H2Pack_p *h2pack_, const int pt_dim, const int krnl_dim,
    const int QR_stop_type, void *QR_stop_param
);

// Destroy an H2Pack structure
// Input parameter:
//   *h2pack : H2Pack structure to be destroyed
void H2P_destroy(H2Pack_p *h2pack_);

#ifdef __cplusplus
}
#endif

#endif
