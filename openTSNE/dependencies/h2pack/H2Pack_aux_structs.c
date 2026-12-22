#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <assert.h>
#include <math.h>

#include "H2Pack_config.h"
#include "H2Pack_aux_structs.h"
#include "utils.h"

// ========================== H2P_tree_node ========================== //

// Initialize an H2P_tree_node structure
void H2P_tree_node_init(H2P_tree_node_p *node_, const int dim)
{
    const int max_child = 1 << dim;
    H2P_tree_node_p node = (H2P_tree_node_p) malloc(sizeof(struct H2P_tree_node));
    ASSERT_PRINTF(node != NULL, "Failed to allocate H2P_tree_node structure\n");
    node->children = (void**) malloc(sizeof(H2P_tree_node_p) * max_child);
    node->enbox    = (DTYPE*) malloc(sizeof(DTYPE) * dim * 2);
    ASSERT_PRINTF(
        node->children != NULL && node->enbox != NULL,
        "Failed to allocate arrays in an H2P_tree_node structure\n"
    );
    for (int i = 0; i < max_child; i++)
        node->children[i] = NULL;
    *node_ = node;
}

// Recursively destroy an H2P_tree_node node and its children nodes
void H2P_tree_node_destroy(H2P_tree_node_p *node_)
{
    H2P_tree_node_p node = *node_;
    if (node == NULL) return;
    for (int i = 0; i < node->n_child; i++)
    {
        H2P_tree_node_p child_i = (H2P_tree_node_p) node->children[i];
        if (child_i != NULL) H2P_tree_node_destroy(&child_i);
        free(child_i);
    }
    free(node->children);
    free(node->enbox);
    free(node);
    *node_ = NULL;
}

// ------------------------------------------------------------------- //


// =========================== H2P_int_vec =========================== //

// Initialize an H2P_int_vec structure
void H2P_int_vec_init(H2P_int_vec_p *int_vec_, int capacity)
{
    if (capacity < 0) capacity = 128;
    H2P_int_vec_p int_vec = (H2P_int_vec_p) malloc(sizeof(struct H2P_int_vec));
    ASSERT_PRINTF(int_vec != NULL, "Failed to allocate H2P_int_vec structure\n");
    int_vec->data = (int*) malloc(sizeof(int) * capacity);
    ASSERT_PRINTF(int_vec->data != NULL, "Failed to allocate integer vector of size %d\n", capacity);
    int_vec->capacity = capacity;
    int_vec->length = 0;
    *int_vec_ = int_vec;
}

// Destroy an H2P_int_vec structure
void H2P_int_vec_destroy(H2P_int_vec_p *int_vec_)
{
    H2P_int_vec_p int_vec = *int_vec_;
    if (int_vec == NULL) return;
    free(int_vec->data);
    free(int_vec);
    *int_vec_ = NULL;
}

// Free the memory used by an H2P_int_vec structure and reset its capacity to 128
void H2P_int_vec_reset(H2P_int_vec_p int_vec)
{
    if (int_vec == NULL) return;
    free(int_vec->data);
    int_vec->capacity = 128;
    int_vec->length   = 0;
    int_vec->data = (int*) malloc(sizeof(int) * int_vec->capacity);
    ASSERT_PRINTF(int_vec->data != NULL, "Failed to allocate integer vector of size %d\n", int_vec->capacity);
}

// Concatenate values in an H2P_int_vec to another H2P_int_vec
void H2P_int_vec_concatenate(H2P_int_vec_p dst_vec, H2P_int_vec_p src_vec)
{
    int s_len = src_vec->length;
    int d_len = dst_vec->length;
    int new_length = s_len + d_len;
    if (new_length > dst_vec->capacity)
        H2P_int_vec_set_capacity(dst_vec, new_length);
    memcpy(dst_vec->data + d_len, src_vec->data, sizeof(int) * s_len);
    dst_vec->length = new_length;
}

// ------------------------------------------------------------------- //


// ======================= H2P_partition_vars ======================== //

// Initialize an H2P_partition_vars structure
void H2P_partition_vars_init(H2P_partition_vars_p *part_vars_)
{
    H2P_partition_vars_p part_vars = (H2P_partition_vars_p) malloc(sizeof(struct H2P_partition_vars));
    H2P_int_vec_init(&part_vars->r_adm_pairs,   10240);
    H2P_int_vec_init(&part_vars->r_inadm_pairs, 10240);
    part_vars->curr_po_idx = 0;
    part_vars->max_level   = 0;
    part_vars->n_leaf_node = 0;
    *part_vars_ = part_vars;
}

// Destroy an H2P_partition_vars structure
void H2P_partition_vars_destroy(H2P_partition_vars_p *part_vars_)
{
    H2P_partition_vars_p part_vars = *part_vars_;
    if (part_vars == NULL) return;
    H2P_int_vec_destroy(&part_vars->r_adm_pairs);
    H2P_int_vec_destroy(&part_vars->r_inadm_pairs);
    free(part_vars->r_adm_pairs);
    free(part_vars->r_inadm_pairs);
    free(part_vars);
    *part_vars_ = NULL;
}

// ------------------------------------------------------------------- //


// ========================== H2P_dense_mat ========================== //

// Initialize an H2P_dense_mat structure
void H2P_dense_mat_init(H2P_dense_mat_p *mat_, const int nrow, const int ncol)
{
    H2P_dense_mat_p mat = (H2P_dense_mat_p) malloc(sizeof(struct H2P_dense_mat));
    ASSERT_PRINTF(mat != NULL, "Failed to allocate H2P_dense_mat structure\n");

    mat->nrow = MAX(0, nrow);
    mat->ncol = MAX(0, ncol);
    mat->ld   = mat->ncol;
    mat->size = mat->nrow * mat->ncol;
    if (mat->size > 0)
    {
        mat->data = malloc(sizeof(DTYPE) * mat->size);
        ASSERT_PRINTF(mat->data != NULL, "Failed to allocate %d * %d dense matrix\n", nrow, ncol);
    } else {
        mat->data = NULL;
    }

    *mat_ = mat;
}

// Destroy an H2P_dense_mat structure
void H2P_dense_mat_destroy(H2P_dense_mat_p *mat_)
{
    H2P_dense_mat_p mat = *mat_;
    if (mat == NULL) return;
    free(mat->data);
    free(mat);
    *mat_ = NULL;
}

// Reset an H2P_dense_mat structure to its default size (0-by-0) and release the memory
void H2P_dense_mat_reset(H2P_dense_mat_p mat)
{
    if (mat == NULL) return;
    free(mat->data);
    mat->data = NULL;
    mat->size = 0;
    mat->nrow = 0;
    mat->ncol = 0;
    mat->ld   = 0;
}

// Permute rows in an H2P_dense_mat structure
void H2P_dense_mat_permute_rows(H2P_dense_mat_p mat, const int *p)
{
    DTYPE *mat_dst = (DTYPE*) malloc(sizeof(DTYPE) * mat->nrow * mat->ncol);
    ASSERT_PRINTF(mat_dst != NULL, "Failed to allocate buffer of size %d * %d\n", mat->nrow, mat->ncol);

    for (int irow = 0; irow < mat->nrow; irow++)
    {
        DTYPE *src_row = mat->data + p[irow] * mat->ld;
        DTYPE *dst_row = mat_dst + irow * mat->ncol;
        memcpy(dst_row, src_row, sizeof(DTYPE) * mat->ncol);
    }

    free(mat->data);
    mat->ld   = mat->ncol;
    mat->size = mat->nrow * mat->ncol;
    mat->data = mat_dst;
}

// Select columns in an H2P_dense_mat structure
void H2P_dense_mat_select_columns(H2P_dense_mat_p mat, H2P_int_vec_p col_idx)
{
    for (int irow = 0; irow < mat->nrow; irow++)
    {
        DTYPE *mat_row = mat->data + irow * mat->ld;
        for (int icol = 0; icol < col_idx->length; icol++)
            mat_row[icol] = mat_row[col_idx->data[icol]];
    }
    mat->ncol = col_idx->length;
    for (int irow = 1; irow < mat->nrow; irow++)
    {
        DTYPE *src = mat->data + irow * mat->ld;
        DTYPE *dst = mat->data + irow * mat->ncol;
        memmove(dst, src, sizeof(DTYPE) * mat->ncol);
    }
    mat->ld = mat->ncol;
}

// ------------------------------------------------------------------- //


// ========================== H2P_thread_buf ========================= //

void H2P_thread_buf_init(H2P_thread_buf_p *thread_buf_)
{
    H2P_thread_buf_p thread_buf = (H2P_thread_buf_p) malloc(sizeof(struct H2P_thread_buf));
    ASSERT_PRINTF(thread_buf != NULL, "Failed to allocate H2P_thread_buf structure\n");
    H2P_int_vec_init(&thread_buf->idx0, 1024);
    H2P_int_vec_init(&thread_buf->idx1, 1024);
    H2P_dense_mat_init(&thread_buf->mat0, 1024, 1);
    H2P_dense_mat_init(&thread_buf->mat1, 1024, 1);
    H2P_dense_mat_init(&thread_buf->mat2, 1024, 1);
    *thread_buf_ = thread_buf;
}

void H2P_thread_buf_destroy(H2P_thread_buf_p *thread_buf_)
{
    H2P_thread_buf_p thread_buf = *thread_buf_;
    if (thread_buf == NULL) return;
    H2P_int_vec_destroy(&thread_buf->idx0);
    H2P_int_vec_destroy(&thread_buf->idx1);
    H2P_dense_mat_destroy(&thread_buf->mat0);
    H2P_dense_mat_destroy(&thread_buf->mat1);
    H2P_dense_mat_destroy(&thread_buf->mat2);
    free(thread_buf);
    *thread_buf_ = NULL;
}

void H2P_thread_buf_reset(H2P_thread_buf_p thread_buf)
{
    if (thread_buf == NULL) return;
    H2P_int_vec_reset(thread_buf->idx0);
    H2P_int_vec_reset(thread_buf->idx1);
    H2P_dense_mat_reset(thread_buf->mat0);
    H2P_dense_mat_reset(thread_buf->mat1);
    H2P_dense_mat_reset(thread_buf->mat2);
}

// ------------------------------------------------------------------- //
