#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <assert.h>
#include <math.h>
#include <omp.h>

#include "H2Pack_config.h"
#include "H2Pack_typedef.h"
#include "H2Pack_aux_structs.h"
#include "H2Pack_ID_compress.h"
#include "H2Pack_build.h"
#include "H2Pack_utils.h"
#include "DAG_task_queue.h"
#include "utils.h"

// Build H2 projection matrices using proxy points
// Input parameter:
//   h2pack : H2Pack structure with point partitioning info
// Output parameter:
//   h2pack : H2Pack structure with H2 projection matrices
void H2P_build_H2_UJ_proxy(H2Pack_p h2pack)
{
    int    pt_dim         = h2pack->pt_dim;
    int    xpt_dim        = h2pack->xpt_dim;
    int    krnl_dim       = h2pack->krnl_dim;
    int    n_node         = h2pack->n_node;
    int    n_point        = h2pack->n_point;
    int    n_thread       = h2pack->n_thread;
    int    max_child      = h2pack->max_child;
    int    stop_type      = h2pack->QR_stop_type;
    int    *children      = h2pack->children;
    int    *n_child       = h2pack->n_child;
    int    *node_level    = h2pack->node_level;
    int    *node_height   = h2pack->node_height;
    int    *pt_cluster    = h2pack->pt_cluster;
    DTYPE  *coord         = h2pack->coord;
    DTYPE  *enbox         = h2pack->enbox;
    void   *krnl_param    = h2pack->krnl_param;
    H2P_dense_mat_p  *pp  = h2pack->pp;
    H2P_thread_buf_p *thread_buf = h2pack->tb;
    kernel_eval_fptr krnl_eval   = h2pack->krnl_eval;
    DAG_task_queue_p upward_tq   = h2pack->upward_tq;
    void *stop_param = NULL;
    if (stop_type == QR_RANK)
        stop_param = &h2pack->QR_stop_rank;
    if ((stop_type == QR_REL_NRM) || (stop_type == QR_ABS_NRM))
        stop_param = &h2pack->QR_stop_tol;

    // 1. Allocate U and J
    h2pack->n_UJ = n_node;
    h2pack->U       = (H2P_dense_mat_p*) malloc(sizeof(H2P_dense_mat_p) * n_node);
    h2pack->J       = (H2P_int_vec_p*)   malloc(sizeof(H2P_int_vec_p)   * n_node);
    h2pack->J_coord = (H2P_dense_mat_p*) malloc(sizeof(H2P_dense_mat_p) * n_node);
    ASSERT_PRINTF(h2pack->U       != NULL, "Failed to allocate %d U matrices\n", n_node);
    ASSERT_PRINTF(h2pack->J       != NULL, "Failed to allocate %d J matrices\n", n_node);
    ASSERT_PRINTF(h2pack->J_coord != NULL, "Failed to allocate %d J_coord auxiliary matrices\n", n_node);
    for (int i = 0; i < h2pack->n_UJ; i++)
    {
        h2pack->U[i]       = NULL;
        h2pack->J[i]       = NULL;
        h2pack->J_coord[i] = NULL;
    }
    H2P_dense_mat_p *U       = h2pack->U;
    H2P_int_vec_p   *J       = h2pack->J;
    H2P_dense_mat_p *J_coord = h2pack->J_coord;

    // 2. Construct U for nodes whose level is not smaller than min_adm_level.
    //    min_adm_level is the highest level that still has admissible blocks.
    #pragma omp parallel num_threads(n_thread)
    {
        int tid = omp_get_thread_num();
        H2P_dense_mat_p A_block         = thread_buf[tid]->mat0;
        H2P_dense_mat_p node_skel_coord = thread_buf[tid]->mat1;
        H2P_dense_mat_p QR_buff         = thread_buf[tid]->mat2;
        H2P_int_vec_p   sub_idx         = thread_buf[tid]->idx0;
        H2P_int_vec_p   ID_buff         = thread_buf[tid]->idx1;

        int node = DAG_task_queue_get_task(upward_tq);
        while (node != -1)
        {
            int height = node_height[node];
            int level  = node_level[node];

            // (1) Update row indices associated with clusters for current node
            if (height == 0)
            {
                // Leaf nodes, use all points
                int pt_s = pt_cluster[node * 2];
                int pt_e = pt_cluster[node * 2 + 1];
                int node_npt = pt_e - pt_s + 1;
                H2P_int_vec_init(&J[node], node_npt);
                for (int k = 0; k < node_npt; k++)
                    J[node]->data[k] = pt_s + k;
                J[node]->length = node_npt;
                H2P_dense_mat_init(&J_coord[node], xpt_dim, node_npt);
                copy_matrix(sizeof(DTYPE), xpt_dim, node_npt, coord + pt_s, n_point, J_coord[node]->data, node_npt, 0);
            } else {
                // Non-leaf nodes, gather row indices from children nodes
                int n_child_node = n_child[node];
                int *child_nodes = children + node * max_child;
                int J_child_size = 0;
                for (int i_child = 0; i_child < n_child_node; i_child++)
                {
                    int i_child_node = child_nodes[i_child];
                    J_child_size += J[i_child_node]->length;
                }
                H2P_int_vec_init(&J[node], J_child_size);
                for (int i_child = 0; i_child < n_child_node; i_child++)
                {
                    int i_child_node = child_nodes[i_child];
                    H2P_int_vec_concatenate(J[node], J[i_child_node]);
                }
            }  // End of "if (height == 0)"

            // (2) Gather current node's skeleton points (== all children nodes' skeleton points)
            H2P_dense_mat_resize(node_skel_coord, xpt_dim, J[node]->length);
            if (height == 0)
            {
                copy_matrix(
                    sizeof(DTYPE), xpt_dim, J[node]->length, J_coord[node]->data,
                    J_coord[node]->ld, node_skel_coord->data, node_skel_coord->ld, 0
                );
            } else {
                int n_child_node = n_child[node];
                int *child_nodes = children + node * max_child;
                int J_child_size = 0;
                for (int i_child = 0; i_child < n_child_node; i_child++)
                {
                    int i_child_node = child_nodes[i_child];
                    int src_ld = J_coord[i_child_node]->ncol;
                    int dst_ld = node_skel_coord->ncol;
                    DTYPE *src_mat = J_coord[i_child_node]->data;
                    DTYPE *dst_mat = node_skel_coord->data + J_child_size;
                    copy_matrix(sizeof(DTYPE), xpt_dim, src_ld, src_mat, src_ld, dst_mat, dst_ld, 0);
                    J_child_size += J[i_child_node]->length;
                }
            }  // End of "if (level == 0)"

            // (3) Shift current node's skeleton points so their center is at the original point
            DTYPE *node_box = enbox + node * 2 * pt_dim;
            int node_skel_npt = J[node]->length;
            int node_pp_npt   = pp[level]->ncol;
            for (int k = 0; k < pt_dim; k++)
            {
                DTYPE box_center_k = node_box[k] + 0.5 * node_box[pt_dim + k];
                DTYPE *node_skel_coord_k = node_skel_coord->data + k * node_skel_npt;
                int l;
                #pragma omp simd
                for (l = 0; l < node_skel_npt; l++)
                    node_skel_coord_k[l] -= box_center_k;
            }

            // (4) Build the kernel matrix block
            int A_blk_nrow = node_skel_npt * krnl_dim;
            int A_blk_ncol = node_pp_npt   * krnl_dim;
            H2P_dense_mat_resize(A_block, A_blk_nrow, A_blk_ncol);
            krnl_eval(
                node_skel_coord->data, node_skel_npt, node_skel_npt,
                pp[level]->data,       node_pp_npt,   node_pp_npt,
                krnl_param, A_block->data, A_block->ld
            );

            // The interpolative decomposition does not depend on the scale of the block, but
            // its column norms do: they square the entries, and the square of a kernel value
            // below 1e-162 is 0. Scale a block of small entries to a sum of 1. A block whose
            // entries are all 0 carries nothing; any basis serves it.
            {
                const int A_size = A_block->nrow * A_block->ncol;
                DTYPE *A = A_block->data, A_sum = 0.0;
                int k;
                #pragma omp simd reduction(+:A_sum)
                for (k = 0; k < A_size; k++) A_sum += DABS(A[k]);
                if (A_sum == 0.0) for (k = 0; k < A_size; k++) A[k] = 1.0;
                else if (A_sum < 1e-100) for (k = 0; k < A_size; k++) A[k] /= A_sum;
            }

            // (5) ID compress
            // Note: A is transposed in ID compress, be careful when calculating the buffer size
            H2P_dense_mat_resize(QR_buff, A_block->nrow, 1);
            H2P_int_vec_set_capacity(ID_buff, 4 * A_block->nrow);
            H2P_ID_compress(
                A_block, stop_type, stop_param, &U[node], sub_idx,
                1, QR_buff->data, ID_buff->data
            );

            // (6) Choose the skeleton points of this node
            for (int k = 0; k < sub_idx->length; k++)
                J[node]->data[k] = J[node]->data[sub_idx->data[k]];
            J[node]->length = sub_idx->length;
            if (J_coord[node] == NULL) H2P_dense_mat_init(&J_coord[node], xpt_dim, sub_idx->length);
            else H2P_dense_mat_resize(J_coord[node], xpt_dim, sub_idx->length);
            H2P_gather_matrix_columns(
                coord, n_point, J_coord[node]->data, J[node]->length,
                xpt_dim, J[node]->data, J[node]->length
            );

            // (7) Tell DAG_task_queue that this node is finished, and get next available node
            DAG_task_queue_finish_task(upward_tq, node);
            node = DAG_task_queue_get_task(upward_tq);
        }  // End of "while (node != -1)"
    }  // End of "#pragma omp parallel num_thread(n_thread)"

    // 3. Initialize other not touched U J & add statistic info
    for (int i = 0; i < h2pack->n_UJ; i++)
    {
        if (U[i] == NULL)
        {
            H2P_dense_mat_init(&U[i], 1, 1);
            U[i]->nrow = 0;
            U[i]->ncol = 0;
            U[i]->ld   = 0;
        } else {
        }
        if (J[i] == NULL) H2P_int_vec_init(&J[i], 1);
        if (J_coord[i] == NULL)
        {
            H2P_dense_mat_init(&J_coord[i], 1, 1);
            J_coord[i]->nrow = 0;
            J_coord[i]->ncol = 0;
            J_coord[i]->ld   = 0;
        }
    }  // End of "for (int i = 0; i < h2pack->n_UJ; i++)"

    for (int i = 0; i < n_thread; i++)
        H2P_thread_buf_reset(thread_buf[i]);
}

// Generate H2 generator matrices metadata
// Input parameter:
//   h2pack : H2Pack structure with H2 projection matrices
// Output parameter:
//   h2pack : H2Pack structure with H2 generator matrices metadata
void H2P_generate_B_metadata(H2Pack_p h2pack)
{
    int    krnl_dim        = h2pack->krnl_dim;
    int    *node_level     = h2pack->node_level;
    int    *pt_cluster     = h2pack->pt_cluster;

    int n_r_adm_pair = h2pack->n_r_adm_pair;
    int *r_adm_pairs = h2pack->r_adm_pairs;

    // 1. Allocate arrays for storing sizes and pair information of B matrices
    h2pack->n_B = n_r_adm_pair;
    h2pack->B_nrow = (int*)    malloc(sizeof(int)    * n_r_adm_pair);
    h2pack->B_ncol = (int*)    malloc(sizeof(int)    * n_r_adm_pair);
    int    *B_nrow = h2pack->B_nrow;
    int    *B_ncol = h2pack->B_ncol;
    ASSERT_PRINTF(
        h2pack->B_nrow != NULL && h2pack->B_ncol != NULL,
        "Failed to allocate %d B matrices infomation array\n", n_r_adm_pair
    );

    // 2. Generate the size of each B matrix
    H2P_int_vec_p *J = h2pack->J;
    for (int i = 0; i < n_r_adm_pair; i++)
    {
        int node0  = r_adm_pairs[2 * i];
        int node1  = r_adm_pairs[2 * i + 1];
        int level0 = node_level[node0];
        int level1 = node_level[node1];
        int node0_npt = 0, node1_npt = 0;
        if (level0 == level1)
        {
            node0_npt = J[node0]->length;
            node1_npt = J[node1]->length;
        }
        if (level0 > level1)
        {
            int pt_s1 = pt_cluster[2 * node1];
            int pt_e1 = pt_cluster[2 * node1 + 1];
            node0_npt = J[node0]->length;
            node1_npt = pt_e1 - pt_s1 + 1;
        }
        if (level0 < level1)
        {
            int pt_s0 = pt_cluster[2 * node0];
            int pt_e0 = pt_cluster[2 * node0 + 1];
            node0_npt = pt_e0 - pt_s0 + 1;
            node1_npt = J[node1]->length;
        }
        B_nrow[i] = node0_npt * krnl_dim;
        B_ncol[i] = node1_npt * krnl_dim;
    }
}

// Generate H2 dense blocks metadata
// Input parameter:
//   h2pack : H2Pack structure with H2 projection matrices
// Output parameter:
//   h2pack : H2Pack structure with H2 dense blocks metadata
void H2P_generate_D_metadata(H2Pack_p h2pack)
{
    int    krnl_dim        = h2pack->krnl_dim;
    int    n_leaf_node     = h2pack->n_leaf_node;
    int    *leaf_nodes     = h2pack->height_nodes;
    int    *pt_cluster     = h2pack->pt_cluster;

    int n_r_inadm_pair = h2pack->n_r_inadm_pair;
    int *r_inadm_pairs = h2pack->r_inadm_pairs;

    // 1. Allocate arrays for storing sizes and pair information of D blocks
    h2pack->n_D = n_leaf_node + n_r_inadm_pair;
    h2pack->D_nrow = (int*)    malloc(sizeof(int)    * h2pack->n_D);
    h2pack->D_ncol = (int*)    malloc(sizeof(int)    * h2pack->n_D);
    int    *D_nrow = h2pack->D_nrow;
    int    *D_ncol = h2pack->D_ncol;
    ASSERT_PRINTF(
        h2pack->D_nrow != NULL && h2pack->D_ncol != NULL,
        "Failed to allocate %d D matrices infomation array\n", h2pack->n_D
    );

    // 2. Generate the size of each D matrix
    for (int i = 0; i < n_leaf_node; i++)
    {
        int node = leaf_nodes[i];
        int pt_s = pt_cluster[2 * node];
        int pt_e = pt_cluster[2 * node + 1];
        int node_npt = pt_e - pt_s + 1;
        D_nrow[i] = node_npt * krnl_dim;
        D_ncol[i] = node_npt * krnl_dim;
    }
    for (int i = 0; i < n_r_inadm_pair; i++)
    {
        int ii = i + n_leaf_node;
        int node0 = r_inadm_pairs[2 * i];
        int node1 = r_inadm_pairs[2 * i + 1];
        int pt_s0 = pt_cluster[2 * node0];
        int pt_s1 = pt_cluster[2 * node1];
        int pt_e0 = pt_cluster[2 * node0 + 1];
        int pt_e1 = pt_cluster[2 * node1 + 1];
        int node0_npt = pt_e0 - pt_s0 + 1;
        int node1_npt = pt_e1 - pt_s1 + 1;
        D_nrow[ii] = node0_npt * krnl_dim;
        D_ncol[ii] = node1_npt * krnl_dim;
    }
}

// Build H2 representation with a kernel function
void H2P_build(
    H2Pack_p h2pack, H2P_dense_mat_p *pp, void *krnl_param, kernel_eval_fptr krnl_eval
)
{
    if (pp == NULL)
    {
        ERROR_PRINTF("You need to provide a set of proxy points.\n");
        return;
    }

    if (krnl_eval == NULL)
    {
        ERROR_PRINTF("You need to provide a valid krnl_eval().\n");
        return;
    }

    h2pack->pp = pp;
    h2pack->krnl_param = krnl_param;
    h2pack->krnl_eval  = krnl_eval;

    // 1. Build projection matrices and skeleton row sets
    H2P_build_H2_UJ_proxy(h2pack);

    // 2. Sizes of the generator matrices and the dense blocks, evaluated in the product
    H2P_generate_B_metadata(h2pack);
    H2P_generate_D_metadata(h2pack);

    // 3. Set up forward and backward permutation indices
    int n_point    = h2pack->n_point;
    int krnl_dim   = h2pack->krnl_dim;
    int *coord_idx = h2pack->coord_idx;
    int *fwd_pmt_idx = (int*) malloc(sizeof(int) * n_point * krnl_dim);
    int *bwd_pmt_idx = (int*) malloc(sizeof(int) * n_point * krnl_dim);
    for (int i = 0; i < n_point; i++)
    {
        for (int j = 0; j < krnl_dim; j++)
        {
            fwd_pmt_idx[i * krnl_dim + j] = coord_idx[i] * krnl_dim + j;
            bwd_pmt_idx[coord_idx[i] * krnl_dim + j] = i * krnl_dim + j;
        }
    }
    h2pack->fwd_pmt_idx = fwd_pmt_idx;
    h2pack->bwd_pmt_idx = bwd_pmt_idx;
}
