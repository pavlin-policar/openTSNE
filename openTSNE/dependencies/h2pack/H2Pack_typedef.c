#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <assert.h>
#include <omp.h>

#include "utils.h"
#include "H2Pack_config.h"
#include "H2Pack_typedef.h"
#include "H2Pack_aux_structs.h"
#include "DAG_task_queue.h"

// Initialize an H2Pack structure
void H2P_init(
    H2Pack_p *h2pack_, const int pt_dim, const int krnl_dim,
    const int QR_stop_type, void *QR_stop_param
)
{
    H2Pack_p h2pack = (H2Pack_p) malloc(sizeof(struct H2Pack));
    ASSERT_PRINTF(h2pack != NULL, "Failed to allocate H2Pack structure\n");
    memset(h2pack, 0, sizeof(struct H2Pack));

    h2pack->n_thread     = omp_get_max_threads();
    h2pack->pt_dim       = pt_dim;
    h2pack->xpt_dim      = pt_dim;  // By default, we don't have any extended information
    h2pack->krnl_dim     = krnl_dim;
    h2pack->max_child    = 1 << pt_dim;

    h2pack->QR_stop_type = QR_stop_type;
    if (QR_stop_type == QR_RANK)
        memcpy(&h2pack->QR_stop_rank, QR_stop_param, sizeof(int));
    if ((QR_stop_type == QR_REL_NRM) || (QR_stop_type == QR_ABS_NRM))
        memcpy(&h2pack->QR_stop_tol,  QR_stop_param, sizeof(DTYPE));

    h2pack->n_node              = 0;
    h2pack->parent              = NULL;
    h2pack->children            = NULL;
    h2pack->pt_cluster          = NULL;
    h2pack->mat_cluster         = NULL;
    h2pack->n_child             = NULL;
    h2pack->node_level          = NULL;
    h2pack->node_height         = NULL;
    h2pack->level_n_node        = NULL;
    h2pack->level_nodes         = NULL;
    h2pack->height_n_node       = NULL;
    h2pack->height_nodes        = NULL;
    h2pack->r_inadm_pairs       = NULL;
    h2pack->r_adm_pairs         = NULL;
    h2pack->coord_idx           = NULL;
    h2pack->fwd_pmt_idx         = NULL;
    h2pack->bwd_pmt_idx         = NULL;
    h2pack->B_nrow              = NULL;
    h2pack->B_ncol              = NULL;
    h2pack->D_nrow              = NULL;
    h2pack->D_ncol              = NULL;
    h2pack->coord               = NULL;
    h2pack->enbox               = NULL;
    h2pack->root_enbox          = NULL;
    h2pack->J                   = NULL;
    h2pack->J_coord             = NULL;
    h2pack->pp                  = NULL;
    h2pack->U                   = NULL;
    h2pack->tb                  = NULL;
    h2pack->upward_tq           = NULL;

    *h2pack_ = h2pack;
}

// Destroy an H2Pack structure
void H2P_destroy(H2Pack_p *h2pack_)
{
    H2Pack_p h2pack = *h2pack_;

    if (h2pack == NULL) return;

    free(h2pack->parent);
    free(h2pack->children);
    free(h2pack->pt_cluster);
    free(h2pack->mat_cluster);
    free(h2pack->n_child);
    free(h2pack->node_level);
    free(h2pack->node_height);
    free(h2pack->level_n_node);
    free(h2pack->level_nodes);
    free(h2pack->height_n_node);
    free(h2pack->height_nodes);
    free(h2pack->r_inadm_pairs);
    free(h2pack->r_adm_pairs);
    free(h2pack->coord_idx);
    free(h2pack->fwd_pmt_idx);
    free(h2pack->bwd_pmt_idx);
    free(h2pack->B_nrow);
    free(h2pack->B_ncol);
    free(h2pack->D_nrow);
    free(h2pack->D_ncol);
    free(h2pack->coord);
    free(h2pack->enbox);
    free(h2pack->root_enbox);
    DAG_task_queue_destroy(&h2pack->upward_tq);

    // Do not delete pp here since the same pp may be used by multiple H2Pack structures

    // J, J_coord and U hold several small blocks per tree node. Releasing them one by one
    // is a noticeable serial part for an application that rebuilds the H2 matrix many times.
    const int par_free = (h2pack->n_UJ >= 1024);
    if (h2pack->J != NULL)
    {
        int i;
        #pragma omp parallel for schedule(static) if(par_free)
        for (i = 0; i < h2pack->n_UJ; i++)
            H2P_int_vec_destroy(&h2pack->J[i]);
        free(h2pack->J);
    }

    if (h2pack->J_coord != NULL)
    {
        int i;
        #pragma omp parallel for schedule(static) if(par_free)
        for (i = 0; i < h2pack->n_UJ; i++)
            H2P_dense_mat_destroy(&h2pack->J_coord[i]);
        free(h2pack->J_coord);
    }

    // If we don't run H2P_build, h2pack->U == NULL
    if (h2pack->U != NULL)
    {
        int i;
        #pragma omp parallel for schedule(static) if(par_free)
        for (i = 0; i < h2pack->n_UJ; i++)
            H2P_dense_mat_destroy(&h2pack->U[i]);
        free(h2pack->U);
    }

    if (h2pack->tb != NULL)
    {
        for (int i = 0; i < h2pack->n_thread; i++)
            H2P_thread_buf_destroy(&h2pack->tb[i]);
        free(h2pack->tb);
    }

    free(h2pack);
    *h2pack_ = NULL;
}

