from libc.stdio cimport FILE

cdef extern from "H2Pack.h" nogil:
    ctypedef void (*kernel_eval_fptr)(
        const double *coord0, const int ld0, const int n0,
        const double *coord1, const int ld1, const int n1,
        const void *krnl_param, double *mat, const int ldm) noexcept nogil
    cdef struct H2P_int_vec:
        int *data
    ctypedef H2P_int_vec *H2P_int_vec_p

    cdef struct H2P_dense_mat:
        int nrow
        int ncol
        int ld
        double *data
    ctypedef H2P_dense_mat *H2P_dense_mat_p

    cdef struct H2Pack:
        int pt_dim
        int n_leaf_node
        int max_level
        int n_UJ
        int n_node
        int root_idx
        int max_child
        int *children
        int *n_child
        int *coord_idx
        double *enbox
        H2P_dense_mat_p *U
        H2P_int_vec_p *J
        double *root_enbox
        int *height_nodes
        int *pt_cluster
    ctypedef H2Pack *H2Pack_p

    int QR_REL_NRM
    void H2P_init(H2Pack_p *h2pack_, const int pt_dim, const int krnl_dim,
                  const int QR_stop_type, void *QR_stop_param)
    void H2P_destroy(H2Pack_p *h2pack_)
    void H2P_partition_points(H2Pack_p h2pack, const int n_point, const double *coord,
                              int max_leaf_points, double max_leaf_size)
    void H2P_generate_proxy_point_ID_file(H2Pack_p h2pack, const void *krnl_param,
                                          kernel_eval_fptr krnl_eval, const char *fname,
                                          H2P_dense_mat_p **pp_)
    void H2P_build(H2Pack_p h2pack, H2P_dense_mat_p *pp, void *krnl_param,
                   kernel_eval_fptr krnl_eval)
    void H2P_dense_mat_destroy(H2P_dense_mat_p *mat_)

cdef extern from "portable.h" nogil:
    FILE *H2P_fopen(const char *name, const char *mode)

cdef extern from "tsne/tsne_h2pack.h" nogil:
    ctypedef double (*tsne_h2_second_fptr)(
        const double *coord0, const int ld0, const int n0,
        const double *coord1, const int ld1, const int n1,
        const void *krnl_param, double *mat, const int ldm,
        const double *w0, const double *w1) noexcept nogil
    int tsne_h2_matmul(H2Pack_p h2, int nv, const double **X, double **Y, int skip_diag,
                       tsne_h2_second_fptr second, double *second_sum, void **ws)
    void tsne_h2_matmul_free(void **ws)
