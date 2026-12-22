/* The stages of openTSNE's H2 evaluation, one call each, with access to what each leaves
   behind. The sequence and the settings are those of `_Kernel` and `_evaluate` in
   `openTSNE/_h2.pyx`. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#include "H2Pack.h"
#include "H2Pack_kernels.h"
#include "tsne/tsne_h2pack.h"
#include "h2_kernels.h"

/* KernelParams of _h2.pyx */
typedef struct {
    int pt_dim;
    int unit;
    double dof;
    double quad[2];
} params_t;

typedef struct {
    H2Pack_p h2;
    params_t kernel;
    int n_pp;
    H2P_dense_mat_p *pp;
} ref_t;

static params_t make_params(int dim, double dof)
{
    params_t p = {dim, dof == 1, dof, {1.0 / dof, -(dof + 1.0)}};
    return p;
}

/* `_kernel_eval` of _h2.pyx */
static void kernel_eval(const double *c0, const int ld0, const int n0, const double *c1, const int ld1,
                        const int n1, const void *param, double *mat, const int ldm)
{
    const params_t *p = (const params_t *) param;
    if (p->unit) {
        for (int i = 0; i < n0; i++) {
            double *row = mat + (size_t) i * ldm;
            for (int j = 0; j < n1; j++) {
                const double dx = c0[i] - c1[j], dy = c0[ld0 + i] - c1[ld1 + j];
                double d = 1.0 + dx * dx + dy * dy;
                if (p->pt_dim == 3) {
                    const double dz = c0[2 * ld0 + i] - c1[2 * ld1 + j];
                    d = d + dz * dz;
                }
                row[j] = 1.0 / (d * d);
            }
        }
    } else if (H2_OWN_POWER_ROWS) {
        h2_kernel_rows(c0, ld0, n0, c1, ld1, n1, p->pt_dim, p->quad[0], p->quad[1], mat, ldm);
    } else if (p->pt_dim == 2) {
        Quadratic_2D_eval_intrin_t(c0, ld0, n0, c1, ld1, n1, p->quad, mat, ldm);
    } else {
        Quadratic_3D_eval_intrin_t(c0, ld0, n0, c1, ld1, n1, p->quad, mat, ldm);
    }
}

static double kernel_eval_with_dof(const double *c0, const int ld0, const int n0, const double *c1,
                                   const int ld1, const int n1, const void *param, double *mat,
                                   const int ldm, const double *w0, const double *w1)
{
    const params_t *p = (const params_t *) param;
    return h2_kernel_rows_with_dof(c0, ld0, n0, c1, ld1, n1, p->pt_dim, p->unit, p->quad[0],
                                   p->quad[1], mat, ldm, w0, w1);
}

/* A block of K, dimension-major coordinates without gaps, and with w0 also w0^T M w1 */
double ref_kernel(int dim, double dof, const double *c0, int n0, const double *c1, int n1,
                  const double *w0, const double *w1, double *mat)
{
    const params_t p = make_params(dim, dof);
    if (w0 != NULL) return kernel_eval_with_dof(c0, n0, n0, c1, n1, n1, &p, mat, n1, w0, w1);
    kernel_eval(c0, n0, n0, c1, n1, n1, &p, mat, n1);
    return 0;
}

/* The root box as upstream has it: `_root_enbox` of _h2.pyx restates this function. */
void ref_root_box(int dim, int n, const double *coord, const char *proxy_file, double *box)
{
    double *enbox;
    H2P_calc_enclosing_box(dim, n, coord, proxy_file, &enbox);
    memcpy(box, enbox, sizeof(double) * 2 * dim);
    free(enbox);
}

void ref_generate_proxy_file(int dim, double tol, double min_width, double max_width,
                             int threads, const char *path)
{
    H2Pack_p h2;
    H2P_dense_mat_p *pp = NULL;
    const params_t p = make_params(dim, 1);
    const double min_L = min_width / 2.0, max_L = max_width / 2.0;
    const int n_levels = (int) ceil(log2(max_L / min_L)) + 2;
    omp_set_num_threads(threads);
    H2P_init(&h2, dim, 1, QR_REL_NRM, &tol);
    h2->root_enbox = (double *) malloc(sizeof(double) * 2 * dim);
    for (int k = 0; k < dim; k++) {
        h2->root_enbox[k] = -max_L;
        h2->root_enbox[dim + k] = 2.0 * max_L;
    }
    h2->max_level = n_levels - 1;
    H2P_generate_proxy_point_ID_file(h2, &p, kernel_eval, path, &pp);
    for (int i = 0; i < n_levels; i++) H2P_dense_mat_destroy(&pp[i]);
    free(pp);
    H2P_destroy(&h2);
}

ref_t *ref_partition(int dim, int n, const double *coord, const double *root_box, int max_points,
                     double min_width, double dof, double tol, int threads)
{
    ref_t *r = (ref_t *) calloc(1, sizeof(ref_t));
    omp_set_num_threads(threads);
    r->kernel = make_params(dim, dof);
    H2P_init(&r->h2, dim, 1, QR_REL_NRM, &tol);
    r->h2->root_enbox = (double *) malloc(sizeof(double) * 2 * dim);
    memcpy(r->h2->root_enbox, root_box, sizeof(double) * 2 * dim);
    H2P_partition_points(r->h2, n, coord, max_points, min_width);
    return r;
}

/* Proxy points of dof 1, whatever the degrees of freedom of the matrix, as in _h2.pyx */
void ref_proxies(ref_t *r, const char *path, int threads)
{
    const params_t p = make_params(r->kernel.pt_dim, 1);
    omp_set_num_threads(threads);
    H2P_generate_proxy_point_ID_file(r->h2, &p, kernel_eval, path, &r->pp);
    r->n_pp = r->h2->max_level + 1;
}

static void no_bimv(const double *c0, const int ld0, const int n0, const double *c1, const int ld1,
                    const int n1, const void *param, const double *in0, const double *in1,
                    double *out0, double *out1)
{
    abort();
}

void ref_build(ref_t *r, int threads)
{
    omp_set_num_threads(threads);
    H2P_build(r->h2, r->pp, 1, &r->kernel, kernel_eval, no_bimv, 1);
}

/* K times the nv columns of x, without the diagonal; with sum, also x_0^T M x_0 */
int ref_product(ref_t *r, int nv, const double *x, double *y, double *sum, int threads)
{
    const double *in[4];
    double *out[4];
    void *scratch = NULL;
    for (int c = 0; c < nv; c++) {
        in[c] = x + (size_t) c * r->h2->n_point;
        out[c] = y + (size_t) c * r->h2->n_point;
    }
    omp_set_num_threads(threads);
    const int status = tsne_h2_matmul(r->h2, nv, in, out, 1, sum != NULL ? kernel_eval_with_dof : NULL,
                                      sum, &scratch);
    tsne_h2_matmul_free(&scratch);
    return status;
}

void ref_free(ref_t *r)
{
    H2P_destroy(&r->h2);
    for (int i = 0; i < r->n_pp; i++) H2P_dense_mat_destroy(&r->pp[i]);
    free(r->pp);
    free(r);
}

/* n_node, n_leaf_node, max_level, min_adm_level */
void ref_sizes(const ref_t *r, int *out)
{
    const H2Pack_p h = r->h2;
    out[0] = h->n_node;
    out[1] = h->n_leaf_node;
    out[2] = h->max_level;
    out[3] = h->min_adm_level;
}

/* The order of the enum `Ints` in lib.rs */
const int *ref_ints(const ref_t *r, int which, size_t *len)
{
    const H2Pack_p h = r->h2;
    const size_t nodes = h->n_node, levels = h->max_level + 1;
    switch (which) {
        case 0: *len = nodes; return h->parent;
        case 1: *len = nodes * h->max_child; return h->children;
        case 2: *len = nodes; return h->n_child;
        case 3: *len = 2 * nodes; return h->pt_cluster;
        case 4: *len = nodes; return h->node_level;
        case 5: *len = nodes; return h->node_height;
        case 6: *len = levels; return h->level_n_node;
        case 7: *len = levels * h->n_leaf_node; return h->level_nodes;
        case 8: *len = levels; return h->height_n_node;
        case 9: *len = levels * h->n_leaf_node; return h->height_nodes;
        case 10: *len = h->n_point; return h->coord_idx;
        case 11: *len = 2 * (size_t) h->n_r_adm_pair; return h->r_adm_pairs;
        case 12: *len = 2 * (size_t) h->n_r_inadm_pair; return h->r_inadm_pairs;
    }
    *len = 0;
    return NULL;
}

const double *ref_coords(const ref_t *r, size_t *len)
{
    *len = (size_t) r->h2->n_point * r->h2->pt_dim;
    return r->h2->coord;
}

const double *ref_boxes(const ref_t *r, size_t *len)
{
    *len = (size_t) r->h2->n_node * 2 * r->h2->pt_dim;
    return r->h2->enbox;
}

const int *ref_skeleton(const ref_t *r, int node, size_t *len)
{
    *len = r->h2->J[node]->length;
    return r->h2->J[node]->data;
}

/* U of a node (which = 0) or the proxy points of a level (which = 1) */
const double *ref_matrix(const ref_t *r, int which, int i, int *nrow, int *ncol, int *ld)
{
    const H2P_dense_mat_p m = which == 0 ? r->h2->U[i] : r->pp[i];
    *nrow = m->nrow;
    *ncol = m->ncol;
    *ld = m->ld;
    return m->data;
}
