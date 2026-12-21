// Include the original translation unit to reach its static proxy cache helpers.
#include "tsne_h2pack.c"

int reference(int n, int d, double tol, double *y, double *force, double *z,
              double *s, double *v, int *used, int repeats)
{
    tsne_params_t params = tsne_create_default_params();
    params.num_threads = 1;
    params.h2_tol = tol;
    params.h2_leaf_size = 100;
    params.h2_rebuild_freq = 1;
    params.verbose = 0;
    tsne_workspace_t ws = {0};
    ws.params = &params;
    ws.n_point = n;
    ws.low_dim = d;
    ws.Y = y;
    ws.ones = malloc(n * sizeof(double));
    if (!ws.ones) return -1;
    for (int i = 0; i < n; ++i) ws.ones[i] = 1;
    ws.temp_cache_file = tsne_acquire_proxy_cache(d, tol, 0);
    int status = -1;
    if (!ws.temp_cache_file) goto done;
    for (int j = 0; j < repeats; ++j) {
        ws.s = s + j * n;
        ws.v = v + j * n * d;
        double *g = force + j * n * d;
        if (update_h2_matrix(&ws, 1)) goto done;
        used[j] = ws.h2pack_W != NULL;
        z[j] = compute_repulsive_forces_h2pack(ws.h2pack_W, y, d, n, &ws, g, 0);
        // openTSNE leaves the factor four out of both halves of the gradient.
        for (int i = 0; i < n * d; ++i) g[i] *= -0.25;
    }
    status = 0;
done:
    if (ws.h2pack_W) H2P_destroy(&ws.h2pack_W);
    tsne_h2_matmul_free(&ws.mm_ws);
    tsne_pp_cache_free(&ws.pp_cache);
    if (ws.temp_cache_file) {
        unlink(ws.temp_cache_file);
        free(ws.temp_cache_file);
    }
    free(ws.ones);
    return status;
}
