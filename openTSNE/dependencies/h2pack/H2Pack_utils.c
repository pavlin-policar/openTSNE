#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <assert.h>
#include <math.h>
#include <omp.h>

#include "H2Pack_config.h"
#include "H2Pack_aux_structs.h"
#include "H2Pack_utils.h"
#include "utils.h"

// Check if two boxes are admissible
int H2P_check_box_admissible(const DTYPE *box0, const DTYPE *box1, const int pt_dim, const DTYPE alpha)
{
    for (int i = 0; i < pt_dim; i++)
    {
        // Radius of each box's i-th dimension
        DTYPE r0 = box0[pt_dim + i];
        DTYPE r1 = box1[pt_dim + i];
        // Center of each box's i-th dimension
        DTYPE c0 = box0[i] + 0.5 * r0;
        DTYPE c1 = box1[i] + 0.5 * r1;
        DTYPE min_r = MIN(r0, r1);
        DTYPE dist  = DABS(c0 - c1);
        if (dist >= alpha * min_r + 0.5 * (r0 + r1)) return 1;
    }
    return 0;
}

// Gather some columns from a matrix to another matrix
void H2P_gather_matrix_columns(
    const DTYPE *src_mat, const int src_ld, DTYPE *dst_mat, const int dst_ld,
    const int nrow, int *col_idx, const int ncol
)
{
    for (int irow = 0; irow < nrow; irow++)
    {
        const DTYPE *src_row = src_mat + src_ld * irow;
        DTYPE *dst_row = dst_mat + dst_ld * irow;
        for (int icol = 0; icol < ncol; icol++)
            dst_row[icol] = src_row[col_idx[icol]];
    }
}

// Evaluate a kernel matrix with OpenMP parallelization
void H2P_eval_kernel_matrix_OMP(
    kernel_eval_fptr krnl_eval, const void *krnl_param,
    const DTYPE *coord0, const int ld0, const int n0,
    const DTYPE *coord1, const int ld1, const int n1,
    DTYPE *kmat, const int ldk, const int n_thread
)
{
    #pragma omp parallel if(n_thread > 1) num_threads(n_thread)
    {
        int tid = omp_get_thread_num();
        int n0_blk_start, n0_blk_len;
        calc_block_spos_len(n0, omp_get_num_threads(), tid, &n0_blk_start, &n0_blk_len);
        DTYPE *kmat_srow = kmat + n0_blk_start * ldk;
        const DTYPE *coord0_spos = coord0 + n0_blk_start;
        krnl_eval(
            coord0_spos, ld0, n0_blk_len, coord1, ld1, n1,
            krnl_param, kmat_srow, ldk
        );
    }
}

// Check if a coordinate is in box [-L/2, L/2]^pt_dim
int H2P_point_in_box(const int pt_dim, DTYPE *coord, DTYPE L)
{
    int res = 1;
    DTYPE semi_L = L * 0.5;
    for (int i = 0; i < pt_dim; i++)
    {
        DTYPE coord_i = coord[i];
        if ((coord_i < -semi_L) || (coord_i > semi_L))
        {
            res = 0;
            break;
        }
    }
    return res;
}

// Generate npt uniformly distributed random points in a ring
// [-L1/2, L1/2]^pt_dim excluding [-L0/2, L0/2]^pt_dim
void H2P_gen_coord_in_ring(const int npt, const int pt_dim, const DTYPE L0, const DTYPE L1, DTYPE *coord, const int ldc, uint64_t *rng)
{
    const DTYPE semi_L1 = 0.5 * L1;
    DTYPE coord_i[8];
    ASSERT_PRINTF(pt_dim <= 8, "Temporary array too small (8 < %d)\n", pt_dim);
    for (int i = 0; i < npt; i++)
    {
        int flag = 0;
        while (flag == 0)
        {
            for (int j = 0; j < pt_dim; j++) coord_i[j] = (DTYPE) H2P_rand_uniform(rng) * L1 - semi_L1;
            if ((H2P_point_in_box(pt_dim, coord_i, L1) == 1) && (H2P_point_in_box(pt_dim, coord_i, L0) == 0))
            {
                flag = 1;
                for (int j = 0; j < pt_dim; j++) coord[j * ldc + i] = coord_i[j];
            }
        }
    }
}

// Ramdonly sample k different integers in [0, n-1]
void H2P_rand_sample(const int n, const int k, int *samples, void *workbuf, uint64_t *rng)
{
    // TODO: replace this with a bitmap implementation
    uint8_t *flag = NULL;
    if (workbuf != NULL) flag = (uint8_t *) workbuf;
    else flag = (uint8_t *) malloc(n);
    memset(flag, 0, n);
    for (int i = 0; i < k; i++)
    {
        int idx = H2P_rand_int(rng, n);
        while (flag[idx] == 1) idx = H2P_rand_int(rng, n);
        samples[i] = idx;
        flag[idx] = 1;
    }
    if (workbuf == NULL) free(flag);
}

// Generate a random sparse matrix A for calculating y^T := A^T * x^T
void H2P_gen_rand_sparse_mat_trans(
    const int max_nnz_col, const int k, const int n,
    H2P_dense_mat_p A_valbuf, H2P_int_vec_p A_idxbuf, uint64_t *rng
)
{
    // Note: we calculate y^T := A^T * x^T. Since x/y is row-major,
    // each of its row is a column of x^T/y^T. We can just use SpMV
    // to calculate y^T(:, i) := A^T * x^T(:, i).
    int rand_nnz_col = (max_nnz_col <= k) ? max_nnz_col : k;
    int nnz = n * rand_nnz_col;
    H2P_dense_mat_resize(A_valbuf, 1, nnz);
    H2P_int_vec_set_capacity(A_idxbuf, (n + 1) + nnz + k);
    DTYPE *val = A_valbuf->data;
    int *row_ptr = A_idxbuf->data;
    int *col_idx = row_ptr + (n + 1);
    int *flag = col_idx + nnz;
    memset(flag, 0, sizeof(int) * k);
    for (int i = 0; i < nnz; i++)
        val[i] = (DTYPE) (2.0 * H2P_rand_int(rng, 2) - 1.0);
    for (int i = 0; i < n; i++)
    {
        row_ptr[i] = i * rand_nnz_col;
        int *row_i_cols = col_idx + i * rand_nnz_col;
        H2P_rand_sample(k, rand_nnz_col, row_i_cols, flag, rng);
    }
    row_ptr[n] = nnz;
    A_idxbuf->length = (n + 1) + nnz;
}

// Calculate y^T := A^T * x^T, where A is a sparse matrix, x and y are row-major matrices
void H2P_calc_sparse_mm_trans(
    const int m, const int n, const int k,
    H2P_dense_mat_p A_valbuf, H2P_int_vec_p A_idxbuf,
    DTYPE *x, const int ldx, DTYPE *y, const int ldy
)
{
    const DTYPE *val = A_valbuf->data;
    const int *row_ptr = A_idxbuf->data;
    const int *col_idx = row_ptr + (n + 1);  // A is k-by-n
    // Doing a naive OpenMP CSR SpMM here is good enough, using MKL SpBLAS is actually
    // slower, probably due to the cost of optimizing the storage of sparse matrix
    int i;
    #pragma omp parallel for schedule(static)
    for (i = 0; i < m; i++)
    {
        DTYPE *x_i = x + i * ldx;
        DTYPE *y_i = y + i * ldy;

        for (int j = 0; j < n; j++)
        {
            DTYPE res = 0.0;
            int l;
            #pragma omp simd
            for (l = row_ptr[j]; l < row_ptr[j+1]; l++)
                res += val[l] * x_i[col_idx[l]];
            y_i[j] = res;
        }
    }
}

// Quick sorting an integer key-value pair array by key
void H2P_qsort_int_key_val(int *key, int *val, int l, int r)
{
    int i = l, j = r, tmp_key, tmp_val;
    int mid_key = key[(l + r) / 2];
    while (i <= j)
    {
        while (key[i] < mid_key) i++;
        while (key[j] > mid_key) j--;
        if (i <= j)
        {
            tmp_key = key[i]; key[i] = key[j]; key[j] = tmp_key;
            tmp_val = val[i]; val[i] = val[j]; val[j] = tmp_val;
            i++;  j--;
        }
    }
    if (i < r) H2P_qsort_int_key_val(key, val, i, r);
    if (j > l) H2P_qsort_int_key_val(key, val, l, j);
}

