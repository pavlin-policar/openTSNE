// Adapted for openTSNE from tsne-h2pack's include/tsne_h2pack.h at commit 4afb89c
// (https://github.com/xinxing02/tsne-h2pack-python/blob/4afb89c281bef048f1452b943c07ed4cc43ab374/include/tsne_h2pack.h):
// declares only the fused product of tsne_h2_matmul.c, with openTSNE's arguments.
#pragma once
#include "H2Pack.h"

// Evaluates the block of the matrix's kernel on (coord0, coord1) into mat, as a
// kernel_eval_fptr does, and returns w0^T M w1 for the same block of a second kernel M
typedef DTYPE (*tsne_h2_second_fptr)(
    const DTYPE *coord0, const int ld0, const int n0,
    const DTYPE *coord1, const int ld1, const int n1,
    const void *krnl_param, DTYPE *mat, const int ldm,
    const DTYPE *w0, const DTYPE *w1
);

int tsne_h2_matmul(H2Pack_p h2, int nv, const DTYPE *const *X, DTYPE *const *Y, int skip_diag,
                   tsne_h2_second_fptr second, DTYPE *second_sum, void **ws);
void tsne_h2_matmul_free(void **ws);
