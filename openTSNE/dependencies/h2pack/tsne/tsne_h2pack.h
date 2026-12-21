#pragma once
#include "H2Pack.h"

int tsne_h2_matmul(H2Pack_p h2, int nv, const DTYPE *const *X, DTYPE *const *Y, int skip_diag, void **ws);
void tsne_h2_matmul_free(void **ws);
