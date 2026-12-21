# H2 repulsion dependencies

`openTSNE._h2` uses these MIT-licensed sources. Each directory contains its upstream license.

- [H2Pack](https://github.com/xinxing02/H2Pack/tree/c45bb2c09ca4efdd73455df33bec5ee53a3278a2/src) supplies the tree, proxy points, compression, matrix construction and products. The headers include dependencies of `H2Pack.h`.
- [ASTER](https://github.com/huanghua1994/ASTER/tree/9bf3b072517bf156d6aa41bd3f1c045ac54eb7d9/include) supplies the vector headers under `ASTER/include`.
- [tsne-h2pack](https://github.com/xinxing02/tsne-h2pack-python/tree/4afb89c281bef048f1452b943c07ed4cc43ab374/src) supplies `tsne/tsne_h2_matmul.c` and the algorithm adapted in `_h2.pyx`. The fused product applies the same matrix to the ones vector and all embedding coordinates in one traversal.

The C sources and ASTER headers have normalized whitespace. `tsne/tsne_h2pack.h` declares only the fused product and its cleanup function. The fused product in `tsne/tsne_h2_matmul.c` takes one more argument than upstream's, `skip_diag`, which leaves the diagonal of the matrix out of the product: upstream adds it and has the caller subtract it, which loses the rest of a row once the points are far apart. It also adds the blocks of the matrix into accumulators that belong to fixed parts of the block lists, where upstream's belong to threads that take blocks as they come: a product is then the same on every call, and correct when the OpenMP runtime grants fewer threads than requested. `linalg_lib_wrapper.h` selects Accelerate on macOS and CBLAS elsewhere. It leaves the host application's BLAS thread settings alone. The subset does not need LAPACKE.
