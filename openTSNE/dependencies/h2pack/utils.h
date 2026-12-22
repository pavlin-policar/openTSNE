// @brief    : Implementations of some helper functions I use here and there
// @author   : Hua Huang <huangh223@gatech.edu>
// @modified : 2023-05-09

#ifndef __HUANGH223_UTILS_H__
#define __HUANGH223_UTILS_H__

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "portable.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MIN(a, b)  ((a) < (b) ? (a) : (b))
#define MAX(a, b)  ((a) > (b) ? (a) : (b))

#define ERROR_PRINTF(fmt, ...)                      \
    do                                              \
    {                                               \
        fprintf(stderr, "[ERROR] %s, %d: " fmt,     \
                __FILE__, __LINE__, ##__VA_ARGS__); \
        fflush(stderr);                             \
    } while (0)

#define ASSERT_PRINTF(expr, fmt, ...)                   \
    do                                                  \
    {                                                   \
        if (!(expr))                                    \
        {                                               \
            fprintf(stderr, "[FATAL] %s, %d: " fmt,     \
                    __FILE__, __LINE__, ##__VA_ARGS__); \
            fflush(stderr);                             \
            assert(expr);                               \
        }                                               \
    } while (0)


// Partition an array into multiple same-size blocks and return the
// start position of a given block
// Input parameters:
//   len  : Length of the array
//   nblk : Total number of blocks to be partitioned
//   iblk : Index of the block whose start position we need.
//          0 <= iblk <= nblk, iblk == 0/nblk return 0/len.
// Output parameters:
//   *blk_spos : The start position of the iblk-th block, -1 means invalid parameters
//   *blk_len  : The length of the iblk-th block
void calc_block_spos_len(
    const int len, const int nblk, const int iblk,
    int *blk_spos, int *blk_len
);

// Copy a row-major matrix to another row-major matrix
// Input parameters:
//   dt_size : Size of matrix element data type, in bytes
//   nrow    : Number of rows to be copied
//   ncol    : Number of columns to be copied
//   src     : Size >= lds * nrow, source matrix
//   lds     : Leading dimension of src, >= ncol
//   ldd     : Leading dimension of dst, >= ncol
//   use_omp : 0 or 1, if this function should use OpenMP parallelization
// Output parameter:
//   dst : Size >= ldd * nrow, destination matrix
void copy_matrix(
    const size_t dt_size, const int nrow, const int ncol,
    const void *src, const int lds, void *dst, const int ldd, const int use_omp
);

#ifdef __cplusplus
}
#endif

#endif
