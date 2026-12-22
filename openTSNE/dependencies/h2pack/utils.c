// @brief    : Implementations of some helper functions I use here and there
// @author   : Hua Huang <huangh223@gatech.edu>
// @modified : 2023-05-09

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

#include "utils.h"

// Partition an array into multiple same-size blocks and return the
// start position of a given block
void calc_block_spos_len(
    const int len, const int nblk, const int iblk,
    int *blk_spos, int *blk_len
)
{
	if (iblk < 0 || iblk > nblk)
    {
        *blk_spos = -1;
        *blk_len  = 0;
        return;
    }
	int rem = len % nblk;
	int bs0 = len / nblk;
	int bs1 = bs0 + 1;
	if (iblk < rem)
    {
        *blk_spos = bs1 * iblk;
        *blk_len  = bs1;
    } else {
        *blk_spos = bs0 * iblk + rem;
        *blk_len  = bs0;
    }
}

// Copy a row-major matrix to another row-major matrix
void copy_matrix(
    const size_t dt_size, const int nrow, const int ncol,
    const void *src, const int lds, void *dst, const int ldd, const int use_omp
)
{
    const char *src_ = (char*) src;
    char *dst_ = (char*) dst;
    const size_t lds_ = dt_size * (size_t) lds;
    const size_t ldd_ = dt_size * (size_t) ldd;
    const size_t row_msize = dt_size * (size_t) ncol;
    if (use_omp == 0)
    {
        for (int irow = 0; irow < nrow; irow++)
        {
            size_t src_offset = (size_t) irow * lds_;
            size_t dst_offset = (size_t) irow * ldd_;
            memcpy(dst_ + dst_offset, src_ + src_offset, row_msize);
        }
    } else {
        #if defined(_OPENMP)
        #pragma omp parallel for schedule(static)
        #endif
        for (int irow = 0; irow < nrow; irow++)
        {
            size_t src_offset = (size_t) irow * lds_;
            size_t dst_offset = (size_t) irow * ldd_;
            memcpy(dst_ + dst_offset, src_ + src_offset, row_msize);
        }
    }
}

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

FILE *H2P_fopen(const char *name, const char *mode)
{
    wchar_t wmode[8];
    int len = MultiByteToWideChar(CP_UTF8, 0, name, -1, NULL, 0);
    if (len == 0 || MultiByteToWideChar(CP_UTF8, 0, mode, -1, wmode, 8) == 0) return NULL;
    wchar_t *wname = (wchar_t *) malloc(sizeof(wchar_t) * len);
    if (wname == NULL) return NULL;
    MultiByteToWideChar(CP_UTF8, 0, name, -1, wname, len);
    FILE *file = _wfopen(wname, wmode);
    free(wname);
    return file;
}
#else
FILE *H2P_fopen(const char *name, const char *mode) { return fopen(name, mode); }
#endif
