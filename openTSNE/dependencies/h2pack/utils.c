// @brief    : Implementations of some helper functions I use here and there
// @author   : Hua Huang <huangh223@gatech.edu>
// @modified : 2023-05-09

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <complex.h>
#include <sys/time.h>
#include <math.h>

#include "utils.h"

// Get wall-clock time in seconds
double get_wtime_sec()
{
    double sec;
    struct timeval tv;
    gettimeofday(&tv, NULL);
    sec = tv.tv_sec + (double) tv.tv_usec / 1000000.0;
    return sec;
}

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

// Optional pool for large aligned blocks (off by default, see malloc_aligned_pool_enable()).
// An application that destroys and rebuilds an H2 matrix of similar size many times
// otherwise pays, on every build, for page-faulting the fresh B/D storage (hundreds of
// MB) back in -- faults are serviced one page at a time, so this does not scale with
// threads. A freed large block is parked here and handed to the next request it fits.
#define MEM_POOL_SLOTS     64
#define MEM_POOL_MIN_BYTES ((size_t) 1 << 20)
typedef struct { void *ptr; size_t cap; int in_use; } mem_pool_slot_t;
static mem_pool_slot_t mem_pool[MEM_POOL_SLOTS];
static int mem_pool_enabled = 0;
static int mem_pool_n_slot  = 0;   // Slots [mem_pool_n_slot, MEM_POOL_SLOTS) have never been used
static long mem_pool_hits = 0, mem_pool_misses = 0;

void malloc_aligned_pool_stats(long *hits, long *misses)
{
    *hits = mem_pool_hits;
    *misses = mem_pool_misses;
}

void malloc_aligned_pool_enable(const int enable)
{
    #pragma omp critical(h2p_mem_pool)
    {
        mem_pool_enabled = enable;
        if (!enable)
        {
            for (int i = 0; i < MEM_POOL_SLOTS; i++)
            {
                if (mem_pool[i].ptr != NULL && !mem_pool[i].in_use)
                {
                    free(mem_pool[i].ptr);
                    #pragma omp atomic write
                    mem_pool[i].ptr = NULL;
                    mem_pool[i].cap = 0;
                }
            }
        }
    }
}

// Allocate a piece of aligned memory
void *malloc_aligned(size_t size, size_t alignment)
{
    void *ptr = NULL;
    if (mem_pool_enabled && size >= MEM_POOL_MIN_BYTES && alignment <= 64)
    {
        #pragma omp critical(h2p_mem_pool)
        {
            // Smallest parked block that fits without wasting more than half of it
            int best = -1;
            for (int i = 0; i < MEM_POOL_SLOTS; i++)
            {
                if (mem_pool[i].ptr == NULL || mem_pool[i].in_use) continue;
                if (mem_pool[i].cap < size || mem_pool[i].cap / 2 > size) continue;
                if (best < 0 || mem_pool[i].cap < mem_pool[best].cap) best = i;
            }
            if (best >= 0)
            {
                mem_pool_hits++;
                mem_pool[best].in_use = 1;
                ptr = mem_pool[best].ptr;
            } else {
                mem_pool_misses++;
                // A parked block just too small for this request is a stale one of the same
                // kind (the matrix grew): release it rather than let such blocks pile up
                for (int i = 0; i < MEM_POOL_SLOTS; i++)
                {
                    if (mem_pool[i].ptr == NULL || mem_pool[i].in_use) continue;
                    if (mem_pool[i].cap >= size || mem_pool[i].cap < size / 2) continue;
                    free(mem_pool[i].ptr);
                    #pragma omp atomic write
                    mem_pool[i].ptr = NULL;
                    mem_pool[i].cap = 0;
                }
                // New block with head-room, tracked in a free slot (evicting a parked one if needed)
                int slot = -1;
                for (int i = 0; i < MEM_POOL_SLOTS && slot < 0; i++)
                    if (mem_pool[i].ptr == NULL) slot = i;
                for (int i = 0; i < MEM_POOL_SLOTS && slot < 0; i++)
                {
                    if (mem_pool[i].in_use) continue;
                    free(mem_pool[i].ptr);
                    #pragma omp atomic write
                    mem_pool[i].ptr = NULL;
                    slot = i;
                }
                if (slot >= 0)
                {
                    size_t cap = size + size / 8;
                    if (posix_memalign(&ptr, 64, cap) != 0) ptr = NULL;
                    if (ptr != NULL)
                    {
                        mem_pool[slot].cap    = cap;
                        mem_pool[slot].in_use = 1;
                        #pragma omp atomic write
                        mem_pool[slot].ptr    = ptr;
                        if (slot >= mem_pool_n_slot)
                        {
                            #pragma omp atomic write
                            mem_pool_n_slot = slot + 1;
                        }
                    }
                }
            }
        }
        if (ptr != NULL) return ptr;
    }
    posix_memalign(&ptr, alignment, size);
    return ptr;
}

// Free a piece of aligned memory allocated by malloc_aligned()
void free_aligned(void *mem)
{
    if (mem == NULL) return;
    // Nearly all blocks are small ones that never entered the pool (several per tree node
    // in the H2 build), and taking the pool lock for each of them serializes the threads of
    // the build. Look for mem without the lock: the slot of a block that is in use -- as mem
    // is -- is not changed by any other thread, so a pooled block is always found.
    int slot = -1, n_slot;
    #pragma omp atomic read
    n_slot = mem_pool_n_slot;
    for (int i = 0; i < n_slot; i++)
    {
        void *ptr_i;
        #pragma omp atomic read
        ptr_i = mem_pool[i].ptr;
        if (ptr_i == mem) { slot = i; break; }
    }
    if (slot < 0)
    {
        free(mem);
        return;
    }
    int pooled = 0;
    #pragma omp critical(h2p_mem_pool)
    {
        // Check again: a slot being evicted can for a moment show the address of a block
        // that was just released and handed out again by malloc
        if (mem_pool[slot].ptr == mem && mem_pool[slot].in_use)
        {
            pooled = 1;
            if (mem_pool_enabled)
            {
                mem_pool[slot].in_use = 0;   // park it for the next request
            } else {
                free(mem);
                #pragma omp atomic write
                mem_pool[slot].ptr = NULL;
                mem_pool[slot].cap = 0;
                mem_pool[slot].in_use = 0;
            }
        }
    }
    if (!pooled) free(mem);
}

// Calculate the 2-norm of a vector
// Warning: this is a naive implementation, not numerically stable
double calc_2norm(const int len, const double *x)
{
    double res = 0.0;
    for (int i = 0; i < len; i++) res += x[i] * x[i];
    return sqrt(res);
}

// Calculate the 2-norm of the difference between two vectors
// and the 2-norm of the reference vector
void calc_err_2norm(
    const int len, const double *x0, const double *x1,
    double *x0_2norm_, double *err_2norm_
)
{
    double x0_2norm = 0.0, err_2norm = 0.0, diff;
    for (int i = 0; i < len; i++)
    {
        diff = x0[i] - x1[i];
        x0_2norm  += x0[i] * x0[i];
        err_2norm += diff  * diff;
    }
    *x0_2norm_  = sqrt(x0_2norm);
    *err_2norm_ = sqrt(err_2norm);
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

// Gather elements from a vector to another vector
void gather_vector_elements(const size_t dt_size, const int nelem, const int *idx, const void *src, void *dst)
{
    if (dt_size == 4)
    {
        const float *src_ = (float*) src;
        float *dst_ = (float*) dst;
        #if defined(_OPENMP)
        #pragma omp simd
        #endif
        for (int i = 0; i < nelem; i++) dst_[i] = src_[idx[i]];
    }
    if (dt_size == 8)
    {
        const double *src_ = (double*) src;
        double *dst_ = (double*) dst;
        #if defined(_OPENMP)
        #pragma omp simd
        #endif
        for (int i = 0; i < nelem; i++) dst_[i] = src_[idx[i]];
    }
    if (dt_size == 16)
    {
        const double _Complex *src_ = (double _Complex*) src;
        double _Complex *dst_ = (double _Complex*) dst;
        #if defined(_OPENMP)
        #pragma omp simd
        #endif
        for (int i = 0; i < nelem; i++) dst_[i] = src_[idx[i]];
    }
}

// Gather rows from a matrix to another matrix
void gather_matrix_rows(
    const size_t dt_size, const int nrow, const int ncol, const int *idx,
    const void *src, const int lds, void *dst, const int ldd
)
{
    const char *src_ = (char*) src;
    char *dst_ = (char*) dst;
    const size_t lds_ = dt_size * (size_t) lds;
    const size_t ldd_ = dt_size * (size_t) ldd;
    const size_t row_msize = dt_size * (size_t) ncol;
    #if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
    #endif
    for (int irow = 0; irow < nrow; irow++)
    {
        size_t src_offset = (size_t) idx[irow] * lds_;
        size_t dst_offset = (size_t) irow * ldd_;
        memcpy(dst_ + dst_offset, src_ + src_offset, row_msize);
    }
}

// Gather columns from a matrix to another matrix
void gather_matrix_cols(
    const size_t dt_size, const int nrow, const int ncol, const int *idx,
    const void *src, const int lds, void *dst, const int ldd
)
{
    const char *src_ = (char*) src;
    char *dst_ = (char*) dst;
    const size_t lds_ = dt_size * (size_t) lds;
    const size_t ldd_ = dt_size * (size_t) ldd;
    #if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
    #endif
    for (int irow = 0; irow < nrow; irow++)
    {
        size_t src_offset = (size_t) irow * lds_;
        size_t dst_offset = (size_t) irow * ldd_;
        gather_vector_elements(dt_size, ncol, idx, src_ + src_offset, dst_ + dst_offset);
    }
}

// Print a matrix to standard output
void print_matrix(
    const int dtype, const int stype, const void *mat, const int ldm,
    const int nrow, const int ncol, const char *fmt, const char *name
)
{
    printf("%s:\n", name);
    int row_stride, col_stride;
    if (stype == 0)
    {
        row_stride = ldm;
        col_stride = 1;
    } else {
        row_stride = 1;
        col_stride = ldm;
    }

    #define PRINT_MATRIX(DTYPE) \
    do { \
        const DTYPE *mat_ = (const DTYPE *) mat; \
        for (int i = 0; i < nrow; i++) \
        { \
            for (int j = 0; j < ncol; j++) \
            { \
                printf(fmt, mat_[i * row_stride + j * col_stride]); \
            } \
            printf("\n"); \
        } \
    } while (0)

    if (dtype == 0) PRINT_MATRIX(int);
    if (dtype == 1) PRINT_MATRIX(double);

    #undef PRINT_MATRIX
}
