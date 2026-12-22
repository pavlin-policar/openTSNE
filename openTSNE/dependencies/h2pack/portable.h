// openTSNE's addition: what differs between compilers and platforms, and random numbers
// that do not.
#ifndef __H2PACK_PORTABLE_H__
#define __H2PACK_PORTABLE_H__

#include <stdint.h>
#include <stdio.h>

// Tasks need OpenMP 3.0. Microsoft's compiler has 2.0: there the code in a task runs in place
#if defined(_OPENMP) && _OPENMP >= 200805
#define H2P_OMP_TASKS 1
#else
#define H2P_OMP_TASKS 0
#endif

// Sequentially consistent operations on an int shared between threads
#ifdef _MSC_VER
#include <intrin.h>
#define H2P_FORCE_INLINE static __forceinline
static inline int  H2P_atomic_fetch_add(int *p, int v) { return (int) _InterlockedExchangeAdd((volatile long *) p, v); }
static inline int  H2P_atomic_load(int *p)             { return (int) _InterlockedOr((volatile long *) p, 0); }
static inline void H2P_atomic_store(int *p, int v)     { _InterlockedExchange((volatile long *) p, v); }
#else
#define H2P_FORCE_INLINE static inline __attribute__((always_inline))
static inline int  H2P_atomic_fetch_add(int *p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
static inline int  H2P_atomic_load(int *p)             { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
static inline void H2P_atomic_store(int *p, int v)     { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
#endif

// The generator of POSIX drand48(), which Windows lacks, with its state held by the caller
static inline uint64_t H2P_rand_seed(uint32_t seed) { return ((uint64_t) seed << 16) | 0x330E; }

// Uniform in [0, 1)
static inline double H2P_rand_uniform(uint64_t *state)
{
    *state = (*state * 0x5DEECE66Dull + 0xB) & 0xFFFFFFFFFFFFull;
    return (double) *state / 281474976710656.0;
}

// Uniform in {0, ..., n - 1}
static inline int H2P_rand_int(uint64_t *state, int n) { return (int) (H2P_rand_uniform(state) * n); }

// fopen() for a UTF-8 file name, which Windows' own fopen() would read in the local code page
FILE *H2P_fopen(const char *name, const char *mode);

#endif
