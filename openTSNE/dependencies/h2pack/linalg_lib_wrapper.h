#pragma once

// This subset uses CBLAS only. Do not change process-wide BLAS thread limits.
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
typedef enum CBLAS_TRANSPOSE CBLAS_TRANSPOSE;
typedef enum CBLAS_ORDER CBLAS_LAYOUT;
#else
#include <cblas.h>
#endif
#define BLAS_SET_NUM_THREADS(n) ((void)(n))
