#ifndef __H2PACK_CONFIG_H__
#define __H2PACK_CONFIG_H__

// Parameters used in H2Pack

#define DOUBLE_SIZE     8
#define FLOAT_SIZE      4

#ifndef DTYPE_SIZE
#define DTYPE_SIZE      DOUBLE_SIZE     // Matrix data type: double or float
#endif

#if DTYPE_SIZE == DOUBLE_SIZE           // Marcos for double data type
#define DTYPE           double          // Data type
#define DTYPE_FMTSTR    "%lf"           // Data type format string
#define DABS            fabs            // Abs function
#define DLOG            log             // Natural logarithm function
#define DLOG2           log2            // Base-2 logarithm function
#define DEXP            exp             // Exponential function
#define DPOW            pow             // Power function
#define DSQRT           sqrt            // Sqrt function
#define DSIN            sin             // Sine function
#define DCOS            cos             // Cosine function
#define DERF            erf             // Erf function
#define DERFC           erfc            // Erfc function
#define DFLOOR          floor           // Floor function
#define DROUND          round           // Rounding function
#define DCEIL           ceil            // Ceiling function
#define DFMOD           fmod            // Floating point remainder function
#define N_DTYPE_64B     8               // 8 double == 64 bytes, for alignment
#define D_EPS           DBL_EPSILON     // Double precision machine epsilon
#endif


#if DTYPE_SIZE == FLOAT_SIZE            // Marcos for float data type
#define DTYPE           float
#define DTYPE_FMTSTR    "%f"
#define DABS            fabsf
#define DLOG            logf
#define DLOG2           log2f
#define DEXP            expf
#define DPOW            powf
#define DSQRT           sqrtf
#define DSIN            sinf
#define DCOS            cosf
#define DERF            erff
#define DERFC           erfcf
#define DFLOOR          floorf
#define DROUND          roundf
#define DFMOD           fmodf
#define DCEIL           ceilf
#define N_DTYPE_64B     16
#define D_EPS           FLT_EPSILON
#endif

#define QR_RANK         0               // Partial QR stop criteria: maximum rank
#define QR_REL_NRM      1               // Partial QR stop criteria: maximum relative column 2-norm
#define QR_ABS_NRM      2               // Partial QR stop criteria: maximum absolute column 2-norm

#define ALPHA_H2        0.999999        // Admissible coefficient for H2,  == 1 here

#endif
