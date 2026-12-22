#ifndef __H2PACK_GEN_PROXY_POINT_H__
#define __H2PACK_GEN_PROXY_POINT_H__

#include "H2Pack_typedef.h"

#ifdef __cplusplus
extern "C" {
#endif

void H2P_generate_proxy_point_ID(
    const int pt_dim, const int krnl_dim, const DTYPE reltol, const int max_level, const int min_level,
    DTYPE max_L, const void *krnl_param, kernel_eval_fptr krnl_eval, H2P_dense_mat_p **pp_
);

// Write a set of proxy points to a text file
// Input parameters:
//   fname     : File name
//   pt_dim    : Point dimension
//   reltol    : Proxy point selection relative error tolerance
//   L3_nlayer : Y box exterior boundary size factor
//   minL      : Radius of the minimal proxy point set (pp[0])
//   num_pp    : Number of proxy point sets
//   pp        : Proxy point sets. Radius of pp[i] should == 2 * radius of pp[i-1]
void H2P_write_proxy_point_file(
    const char *fname, const int pt_dim, const DTYPE reltol, const int L3_nlayer,
    const DTYPE minL, const int num_pp, H2P_dense_mat_p *pp
);

// Generate proxy points for constructing H2 projection and skeleton matrices using
// ID compress, also try to load proxy points from a file and update this file
// Input parameters:
//   h2pack     : Initialized H2Pack structure
//   krnl_param : Pointer to kernel function parameter array
//   krnl_eval  : Pointer to kernel matrix evaluation function
//   fname      : Proxy point file name, if == NULL or cannot find that file, compute all proxy points
// Output parameter:
//   pp_  : Array of proxy points for each level
void H2P_generate_proxy_point_ID_file(
    H2Pack_p h2pack, const void *krnl_param, kernel_eval_fptr krnl_eval,
    const char *fname, H2P_dense_mat_p **pp_
);

#ifdef __cplusplus
}
#endif

#endif
