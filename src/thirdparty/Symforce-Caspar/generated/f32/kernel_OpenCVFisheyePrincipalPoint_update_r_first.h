#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePrincipalPointUpdateRFirst(
    float *OpenCVFisheyePrincipalPoint_r_k,
    unsigned int OpenCVFisheyePrincipalPoint_r_k_num_alloc,
    float *OpenCVFisheyePrincipalPoint_w,
    unsigned int OpenCVFisheyePrincipalPoint_w_num_alloc,
    const float *const negalpha, float *out_OpenCVFisheyePrincipalPoint_r_kp1,
    unsigned int out_OpenCVFisheyePrincipalPoint_r_kp1_num_alloc,
    float *const out_OpenCVFisheyePrincipalPoint_r_0_norm2_tot,
    float *const out_OpenCVFisheyePrincipalPoint_r_kp1_norm2_tot,
    size_t problem_size);

} // namespace caspar