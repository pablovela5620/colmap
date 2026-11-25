#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePrincipalPointUpdateMp(
    float *OpenCVFisheyePrincipalPoint_r_k,
    unsigned int OpenCVFisheyePrincipalPoint_r_k_num_alloc,
    float *OpenCVFisheyePrincipalPoint_Mp,
    unsigned int OpenCVFisheyePrincipalPoint_Mp_num_alloc,
    const float *const beta, float *out_OpenCVFisheyePrincipalPoint_Mp_kp1,
    unsigned int out_OpenCVFisheyePrincipalPoint_Mp_kp1_num_alloc,
    float *out_OpenCVFisheyePrincipalPoint_w,
    unsigned int out_OpenCVFisheyePrincipalPoint_w_num_alloc,
    size_t problem_size);

} // namespace caspar