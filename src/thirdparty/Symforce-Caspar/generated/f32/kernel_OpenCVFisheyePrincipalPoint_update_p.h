#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePrincipalPointUpdateP(
    float *OpenCVFisheyePrincipalPoint_z,
    unsigned int OpenCVFisheyePrincipalPoint_z_num_alloc,
    float *OpenCVFisheyePrincipalPoint_p_k,
    unsigned int OpenCVFisheyePrincipalPoint_p_k_num_alloc,
    const float *const beta, float *out_OpenCVFisheyePrincipalPoint_p_kp1,
    unsigned int out_OpenCVFisheyePrincipalPoint_p_kp1_num_alloc,
    size_t problem_size);

} // namespace caspar