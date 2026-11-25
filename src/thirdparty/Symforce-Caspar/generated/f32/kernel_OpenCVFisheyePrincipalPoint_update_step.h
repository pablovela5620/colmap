#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePrincipalPointUpdateStep(
    float *OpenCVFisheyePrincipalPoint_step_k,
    unsigned int OpenCVFisheyePrincipalPoint_step_k_num_alloc,
    float *OpenCVFisheyePrincipalPoint_p_kp1,
    unsigned int OpenCVFisheyePrincipalPoint_p_kp1_num_alloc,
    const float *const alpha, float *out_OpenCVFisheyePrincipalPoint_step_kp1,
    unsigned int out_OpenCVFisheyePrincipalPoint_step_kp1_num_alloc,
    size_t problem_size);

} // namespace caspar