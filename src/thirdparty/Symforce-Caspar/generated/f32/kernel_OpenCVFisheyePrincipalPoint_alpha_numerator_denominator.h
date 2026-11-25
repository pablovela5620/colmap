#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePrincipalPointAlphaNumeratorDenominator(
    float *OpenCVFisheyePrincipalPoint_p_kp1,
    unsigned int OpenCVFisheyePrincipalPoint_p_kp1_num_alloc,
    float *OpenCVFisheyePrincipalPoint_r_k,
    unsigned int OpenCVFisheyePrincipalPoint_r_k_num_alloc,
    float *OpenCVFisheyePrincipalPoint_w,
    unsigned int OpenCVFisheyePrincipalPoint_w_num_alloc,
    float *const OpenCVFisheyePrincipalPoint_total_ag,
    float *const OpenCVFisheyePrincipalPoint_total_ac, size_t problem_size);

} // namespace caspar