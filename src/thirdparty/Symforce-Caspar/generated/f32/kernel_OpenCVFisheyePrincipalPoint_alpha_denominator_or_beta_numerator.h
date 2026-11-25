#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePrincipalPointAlphaDenominatorOrBetaNumerator(
    float *OpenCVFisheyePrincipalPoint_p_kp1,
    unsigned int OpenCVFisheyePrincipalPoint_p_kp1_num_alloc,
    float *OpenCVFisheyePrincipalPoint_w,
    unsigned int OpenCVFisheyePrincipalPoint_w_num_alloc,
    float *const OpenCVFisheyePrincipalPoint_out, size_t problem_size);

} // namespace caspar