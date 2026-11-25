#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePoseAlphaDenominatorOrBetaNumerator(
    float *OpenCVFisheyePose_p_kp1,
    unsigned int OpenCVFisheyePose_p_kp1_num_alloc, float *OpenCVFisheyePose_w,
    unsigned int OpenCVFisheyePose_w_num_alloc,
    float *const OpenCVFisheyePose_out, size_t problem_size);

} // namespace caspar