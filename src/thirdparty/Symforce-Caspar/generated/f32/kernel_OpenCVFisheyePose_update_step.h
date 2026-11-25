#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePoseUpdateStep(
    float *OpenCVFisheyePose_step_k,
    unsigned int OpenCVFisheyePose_step_k_num_alloc,
    float *OpenCVFisheyePose_p_kp1,
    unsigned int OpenCVFisheyePose_p_kp1_num_alloc, const float *const alpha,
    float *out_OpenCVFisheyePose_step_kp1,
    unsigned int out_OpenCVFisheyePose_step_kp1_num_alloc, size_t problem_size);

} // namespace caspar