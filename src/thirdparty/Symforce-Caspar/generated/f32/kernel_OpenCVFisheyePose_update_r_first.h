#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePoseUpdateRFirst(
    float *OpenCVFisheyePose_r_k, unsigned int OpenCVFisheyePose_r_k_num_alloc,
    float *OpenCVFisheyePose_w, unsigned int OpenCVFisheyePose_w_num_alloc,
    const float *const negalpha, float *out_OpenCVFisheyePose_r_kp1,
    unsigned int out_OpenCVFisheyePose_r_kp1_num_alloc,
    float *const out_OpenCVFisheyePose_r_0_norm2_tot,
    float *const out_OpenCVFisheyePose_r_kp1_norm2_tot, size_t problem_size);

} // namespace caspar