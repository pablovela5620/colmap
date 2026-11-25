#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePoseUpdateP(
    float *OpenCVFisheyePose_z, unsigned int OpenCVFisheyePose_z_num_alloc,
    float *OpenCVFisheyePose_p_k, unsigned int OpenCVFisheyePose_p_k_num_alloc,
    const float *const beta, float *out_OpenCVFisheyePose_p_kp1,
    unsigned int out_OpenCVFisheyePose_p_kp1_num_alloc, size_t problem_size);

} // namespace caspar