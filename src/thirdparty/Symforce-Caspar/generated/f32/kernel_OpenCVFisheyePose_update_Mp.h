#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePoseUpdateMp(
    float *OpenCVFisheyePose_r_k, unsigned int OpenCVFisheyePose_r_k_num_alloc,
    float *OpenCVFisheyePose_Mp, unsigned int OpenCVFisheyePose_Mp_num_alloc,
    const float *const beta, float *out_OpenCVFisheyePose_Mp_kp1,
    unsigned int out_OpenCVFisheyePose_Mp_kp1_num_alloc,
    float *out_OpenCVFisheyePose_w,
    unsigned int out_OpenCVFisheyePose_w_num_alloc, size_t problem_size);

} // namespace caspar