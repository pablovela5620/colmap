#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void FullOpenCVPoseUpdateMp(
    float *FullOpenCVPose_r_k, unsigned int FullOpenCVPose_r_k_num_alloc,
    float *FullOpenCVPose_Mp, unsigned int FullOpenCVPose_Mp_num_alloc,
    const float *const beta, float *out_FullOpenCVPose_Mp_kp1,
    unsigned int out_FullOpenCVPose_Mp_kp1_num_alloc,
    float *out_FullOpenCVPose_w, unsigned int out_FullOpenCVPose_w_num_alloc,
    size_t problem_size);

} // namespace caspar