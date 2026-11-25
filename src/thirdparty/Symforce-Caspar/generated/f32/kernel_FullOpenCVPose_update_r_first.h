#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void FullOpenCVPoseUpdateRFirst(
    float *FullOpenCVPose_r_k, unsigned int FullOpenCVPose_r_k_num_alloc,
    float *FullOpenCVPose_w, unsigned int FullOpenCVPose_w_num_alloc,
    const float *const negalpha, float *out_FullOpenCVPose_r_kp1,
    unsigned int out_FullOpenCVPose_r_kp1_num_alloc,
    float *const out_FullOpenCVPose_r_0_norm2_tot,
    float *const out_FullOpenCVPose_r_kp1_norm2_tot, size_t problem_size);

} // namespace caspar