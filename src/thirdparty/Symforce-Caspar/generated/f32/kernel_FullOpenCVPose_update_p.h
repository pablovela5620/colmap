#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void FullOpenCVPoseUpdateP(
    float *FullOpenCVPose_z, unsigned int FullOpenCVPose_z_num_alloc,
    float *FullOpenCVPose_p_k, unsigned int FullOpenCVPose_p_k_num_alloc,
    const float *const beta, float *out_FullOpenCVPose_p_kp1,
    unsigned int out_FullOpenCVPose_p_kp1_num_alloc, size_t problem_size);

} // namespace caspar