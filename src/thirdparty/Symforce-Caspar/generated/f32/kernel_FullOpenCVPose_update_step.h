#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void FullOpenCVPoseUpdateStep(
    float *FullOpenCVPose_step_k, unsigned int FullOpenCVPose_step_k_num_alloc,
    float *FullOpenCVPose_p_kp1, unsigned int FullOpenCVPose_p_kp1_num_alloc,
    const float *const alpha, float *out_FullOpenCVPose_step_kp1,
    unsigned int out_FullOpenCVPose_step_kp1_num_alloc, size_t problem_size);

} // namespace caspar