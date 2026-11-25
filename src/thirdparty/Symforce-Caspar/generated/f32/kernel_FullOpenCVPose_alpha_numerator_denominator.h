#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void FullOpenCVPoseAlphaNumeratorDenominator(
    float *FullOpenCVPose_p_kp1, unsigned int FullOpenCVPose_p_kp1_num_alloc,
    float *FullOpenCVPose_r_k, unsigned int FullOpenCVPose_r_k_num_alloc,
    float *FullOpenCVPose_w, unsigned int FullOpenCVPose_w_num_alloc,
    float *const FullOpenCVPose_total_ag, float *const FullOpenCVPose_total_ac,
    size_t problem_size);

} // namespace caspar