#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeSensorFromRigUpdateStep(
    float *OpenCVFisheyeSensorFromRig_step_k,
    unsigned int OpenCVFisheyeSensorFromRig_step_k_num_alloc,
    float *OpenCVFisheyeSensorFromRig_p_kp1,
    unsigned int OpenCVFisheyeSensorFromRig_p_kp1_num_alloc,
    const float *const alpha, float *out_OpenCVFisheyeSensorFromRig_step_kp1,
    unsigned int out_OpenCVFisheyeSensorFromRig_step_kp1_num_alloc,
    size_t problem_size);

} // namespace caspar