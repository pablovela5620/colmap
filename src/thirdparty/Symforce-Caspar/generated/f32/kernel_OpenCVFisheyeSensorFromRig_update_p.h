#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeSensorFromRigUpdateP(
    float *OpenCVFisheyeSensorFromRig_z,
    unsigned int OpenCVFisheyeSensorFromRig_z_num_alloc,
    float *OpenCVFisheyeSensorFromRig_p_k,
    unsigned int OpenCVFisheyeSensorFromRig_p_k_num_alloc,
    const float *const beta, float *out_OpenCVFisheyeSensorFromRig_p_kp1,
    unsigned int out_OpenCVFisheyeSensorFromRig_p_kp1_num_alloc,
    size_t problem_size);

} // namespace caspar