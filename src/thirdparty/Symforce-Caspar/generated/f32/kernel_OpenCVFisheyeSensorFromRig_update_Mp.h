#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeSensorFromRigUpdateMp(
    float *OpenCVFisheyeSensorFromRig_r_k,
    unsigned int OpenCVFisheyeSensorFromRig_r_k_num_alloc,
    float *OpenCVFisheyeSensorFromRig_Mp,
    unsigned int OpenCVFisheyeSensorFromRig_Mp_num_alloc,
    const float *const beta, float *out_OpenCVFisheyeSensorFromRig_Mp_kp1,
    unsigned int out_OpenCVFisheyeSensorFromRig_Mp_kp1_num_alloc,
    float *out_OpenCVFisheyeSensorFromRig_w,
    unsigned int out_OpenCVFisheyeSensorFromRig_w_num_alloc,
    size_t problem_size);

} // namespace caspar