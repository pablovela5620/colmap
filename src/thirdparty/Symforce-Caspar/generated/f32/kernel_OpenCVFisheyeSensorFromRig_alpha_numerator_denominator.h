#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeSensorFromRigAlphaNumeratorDenominator(
    float *OpenCVFisheyeSensorFromRig_p_kp1,
    unsigned int OpenCVFisheyeSensorFromRig_p_kp1_num_alloc,
    float *OpenCVFisheyeSensorFromRig_r_k,
    unsigned int OpenCVFisheyeSensorFromRig_r_k_num_alloc,
    float *OpenCVFisheyeSensorFromRig_w,
    unsigned int OpenCVFisheyeSensorFromRig_w_num_alloc,
    float *const OpenCVFisheyeSensorFromRig_total_ag,
    float *const OpenCVFisheyeSensorFromRig_total_ac, size_t problem_size);

} // namespace caspar