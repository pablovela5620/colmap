#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void FullOpenCVSensorFromRigUpdateRFirst(
    float *FullOpenCVSensorFromRig_r_k,
    unsigned int FullOpenCVSensorFromRig_r_k_num_alloc,
    float *FullOpenCVSensorFromRig_w,
    unsigned int FullOpenCVSensorFromRig_w_num_alloc,
    const float *const negalpha, float *out_FullOpenCVSensorFromRig_r_kp1,
    unsigned int out_FullOpenCVSensorFromRig_r_kp1_num_alloc,
    float *const out_FullOpenCVSensorFromRig_r_0_norm2_tot,
    float *const out_FullOpenCVSensorFromRig_r_kp1_norm2_tot,
    size_t problem_size);

} // namespace caspar