#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void SimpleRadialSensorFromRigUpdateRFirst(
    float *SimpleRadialSensorFromRig_r_k,
    unsigned int SimpleRadialSensorFromRig_r_k_num_alloc,
    float *SimpleRadialSensorFromRig_w,
    unsigned int SimpleRadialSensorFromRig_w_num_alloc,
    const float *const negalpha, float *out_SimpleRadialSensorFromRig_r_kp1,
    unsigned int out_SimpleRadialSensorFromRig_r_kp1_num_alloc,
    float *const out_SimpleRadialSensorFromRig_r_0_norm2_tot,
    float *const out_SimpleRadialSensorFromRig_r_kp1_norm2_tot,
    size_t problem_size);

} // namespace caspar