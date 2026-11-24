#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void SimpleRadialSensorFromRigUpdateMp(
    float *SimpleRadialSensorFromRig_r_k,
    unsigned int SimpleRadialSensorFromRig_r_k_num_alloc,
    float *SimpleRadialSensorFromRig_Mp,
    unsigned int SimpleRadialSensorFromRig_Mp_num_alloc,
    const float *const beta, float *out_SimpleRadialSensorFromRig_Mp_kp1,
    unsigned int out_SimpleRadialSensorFromRig_Mp_kp1_num_alloc,
    float *out_SimpleRadialSensorFromRig_w,
    unsigned int out_SimpleRadialSensorFromRig_w_num_alloc,
    size_t problem_size);

} // namespace caspar