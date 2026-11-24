#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void SimpleRadialSensorFromRigUpdateP(
    float *SimpleRadialSensorFromRig_z,
    unsigned int SimpleRadialSensorFromRig_z_num_alloc,
    float *SimpleRadialSensorFromRig_p_k,
    unsigned int SimpleRadialSensorFromRig_p_k_num_alloc,
    const float *const beta, float *out_SimpleRadialSensorFromRig_p_kp1,
    unsigned int out_SimpleRadialSensorFromRig_p_kp1_num_alloc,
    size_t problem_size);

} // namespace caspar