#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void SimpleRadialSensorFromRigUpdateStep(
    float *SimpleRadialSensorFromRig_step_k,
    unsigned int SimpleRadialSensorFromRig_step_k_num_alloc,
    float *SimpleRadialSensorFromRig_p_kp1,
    unsigned int SimpleRadialSensorFromRig_p_kp1_num_alloc,
    const float *const alpha, float *out_SimpleRadialSensorFromRig_step_kp1,
    unsigned int out_SimpleRadialSensorFromRig_step_kp1_num_alloc,
    size_t problem_size);

} // namespace caspar