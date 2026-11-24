#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void PinholeSensorFromRigUpdateStep(
    float *PinholeSensorFromRig_step_k,
    unsigned int PinholeSensorFromRig_step_k_num_alloc,
    float *PinholeSensorFromRig_p_kp1,
    unsigned int PinholeSensorFromRig_p_kp1_num_alloc, const float *const alpha,
    float *out_PinholeSensorFromRig_step_kp1,
    unsigned int out_PinholeSensorFromRig_step_kp1_num_alloc,
    size_t problem_size);

} // namespace caspar