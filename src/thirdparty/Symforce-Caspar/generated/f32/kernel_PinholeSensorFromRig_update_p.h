#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void PinholeSensorFromRigUpdateP(
    float *PinholeSensorFromRig_z,
    unsigned int PinholeSensorFromRig_z_num_alloc,
    float *PinholeSensorFromRig_p_k,
    unsigned int PinholeSensorFromRig_p_k_num_alloc, const float *const beta,
    float *out_PinholeSensorFromRig_p_kp1,
    unsigned int out_PinholeSensorFromRig_p_kp1_num_alloc, size_t problem_size);

} // namespace caspar