#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void PinholeSensorFromRigUpdateRFirst(
    float *PinholeSensorFromRig_r_k,
    unsigned int PinholeSensorFromRig_r_k_num_alloc,
    float *PinholeSensorFromRig_w,
    unsigned int PinholeSensorFromRig_w_num_alloc, const float *const negalpha,
    float *out_PinholeSensorFromRig_r_kp1,
    unsigned int out_PinholeSensorFromRig_r_kp1_num_alloc,
    float *const out_PinholeSensorFromRig_r_0_norm2_tot,
    float *const out_PinholeSensorFromRig_r_kp1_norm2_tot, size_t problem_size);

} // namespace caspar