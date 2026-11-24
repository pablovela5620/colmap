#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void PinholeSensorFromRigUpdateMp(
    float *PinholeSensorFromRig_r_k,
    unsigned int PinholeSensorFromRig_r_k_num_alloc,
    float *PinholeSensorFromRig_Mp,
    unsigned int PinholeSensorFromRig_Mp_num_alloc, const float *const beta,
    float *out_PinholeSensorFromRig_Mp_kp1,
    unsigned int out_PinholeSensorFromRig_Mp_kp1_num_alloc,
    float *out_PinholeSensorFromRig_w,
    unsigned int out_PinholeSensorFromRig_w_num_alloc, size_t problem_size);

} // namespace caspar