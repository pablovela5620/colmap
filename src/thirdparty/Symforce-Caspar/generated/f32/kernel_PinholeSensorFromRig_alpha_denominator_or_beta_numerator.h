#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void PinholeSensorFromRigAlphaDenominatorOrBetaNumerator(
    float *PinholeSensorFromRig_p_kp1,
    unsigned int PinholeSensorFromRig_p_kp1_num_alloc,
    float *PinholeSensorFromRig_w,
    unsigned int PinholeSensorFromRig_w_num_alloc,
    float *const PinholeSensorFromRig_out, size_t problem_size);

} // namespace caspar