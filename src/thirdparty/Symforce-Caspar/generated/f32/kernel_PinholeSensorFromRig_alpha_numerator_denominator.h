#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void PinholeSensorFromRigAlphaNumeratorDenominator(
    float *PinholeSensorFromRig_p_kp1,
    unsigned int PinholeSensorFromRig_p_kp1_num_alloc,
    float *PinholeSensorFromRig_r_k,
    unsigned int PinholeSensorFromRig_r_k_num_alloc,
    float *PinholeSensorFromRig_w,
    unsigned int PinholeSensorFromRig_w_num_alloc,
    float *const PinholeSensorFromRig_total_ag,
    float *const PinholeSensorFromRig_total_ac, size_t problem_size);

} // namespace caspar