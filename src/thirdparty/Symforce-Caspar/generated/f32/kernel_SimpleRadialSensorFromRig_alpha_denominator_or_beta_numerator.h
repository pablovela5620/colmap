#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void SimpleRadialSensorFromRigAlphaDenominatorOrBetaNumerator(
    float *SimpleRadialSensorFromRig_p_kp1,
    unsigned int SimpleRadialSensorFromRig_p_kp1_num_alloc,
    float *SimpleRadialSensorFromRig_w,
    unsigned int SimpleRadialSensorFromRig_w_num_alloc,
    float *const SimpleRadialSensorFromRig_out, size_t problem_size);

} // namespace caspar