#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void FullOpenCVSensorFromRigAlphaDenominatorOrBetaNumerator(
    float *FullOpenCVSensorFromRig_p_kp1,
    unsigned int FullOpenCVSensorFromRig_p_kp1_num_alloc,
    float *FullOpenCVSensorFromRig_w,
    unsigned int FullOpenCVSensorFromRig_w_num_alloc,
    float *const FullOpenCVSensorFromRig_out, size_t problem_size);

} // namespace caspar