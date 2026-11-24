#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void FullOpenCVSensorFromRigAlphaNumeratorDenominator(
    float *FullOpenCVSensorFromRig_p_kp1,
    unsigned int FullOpenCVSensorFromRig_p_kp1_num_alloc,
    float *FullOpenCVSensorFromRig_r_k,
    unsigned int FullOpenCVSensorFromRig_r_k_num_alloc,
    float *FullOpenCVSensorFromRig_w,
    unsigned int FullOpenCVSensorFromRig_w_num_alloc,
    float *const FullOpenCVSensorFromRig_total_ag,
    float *const FullOpenCVSensorFromRig_total_ac, size_t problem_size);

} // namespace caspar