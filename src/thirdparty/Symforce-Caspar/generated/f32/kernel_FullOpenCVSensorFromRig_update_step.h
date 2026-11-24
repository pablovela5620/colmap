#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void FullOpenCVSensorFromRigUpdateStep(
    float *FullOpenCVSensorFromRig_step_k,
    unsigned int FullOpenCVSensorFromRig_step_k_num_alloc,
    float *FullOpenCVSensorFromRig_p_kp1,
    unsigned int FullOpenCVSensorFromRig_p_kp1_num_alloc,
    const float *const alpha, float *out_FullOpenCVSensorFromRig_step_kp1,
    unsigned int out_FullOpenCVSensorFromRig_step_kp1_num_alloc,
    size_t problem_size);

} // namespace caspar