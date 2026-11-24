#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void FullOpenCVSensorFromRigUpdateP(
    float *FullOpenCVSensorFromRig_z,
    unsigned int FullOpenCVSensorFromRig_z_num_alloc,
    float *FullOpenCVSensorFromRig_p_k,
    unsigned int FullOpenCVSensorFromRig_p_k_num_alloc, const float *const beta,
    float *out_FullOpenCVSensorFromRig_p_kp1,
    unsigned int out_FullOpenCVSensorFromRig_p_kp1_num_alloc,
    size_t problem_size);

} // namespace caspar