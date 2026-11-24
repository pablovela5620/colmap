#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void FullOpenCVSensorFromRigUpdateMp(
    float *FullOpenCVSensorFromRig_r_k,
    unsigned int FullOpenCVSensorFromRig_r_k_num_alloc,
    float *FullOpenCVSensorFromRig_Mp,
    unsigned int FullOpenCVSensorFromRig_Mp_num_alloc, const float *const beta,
    float *out_FullOpenCVSensorFromRig_Mp_kp1,
    unsigned int out_FullOpenCVSensorFromRig_Mp_kp1_num_alloc,
    float *out_FullOpenCVSensorFromRig_w,
    unsigned int out_FullOpenCVSensorFromRig_w_num_alloc, size_t problem_size);

} // namespace caspar