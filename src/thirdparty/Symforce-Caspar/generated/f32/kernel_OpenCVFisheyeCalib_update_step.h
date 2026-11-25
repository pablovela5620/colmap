#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeCalibUpdateStep(
    float *OpenCVFisheyeCalib_step_k,
    unsigned int OpenCVFisheyeCalib_step_k_num_alloc,
    float *OpenCVFisheyeCalib_p_kp1,
    unsigned int OpenCVFisheyeCalib_p_kp1_num_alloc, const float *const alpha,
    float *out_OpenCVFisheyeCalib_step_kp1,
    unsigned int out_OpenCVFisheyeCalib_step_kp1_num_alloc,
    size_t problem_size);

} // namespace caspar