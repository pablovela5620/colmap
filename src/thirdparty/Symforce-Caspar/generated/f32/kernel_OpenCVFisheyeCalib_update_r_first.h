#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeCalibUpdateRFirst(
    float *OpenCVFisheyeCalib_r_k,
    unsigned int OpenCVFisheyeCalib_r_k_num_alloc, float *OpenCVFisheyeCalib_w,
    unsigned int OpenCVFisheyeCalib_w_num_alloc, const float *const negalpha,
    float *out_OpenCVFisheyeCalib_r_kp1,
    unsigned int out_OpenCVFisheyeCalib_r_kp1_num_alloc,
    float *const out_OpenCVFisheyeCalib_r_0_norm2_tot,
    float *const out_OpenCVFisheyeCalib_r_kp1_norm2_tot, size_t problem_size);

} // namespace caspar