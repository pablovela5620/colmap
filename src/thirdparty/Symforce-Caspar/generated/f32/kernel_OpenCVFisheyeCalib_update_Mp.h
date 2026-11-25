#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeCalibUpdateMp(
    float *OpenCVFisheyeCalib_r_k,
    unsigned int OpenCVFisheyeCalib_r_k_num_alloc, float *OpenCVFisheyeCalib_Mp,
    unsigned int OpenCVFisheyeCalib_Mp_num_alloc, const float *const beta,
    float *out_OpenCVFisheyeCalib_Mp_kp1,
    unsigned int out_OpenCVFisheyeCalib_Mp_kp1_num_alloc,
    float *out_OpenCVFisheyeCalib_w,
    unsigned int out_OpenCVFisheyeCalib_w_num_alloc, size_t problem_size);

} // namespace caspar