#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeCalibUpdateP(
    float *OpenCVFisheyeCalib_z, unsigned int OpenCVFisheyeCalib_z_num_alloc,
    float *OpenCVFisheyeCalib_p_k,
    unsigned int OpenCVFisheyeCalib_p_k_num_alloc, const float *const beta,
    float *out_OpenCVFisheyeCalib_p_kp1,
    unsigned int out_OpenCVFisheyeCalib_p_kp1_num_alloc, size_t problem_size);

} // namespace caspar