#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeCalibAlphaNumeratorDenominator(
    float *OpenCVFisheyeCalib_p_kp1,
    unsigned int OpenCVFisheyeCalib_p_kp1_num_alloc,
    float *OpenCVFisheyeCalib_r_k,
    unsigned int OpenCVFisheyeCalib_r_k_num_alloc, float *OpenCVFisheyeCalib_w,
    unsigned int OpenCVFisheyeCalib_w_num_alloc,
    float *const OpenCVFisheyeCalib_total_ag,
    float *const OpenCVFisheyeCalib_total_ac, size_t problem_size);

} // namespace caspar