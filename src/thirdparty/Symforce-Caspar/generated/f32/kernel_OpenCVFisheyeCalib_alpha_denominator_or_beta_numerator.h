#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeCalibAlphaDenominatorOrBetaNumerator(
    float *OpenCVFisheyeCalib_p_kp1,
    unsigned int OpenCVFisheyeCalib_p_kp1_num_alloc,
    float *OpenCVFisheyeCalib_w, unsigned int OpenCVFisheyeCalib_w_num_alloc,
    float *const OpenCVFisheyeCalib_out, size_t problem_size);

} // namespace caspar