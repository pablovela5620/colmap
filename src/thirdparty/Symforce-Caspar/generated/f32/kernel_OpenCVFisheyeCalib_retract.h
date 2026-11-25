#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeCalibRetract(
    float *OpenCVFisheyeCalib, unsigned int OpenCVFisheyeCalib_num_alloc,
    float *delta, unsigned int delta_num_alloc,
    float *out_OpenCVFisheyeCalib_retracted,
    unsigned int out_OpenCVFisheyeCalib_retracted_num_alloc,
    size_t problem_size);

} // namespace caspar