#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeCalibStartWContribute(
    float *OpenCVFisheyeCalib_precond_diag,
    unsigned int OpenCVFisheyeCalib_precond_diag_num_alloc,
    const float *const diag, float *OpenCVFisheyeCalib_p,
    unsigned int OpenCVFisheyeCalib_p_num_alloc,
    float *out_OpenCVFisheyeCalib_w,
    unsigned int out_OpenCVFisheyeCalib_w_num_alloc, size_t problem_size);

} // namespace caspar