#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeCalibPredDecreaseTimesTwo(
    float *OpenCVFisheyeCalib_step,
    unsigned int OpenCVFisheyeCalib_step_num_alloc,
    float *OpenCVFisheyeCalib_precond_diag,
    unsigned int OpenCVFisheyeCalib_precond_diag_num_alloc,
    const float *const diag, float *OpenCVFisheyeCalib_njtr,
    unsigned int OpenCVFisheyeCalib_njtr_num_alloc,
    float *const out_OpenCVFisheyeCalib_pred_dec, size_t problem_size);

} // namespace caspar