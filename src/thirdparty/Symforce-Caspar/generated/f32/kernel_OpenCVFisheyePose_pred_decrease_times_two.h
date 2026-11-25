#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePosePredDecreaseTimesTwo(
    float *OpenCVFisheyePose_step,
    unsigned int OpenCVFisheyePose_step_num_alloc,
    float *OpenCVFisheyePose_precond_diag,
    unsigned int OpenCVFisheyePose_precond_diag_num_alloc,
    const float *const diag, float *OpenCVFisheyePose_njtr,
    unsigned int OpenCVFisheyePose_njtr_num_alloc,
    float *const out_OpenCVFisheyePose_pred_dec, size_t problem_size);

} // namespace caspar