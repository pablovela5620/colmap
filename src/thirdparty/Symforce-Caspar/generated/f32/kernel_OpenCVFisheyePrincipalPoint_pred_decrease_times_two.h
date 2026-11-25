#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePrincipalPointPredDecreaseTimesTwo(
    float *OpenCVFisheyePrincipalPoint_step,
    unsigned int OpenCVFisheyePrincipalPoint_step_num_alloc,
    float *OpenCVFisheyePrincipalPoint_precond_diag,
    unsigned int OpenCVFisheyePrincipalPoint_precond_diag_num_alloc,
    const float *const diag, float *OpenCVFisheyePrincipalPoint_njtr,
    unsigned int OpenCVFisheyePrincipalPoint_njtr_num_alloc,
    float *const out_OpenCVFisheyePrincipalPoint_pred_dec, size_t problem_size);

} // namespace caspar