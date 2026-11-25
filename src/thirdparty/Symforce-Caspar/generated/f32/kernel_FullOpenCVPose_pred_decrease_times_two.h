#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void FullOpenCVPosePredDecreaseTimesTwo(
    float *FullOpenCVPose_step, unsigned int FullOpenCVPose_step_num_alloc,
    float *FullOpenCVPose_precond_diag,
    unsigned int FullOpenCVPose_precond_diag_num_alloc, const float *const diag,
    float *FullOpenCVPose_njtr, unsigned int FullOpenCVPose_njtr_num_alloc,
    float *const out_FullOpenCVPose_pred_dec, size_t problem_size);

} // namespace caspar