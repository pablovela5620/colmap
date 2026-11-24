#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeSensorFromRigPredDecreaseTimesTwo(
    float *OpenCVFisheyeSensorFromRig_step,
    unsigned int OpenCVFisheyeSensorFromRig_step_num_alloc,
    float *OpenCVFisheyeSensorFromRig_precond_diag,
    unsigned int OpenCVFisheyeSensorFromRig_precond_diag_num_alloc,
    const float *const diag, float *OpenCVFisheyeSensorFromRig_njtr,
    unsigned int OpenCVFisheyeSensorFromRig_njtr_num_alloc,
    float *const out_OpenCVFisheyeSensorFromRig_pred_dec, size_t problem_size);

} // namespace caspar