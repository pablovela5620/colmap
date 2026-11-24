#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void FullOpenCVSensorFromRigPredDecreaseTimesTwo(
    float *FullOpenCVSensorFromRig_step,
    unsigned int FullOpenCVSensorFromRig_step_num_alloc,
    float *FullOpenCVSensorFromRig_precond_diag,
    unsigned int FullOpenCVSensorFromRig_precond_diag_num_alloc,
    const float *const diag, float *FullOpenCVSensorFromRig_njtr,
    unsigned int FullOpenCVSensorFromRig_njtr_num_alloc,
    float *const out_FullOpenCVSensorFromRig_pred_dec, size_t problem_size);

} // namespace caspar