#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void PinholeSensorFromRigPredDecreaseTimesTwo(
    float *PinholeSensorFromRig_step,
    unsigned int PinholeSensorFromRig_step_num_alloc,
    float *PinholeSensorFromRig_precond_diag,
    unsigned int PinholeSensorFromRig_precond_diag_num_alloc,
    const float *const diag, float *PinholeSensorFromRig_njtr,
    unsigned int PinholeSensorFromRig_njtr_num_alloc,
    float *const out_PinholeSensorFromRig_pred_dec, size_t problem_size);

} // namespace caspar