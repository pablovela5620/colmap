#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void SimpleRadialSensorFromRigPredDecreaseTimesTwo(
    float *SimpleRadialSensorFromRig_step,
    unsigned int SimpleRadialSensorFromRig_step_num_alloc,
    float *SimpleRadialSensorFromRig_precond_diag,
    unsigned int SimpleRadialSensorFromRig_precond_diag_num_alloc,
    const float *const diag, float *SimpleRadialSensorFromRig_njtr,
    unsigned int SimpleRadialSensorFromRig_njtr_num_alloc,
    float *const out_SimpleRadialSensorFromRig_pred_dec, size_t problem_size);

} // namespace caspar