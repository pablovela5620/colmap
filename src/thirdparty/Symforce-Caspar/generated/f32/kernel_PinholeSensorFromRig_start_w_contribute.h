#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void PinholeSensorFromRigStartWContribute(
    float *PinholeSensorFromRig_precond_diag,
    unsigned int PinholeSensorFromRig_precond_diag_num_alloc,
    const float *const diag, float *PinholeSensorFromRig_p,
    unsigned int PinholeSensorFromRig_p_num_alloc,
    float *out_PinholeSensorFromRig_w,
    unsigned int out_PinholeSensorFromRig_w_num_alloc, size_t problem_size);

} // namespace caspar