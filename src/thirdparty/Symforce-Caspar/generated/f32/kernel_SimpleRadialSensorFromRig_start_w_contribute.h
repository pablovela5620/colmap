#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void SimpleRadialSensorFromRigStartWContribute(
    float *SimpleRadialSensorFromRig_precond_diag,
    unsigned int SimpleRadialSensorFromRig_precond_diag_num_alloc,
    const float *const diag, float *SimpleRadialSensorFromRig_p,
    unsigned int SimpleRadialSensorFromRig_p_num_alloc,
    float *out_SimpleRadialSensorFromRig_w,
    unsigned int out_SimpleRadialSensorFromRig_w_num_alloc,
    size_t problem_size);

} // namespace caspar