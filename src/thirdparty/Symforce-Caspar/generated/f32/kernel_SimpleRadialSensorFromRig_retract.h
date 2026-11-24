#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void SimpleRadialSensorFromRigRetract(
    float *SimpleRadialSensorFromRig,
    unsigned int SimpleRadialSensorFromRig_num_alloc, float *delta,
    unsigned int delta_num_alloc,
    float *out_SimpleRadialSensorFromRig_retracted,
    unsigned int out_SimpleRadialSensorFromRig_retracted_num_alloc,
    size_t problem_size);

} // namespace caspar