#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void PinholeSensorFromRigRetract(
    float *PinholeSensorFromRig, unsigned int PinholeSensorFromRig_num_alloc,
    float *delta, unsigned int delta_num_alloc,
    float *out_PinholeSensorFromRig_retracted,
    unsigned int out_PinholeSensorFromRig_retracted_num_alloc,
    size_t problem_size);

} // namespace caspar