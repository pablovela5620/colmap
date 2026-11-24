#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeSensorFromRigRetract(
    float *OpenCVFisheyeSensorFromRig,
    unsigned int OpenCVFisheyeSensorFromRig_num_alloc, float *delta,
    unsigned int delta_num_alloc,
    float *out_OpenCVFisheyeSensorFromRig_retracted,
    unsigned int out_OpenCVFisheyeSensorFromRig_retracted_num_alloc,
    size_t problem_size);

} // namespace caspar