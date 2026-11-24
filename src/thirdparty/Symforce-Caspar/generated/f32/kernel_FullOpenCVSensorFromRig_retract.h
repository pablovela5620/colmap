#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void FullOpenCVSensorFromRigRetract(
    float *FullOpenCVSensorFromRig,
    unsigned int FullOpenCVSensorFromRig_num_alloc, float *delta,
    unsigned int delta_num_alloc, float *out_FullOpenCVSensorFromRig_retracted,
    unsigned int out_FullOpenCVSensorFromRig_retracted_num_alloc,
    size_t problem_size);

} // namespace caspar