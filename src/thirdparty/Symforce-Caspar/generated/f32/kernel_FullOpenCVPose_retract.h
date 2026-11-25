#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void FullOpenCVPoseRetract(float *FullOpenCVPose,
                           unsigned int FullOpenCVPose_num_alloc, float *delta,
                           unsigned int delta_num_alloc,
                           float *out_FullOpenCVPose_retracted,
                           unsigned int out_FullOpenCVPose_retracted_num_alloc,
                           size_t problem_size);

} // namespace caspar