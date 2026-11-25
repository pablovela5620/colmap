#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePoseRetract(
    float *OpenCVFisheyePose, unsigned int OpenCVFisheyePose_num_alloc,
    float *delta, unsigned int delta_num_alloc,
    float *out_OpenCVFisheyePose_retracted,
    unsigned int out_OpenCVFisheyePose_retracted_num_alloc,
    size_t problem_size);

} // namespace caspar