#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePrincipalPointRetract(
    float *OpenCVFisheyePrincipalPoint,
    unsigned int OpenCVFisheyePrincipalPoint_num_alloc, float *delta,
    unsigned int delta_num_alloc,
    float *out_OpenCVFisheyePrincipalPoint_retracted,
    unsigned int out_OpenCVFisheyePrincipalPoint_retracted_num_alloc,
    size_t problem_size);

} // namespace caspar