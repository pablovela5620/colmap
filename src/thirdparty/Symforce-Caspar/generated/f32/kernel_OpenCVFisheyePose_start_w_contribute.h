#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePoseStartWContribute(
    float *OpenCVFisheyePose_precond_diag,
    unsigned int OpenCVFisheyePose_precond_diag_num_alloc,
    const float *const diag, float *OpenCVFisheyePose_p,
    unsigned int OpenCVFisheyePose_p_num_alloc, float *out_OpenCVFisheyePose_w,
    unsigned int out_OpenCVFisheyePose_w_num_alloc, size_t problem_size);

} // namespace caspar