#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePrincipalPointStartWContribute(
    float *OpenCVFisheyePrincipalPoint_precond_diag,
    unsigned int OpenCVFisheyePrincipalPoint_precond_diag_num_alloc,
    const float *const diag, float *OpenCVFisheyePrincipalPoint_p,
    unsigned int OpenCVFisheyePrincipalPoint_p_num_alloc,
    float *out_OpenCVFisheyePrincipalPoint_w,
    unsigned int out_OpenCVFisheyePrincipalPoint_w_num_alloc,
    size_t problem_size);

} // namespace caspar