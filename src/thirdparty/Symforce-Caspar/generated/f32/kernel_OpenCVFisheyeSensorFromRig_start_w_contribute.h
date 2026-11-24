#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeSensorFromRigStartWContribute(
    float *OpenCVFisheyeSensorFromRig_precond_diag,
    unsigned int OpenCVFisheyeSensorFromRig_precond_diag_num_alloc,
    const float *const diag, float *OpenCVFisheyeSensorFromRig_p,
    unsigned int OpenCVFisheyeSensorFromRig_p_num_alloc,
    float *out_OpenCVFisheyeSensorFromRig_w,
    unsigned int out_OpenCVFisheyeSensorFromRig_w_num_alloc,
    size_t problem_size);

} // namespace caspar