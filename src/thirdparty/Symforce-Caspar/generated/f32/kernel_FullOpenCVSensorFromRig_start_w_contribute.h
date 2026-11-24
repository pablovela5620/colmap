#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void FullOpenCVSensorFromRigStartWContribute(
    float *FullOpenCVSensorFromRig_precond_diag,
    unsigned int FullOpenCVSensorFromRig_precond_diag_num_alloc,
    const float *const diag, float *FullOpenCVSensorFromRig_p,
    unsigned int FullOpenCVSensorFromRig_p_num_alloc,
    float *out_FullOpenCVSensorFromRig_w,
    unsigned int out_FullOpenCVSensorFromRig_w_num_alloc, size_t problem_size);

} // namespace caspar