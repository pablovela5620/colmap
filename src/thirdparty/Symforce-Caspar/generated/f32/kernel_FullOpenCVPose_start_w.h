#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void FullOpenCVPoseStartW(float *FullOpenCVPose_precond_diag,
                          unsigned int FullOpenCVPose_precond_diag_num_alloc,
                          const float *const diag, float *FullOpenCVPose_p,
                          unsigned int FullOpenCVPose_p_num_alloc,
                          float *out_FullOpenCVPose_w,
                          unsigned int out_FullOpenCVPose_w_num_alloc,
                          size_t problem_size);

} // namespace caspar