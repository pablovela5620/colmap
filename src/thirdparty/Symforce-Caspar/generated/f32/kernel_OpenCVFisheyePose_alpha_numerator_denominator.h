#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyePoseAlphaNumeratorDenominator(
    float *OpenCVFisheyePose_p_kp1,
    unsigned int OpenCVFisheyePose_p_kp1_num_alloc,
    float *OpenCVFisheyePose_r_k, unsigned int OpenCVFisheyePose_r_k_num_alloc,
    float *OpenCVFisheyePose_w, unsigned int OpenCVFisheyePose_w_num_alloc,
    float *const OpenCVFisheyePose_total_ag,
    float *const OpenCVFisheyePose_total_ac, size_t problem_size);

} // namespace caspar