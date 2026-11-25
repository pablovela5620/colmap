#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeFocalAndExtraAlphaNumeratorDenominator(
    float *OpenCVFisheyeFocalAndExtra_p_kp1,
    unsigned int OpenCVFisheyeFocalAndExtra_p_kp1_num_alloc,
    float *OpenCVFisheyeFocalAndExtra_r_k,
    unsigned int OpenCVFisheyeFocalAndExtra_r_k_num_alloc,
    float *OpenCVFisheyeFocalAndExtra_w,
    unsigned int OpenCVFisheyeFocalAndExtra_w_num_alloc,
    float *const OpenCVFisheyeFocalAndExtra_total_ag,
    float *const OpenCVFisheyeFocalAndExtra_total_ac, size_t problem_size);

} // namespace caspar