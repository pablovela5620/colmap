#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeFocalAndExtraUpdateRFirst(
    float *OpenCVFisheyeFocalAndExtra_r_k,
    unsigned int OpenCVFisheyeFocalAndExtra_r_k_num_alloc,
    float *OpenCVFisheyeFocalAndExtra_w,
    unsigned int OpenCVFisheyeFocalAndExtra_w_num_alloc,
    const float *const negalpha, float *out_OpenCVFisheyeFocalAndExtra_r_kp1,
    unsigned int out_OpenCVFisheyeFocalAndExtra_r_kp1_num_alloc,
    float *const out_OpenCVFisheyeFocalAndExtra_r_0_norm2_tot,
    float *const out_OpenCVFisheyeFocalAndExtra_r_kp1_norm2_tot,
    size_t problem_size);

} // namespace caspar