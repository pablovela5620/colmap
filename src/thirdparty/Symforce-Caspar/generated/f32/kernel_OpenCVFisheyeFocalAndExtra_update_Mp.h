#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeFocalAndExtraUpdateMp(
    float *OpenCVFisheyeFocalAndExtra_r_k,
    unsigned int OpenCVFisheyeFocalAndExtra_r_k_num_alloc,
    float *OpenCVFisheyeFocalAndExtra_Mp,
    unsigned int OpenCVFisheyeFocalAndExtra_Mp_num_alloc,
    const float *const beta, float *out_OpenCVFisheyeFocalAndExtra_Mp_kp1,
    unsigned int out_OpenCVFisheyeFocalAndExtra_Mp_kp1_num_alloc,
    float *out_OpenCVFisheyeFocalAndExtra_w,
    unsigned int out_OpenCVFisheyeFocalAndExtra_w_num_alloc,
    size_t problem_size);

} // namespace caspar