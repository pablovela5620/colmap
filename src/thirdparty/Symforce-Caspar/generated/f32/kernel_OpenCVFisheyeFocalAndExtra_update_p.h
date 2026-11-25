#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeFocalAndExtraUpdateP(
    float *OpenCVFisheyeFocalAndExtra_z,
    unsigned int OpenCVFisheyeFocalAndExtra_z_num_alloc,
    float *OpenCVFisheyeFocalAndExtra_p_k,
    unsigned int OpenCVFisheyeFocalAndExtra_p_k_num_alloc,
    const float *const beta, float *out_OpenCVFisheyeFocalAndExtra_p_kp1,
    unsigned int out_OpenCVFisheyeFocalAndExtra_p_kp1_num_alloc,
    size_t problem_size);

} // namespace caspar