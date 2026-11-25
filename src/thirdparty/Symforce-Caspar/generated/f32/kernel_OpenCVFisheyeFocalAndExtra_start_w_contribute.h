#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeFocalAndExtraStartWContribute(
    float *OpenCVFisheyeFocalAndExtra_precond_diag,
    unsigned int OpenCVFisheyeFocalAndExtra_precond_diag_num_alloc,
    const float *const diag, float *OpenCVFisheyeFocalAndExtra_p,
    unsigned int OpenCVFisheyeFocalAndExtra_p_num_alloc,
    float *out_OpenCVFisheyeFocalAndExtra_w,
    unsigned int out_OpenCVFisheyeFocalAndExtra_w_num_alloc,
    size_t problem_size);

} // namespace caspar