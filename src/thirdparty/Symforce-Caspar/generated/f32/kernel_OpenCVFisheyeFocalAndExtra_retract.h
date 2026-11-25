#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeFocalAndExtraRetract(
    float *OpenCVFisheyeFocalAndExtra,
    unsigned int OpenCVFisheyeFocalAndExtra_num_alloc, float *delta,
    unsigned int delta_num_alloc,
    float *out_OpenCVFisheyeFocalAndExtra_retracted,
    unsigned int out_OpenCVFisheyeFocalAndExtra_retracted_num_alloc,
    size_t problem_size);

} // namespace caspar