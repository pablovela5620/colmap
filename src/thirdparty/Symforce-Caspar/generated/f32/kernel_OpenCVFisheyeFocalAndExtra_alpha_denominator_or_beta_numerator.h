#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeFocalAndExtraAlphaDenominatorOrBetaNumerator(
    float *OpenCVFisheyeFocalAndExtra_p_kp1,
    unsigned int OpenCVFisheyeFocalAndExtra_p_kp1_num_alloc,
    float *OpenCVFisheyeFocalAndExtra_w,
    unsigned int OpenCVFisheyeFocalAndExtra_w_num_alloc,
    float *const OpenCVFisheyeFocalAndExtra_out, size_t problem_size);

} // namespace caspar