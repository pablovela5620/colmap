#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void OpenCVFisheyeFocalAndExtraPredDecreaseTimesTwo(
    float *OpenCVFisheyeFocalAndExtra_step,
    unsigned int OpenCVFisheyeFocalAndExtra_step_num_alloc,
    float *OpenCVFisheyeFocalAndExtra_precond_diag,
    unsigned int OpenCVFisheyeFocalAndExtra_precond_diag_num_alloc,
    const float *const diag, float *OpenCVFisheyeFocalAndExtra_njtr,
    unsigned int OpenCVFisheyeFocalAndExtra_njtr_num_alloc,
    float *const out_OpenCVFisheyeFocalAndExtra_pred_dec, size_t problem_size);

} // namespace caspar