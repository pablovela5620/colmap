#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_OpenCVFisheyeFocalAndExtra_alpha_numerator_denominator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpenCVFisheyeFocalAndExtraAlphaNumeratorDenominatorKernel(
        float *OpenCVFisheyeFocalAndExtra_p_kp1,
        unsigned int OpenCVFisheyeFocalAndExtra_p_kp1_num_alloc,
        float *OpenCVFisheyeFocalAndExtra_r_k,
        unsigned int OpenCVFisheyeFocalAndExtra_r_k_num_alloc,
        float *OpenCVFisheyeFocalAndExtra_w,
        unsigned int OpenCVFisheyeFocalAndExtra_w_num_alloc,
        float *const OpenCVFisheyeFocalAndExtra_total_ag,
        float *const OpenCVFisheyeFocalAndExtra_total_ac, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[128];

  __shared__ float OpenCVFisheyeFocalAndExtra_total_ag_local[1];

  __shared__ float OpenCVFisheyeFocalAndExtra_total_ac_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(
        OpenCVFisheyeFocalAndExtra_p_kp1,
        0 * OpenCVFisheyeFocalAndExtra_p_kp1_num_alloc, global_thread_idx, r0,
        r1, r2, r3);
    ReadIdx4<1024, float, float, float4>(
        OpenCVFisheyeFocalAndExtra_r_k,
        0 * OpenCVFisheyeFocalAndExtra_r_k_num_alloc, global_thread_idx, r4, r5,
        r6, r7);
    ReadIdx2<1024, float, float, float2>(
        OpenCVFisheyeFocalAndExtra_p_kp1,
        4 * OpenCVFisheyeFocalAndExtra_p_kp1_num_alloc, global_thread_idx, r8,
        r9);
    ReadIdx2<1024, float, float, float2>(
        OpenCVFisheyeFocalAndExtra_r_k,
        4 * OpenCVFisheyeFocalAndExtra_r_k_num_alloc, global_thread_idx, r10,
        r11);
    r10 = fmaf(r8, r10, r2 * r6);
    r10 = fmaf(r9, r11, r10);
    r10 = fmaf(r1, r5, r10);
    r10 = fmaf(r0, r4, r10);
    r10 = fmaf(r3, r7, r10);
  };
  SumStore<float>(
      OpenCVFisheyeFocalAndExtra_total_ag_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r10 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(
        OpenCVFisheyeFocalAndExtra_w,
        0 * OpenCVFisheyeFocalAndExtra_w_num_alloc, global_thread_idx, r10, r7,
        r4, r5);
    ReadIdx2<1024, float, float, float2>(
        OpenCVFisheyeFocalAndExtra_w,
        4 * OpenCVFisheyeFocalAndExtra_w_num_alloc, global_thread_idx, r11, r6);
    r6 = fmaf(r9, r6, r0 * r10);
    r6 = fmaf(r1, r7, r6);
    r6 = fmaf(r3, r5, r6);
    r6 = fmaf(r8, r11, r6);
    r6 = fmaf(r2, r4, r6);
  };
  SumStore<float>(
      OpenCVFisheyeFocalAndExtra_total_ac_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r6 : static_cast<float>(0)));
  SumFlushFinal<float>(OpenCVFisheyeFocalAndExtra_total_ag_local,
                       OpenCVFisheyeFocalAndExtra_total_ag, 1);
  SumFlushFinal<float>(OpenCVFisheyeFocalAndExtra_total_ac_local,
                       OpenCVFisheyeFocalAndExtra_total_ac, 1);
}

void OpenCVFisheyeFocalAndExtraAlphaNumeratorDenominator(
    float *OpenCVFisheyeFocalAndExtra_p_kp1,
    unsigned int OpenCVFisheyeFocalAndExtra_p_kp1_num_alloc,
    float *OpenCVFisheyeFocalAndExtra_r_k,
    unsigned int OpenCVFisheyeFocalAndExtra_r_k_num_alloc,
    float *OpenCVFisheyeFocalAndExtra_w,
    unsigned int OpenCVFisheyeFocalAndExtra_w_num_alloc,
    float *const OpenCVFisheyeFocalAndExtra_total_ag,
    float *const OpenCVFisheyeFocalAndExtra_total_ac, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpenCVFisheyeFocalAndExtraAlphaNumeratorDenominatorKernel<<<n_blocks, 1024>>>(
      OpenCVFisheyeFocalAndExtra_p_kp1,
      OpenCVFisheyeFocalAndExtra_p_kp1_num_alloc,
      OpenCVFisheyeFocalAndExtra_r_k, OpenCVFisheyeFocalAndExtra_r_k_num_alloc,
      OpenCVFisheyeFocalAndExtra_w, OpenCVFisheyeFocalAndExtra_w_num_alloc,
      OpenCVFisheyeFocalAndExtra_total_ag, OpenCVFisheyeFocalAndExtra_total_ac,
      problem_size);
}

} // namespace caspar