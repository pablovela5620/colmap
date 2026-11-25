#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_OpenCVFisheyePose_alpha_denominator_or_beta_numerator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpenCVFisheyePoseAlphaDenominatorOrBetaNumeratorKernel(
        float *OpenCVFisheyePose_p_kp1,
        unsigned int OpenCVFisheyePose_p_kp1_num_alloc,
        float *OpenCVFisheyePose_w, unsigned int OpenCVFisheyePose_w_num_alloc,
        float *const OpenCVFisheyePose_out, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[128];

  __shared__ float OpenCVFisheyePose_out_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(OpenCVFisheyePose_p_kp1,
                                         4 * OpenCVFisheyePose_p_kp1_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(OpenCVFisheyePose_w,
                                         4 * OpenCVFisheyePose_w_num_alloc,
                                         global_thread_idx, r2, r3);
    r2 = fmaf(r0, r2, r1 * r3);
    ReadIdx4<1024, float, float, float4>(OpenCVFisheyePose_p_kp1,
                                         0 * OpenCVFisheyePose_p_kp1_num_alloc,
                                         global_thread_idx, r0, r3, r1, r4);
    ReadIdx4<1024, float, float, float4>(OpenCVFisheyePose_w,
                                         0 * OpenCVFisheyePose_w_num_alloc,
                                         global_thread_idx, r5, r6, r7, r8);
    r2 = fmaf(r0, r5, r2);
    r2 = fmaf(r3, r6, r2);
    r2 = fmaf(r4, r8, r2);
    r2 = fmaf(r1, r7, r2);
  };
  SumStore<float>(
      OpenCVFisheyePose_out_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r2 : static_cast<float>(0)));
  SumFlushFinal<float>(OpenCVFisheyePose_out_local, OpenCVFisheyePose_out, 1);
}

void OpenCVFisheyePoseAlphaDenominatorOrBetaNumerator(
    float *OpenCVFisheyePose_p_kp1,
    unsigned int OpenCVFisheyePose_p_kp1_num_alloc, float *OpenCVFisheyePose_w,
    unsigned int OpenCVFisheyePose_w_num_alloc,
    float *const OpenCVFisheyePose_out, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpenCVFisheyePoseAlphaDenominatorOrBetaNumeratorKernel<<<n_blocks, 1024>>>(
      OpenCVFisheyePose_p_kp1, OpenCVFisheyePose_p_kp1_num_alloc,
      OpenCVFisheyePose_w, OpenCVFisheyePose_w_num_alloc, OpenCVFisheyePose_out,
      problem_size);
}

} // namespace caspar