#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_FullOpenCVPose_alpha_denominator_or_beta_numerator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    FullOpenCVPoseAlphaDenominatorOrBetaNumeratorKernel(
        float *FullOpenCVPose_p_kp1,
        unsigned int FullOpenCVPose_p_kp1_num_alloc, float *FullOpenCVPose_w,
        unsigned int FullOpenCVPose_w_num_alloc,
        float *const FullOpenCVPose_out, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[128];

  __shared__ float FullOpenCVPose_out_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(FullOpenCVPose_p_kp1,
                                         4 * FullOpenCVPose_p_kp1_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(FullOpenCVPose_w,
                                         4 * FullOpenCVPose_w_num_alloc,
                                         global_thread_idx, r2, r3);
    r3 = fmaf(r1, r3, r0 * r2);
    ReadIdx4<1024, float, float, float4>(FullOpenCVPose_p_kp1,
                                         0 * FullOpenCVPose_p_kp1_num_alloc,
                                         global_thread_idx, r1, r2, r0, r4);
    ReadIdx4<1024, float, float, float4>(FullOpenCVPose_w,
                                         0 * FullOpenCVPose_w_num_alloc,
                                         global_thread_idx, r5, r6, r7, r8);
    r3 = fmaf(r1, r5, r3);
    r3 = fmaf(r0, r7, r3);
    r3 = fmaf(r4, r8, r3);
    r3 = fmaf(r2, r6, r3);
  };
  SumStore<float>(
      FullOpenCVPose_out_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r3 : static_cast<float>(0)));
  SumFlushFinal<float>(FullOpenCVPose_out_local, FullOpenCVPose_out, 1);
}

void FullOpenCVPoseAlphaDenominatorOrBetaNumerator(
    float *FullOpenCVPose_p_kp1, unsigned int FullOpenCVPose_p_kp1_num_alloc,
    float *FullOpenCVPose_w, unsigned int FullOpenCVPose_w_num_alloc,
    float *const FullOpenCVPose_out, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  FullOpenCVPoseAlphaDenominatorOrBetaNumeratorKernel<<<n_blocks, 1024>>>(
      FullOpenCVPose_p_kp1, FullOpenCVPose_p_kp1_num_alloc, FullOpenCVPose_w,
      FullOpenCVPose_w_num_alloc, FullOpenCVPose_out, problem_size);
}

} // namespace caspar