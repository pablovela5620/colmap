#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_FullOpenCVPose_alpha_numerator_denominator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    FullOpenCVPoseAlphaNumeratorDenominatorKernel(
        float *FullOpenCVPose_p_kp1,
        unsigned int FullOpenCVPose_p_kp1_num_alloc, float *FullOpenCVPose_r_k,
        unsigned int FullOpenCVPose_r_k_num_alloc, float *FullOpenCVPose_w,
        unsigned int FullOpenCVPose_w_num_alloc,
        float *const FullOpenCVPose_total_ag,
        float *const FullOpenCVPose_total_ac, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[128];

  __shared__ float FullOpenCVPose_total_ag_local[1];

  __shared__ float FullOpenCVPose_total_ac_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(FullOpenCVPose_p_kp1,
                                         0 * FullOpenCVPose_p_kp1_num_alloc,
                                         global_thread_idx, r0, r1, r2, r3);
    ReadIdx4<1024, float, float, float4>(FullOpenCVPose_r_k,
                                         0 * FullOpenCVPose_r_k_num_alloc,
                                         global_thread_idx, r4, r5, r6, r7);
    r4 = fmaf(r0, r4, r3 * r7);
    ReadIdx2<1024, float, float, float2>(FullOpenCVPose_p_kp1,
                                         4 * FullOpenCVPose_p_kp1_num_alloc,
                                         global_thread_idx, r7, r8);
    ReadIdx2<1024, float, float, float2>(FullOpenCVPose_r_k,
                                         4 * FullOpenCVPose_r_k_num_alloc,
                                         global_thread_idx, r9, r10);
    r4 = fmaf(r2, r6, r4);
    r4 = fmaf(r1, r5, r4);
    r4 = fmaf(r7, r9, r4);
    r4 = fmaf(r8, r10, r4);
  };
  SumStore<float>(
      FullOpenCVPose_total_ag_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r4 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(FullOpenCVPose_w,
                                         4 * FullOpenCVPose_w_num_alloc,
                                         global_thread_idx, r4, r10);
    r10 = fmaf(r8, r10, r7 * r4);
    ReadIdx4<1024, float, float, float4>(FullOpenCVPose_w,
                                         0 * FullOpenCVPose_w_num_alloc,
                                         global_thread_idx, r8, r4, r7, r9);
    r10 = fmaf(r0, r8, r10);
    r10 = fmaf(r2, r7, r10);
    r10 = fmaf(r3, r9, r10);
    r10 = fmaf(r1, r4, r10);
  };
  SumStore<float>(
      FullOpenCVPose_total_ac_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r10 : static_cast<float>(0)));
  SumFlushFinal<float>(FullOpenCVPose_total_ag_local, FullOpenCVPose_total_ag,
                       1);
  SumFlushFinal<float>(FullOpenCVPose_total_ac_local, FullOpenCVPose_total_ac,
                       1);
}

void FullOpenCVPoseAlphaNumeratorDenominator(
    float *FullOpenCVPose_p_kp1, unsigned int FullOpenCVPose_p_kp1_num_alloc,
    float *FullOpenCVPose_r_k, unsigned int FullOpenCVPose_r_k_num_alloc,
    float *FullOpenCVPose_w, unsigned int FullOpenCVPose_w_num_alloc,
    float *const FullOpenCVPose_total_ag, float *const FullOpenCVPose_total_ac,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  FullOpenCVPoseAlphaNumeratorDenominatorKernel<<<n_blocks, 1024>>>(
      FullOpenCVPose_p_kp1, FullOpenCVPose_p_kp1_num_alloc, FullOpenCVPose_r_k,
      FullOpenCVPose_r_k_num_alloc, FullOpenCVPose_w,
      FullOpenCVPose_w_num_alloc, FullOpenCVPose_total_ag,
      FullOpenCVPose_total_ac, problem_size);
}

} // namespace caspar