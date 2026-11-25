#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_OpenCVFisheyePose_alpha_numerator_denominator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpenCVFisheyePoseAlphaNumeratorDenominatorKernel(
        float *OpenCVFisheyePose_p_kp1,
        unsigned int OpenCVFisheyePose_p_kp1_num_alloc,
        float *OpenCVFisheyePose_r_k,
        unsigned int OpenCVFisheyePose_r_k_num_alloc,
        float *OpenCVFisheyePose_w, unsigned int OpenCVFisheyePose_w_num_alloc,
        float *const OpenCVFisheyePose_total_ag,
        float *const OpenCVFisheyePose_total_ac, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[128];

  __shared__ float OpenCVFisheyePose_total_ag_local[1];

  __shared__ float OpenCVFisheyePose_total_ac_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(OpenCVFisheyePose_p_kp1,
                                         0 * OpenCVFisheyePose_p_kp1_num_alloc,
                                         global_thread_idx, r0, r1, r2, r3);
    ReadIdx4<1024, float, float, float4>(OpenCVFisheyePose_r_k,
                                         0 * OpenCVFisheyePose_r_k_num_alloc,
                                         global_thread_idx, r4, r5, r6, r7);
    r6 = fmaf(r2, r6, r0 * r4);
    ReadIdx2<1024, float, float, float2>(OpenCVFisheyePose_p_kp1,
                                         4 * OpenCVFisheyePose_p_kp1_num_alloc,
                                         global_thread_idx, r4, r8);
    ReadIdx2<1024, float, float, float2>(OpenCVFisheyePose_r_k,
                                         4 * OpenCVFisheyePose_r_k_num_alloc,
                                         global_thread_idx, r9, r10);
    r6 = fmaf(r1, r5, r6);
    r6 = fmaf(r3, r7, r6);
    r6 = fmaf(r4, r9, r6);
    r6 = fmaf(r8, r10, r6);
  };
  SumStore<float>(
      OpenCVFisheyePose_total_ag_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r6 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(OpenCVFisheyePose_w,
                                         4 * OpenCVFisheyePose_w_num_alloc,
                                         global_thread_idx, r6, r10);
    r6 = fmaf(r4, r6, r8 * r10);
    ReadIdx4<1024, float, float, float4>(OpenCVFisheyePose_w,
                                         0 * OpenCVFisheyePose_w_num_alloc,
                                         global_thread_idx, r4, r10, r8, r9);
    r6 = fmaf(r0, r4, r6);
    r6 = fmaf(r1, r10, r6);
    r6 = fmaf(r3, r9, r6);
    r6 = fmaf(r2, r8, r6);
  };
  SumStore<float>(
      OpenCVFisheyePose_total_ac_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r6 : static_cast<float>(0)));
  SumFlushFinal<float>(OpenCVFisheyePose_total_ag_local,
                       OpenCVFisheyePose_total_ag, 1);
  SumFlushFinal<float>(OpenCVFisheyePose_total_ac_local,
                       OpenCVFisheyePose_total_ac, 1);
}

void OpenCVFisheyePoseAlphaNumeratorDenominator(
    float *OpenCVFisheyePose_p_kp1,
    unsigned int OpenCVFisheyePose_p_kp1_num_alloc,
    float *OpenCVFisheyePose_r_k, unsigned int OpenCVFisheyePose_r_k_num_alloc,
    float *OpenCVFisheyePose_w, unsigned int OpenCVFisheyePose_w_num_alloc,
    float *const OpenCVFisheyePose_total_ag,
    float *const OpenCVFisheyePose_total_ac, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpenCVFisheyePoseAlphaNumeratorDenominatorKernel<<<n_blocks, 1024>>>(
      OpenCVFisheyePose_p_kp1, OpenCVFisheyePose_p_kp1_num_alloc,
      OpenCVFisheyePose_r_k, OpenCVFisheyePose_r_k_num_alloc,
      OpenCVFisheyePose_w, OpenCVFisheyePose_w_num_alloc,
      OpenCVFisheyePose_total_ag, OpenCVFisheyePose_total_ac, problem_size);
}

} // namespace caspar