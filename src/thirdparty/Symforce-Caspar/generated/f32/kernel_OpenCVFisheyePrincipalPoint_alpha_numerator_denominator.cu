#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_OpenCVFisheyePrincipalPoint_alpha_numerator_denominator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpenCVFisheyePrincipalPointAlphaNumeratorDenominatorKernel(
        float *OpenCVFisheyePrincipalPoint_p_kp1,
        unsigned int OpenCVFisheyePrincipalPoint_p_kp1_num_alloc,
        float *OpenCVFisheyePrincipalPoint_r_k,
        unsigned int OpenCVFisheyePrincipalPoint_r_k_num_alloc,
        float *OpenCVFisheyePrincipalPoint_w,
        unsigned int OpenCVFisheyePrincipalPoint_w_num_alloc,
        float *const OpenCVFisheyePrincipalPoint_total_ag,
        float *const OpenCVFisheyePrincipalPoint_total_ac,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[128];

  __shared__ float OpenCVFisheyePrincipalPoint_total_ag_local[1];

  __shared__ float OpenCVFisheyePrincipalPoint_total_ac_local[1];

  float r0, r1, r2, r3;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(
        OpenCVFisheyePrincipalPoint_p_kp1,
        0 * OpenCVFisheyePrincipalPoint_p_kp1_num_alloc, global_thread_idx, r0,
        r1);
    ReadIdx2<1024, float, float, float2>(
        OpenCVFisheyePrincipalPoint_r_k,
        0 * OpenCVFisheyePrincipalPoint_r_k_num_alloc, global_thread_idx, r2,
        r3);
    r3 = fmaf(r1, r3, r0 * r2);
  };
  SumStore<float>(
      OpenCVFisheyePrincipalPoint_total_ag_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r3 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(
        OpenCVFisheyePrincipalPoint_w,
        0 * OpenCVFisheyePrincipalPoint_w_num_alloc, global_thread_idx, r3, r2);
    r3 = fmaf(r0, r3, r1 * r2);
  };
  SumStore<float>(
      OpenCVFisheyePrincipalPoint_total_ac_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r3 : static_cast<float>(0)));
  SumFlushFinal<float>(OpenCVFisheyePrincipalPoint_total_ag_local,
                       OpenCVFisheyePrincipalPoint_total_ag, 1);
  SumFlushFinal<float>(OpenCVFisheyePrincipalPoint_total_ac_local,
                       OpenCVFisheyePrincipalPoint_total_ac, 1);
}

void OpenCVFisheyePrincipalPointAlphaNumeratorDenominator(
    float *OpenCVFisheyePrincipalPoint_p_kp1,
    unsigned int OpenCVFisheyePrincipalPoint_p_kp1_num_alloc,
    float *OpenCVFisheyePrincipalPoint_r_k,
    unsigned int OpenCVFisheyePrincipalPoint_r_k_num_alloc,
    float *OpenCVFisheyePrincipalPoint_w,
    unsigned int OpenCVFisheyePrincipalPoint_w_num_alloc,
    float *const OpenCVFisheyePrincipalPoint_total_ag,
    float *const OpenCVFisheyePrincipalPoint_total_ac, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpenCVFisheyePrincipalPointAlphaNumeratorDenominatorKernel<<<n_blocks,
                                                               1024>>>(
      OpenCVFisheyePrincipalPoint_p_kp1,
      OpenCVFisheyePrincipalPoint_p_kp1_num_alloc,
      OpenCVFisheyePrincipalPoint_r_k,
      OpenCVFisheyePrincipalPoint_r_k_num_alloc, OpenCVFisheyePrincipalPoint_w,
      OpenCVFisheyePrincipalPoint_w_num_alloc,
      OpenCVFisheyePrincipalPoint_total_ag,
      OpenCVFisheyePrincipalPoint_total_ac, problem_size);
}

} // namespace caspar