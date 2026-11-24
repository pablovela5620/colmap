#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_OpenCVFisheyeSensorFromRig_alpha_numerator_denominator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpenCVFisheyeSensorFromRigAlphaNumeratorDenominatorKernel(
        float *OpenCVFisheyeSensorFromRig_p_kp1,
        unsigned int OpenCVFisheyeSensorFromRig_p_kp1_num_alloc,
        float *OpenCVFisheyeSensorFromRig_r_k,
        unsigned int OpenCVFisheyeSensorFromRig_r_k_num_alloc,
        float *OpenCVFisheyeSensorFromRig_w,
        unsigned int OpenCVFisheyeSensorFromRig_w_num_alloc,
        float *const OpenCVFisheyeSensorFromRig_total_ag,
        float *const OpenCVFisheyeSensorFromRig_total_ac, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[128];

  __shared__ float OpenCVFisheyeSensorFromRig_total_ag_local[1];

  __shared__ float OpenCVFisheyeSensorFromRig_total_ac_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(
        OpenCVFisheyeSensorFromRig_p_kp1,
        0 * OpenCVFisheyeSensorFromRig_p_kp1_num_alloc, global_thread_idx, r0,
        r1, r2, r3);
    ReadIdx4<1024, float, float, float4>(
        OpenCVFisheyeSensorFromRig_r_k,
        0 * OpenCVFisheyeSensorFromRig_r_k_num_alloc, global_thread_idx, r4, r5,
        r6, r7);
    r4 = fmaf(r0, r4, r2 * r6);
    ReadIdx2<1024, float, float, float2>(
        OpenCVFisheyeSensorFromRig_p_kp1,
        4 * OpenCVFisheyeSensorFromRig_p_kp1_num_alloc, global_thread_idx, r6,
        r8);
    ReadIdx2<1024, float, float, float2>(
        OpenCVFisheyeSensorFromRig_r_k,
        4 * OpenCVFisheyeSensorFromRig_r_k_num_alloc, global_thread_idx, r9,
        r10);
    r4 = fmaf(r8, r10, r4);
    r4 = fmaf(r1, r5, r4);
    r4 = fmaf(r3, r7, r4);
    r4 = fmaf(r6, r9, r4);
  };
  SumStore<float>(
      OpenCVFisheyeSensorFromRig_total_ag_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r4 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(
        OpenCVFisheyeSensorFromRig_w,
        4 * OpenCVFisheyeSensorFromRig_w_num_alloc, global_thread_idx, r4, r9);
    r4 = fmaf(r6, r4, r8 * r9);
    ReadIdx4<1024, float, float, float4>(
        OpenCVFisheyeSensorFromRig_w,
        0 * OpenCVFisheyeSensorFromRig_w_num_alloc, global_thread_idx, r6, r9,
        r8, r7);
    r4 = fmaf(r3, r7, r4);
    r4 = fmaf(r1, r9, r4);
    r4 = fmaf(r2, r8, r4);
    r4 = fmaf(r0, r6, r4);
  };
  SumStore<float>(
      OpenCVFisheyeSensorFromRig_total_ac_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r4 : static_cast<float>(0)));
  SumFlushFinal<float>(OpenCVFisheyeSensorFromRig_total_ag_local,
                       OpenCVFisheyeSensorFromRig_total_ag, 1);
  SumFlushFinal<float>(OpenCVFisheyeSensorFromRig_total_ac_local,
                       OpenCVFisheyeSensorFromRig_total_ac, 1);
}

void OpenCVFisheyeSensorFromRigAlphaNumeratorDenominator(
    float *OpenCVFisheyeSensorFromRig_p_kp1,
    unsigned int OpenCVFisheyeSensorFromRig_p_kp1_num_alloc,
    float *OpenCVFisheyeSensorFromRig_r_k,
    unsigned int OpenCVFisheyeSensorFromRig_r_k_num_alloc,
    float *OpenCVFisheyeSensorFromRig_w,
    unsigned int OpenCVFisheyeSensorFromRig_w_num_alloc,
    float *const OpenCVFisheyeSensorFromRig_total_ag,
    float *const OpenCVFisheyeSensorFromRig_total_ac, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpenCVFisheyeSensorFromRigAlphaNumeratorDenominatorKernel<<<n_blocks, 1024>>>(
      OpenCVFisheyeSensorFromRig_p_kp1,
      OpenCVFisheyeSensorFromRig_p_kp1_num_alloc,
      OpenCVFisheyeSensorFromRig_r_k, OpenCVFisheyeSensorFromRig_r_k_num_alloc,
      OpenCVFisheyeSensorFromRig_w, OpenCVFisheyeSensorFromRig_w_num_alloc,
      OpenCVFisheyeSensorFromRig_total_ag, OpenCVFisheyeSensorFromRig_total_ac,
      problem_size);
}

} // namespace caspar