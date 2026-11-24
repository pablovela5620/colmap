#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_PinholeSensorFromRig_alpha_numerator_denominator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeSensorFromRigAlphaNumeratorDenominatorKernel(
        float *PinholeSensorFromRig_p_kp1,
        unsigned int PinholeSensorFromRig_p_kp1_num_alloc,
        float *PinholeSensorFromRig_r_k,
        unsigned int PinholeSensorFromRig_r_k_num_alloc,
        float *PinholeSensorFromRig_w,
        unsigned int PinholeSensorFromRig_w_num_alloc,
        float *const PinholeSensorFromRig_total_ag,
        float *const PinholeSensorFromRig_total_ac, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[128];

  __shared__ float PinholeSensorFromRig_total_ag_local[1];

  __shared__ float PinholeSensorFromRig_total_ac_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(
        PinholeSensorFromRig_p_kp1, 0 * PinholeSensorFromRig_p_kp1_num_alloc,
        global_thread_idx, r0, r1, r2, r3);
    ReadIdx4<1024, float, float, float4>(PinholeSensorFromRig_r_k,
                                         0 * PinholeSensorFromRig_r_k_num_alloc,
                                         global_thread_idx, r4, r5, r6, r7);
    r4 = fmaf(r0, r4, r2 * r6);
    ReadIdx2<1024, float, float, float2>(
        PinholeSensorFromRig_p_kp1, 4 * PinholeSensorFromRig_p_kp1_num_alloc,
        global_thread_idx, r6, r8);
    ReadIdx2<1024, float, float, float2>(PinholeSensorFromRig_r_k,
                                         4 * PinholeSensorFromRig_r_k_num_alloc,
                                         global_thread_idx, r9, r10);
    r4 = fmaf(r1, r5, r4);
    r4 = fmaf(r6, r9, r4);
    r4 = fmaf(r8, r10, r4);
    r4 = fmaf(r3, r7, r4);
  };
  SumStore<float>(
      PinholeSensorFromRig_total_ag_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r4 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(PinholeSensorFromRig_w,
                                         4 * PinholeSensorFromRig_w_num_alloc,
                                         global_thread_idx, r4, r7);
    ReadIdx4<1024, float, float, float4>(PinholeSensorFromRig_w,
                                         0 * PinholeSensorFromRig_w_num_alloc,
                                         global_thread_idx, r10, r9, r5, r11);
    r11 = fmaf(r3, r11, r6 * r4);
    r11 = fmaf(r2, r5, r11);
    r11 = fmaf(r1, r9, r11);
    r11 = fmaf(r0, r10, r11);
    r11 = fmaf(r8, r7, r11);
  };
  SumStore<float>(
      PinholeSensorFromRig_total_ac_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r11 : static_cast<float>(0)));
  SumFlushFinal<float>(PinholeSensorFromRig_total_ag_local,
                       PinholeSensorFromRig_total_ag, 1);
  SumFlushFinal<float>(PinholeSensorFromRig_total_ac_local,
                       PinholeSensorFromRig_total_ac, 1);
}

void PinholeSensorFromRigAlphaNumeratorDenominator(
    float *PinholeSensorFromRig_p_kp1,
    unsigned int PinholeSensorFromRig_p_kp1_num_alloc,
    float *PinholeSensorFromRig_r_k,
    unsigned int PinholeSensorFromRig_r_k_num_alloc,
    float *PinholeSensorFromRig_w,
    unsigned int PinholeSensorFromRig_w_num_alloc,
    float *const PinholeSensorFromRig_total_ag,
    float *const PinholeSensorFromRig_total_ac, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  PinholeSensorFromRigAlphaNumeratorDenominatorKernel<<<n_blocks, 1024>>>(
      PinholeSensorFromRig_p_kp1, PinholeSensorFromRig_p_kp1_num_alloc,
      PinholeSensorFromRig_r_k, PinholeSensorFromRig_r_k_num_alloc,
      PinholeSensorFromRig_w, PinholeSensorFromRig_w_num_alloc,
      PinholeSensorFromRig_total_ag, PinholeSensorFromRig_total_ac,
      problem_size);
}

} // namespace caspar