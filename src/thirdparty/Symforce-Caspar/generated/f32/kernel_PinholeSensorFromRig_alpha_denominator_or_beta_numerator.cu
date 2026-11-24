#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_PinholeSensorFromRig_alpha_denominator_or_beta_numerator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeSensorFromRigAlphaDenominatorOrBetaNumeratorKernel(
        float *PinholeSensorFromRig_p_kp1,
        unsigned int PinholeSensorFromRig_p_kp1_num_alloc,
        float *PinholeSensorFromRig_w,
        unsigned int PinholeSensorFromRig_w_num_alloc,
        float *const PinholeSensorFromRig_out, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[128];

  __shared__ float PinholeSensorFromRig_out_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(
        PinholeSensorFromRig_p_kp1, 4 * PinholeSensorFromRig_p_kp1_num_alloc,
        global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(PinholeSensorFromRig_w,
                                         4 * PinholeSensorFromRig_w_num_alloc,
                                         global_thread_idx, r2, r3);
    ReadIdx4<1024, float, float, float4>(
        PinholeSensorFromRig_p_kp1, 0 * PinholeSensorFromRig_p_kp1_num_alloc,
        global_thread_idx, r4, r5, r6, r7);
    ReadIdx4<1024, float, float, float4>(PinholeSensorFromRig_w,
                                         0 * PinholeSensorFromRig_w_num_alloc,
                                         global_thread_idx, r8, r9, r10, r11);
    r11 = fmaf(r7, r11, r0 * r2);
    r11 = fmaf(r6, r10, r11);
    r11 = fmaf(r5, r9, r11);
    r11 = fmaf(r4, r8, r11);
    r11 = fmaf(r1, r3, r11);
  };
  SumStore<float>(
      PinholeSensorFromRig_out_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r11 : static_cast<float>(0)));
  SumFlushFinal<float>(PinholeSensorFromRig_out_local, PinholeSensorFromRig_out,
                       1);
}

void PinholeSensorFromRigAlphaDenominatorOrBetaNumerator(
    float *PinholeSensorFromRig_p_kp1,
    unsigned int PinholeSensorFromRig_p_kp1_num_alloc,
    float *PinholeSensorFromRig_w,
    unsigned int PinholeSensorFromRig_w_num_alloc,
    float *const PinholeSensorFromRig_out, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  PinholeSensorFromRigAlphaDenominatorOrBetaNumeratorKernel<<<n_blocks, 1024>>>(
      PinholeSensorFromRig_p_kp1, PinholeSensorFromRig_p_kp1_num_alloc,
      PinholeSensorFromRig_w, PinholeSensorFromRig_w_num_alloc,
      PinholeSensorFromRig_out, problem_size);
}

} // namespace caspar