#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_SimpleRadialSensorFromRig_alpha_denominator_or_beta_numerator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialSensorFromRigAlphaDenominatorOrBetaNumeratorKernel(
        float *SimpleRadialSensorFromRig_p_kp1,
        unsigned int SimpleRadialSensorFromRig_p_kp1_num_alloc,
        float *SimpleRadialSensorFromRig_w,
        unsigned int SimpleRadialSensorFromRig_w_num_alloc,
        float *const SimpleRadialSensorFromRig_out, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[128];

  __shared__ float SimpleRadialSensorFromRig_out_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(
        SimpleRadialSensorFromRig_p_kp1,
        0 * SimpleRadialSensorFromRig_p_kp1_num_alloc, global_thread_idx, r0,
        r1, r2, r3);
    ReadIdx4<1024, float, float, float4>(
        SimpleRadialSensorFromRig_w, 0 * SimpleRadialSensorFromRig_w_num_alloc,
        global_thread_idx, r4, r5, r6, r7);
    ReadIdx2<1024, float, float, float2>(
        SimpleRadialSensorFromRig_p_kp1,
        4 * SimpleRadialSensorFromRig_p_kp1_num_alloc, global_thread_idx, r8,
        r9);
    ReadIdx2<1024, float, float, float2>(
        SimpleRadialSensorFromRig_w, 4 * SimpleRadialSensorFromRig_w_num_alloc,
        global_thread_idx, r10, r11);
    r11 = fmaf(r9, r11, r2 * r6);
    r11 = fmaf(r8, r10, r11);
    r11 = fmaf(r0, r4, r11);
    r11 = fmaf(r3, r7, r11);
    r11 = fmaf(r1, r5, r11);
  };
  SumStore<float>(
      SimpleRadialSensorFromRig_out_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r11 : static_cast<float>(0)));
  SumFlushFinal<float>(SimpleRadialSensorFromRig_out_local,
                       SimpleRadialSensorFromRig_out, 1);
}

void SimpleRadialSensorFromRigAlphaDenominatorOrBetaNumerator(
    float *SimpleRadialSensorFromRig_p_kp1,
    unsigned int SimpleRadialSensorFromRig_p_kp1_num_alloc,
    float *SimpleRadialSensorFromRig_w,
    unsigned int SimpleRadialSensorFromRig_w_num_alloc,
    float *const SimpleRadialSensorFromRig_out, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  SimpleRadialSensorFromRigAlphaDenominatorOrBetaNumeratorKernel<<<n_blocks,
                                                                   1024>>>(
      SimpleRadialSensorFromRig_p_kp1,
      SimpleRadialSensorFromRig_p_kp1_num_alloc, SimpleRadialSensorFromRig_w,
      SimpleRadialSensorFromRig_w_num_alloc, SimpleRadialSensorFromRig_out,
      problem_size);
}

} // namespace caspar