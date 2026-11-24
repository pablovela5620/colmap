#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_FullOpenCVSensorFromRig_alpha_denominator_or_beta_numerator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    FullOpenCVSensorFromRigAlphaDenominatorOrBetaNumeratorKernel(
        float *FullOpenCVSensorFromRig_p_kp1,
        unsigned int FullOpenCVSensorFromRig_p_kp1_num_alloc,
        float *FullOpenCVSensorFromRig_w,
        unsigned int FullOpenCVSensorFromRig_w_num_alloc,
        float *const FullOpenCVSensorFromRig_out, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[128];

  __shared__ float FullOpenCVSensorFromRig_out_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(
        FullOpenCVSensorFromRig_p_kp1,
        4 * FullOpenCVSensorFromRig_p_kp1_num_alloc, global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(
        FullOpenCVSensorFromRig_w, 4 * FullOpenCVSensorFromRig_w_num_alloc,
        global_thread_idx, r2, r3);
    ReadIdx4<1024, float, float, float4>(
        FullOpenCVSensorFromRig_p_kp1,
        0 * FullOpenCVSensorFromRig_p_kp1_num_alloc, global_thread_idx, r4, r5,
        r6, r7);
    ReadIdx4<1024, float, float, float4>(
        FullOpenCVSensorFromRig_w, 0 * FullOpenCVSensorFromRig_w_num_alloc,
        global_thread_idx, r8, r9, r10, r11);
    r8 = fmaf(r4, r8, r0 * r2);
    r8 = fmaf(r1, r3, r8);
    r8 = fmaf(r7, r11, r8);
    r8 = fmaf(r6, r10, r8);
    r8 = fmaf(r5, r9, r8);
  };
  SumStore<float>(
      FullOpenCVSensorFromRig_out_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r8 : static_cast<float>(0)));
  SumFlushFinal<float>(FullOpenCVSensorFromRig_out_local,
                       FullOpenCVSensorFromRig_out, 1);
}

void FullOpenCVSensorFromRigAlphaDenominatorOrBetaNumerator(
    float *FullOpenCVSensorFromRig_p_kp1,
    unsigned int FullOpenCVSensorFromRig_p_kp1_num_alloc,
    float *FullOpenCVSensorFromRig_w,
    unsigned int FullOpenCVSensorFromRig_w_num_alloc,
    float *const FullOpenCVSensorFromRig_out, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  FullOpenCVSensorFromRigAlphaDenominatorOrBetaNumeratorKernel<<<n_blocks,
                                                                 1024>>>(
      FullOpenCVSensorFromRig_p_kp1, FullOpenCVSensorFromRig_p_kp1_num_alloc,
      FullOpenCVSensorFromRig_w, FullOpenCVSensorFromRig_w_num_alloc,
      FullOpenCVSensorFromRig_out, problem_size);
}

} // namespace caspar