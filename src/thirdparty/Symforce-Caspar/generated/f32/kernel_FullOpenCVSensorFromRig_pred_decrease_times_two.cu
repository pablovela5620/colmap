#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_FullOpenCVSensorFromRig_pred_decrease_times_two.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    FullOpenCVSensorFromRigPredDecreaseTimesTwoKernel(
        float *FullOpenCVSensorFromRig_step,
        unsigned int FullOpenCVSensorFromRig_step_num_alloc,
        float *FullOpenCVSensorFromRig_precond_diag,
        unsigned int FullOpenCVSensorFromRig_precond_diag_num_alloc,
        const float *const diag, float *FullOpenCVSensorFromRig_njtr,
        unsigned int FullOpenCVSensorFromRig_njtr_num_alloc,
        float *const out_FullOpenCVSensorFromRig_pred_dec,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[4096];

  __shared__ float out_FullOpenCVSensorFromRig_pred_dec_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(
        FullOpenCVSensorFromRig_step,
        0 * FullOpenCVSensorFromRig_step_num_alloc, global_thread_idx, r0, r1,
        r2, r3);
    ReadIdx4<1024, float, float, float4>(
        FullOpenCVSensorFromRig_njtr,
        0 * FullOpenCVSensorFromRig_njtr_num_alloc, global_thread_idx, r4, r5,
        r6, r7);
    ReadIdx4<1024, float, float, float4>(
        FullOpenCVSensorFromRig_precond_diag,
        0 * FullOpenCVSensorFromRig_precond_diag_num_alloc, global_thread_idx,
        r8, r9, r10, r11);
    r12 = r0 * r8;
  };
  LoadUnique<1, float, float>(diag, 0, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<float>((float *)inout_shared, 0, r13);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r12 = fmaf(r13, r12, r4);
    ReadIdx2<1024, float, float, float2>(
        FullOpenCVSensorFromRig_step,
        4 * FullOpenCVSensorFromRig_step_num_alloc, global_thread_idx, r4, r14);
    ReadIdx2<1024, float, float, float2>(
        FullOpenCVSensorFromRig_njtr,
        4 * FullOpenCVSensorFromRig_njtr_num_alloc, global_thread_idx, r15,
        r16);
    ReadIdx2<1024, float, float, float2>(
        FullOpenCVSensorFromRig_precond_diag,
        4 * FullOpenCVSensorFromRig_precond_diag_num_alloc, global_thread_idx,
        r17, r18);
    r19 = r4 * r17;
    r19 = fmaf(r13, r19, r15);
    r19 = fmaf(r4, r19, r0 * r12);
    r12 = r1 * r9;
    r12 = fmaf(r13, r12, r5);
    r5 = r3 * r11;
    r5 = fmaf(r13, r5, r7);
    r7 = r2 * r10;
    r7 = fmaf(r13, r7, r6);
    r6 = r14 * r18;
    r6 = fmaf(r13, r6, r16);
    r19 = fmaf(r1, r12, r19);
    r19 = fmaf(r3, r5, r19);
    r19 = fmaf(r2, r7, r19);
    r19 = fmaf(r14, r6, r19);
  };
  SumStore<float>(
      out_FullOpenCVSensorFromRig_pred_dec_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r19 : static_cast<float>(0)));
  SumFlushFinal<float>(out_FullOpenCVSensorFromRig_pred_dec_local,
                       out_FullOpenCVSensorFromRig_pred_dec, 1);
}

void FullOpenCVSensorFromRigPredDecreaseTimesTwo(
    float *FullOpenCVSensorFromRig_step,
    unsigned int FullOpenCVSensorFromRig_step_num_alloc,
    float *FullOpenCVSensorFromRig_precond_diag,
    unsigned int FullOpenCVSensorFromRig_precond_diag_num_alloc,
    const float *const diag, float *FullOpenCVSensorFromRig_njtr,
    unsigned int FullOpenCVSensorFromRig_njtr_num_alloc,
    float *const out_FullOpenCVSensorFromRig_pred_dec, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  FullOpenCVSensorFromRigPredDecreaseTimesTwoKernel<<<n_blocks, 1024>>>(
      FullOpenCVSensorFromRig_step, FullOpenCVSensorFromRig_step_num_alloc,
      FullOpenCVSensorFromRig_precond_diag,
      FullOpenCVSensorFromRig_precond_diag_num_alloc, diag,
      FullOpenCVSensorFromRig_njtr, FullOpenCVSensorFromRig_njtr_num_alloc,
      out_FullOpenCVSensorFromRig_pred_dec, problem_size);
}

} // namespace caspar