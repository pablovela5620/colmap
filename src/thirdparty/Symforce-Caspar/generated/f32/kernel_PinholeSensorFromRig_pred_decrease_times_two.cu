#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_PinholeSensorFromRig_pred_decrease_times_two.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeSensorFromRigPredDecreaseTimesTwoKernel(
        float *PinholeSensorFromRig_step,
        unsigned int PinholeSensorFromRig_step_num_alloc,
        float *PinholeSensorFromRig_precond_diag,
        unsigned int PinholeSensorFromRig_precond_diag_num_alloc,
        const float *const diag, float *PinholeSensorFromRig_njtr,
        unsigned int PinholeSensorFromRig_njtr_num_alloc,
        float *const out_PinholeSensorFromRig_pred_dec, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[4096];

  __shared__ float out_PinholeSensorFromRig_pred_dec_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(
        PinholeSensorFromRig_step, 0 * PinholeSensorFromRig_step_num_alloc,
        global_thread_idx, r0, r1, r2, r3);
    ReadIdx4<1024, float, float, float4>(
        PinholeSensorFromRig_njtr, 0 * PinholeSensorFromRig_njtr_num_alloc,
        global_thread_idx, r4, r5, r6, r7);
    ReadIdx4<1024, float, float, float4>(
        PinholeSensorFromRig_precond_diag,
        0 * PinholeSensorFromRig_precond_diag_num_alloc, global_thread_idx, r8,
        r9, r10, r11);
    r12 = r2 * r10;
  };
  LoadUnique<1, float, float>(diag, 0, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<float>((float *)inout_shared, 0, r13);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r12 = fmaf(r13, r12, r6);
    ReadIdx2<1024, float, float, float2>(
        PinholeSensorFromRig_step, 4 * PinholeSensorFromRig_step_num_alloc,
        global_thread_idx, r6, r14);
    ReadIdx2<1024, float, float, float2>(
        PinholeSensorFromRig_njtr, 4 * PinholeSensorFromRig_njtr_num_alloc,
        global_thread_idx, r15, r16);
    ReadIdx2<1024, float, float, float2>(
        PinholeSensorFromRig_precond_diag,
        4 * PinholeSensorFromRig_precond_diag_num_alloc, global_thread_idx, r17,
        r18);
    r19 = r6 * r17;
    r19 = fmaf(r13, r19, r15);
    r19 = fmaf(r6, r19, r2 * r12);
    r12 = r1 * r9;
    r12 = fmaf(r13, r12, r5);
    r5 = r3 * r11;
    r5 = fmaf(r13, r5, r7);
    r7 = r14 * r18;
    r7 = fmaf(r13, r7, r16);
    r16 = r0 * r8;
    r16 = fmaf(r13, r16, r4);
    r19 = fmaf(r1, r12, r19);
    r19 = fmaf(r3, r5, r19);
    r19 = fmaf(r14, r7, r19);
    r19 = fmaf(r0, r16, r19);
  };
  SumStore<float>(
      out_PinholeSensorFromRig_pred_dec_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r19 : static_cast<float>(0)));
  SumFlushFinal<float>(out_PinholeSensorFromRig_pred_dec_local,
                       out_PinholeSensorFromRig_pred_dec, 1);
}

void PinholeSensorFromRigPredDecreaseTimesTwo(
    float *PinholeSensorFromRig_step,
    unsigned int PinholeSensorFromRig_step_num_alloc,
    float *PinholeSensorFromRig_precond_diag,
    unsigned int PinholeSensorFromRig_precond_diag_num_alloc,
    const float *const diag, float *PinholeSensorFromRig_njtr,
    unsigned int PinholeSensorFromRig_njtr_num_alloc,
    float *const out_PinholeSensorFromRig_pred_dec, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  PinholeSensorFromRigPredDecreaseTimesTwoKernel<<<n_blocks, 1024>>>(
      PinholeSensorFromRig_step, PinholeSensorFromRig_step_num_alloc,
      PinholeSensorFromRig_precond_diag,
      PinholeSensorFromRig_precond_diag_num_alloc, diag,
      PinholeSensorFromRig_njtr, PinholeSensorFromRig_njtr_num_alloc,
      out_PinholeSensorFromRig_pred_dec, problem_size);
}

} // namespace caspar