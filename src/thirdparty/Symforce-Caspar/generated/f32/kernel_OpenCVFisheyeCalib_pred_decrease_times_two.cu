#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_OpenCVFisheyeCalib_pred_decrease_times_two.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpenCVFisheyeCalibPredDecreaseTimesTwoKernel(
        float *OpenCVFisheyeCalib_step,
        unsigned int OpenCVFisheyeCalib_step_num_alloc,
        float *OpenCVFisheyeCalib_precond_diag,
        unsigned int OpenCVFisheyeCalib_precond_diag_num_alloc,
        const float *const diag, float *OpenCVFisheyeCalib_njtr,
        unsigned int OpenCVFisheyeCalib_njtr_num_alloc,
        float *const out_OpenCVFisheyeCalib_pred_dec, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[4096];

  __shared__ float out_OpenCVFisheyeCalib_pred_dec_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(OpenCVFisheyeCalib_step,
                                         0 * OpenCVFisheyeCalib_step_num_alloc,
                                         global_thread_idx, r0, r1, r2, r3);
    ReadIdx4<1024, float, float, float4>(OpenCVFisheyeCalib_njtr,
                                         0 * OpenCVFisheyeCalib_njtr_num_alloc,
                                         global_thread_idx, r4, r5, r6, r7);
    ReadIdx4<1024, float, float, float4>(
        OpenCVFisheyeCalib_precond_diag,
        0 * OpenCVFisheyeCalib_precond_diag_num_alloc, global_thread_idx, r8,
        r9, r10, r11);
    r12 = r1 * r9;
  };
  LoadUnique<1, float, float>(diag, 0, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<float>((float *)inout_shared, 0, r13);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r12 = fmaf(r13, r12, r5);
    ReadIdx4<1024, float, float, float4>(OpenCVFisheyeCalib_step,
                                         4 * OpenCVFisheyeCalib_step_num_alloc,
                                         global_thread_idx, r5, r14, r15, r16);
    ReadIdx4<1024, float, float, float4>(OpenCVFisheyeCalib_njtr,
                                         4 * OpenCVFisheyeCalib_njtr_num_alloc,
                                         global_thread_idx, r17, r18, r19, r20);
    ReadIdx4<1024, float, float, float4>(
        OpenCVFisheyeCalib_precond_diag,
        4 * OpenCVFisheyeCalib_precond_diag_num_alloc, global_thread_idx, r21,
        r22, r23, r24);
    r25 = r5 * r21;
    r25 = fmaf(r13, r25, r17);
    r25 = fmaf(r5, r25, r1 * r12);
    r12 = r15 * r23;
    r12 = fmaf(r13, r12, r19);
    r19 = r16 * r24;
    r19 = fmaf(r13, r19, r20);
    r20 = r14 * r22;
    r20 = fmaf(r13, r20, r18);
    r18 = r3 * r11;
    r18 = fmaf(r13, r18, r7);
    r7 = r0 * r8;
    r7 = fmaf(r13, r7, r4);
    r4 = r2 * r10;
    r4 = fmaf(r13, r4, r6);
    r25 = fmaf(r15, r12, r25);
    r25 = fmaf(r16, r19, r25);
    r25 = fmaf(r14, r20, r25);
    r25 = fmaf(r3, r18, r25);
    r25 = fmaf(r0, r7, r25);
    r25 = fmaf(r2, r4, r25);
  };
  SumStore<float>(
      out_OpenCVFisheyeCalib_pred_dec_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r25 : static_cast<float>(0)));
  SumFlushFinal<float>(out_OpenCVFisheyeCalib_pred_dec_local,
                       out_OpenCVFisheyeCalib_pred_dec, 1);
}

void OpenCVFisheyeCalibPredDecreaseTimesTwo(
    float *OpenCVFisheyeCalib_step,
    unsigned int OpenCVFisheyeCalib_step_num_alloc,
    float *OpenCVFisheyeCalib_precond_diag,
    unsigned int OpenCVFisheyeCalib_precond_diag_num_alloc,
    const float *const diag, float *OpenCVFisheyeCalib_njtr,
    unsigned int OpenCVFisheyeCalib_njtr_num_alloc,
    float *const out_OpenCVFisheyeCalib_pred_dec, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpenCVFisheyeCalibPredDecreaseTimesTwoKernel<<<n_blocks, 1024>>>(
      OpenCVFisheyeCalib_step, OpenCVFisheyeCalib_step_num_alloc,
      OpenCVFisheyeCalib_precond_diag,
      OpenCVFisheyeCalib_precond_diag_num_alloc, diag, OpenCVFisheyeCalib_njtr,
      OpenCVFisheyeCalib_njtr_num_alloc, out_OpenCVFisheyeCalib_pred_dec,
      problem_size);
}

} // namespace caspar