#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_FullOpenCVPose_pred_decrease_times_two.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    FullOpenCVPosePredDecreaseTimesTwoKernel(
        float *FullOpenCVPose_step, unsigned int FullOpenCVPose_step_num_alloc,
        float *FullOpenCVPose_precond_diag,
        unsigned int FullOpenCVPose_precond_diag_num_alloc,
        const float *const diag, float *FullOpenCVPose_njtr,
        unsigned int FullOpenCVPose_njtr_num_alloc,
        float *const out_FullOpenCVPose_pred_dec, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[4096];

  __shared__ float out_FullOpenCVPose_pred_dec_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(FullOpenCVPose_step,
                                         4 * FullOpenCVPose_step_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(FullOpenCVPose_njtr,
                                         4 * FullOpenCVPose_njtr_num_alloc,
                                         global_thread_idx, r2, r3);
    ReadIdx2<1024, float, float, float2>(
        FullOpenCVPose_precond_diag, 4 * FullOpenCVPose_precond_diag_num_alloc,
        global_thread_idx, r4, r5);
    r6 = r1 * r5;
  };
  LoadUnique<1, float, float>(diag, 0, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<float>((float *)inout_shared, 0, r7);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r6 = fmaf(r7, r6, r3);
    ReadIdx4<1024, float, float, float4>(FullOpenCVPose_step,
                                         0 * FullOpenCVPose_step_num_alloc,
                                         global_thread_idx, r3, r8, r9, r10);
    ReadIdx4<1024, float, float, float4>(FullOpenCVPose_njtr,
                                         0 * FullOpenCVPose_njtr_num_alloc,
                                         global_thread_idx, r11, r12, r13, r14);
    ReadIdx4<1024, float, float, float4>(
        FullOpenCVPose_precond_diag, 0 * FullOpenCVPose_precond_diag_num_alloc,
        global_thread_idx, r15, r16, r17, r18);
    r19 = r3 * r15;
    r19 = fmaf(r7, r19, r11);
    r19 = fmaf(r3, r19, r1 * r6);
    r6 = r8 * r16;
    r6 = fmaf(r7, r6, r12);
    r12 = r10 * r18;
    r12 = fmaf(r7, r12, r14);
    r14 = r9 * r17;
    r14 = fmaf(r7, r14, r13);
    r13 = r0 * r4;
    r13 = fmaf(r7, r13, r2);
    r19 = fmaf(r8, r6, r19);
    r19 = fmaf(r10, r12, r19);
    r19 = fmaf(r9, r14, r19);
    r19 = fmaf(r0, r13, r19);
  };
  SumStore<float>(
      out_FullOpenCVPose_pred_dec_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r19 : static_cast<float>(0)));
  SumFlushFinal<float>(out_FullOpenCVPose_pred_dec_local,
                       out_FullOpenCVPose_pred_dec, 1);
}

void FullOpenCVPosePredDecreaseTimesTwo(
    float *FullOpenCVPose_step, unsigned int FullOpenCVPose_step_num_alloc,
    float *FullOpenCVPose_precond_diag,
    unsigned int FullOpenCVPose_precond_diag_num_alloc, const float *const diag,
    float *FullOpenCVPose_njtr, unsigned int FullOpenCVPose_njtr_num_alloc,
    float *const out_FullOpenCVPose_pred_dec, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  FullOpenCVPosePredDecreaseTimesTwoKernel<<<n_blocks, 1024>>>(
      FullOpenCVPose_step, FullOpenCVPose_step_num_alloc,
      FullOpenCVPose_precond_diag, FullOpenCVPose_precond_diag_num_alloc, diag,
      FullOpenCVPose_njtr, FullOpenCVPose_njtr_num_alloc,
      out_FullOpenCVPose_pred_dec, problem_size);
}

} // namespace caspar