#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_FullOpenCVPose_retract.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) FullOpenCVPoseRetractKernel(
    float *FullOpenCVPose, unsigned int FullOpenCVPose_num_alloc, float *delta,
    unsigned int delta_num_alloc, float *out_FullOpenCVPose_retracted,
    unsigned int out_FullOpenCVPose_retracted_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15;

  if (global_thread_idx < problem_size) {
    r0 = -1.00000000000000000e+00;
    ReadIdx4<1024, float, float, float4>(FullOpenCVPose,
                                         0 * FullOpenCVPose_num_alloc,
                                         global_thread_idx, r1, r2, r3, r4);
    ReadIdx4<1024, float, float, float4>(delta, 0 * delta_num_alloc,
                                         global_thread_idx, r5, r6, r7, r8);
    r9 = 5.00000000000000000e-01;
    r10 = 9.99999999999999980e-13;
    r10 = fmaf(r5, r5, r10);
    r10 = fmaf(r7, r7, r10);
    r10 = fmaf(r6, r6, r10);
    r11 = sqrtf(r10);
    r11 = r9 * r11;
    r9 = sinf(r11);
    r10 = rsqrtf(r10);
    r10 = r9 * r10;
    r7 = r7 * r10;
    r9 = r1 * r5;
    r9 = fmaf(r10, r9, r3 * r7);
    r12 = r2 * r6;
    r9 = fmaf(r10, r12, r9);
    r11 = cosf(r11);
    r9 = fmaf(r4, r11, r0 * r9);
    r12 = fmaf(r2, r7, r1 * r11);
    r13 = r4 * r5;
    r12 = fmaf(r10, r13, r12);
    r14 = r3 * r6;
    r14 = r14 * r0;
    r12 = fmaf(r10, r14, r12);
    r14 = r1 * r0;
    r14 = fmaf(r7, r14, r2 * r11);
    r13 = r3 * r5;
    r14 = fmaf(r10, r13, r14);
    r15 = r4 * r6;
    r14 = fmaf(r10, r15, r14);
    r7 = fmaf(r4, r7, r3 * r11);
    r11 = r2 * r5;
    r11 = r11 * r0;
    r7 = fmaf(r10, r11, r7);
    r15 = r1 * r6;
    r7 = fmaf(r10, r15, r7);
    WriteIdx4<1024, float, float, float4>(
        out_FullOpenCVPose_retracted,
        0 * out_FullOpenCVPose_retracted_num_alloc, global_thread_idx, r12, r14,
        r7, r9);
    ReadIdx3<1024, float, float, float4>(FullOpenCVPose,
                                         4 * FullOpenCVPose_num_alloc,
                                         global_thread_idx, r9, r7, r14);
    r8 = r9 + r8;
    ReadIdx2<1024, float, float, float2>(delta, 4 * delta_num_alloc,
                                         global_thread_idx, r9, r12);
    r9 = r7 + r9;
    r12 = r14 + r12;
    WriteIdx3<1024, float, float, float4>(
        out_FullOpenCVPose_retracted,
        4 * out_FullOpenCVPose_retracted_num_alloc, global_thread_idx, r8, r9,
        r12);
  };
}

void FullOpenCVPoseRetract(float *FullOpenCVPose,
                           unsigned int FullOpenCVPose_num_alloc, float *delta,
                           unsigned int delta_num_alloc,
                           float *out_FullOpenCVPose_retracted,
                           unsigned int out_FullOpenCVPose_retracted_num_alloc,
                           size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  FullOpenCVPoseRetractKernel<<<n_blocks, 1024>>>(
      FullOpenCVPose, FullOpenCVPose_num_alloc, delta, delta_num_alloc,
      out_FullOpenCVPose_retracted, out_FullOpenCVPose_retracted_num_alloc,
      problem_size);
}

} // namespace caspar