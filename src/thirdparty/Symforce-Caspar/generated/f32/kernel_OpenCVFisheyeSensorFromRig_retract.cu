#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_OpenCVFisheyeSensorFromRig_retract.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpenCVFisheyeSensorFromRigRetractKernel(
        float *OpenCVFisheyeSensorFromRig,
        unsigned int OpenCVFisheyeSensorFromRig_num_alloc, float *delta,
        unsigned int delta_num_alloc,
        float *out_OpenCVFisheyeSensorFromRig_retracted,
        unsigned int out_OpenCVFisheyeSensorFromRig_retracted_num_alloc,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14;

  if (global_thread_idx < problem_size) {
    r0 = -1.00000000000000000e+00;
    ReadIdx4<1024, float, float, float4>(
        OpenCVFisheyeSensorFromRig, 0 * OpenCVFisheyeSensorFromRig_num_alloc,
        global_thread_idx, r1, r2, r3, r4);
    ReadIdx4<1024, float, float, float4>(delta, 0 * delta_num_alloc,
                                         global_thread_idx, r5, r6, r7, r8);
    r9 = r3 * r7;
    r10 = 5.00000000000000000e-01;
    r11 = 9.99999999999999980e-13;
    r11 = fmaf(r5, r5, r11);
    r11 = fmaf(r7, r7, r11);
    r11 = fmaf(r6, r6, r11);
    r12 = sqrtf(r11);
    r12 = r10 * r12;
    r10 = sinf(r12);
    r11 = rsqrtf(r11);
    r11 = r10 * r11;
    r6 = r6 * r11;
    r9 = fmaf(r2, r6, r11 * r9);
    r10 = r1 * r5;
    r9 = fmaf(r11, r10, r9);
    r12 = cosf(r12);
    r9 = fmaf(r4, r12, r0 * r9);
    r10 = r3 * r0;
    r10 = fmaf(r6, r10, r1 * r12);
    r13 = r2 * r7;
    r10 = fmaf(r11, r13, r10);
    r14 = r4 * r5;
    r10 = fmaf(r11, r14, r10);
    r14 = r3 * r5;
    r14 = fmaf(r11, r14, r2 * r12);
    r13 = r1 * r7;
    r13 = r13 * r0;
    r14 = fmaf(r11, r13, r14);
    r14 = fmaf(r4, r6, r14);
    r13 = r2 * r5;
    r13 = r13 * r0;
    r13 = fmaf(r11, r13, r3 * r12);
    r12 = r4 * r7;
    r13 = fmaf(r11, r12, r13);
    r13 = fmaf(r1, r6, r13);
    WriteIdx4<1024, float, float, float4>(
        out_OpenCVFisheyeSensorFromRig_retracted,
        0 * out_OpenCVFisheyeSensorFromRig_retracted_num_alloc,
        global_thread_idx, r10, r14, r13, r9);
    ReadIdx3<1024, float, float, float4>(
        OpenCVFisheyeSensorFromRig, 4 * OpenCVFisheyeSensorFromRig_num_alloc,
        global_thread_idx, r9, r13, r14);
    r8 = r9 + r8;
    ReadIdx2<1024, float, float, float2>(delta, 4 * delta_num_alloc,
                                         global_thread_idx, r9, r10);
    r9 = r13 + r9;
    r10 = r14 + r10;
    WriteIdx3<1024, float, float, float4>(
        out_OpenCVFisheyeSensorFromRig_retracted,
        4 * out_OpenCVFisheyeSensorFromRig_retracted_num_alloc,
        global_thread_idx, r8, r9, r10);
  };
}

void OpenCVFisheyeSensorFromRigRetract(
    float *OpenCVFisheyeSensorFromRig,
    unsigned int OpenCVFisheyeSensorFromRig_num_alloc, float *delta,
    unsigned int delta_num_alloc,
    float *out_OpenCVFisheyeSensorFromRig_retracted,
    unsigned int out_OpenCVFisheyeSensorFromRig_retracted_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpenCVFisheyeSensorFromRigRetractKernel<<<n_blocks, 1024>>>(
      OpenCVFisheyeSensorFromRig, OpenCVFisheyeSensorFromRig_num_alloc, delta,
      delta_num_alloc, out_OpenCVFisheyeSensorFromRig_retracted,
      out_OpenCVFisheyeSensorFromRig_retracted_num_alloc, problem_size);
}

} // namespace caspar