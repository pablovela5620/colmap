#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_OpenCVFisheyeSensorFromRig_update_step.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpenCVFisheyeSensorFromRigUpdateStepKernel(
        float *OpenCVFisheyeSensorFromRig_step_k,
        unsigned int OpenCVFisheyeSensorFromRig_step_k_num_alloc,
        float *OpenCVFisheyeSensorFromRig_p_kp1,
        unsigned int OpenCVFisheyeSensorFromRig_p_kp1_num_alloc,
        const float *const alpha,
        float *out_OpenCVFisheyeSensorFromRig_step_kp1,
        unsigned int out_OpenCVFisheyeSensorFromRig_step_kp1_num_alloc,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[4096];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(
        OpenCVFisheyeSensorFromRig_step_k,
        0 * OpenCVFisheyeSensorFromRig_step_k_num_alloc, global_thread_idx, r0,
        r1, r2, r3);
    ReadIdx4<1024, float, float, float4>(
        OpenCVFisheyeSensorFromRig_p_kp1,
        0 * OpenCVFisheyeSensorFromRig_p_kp1_num_alloc, global_thread_idx, r4,
        r5, r6, r7);
  };
  LoadUnique<1, float, float>(alpha, 0, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<float>((float *)inout_shared, 0, r8);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r4 = fmaf(r4, r8, r0);
    r5 = fmaf(r5, r8, r1);
    r6 = fmaf(r6, r8, r2);
    r7 = fmaf(r7, r8, r3);
    WriteIdx4<1024, float, float, float4>(
        out_OpenCVFisheyeSensorFromRig_step_kp1,
        0 * out_OpenCVFisheyeSensorFromRig_step_kp1_num_alloc,
        global_thread_idx, r4, r5, r6, r7);
    ReadIdx2<1024, float, float, float2>(
        OpenCVFisheyeSensorFromRig_step_k,
        4 * OpenCVFisheyeSensorFromRig_step_k_num_alloc, global_thread_idx, r7,
        r6);
    ReadIdx2<1024, float, float, float2>(
        OpenCVFisheyeSensorFromRig_p_kp1,
        4 * OpenCVFisheyeSensorFromRig_p_kp1_num_alloc, global_thread_idx, r5,
        r4);
    r5 = fmaf(r5, r8, r7);
    r8 = fmaf(r4, r8, r6);
    WriteIdx2<1024, float, float, float2>(
        out_OpenCVFisheyeSensorFromRig_step_kp1,
        4 * out_OpenCVFisheyeSensorFromRig_step_kp1_num_alloc,
        global_thread_idx, r5, r8);
  };
}

void OpenCVFisheyeSensorFromRigUpdateStep(
    float *OpenCVFisheyeSensorFromRig_step_k,
    unsigned int OpenCVFisheyeSensorFromRig_step_k_num_alloc,
    float *OpenCVFisheyeSensorFromRig_p_kp1,
    unsigned int OpenCVFisheyeSensorFromRig_p_kp1_num_alloc,
    const float *const alpha, float *out_OpenCVFisheyeSensorFromRig_step_kp1,
    unsigned int out_OpenCVFisheyeSensorFromRig_step_kp1_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpenCVFisheyeSensorFromRigUpdateStepKernel<<<n_blocks, 1024>>>(
      OpenCVFisheyeSensorFromRig_step_k,
      OpenCVFisheyeSensorFromRig_step_k_num_alloc,
      OpenCVFisheyeSensorFromRig_p_kp1,
      OpenCVFisheyeSensorFromRig_p_kp1_num_alloc, alpha,
      out_OpenCVFisheyeSensorFromRig_step_kp1,
      out_OpenCVFisheyeSensorFromRig_step_kp1_num_alloc, problem_size);
}

} // namespace caspar