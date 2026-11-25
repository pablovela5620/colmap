#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_FullOpenCVPose_update_r.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) FullOpenCVPoseUpdateRKernel(
    float *FullOpenCVPose_r_k, unsigned int FullOpenCVPose_r_k_num_alloc,
    float *FullOpenCVPose_w, unsigned int FullOpenCVPose_w_num_alloc,
    const float *const negalpha, float *out_FullOpenCVPose_r_kp1,
    unsigned int out_FullOpenCVPose_r_kp1_num_alloc,
    float *const out_FullOpenCVPose_r_kp1_norm2_tot, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[4096];

  __shared__ float out_FullOpenCVPose_r_kp1_norm2_tot_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(FullOpenCVPose_r_k,
                                         0 * FullOpenCVPose_r_k_num_alloc,
                                         global_thread_idx, r0, r1, r2, r3);
    ReadIdx4<1024, float, float, float4>(FullOpenCVPose_w,
                                         0 * FullOpenCVPose_w_num_alloc,
                                         global_thread_idx, r4, r5, r6, r7);
  };
  LoadUnique<1, float, float>(negalpha, 0, (float *)inout_shared);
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
        out_FullOpenCVPose_r_kp1, 0 * out_FullOpenCVPose_r_kp1_num_alloc,
        global_thread_idx, r4, r5, r6, r7);
    ReadIdx2<1024, float, float, float2>(FullOpenCVPose_r_k,
                                         4 * FullOpenCVPose_r_k_num_alloc,
                                         global_thread_idx, r3, r2);
    ReadIdx2<1024, float, float, float2>(FullOpenCVPose_w,
                                         4 * FullOpenCVPose_w_num_alloc,
                                         global_thread_idx, r1, r0);
    r1 = fmaf(r1, r8, r3);
    r8 = fmaf(r0, r8, r2);
    WriteIdx2<1024, float, float, float2>(
        out_FullOpenCVPose_r_kp1, 4 * out_FullOpenCVPose_r_kp1_num_alloc,
        global_thread_idx, r1, r8);
    r1 = fmaf(r1, r1, r8 * r8);
    r1 = fmaf(r5, r5, r1);
    r1 = fmaf(r4, r4, r1);
    r1 = fmaf(r7, r7, r1);
    r1 = fmaf(r6, r6, r1);
  };
  SumStore<float>(
      out_FullOpenCVPose_r_kp1_norm2_tot_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r1 : static_cast<float>(0)));
  SumFlushFinal<float>(out_FullOpenCVPose_r_kp1_norm2_tot_local,
                       out_FullOpenCVPose_r_kp1_norm2_tot, 1);
}

void FullOpenCVPoseUpdateR(
    float *FullOpenCVPose_r_k, unsigned int FullOpenCVPose_r_k_num_alloc,
    float *FullOpenCVPose_w, unsigned int FullOpenCVPose_w_num_alloc,
    const float *const negalpha, float *out_FullOpenCVPose_r_kp1,
    unsigned int out_FullOpenCVPose_r_kp1_num_alloc,
    float *const out_FullOpenCVPose_r_kp1_norm2_tot, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  FullOpenCVPoseUpdateRKernel<<<n_blocks, 1024>>>(
      FullOpenCVPose_r_k, FullOpenCVPose_r_k_num_alloc, FullOpenCVPose_w,
      FullOpenCVPose_w_num_alloc, negalpha, out_FullOpenCVPose_r_kp1,
      out_FullOpenCVPose_r_kp1_num_alloc, out_FullOpenCVPose_r_kp1_norm2_tot,
      problem_size);
}

} // namespace caspar