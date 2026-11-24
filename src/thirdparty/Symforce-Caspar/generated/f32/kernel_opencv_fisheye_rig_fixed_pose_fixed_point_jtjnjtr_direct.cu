#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_fixed_pose_fixed_point_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeRigFixedPoseFixedPointJtjnjtrDirectKernel(
        float *sensor_from_rig_njtr,
        unsigned int sensor_from_rig_njtr_num_alloc,
        SharedIndex *sensor_from_rig_njtr_indices, float *sensor_from_rig_jac,
        unsigned int sensor_from_rig_jac_num_alloc, float *calib_njtr,
        unsigned int calib_njtr_num_alloc, SharedIndex *calib_njtr_indices,
        float *calib_jac, unsigned int calib_jac_num_alloc,
        float *const out_sensor_from_rig_njtr,
        unsigned int out_sensor_from_rig_njtr_num_alloc,
        float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

  __shared__ SharedIndex sensor_from_rig_njtr_indices_loc[1024];
  sensor_from_rig_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? sensor_from_rig_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ SharedIndex calib_njtr_indices_loc[1024];
  calib_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? calib_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         0 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r0, r1, r2, r3);
  };
  LoadShared<4, float, float>(calib_njtr, 4 * calib_njtr_num_alloc,
                              calib_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       calib_njtr_indices_loc[threadIdx.x].target, r4, r5, r6,
                       r7);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(calib_jac, 8 * calib_jac_num_alloc,
                                         global_thread_idx, r8, r9);
    r7 = fmaf(r5, r9, r7);
    ReadIdx4<1024, float, float, float4>(calib_jac, 4 * calib_jac_num_alloc,
                                         global_thread_idx, r10, r11, r12, r13);
  };
  LoadShared<4, float, float>(calib_njtr, 0 * calib_njtr_num_alloc,
                              calib_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       calib_njtr_indices_loc[threadIdx.x].target, r14, r15,
                       r16, r17);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(calib_jac, 0 * calib_jac_num_alloc,
                                         global_thread_idx, r18, r19, r20, r21);
    r7 = fmaf(r4, r13, r7);
    r7 = fmaf(r17, r11, r7);
    r7 = fmaf(r16, r21, r7);
    r7 = fmaf(r15, r19, r7);
    r5 = fmaf(r5, r8, r6);
    r5 = fmaf(r4, r12, r5);
    r5 = fmaf(r16, r20, r5);
    r5 = fmaf(r17, r10, r5);
    r5 = fmaf(r14, r18, r5);
    r14 = fmaf(r0, r5, r1 * r7);
    r17 = fmaf(r2, r5, r3 * r7);
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         4 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r16, r4, r6, r15);
    r22 = fmaf(r16, r5, r4 * r7);
    r23 = fmaf(r6, r5, r15 * r7);
    WriteSum4<float, float>((float *)inout_shared, r14, r17, r22, r23);
  };
  FlushSumShared<4, float>(
      out_sensor_from_rig_njtr, 0 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         8 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r23, r22, r17, r14);
    r24 = fmaf(r23, r5, r22 * r7);
    r7 = fmaf(r14, r7, r17 * r5);
    WriteSum2<float, float>((float *)inout_shared, r24, r7);
  };
  FlushSumShared<2, float>(
      out_sensor_from_rig_njtr, 4 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  LoadShared<2, float, float>(
      sensor_from_rig_njtr, 4 * sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       sensor_from_rig_njtr_indices_loc[threadIdx.x].target, r7,
                       r24);
  };
  __syncthreads();
  LoadShared<4, float, float>(
      sensor_from_rig_njtr, 0 * sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_njtr_indices_loc[threadIdx.x].target, r5,
                       r25, r26, r27);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r0 = fmaf(r5, r0, r24 * r17);
    r0 = fmaf(r26, r16, r0);
    r0 = fmaf(r25, r2, r0);
    r0 = fmaf(r27, r6, r0);
    r0 = fmaf(r7, r23, r0);
    r18 = r18 * r0;
    r3 = fmaf(r25, r3, r24 * r14);
    r3 = fmaf(r26, r4, r3);
    r3 = fmaf(r5, r1, r3);
    r3 = fmaf(r7, r22, r3);
    r3 = fmaf(r27, r15, r3);
    r19 = r19 * r3;
    r21 = fmaf(r21, r3, r20 * r0);
    r11 = fmaf(r11, r3, r10 * r0);
    WriteSum4<float, float>((float *)inout_shared, r18, r19, r21, r11);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = fmaf(r13, r3, r12 * r0);
    r8 = fmaf(r8, r0, r9 * r3);
    WriteSum4<float, float>((float *)inout_shared, r13, r8, r0, r3);
  };
  FlushSumShared<4, float>(out_calib_njtr, 4 * out_calib_njtr_num_alloc,
                           calib_njtr_indices_loc, (float *)inout_shared);
}

void OpencvFisheyeRigFixedPoseFixedPointJtjnjtrDirect(
    float *sensor_from_rig_njtr, unsigned int sensor_from_rig_njtr_num_alloc,
    SharedIndex *sensor_from_rig_njtr_indices, float *sensor_from_rig_jac,
    unsigned int sensor_from_rig_jac_num_alloc, float *calib_njtr,
    unsigned int calib_njtr_num_alloc, SharedIndex *calib_njtr_indices,
    float *calib_jac, unsigned int calib_jac_num_alloc,
    float *const out_sensor_from_rig_njtr,
    unsigned int out_sensor_from_rig_njtr_num_alloc,
    float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeRigFixedPoseFixedPointJtjnjtrDirectKernel<<<n_blocks, 1024>>>(
      sensor_from_rig_njtr, sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices, sensor_from_rig_jac,
      sensor_from_rig_jac_num_alloc, calib_njtr, calib_njtr_num_alloc,
      calib_njtr_indices, calib_jac, calib_jac_num_alloc,
      out_sensor_from_rig_njtr, out_sensor_from_rig_njtr_num_alloc,
      out_calib_njtr, out_calib_njtr_num_alloc, problem_size);
}

} // namespace caspar