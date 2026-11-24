#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_fixed_point_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeRigFixedPointJtjnjtrDirectKernel(
        float *pose_njtr, unsigned int pose_njtr_num_alloc,
        SharedIndex *pose_njtr_indices, float *pose_jac,
        unsigned int pose_jac_num_alloc, float *sensor_from_rig_njtr,
        unsigned int sensor_from_rig_njtr_num_alloc,
        SharedIndex *sensor_from_rig_njtr_indices, float *sensor_from_rig_jac,
        unsigned int sensor_from_rig_jac_num_alloc, float *calib_njtr,
        unsigned int calib_njtr_num_alloc, SharedIndex *calib_njtr_indices,
        float *calib_jac, unsigned int calib_jac_num_alloc,
        float *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
        float *const out_sensor_from_rig_njtr,
        unsigned int out_sensor_from_rig_njtr_num_alloc,
        float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

  __shared__ SharedIndex pose_njtr_indices_loc[1024];
  pose_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? pose_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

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
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(pose_jac, 0 * pose_jac_num_alloc,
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
    r6 = fmaf(r5, r8, r6);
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
    r6 = fmaf(r4, r12, r6);
    r6 = fmaf(r16, r20, r6);
    r6 = fmaf(r17, r10, r6);
    r6 = fmaf(r14, r18, r6);
  };
  LoadShared<2, float, float>(
      sensor_from_rig_njtr, 4 * sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       sensor_from_rig_njtr_indices_loc[threadIdx.x].target,
                       r14, r22);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         8 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r23, r24, r25, r26);
  };
  LoadShared<4, float, float>(
      sensor_from_rig_njtr, 0 * sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_njtr_indices_loc[threadIdx.x].target,
                       r27, r28, r29, r30);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         0 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r31, r32, r33, r34);
    r35 = fmaf(r27, r31, r22 * r25);
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         4 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r36, r37, r38, r39);
    r35 = fmaf(r29, r36, r35);
    r35 = fmaf(r28, r33, r35);
    r35 = fmaf(r30, r38, r35);
    r35 = fmaf(r14, r23, r35);
    r40 = r6 + r35;
    r5 = fmaf(r5, r9, r7);
    r5 = fmaf(r4, r13, r5);
    r5 = fmaf(r17, r11, r5);
    r5 = fmaf(r16, r21, r5);
    r5 = fmaf(r15, r19, r5);
    r28 = fmaf(r28, r34, r22 * r26);
    r28 = fmaf(r29, r37, r28);
    r28 = fmaf(r27, r32, r28);
    r28 = fmaf(r14, r24, r28);
    r28 = fmaf(r30, r39, r28);
    r30 = r5 + r28;
    r14 = fmaf(r1, r30, r0 * r40);
    r27 = fmaf(r3, r30, r2 * r40);
    ReadIdx4<1024, float, float, float4>(pose_jac, 4 * pose_jac_num_alloc,
                                         global_thread_idx, r29, r22, r15, r16);
    r17 = fmaf(r22, r30, r29 * r40);
    r4 = fmaf(r16, r30, r15 * r40);
    WriteSum4<float, float>((float *)inout_shared, r14, r27, r17, r4);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(pose_jac, 8 * pose_jac_num_alloc,
                                         global_thread_idx, r4, r17, r27, r14);
    r7 = fmaf(r17, r30, r4 * r40);
    r30 = fmaf(r14, r30, r27 * r40);
    WriteSum2<float, float>((float *)inout_shared, r7, r30);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_njtr_indices_loc, (float *)inout_shared);
  LoadShared<2, float, float>(pose_njtr, 4 * pose_njtr_num_alloc,
                              pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       pose_njtr_indices_loc[threadIdx.x].target, r30, r7);
  };
  __syncthreads();
  LoadShared<4, float, float>(pose_njtr, 0 * pose_njtr_num_alloc,
                              pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_njtr_indices_loc[threadIdx.x].target, r40, r41, r42,
                       r43);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r16 = fmaf(r43, r16, r7 * r14);
    r16 = fmaf(r42, r22, r16);
    r16 = fmaf(r40, r1, r16);
    r16 = fmaf(r41, r3, r16);
    r16 = fmaf(r30, r17, r16);
    r5 = r5 + r16;
    r4 = fmaf(r30, r4, r7 * r27);
    r4 = fmaf(r42, r29, r4);
    r4 = fmaf(r43, r15, r4);
    r4 = fmaf(r40, r0, r4);
    r4 = fmaf(r41, r2, r4);
    r6 = r6 + r4;
    r31 = fmaf(r31, r6, r32 * r5);
    r33 = fmaf(r33, r6, r34 * r5);
    r36 = fmaf(r36, r6, r37 * r5);
    r38 = fmaf(r38, r6, r39 * r5);
    WriteSum4<float, float>((float *)inout_shared, r31, r33, r36, r38);
  };
  FlushSumShared<4, float>(
      out_sensor_from_rig_njtr, 0 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r23 = fmaf(r23, r6, r24 * r5);
    r5 = fmaf(r26, r5, r25 * r6);
    WriteSum2<float, float>((float *)inout_shared, r23, r5);
  };
  FlushSumShared<2, float>(
      out_sensor_from_rig_njtr, 4 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r4 = r35 + r4;
    r18 = r18 * r4;
    r16 = r28 + r16;
    r19 = r19 * r16;
    r21 = fmaf(r21, r16, r20 * r4);
    r11 = fmaf(r11, r16, r10 * r4);
    WriteSum4<float, float>((float *)inout_shared, r18, r19, r21, r11);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = fmaf(r13, r16, r12 * r4);
    r9 = fmaf(r9, r16, r8 * r4);
    WriteSum4<float, float>((float *)inout_shared, r13, r9, r4, r16);
  };
  FlushSumShared<4, float>(out_calib_njtr, 4 * out_calib_njtr_num_alloc,
                           calib_njtr_indices_loc, (float *)inout_shared);
}

void OpencvFisheyeRigFixedPointJtjnjtrDirect(
    float *pose_njtr, unsigned int pose_njtr_num_alloc,
    SharedIndex *pose_njtr_indices, float *pose_jac,
    unsigned int pose_jac_num_alloc, float *sensor_from_rig_njtr,
    unsigned int sensor_from_rig_njtr_num_alloc,
    SharedIndex *sensor_from_rig_njtr_indices, float *sensor_from_rig_jac,
    unsigned int sensor_from_rig_jac_num_alloc, float *calib_njtr,
    unsigned int calib_njtr_num_alloc, SharedIndex *calib_njtr_indices,
    float *calib_jac, unsigned int calib_jac_num_alloc,
    float *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
    float *const out_sensor_from_rig_njtr,
    unsigned int out_sensor_from_rig_njtr_num_alloc,
    float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeRigFixedPointJtjnjtrDirectKernel<<<n_blocks, 1024>>>(
      pose_njtr, pose_njtr_num_alloc, pose_njtr_indices, pose_jac,
      pose_jac_num_alloc, sensor_from_rig_njtr, sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices, sensor_from_rig_jac,
      sensor_from_rig_jac_num_alloc, calib_njtr, calib_njtr_num_alloc,
      calib_njtr_indices, calib_jac, calib_jac_num_alloc, out_pose_njtr,
      out_pose_njtr_num_alloc, out_sensor_from_rig_njtr,
      out_sensor_from_rig_njtr_num_alloc, out_calib_njtr,
      out_calib_njtr_num_alloc, problem_size);
}

} // namespace caspar