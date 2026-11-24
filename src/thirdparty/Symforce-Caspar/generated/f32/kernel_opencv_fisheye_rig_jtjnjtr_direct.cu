#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) OpencvFisheyeRigJtjnjtrDirectKernel(
    float *pose_njtr, unsigned int pose_njtr_num_alloc,
    SharedIndex *pose_njtr_indices, float *pose_jac,
    unsigned int pose_jac_num_alloc, float *sensor_from_rig_njtr,
    unsigned int sensor_from_rig_njtr_num_alloc,
    SharedIndex *sensor_from_rig_njtr_indices, float *sensor_from_rig_jac,
    unsigned int sensor_from_rig_jac_num_alloc, float *calib_njtr,
    unsigned int calib_njtr_num_alloc, SharedIndex *calib_njtr_indices,
    float *calib_jac, unsigned int calib_jac_num_alloc, float *point_njtr,
    unsigned int point_njtr_num_alloc, SharedIndex *point_njtr_indices,
    float *point_jac, unsigned int point_jac_num_alloc,
    float *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
    float *const out_sensor_from_rig_njtr,
    unsigned int out_sensor_from_rig_njtr_num_alloc,
    float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
    float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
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

  __shared__ SharedIndex point_njtr_indices_loc[1024];
  point_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? point_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51, r52;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(pose_jac, 0 * pose_jac_num_alloc,
                                         global_thread_idx, r0, r1, r2, r3);
  };
  LoadShared<3, float, float>(point_njtr, 0 * point_njtr_num_alloc,
                              point_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_njtr_indices_loc[threadIdx.x].target, r4, r5, r6);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(point_jac, 4 * point_jac_num_alloc,
                                         global_thread_idx, r7, r8);
    ReadIdx4<1024, float, float, float4>(point_jac, 0 * point_jac_num_alloc,
                                         global_thread_idx, r9, r10, r11, r12);
    r13 = fmaf(r5, r12, r6 * r8);
    r13 = fmaf(r4, r10, r13);
  };
  LoadShared<4, float, float>(calib_njtr, 4 * calib_njtr_num_alloc,
                              calib_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       calib_njtr_indices_loc[threadIdx.x].target, r14, r15,
                       r16, r17);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(calib_jac, 8 * calib_jac_num_alloc,
                                         global_thread_idx, r18, r19);
    r17 = fmaf(r15, r19, r17);
    ReadIdx4<1024, float, float, float4>(calib_jac, 4 * calib_jac_num_alloc,
                                         global_thread_idx, r20, r21, r22, r23);
  };
  LoadShared<4, float, float>(calib_njtr, 0 * calib_njtr_num_alloc,
                              calib_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       calib_njtr_indices_loc[threadIdx.x].target, r24, r25,
                       r26, r27);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(calib_jac, 0 * calib_jac_num_alloc,
                                         global_thread_idx, r28, r29, r30, r31);
    r17 = fmaf(r14, r23, r17);
    r17 = fmaf(r27, r21, r17);
    r17 = fmaf(r26, r31, r17);
    r17 = fmaf(r25, r29, r17);
  };
  LoadShared<2, float, float>(
      sensor_from_rig_njtr, 4 * sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       sensor_from_rig_njtr_indices_loc[threadIdx.x].target,
                       r25, r32);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         8 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r33, r34, r35, r36);
  };
  LoadShared<4, float, float>(
      sensor_from_rig_njtr, 0 * sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_njtr_indices_loc[threadIdx.x].target,
                       r37, r38, r39, r40);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         0 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r41, r42, r43, r44);
    r45 = fmaf(r38, r44, r32 * r36);
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         4 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r46, r47, r48, r49);
    r45 = fmaf(r39, r47, r45);
    r45 = fmaf(r37, r42, r45);
    r45 = fmaf(r25, r34, r45);
    r45 = fmaf(r40, r49, r45);
    r50 = r17 + r45;
    r51 = r13 + r50;
    r5 = fmaf(r5, r11, r6 * r7);
    r5 = fmaf(r4, r9, r5);
    r15 = fmaf(r15, r18, r16);
    r15 = fmaf(r14, r22, r15);
    r15 = fmaf(r26, r30, r15);
    r15 = fmaf(r27, r20, r15);
    r15 = fmaf(r24, r28, r15);
    r37 = fmaf(r37, r41, r32 * r35);
    r37 = fmaf(r39, r46, r37);
    r37 = fmaf(r38, r43, r37);
    r37 = fmaf(r40, r48, r37);
    r37 = fmaf(r25, r33, r37);
    r25 = r15 + r37;
    r40 = r5 + r25;
    r38 = fmaf(r0, r40, r1 * r51);
    r39 = fmaf(r2, r40, r3 * r51);
    ReadIdx4<1024, float, float, float4>(pose_jac, 4 * pose_jac_num_alloc,
                                         global_thread_idx, r32, r24, r27, r26);
    r14 = fmaf(r32, r40, r24 * r51);
    r16 = fmaf(r27, r40, r26 * r51);
    WriteSum4<float, float>((float *)inout_shared, r38, r39, r14, r16);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(pose_jac, 8 * pose_jac_num_alloc,
                                         global_thread_idx, r16, r14, r39, r38);
    r4 = fmaf(r16, r40, r14 * r51);
    r40 = fmaf(r39, r40, r38 * r51);
    WriteSum2<float, float>((float *)inout_shared, r4, r40);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_njtr_indices_loc, (float *)inout_shared);
  LoadShared<2, float, float>(pose_njtr, 4 * pose_njtr_num_alloc,
                              pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       pose_njtr_indices_loc[threadIdx.x].target, r40, r4);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r16 = fmaf(r40, r16, r4 * r39);
  };
  LoadShared<4, float, float>(pose_njtr, 0 * pose_njtr_num_alloc,
                              pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_njtr_indices_loc[threadIdx.x].target, r39, r51, r6,
                       r52);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r16 = fmaf(r6, r32, r16);
    r16 = fmaf(r52, r27, r16);
    r16 = fmaf(r39, r0, r16);
    r16 = fmaf(r51, r2, r16);
    r5 = r16 + r5;
    r15 = r15 + r5;
    r26 = fmaf(r52, r26, r4 * r38);
    r26 = fmaf(r6, r24, r26);
    r26 = fmaf(r39, r1, r26);
    r26 = fmaf(r51, r3, r26);
    r26 = fmaf(r40, r14, r26);
    r13 = r26 + r13;
    r17 = r17 + r13;
    r42 = fmaf(r42, r17, r41 * r15);
    r44 = fmaf(r44, r17, r43 * r15);
    r47 = fmaf(r47, r17, r46 * r15);
    r49 = fmaf(r49, r17, r48 * r15);
    WriteSum4<float, float>((float *)inout_shared, r42, r44, r47, r49);
  };
  FlushSumShared<4, float>(
      out_sensor_from_rig_njtr, 0 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r34 = fmaf(r34, r17, r33 * r15);
    r17 = fmaf(r36, r17, r35 * r15);
    WriteSum2<float, float>((float *)inout_shared, r34, r17);
  };
  FlushSumShared<2, float>(
      out_sensor_from_rig_njtr, 4 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r5 = r37 + r5;
    r28 = r28 * r5;
    r13 = r45 + r13;
    r29 = r29 * r13;
    r30 = fmaf(r30, r5, r31 * r13);
    r20 = fmaf(r20, r5, r21 * r13);
    WriteSum4<float, float>((float *)inout_shared, r28, r29, r30, r20);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r22 = fmaf(r22, r5, r23 * r13);
    r18 = fmaf(r18, r5, r19 * r13);
    WriteSum4<float, float>((float *)inout_shared, r22, r18, r5, r13);
  };
  FlushSumShared<4, float>(out_calib_njtr, 4 * out_calib_njtr_num_alloc,
                           calib_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r50 = r26 + r50;
    r25 = r16 + r25;
    r9 = fmaf(r9, r25, r10 * r50);
    r11 = fmaf(r11, r25, r12 * r50);
    r25 = fmaf(r7, r25, r8 * r50);
    WriteSum3<float, float>((float *)inout_shared, r9, r11, r25);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_njtr_indices_loc, (float *)inout_shared);
}

void OpencvFisheyeRigJtjnjtrDirect(
    float *pose_njtr, unsigned int pose_njtr_num_alloc,
    SharedIndex *pose_njtr_indices, float *pose_jac,
    unsigned int pose_jac_num_alloc, float *sensor_from_rig_njtr,
    unsigned int sensor_from_rig_njtr_num_alloc,
    SharedIndex *sensor_from_rig_njtr_indices, float *sensor_from_rig_jac,
    unsigned int sensor_from_rig_jac_num_alloc, float *calib_njtr,
    unsigned int calib_njtr_num_alloc, SharedIndex *calib_njtr_indices,
    float *calib_jac, unsigned int calib_jac_num_alloc, float *point_njtr,
    unsigned int point_njtr_num_alloc, SharedIndex *point_njtr_indices,
    float *point_jac, unsigned int point_jac_num_alloc,
    float *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
    float *const out_sensor_from_rig_njtr,
    unsigned int out_sensor_from_rig_njtr_num_alloc,
    float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
    float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeRigJtjnjtrDirectKernel<<<n_blocks, 1024>>>(
      pose_njtr, pose_njtr_num_alloc, pose_njtr_indices, pose_jac,
      pose_jac_num_alloc, sensor_from_rig_njtr, sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices, sensor_from_rig_jac,
      sensor_from_rig_jac_num_alloc, calib_njtr, calib_njtr_num_alloc,
      calib_njtr_indices, calib_jac, calib_jac_num_alloc, point_njtr,
      point_njtr_num_alloc, point_njtr_indices, point_jac, point_jac_num_alloc,
      out_pose_njtr, out_pose_njtr_num_alloc, out_sensor_from_rig_njtr,
      out_sensor_from_rig_njtr_num_alloc, out_calib_njtr,
      out_calib_njtr_num_alloc, out_point_njtr, out_point_njtr_num_alloc,
      problem_size);
}

} // namespace caspar