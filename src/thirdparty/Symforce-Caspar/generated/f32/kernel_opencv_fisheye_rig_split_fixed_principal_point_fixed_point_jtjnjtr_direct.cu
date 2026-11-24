#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_split_fixed_principal_point_fixed_point_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeRigSplitFixedPrincipalPointFixedPointJtjnjtrDirectKernel(
        float *pose_njtr, unsigned int pose_njtr_num_alloc,
        SharedIndex *pose_njtr_indices, float *pose_jac,
        unsigned int pose_jac_num_alloc, float *sensor_from_rig_njtr,
        unsigned int sensor_from_rig_njtr_num_alloc,
        SharedIndex *sensor_from_rig_njtr_indices, float *sensor_from_rig_jac,
        unsigned int sensor_from_rig_jac_num_alloc, float *focal_and_extra_njtr,
        unsigned int focal_and_extra_njtr_num_alloc,
        SharedIndex *focal_and_extra_njtr_indices, float *focal_and_extra_jac,
        unsigned int focal_and_extra_jac_num_alloc, float *const out_pose_njtr,
        unsigned int out_pose_njtr_num_alloc,
        float *const out_sensor_from_rig_njtr,
        unsigned int out_sensor_from_rig_njtr_num_alloc,
        float *const out_focal_and_extra_njtr,
        unsigned int out_focal_and_extra_njtr_num_alloc, size_t problem_size) {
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

  __shared__ SharedIndex focal_and_extra_njtr_indices_loc[1024];
  focal_and_extra_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? focal_and_extra_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(pose_jac, 0 * pose_jac_num_alloc,
                                         global_thread_idx, r0, r1, r2, r3);
  };
  LoadShared<2, float, float>(
      sensor_from_rig_njtr, 4 * sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       sensor_from_rig_njtr_indices_loc[threadIdx.x].target, r4,
                       r5);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         8 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r6, r7, r8, r9);
  };
  LoadShared<4, float, float>(
      sensor_from_rig_njtr, 0 * sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_njtr_indices_loc[threadIdx.x].target,
                       r10, r11, r12, r13);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         0 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r14, r15, r16, r17);
    r18 = fmaf(r10, r14, r5 * r8);
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         4 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r19, r20, r21, r22);
    r18 = fmaf(r12, r19, r18);
    r18 = fmaf(r11, r16, r18);
    r18 = fmaf(r13, r21, r18);
    r18 = fmaf(r4, r6, r18);
  };
  LoadShared<4, float, float>(
      focal_and_extra_njtr, 0 * focal_and_extra_njtr_num_alloc,
      focal_and_extra_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       focal_and_extra_njtr_indices_loc[threadIdx.x].target,
                       r23, r24, r25, r26);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(focal_and_extra_jac,
                                         4 * focal_and_extra_jac_num_alloc,
                                         global_thread_idx, r27, r28, r29, r30);
  };
  LoadShared<2, float, float>(
      focal_and_extra_njtr, 4 * focal_and_extra_njtr_num_alloc,
      focal_and_extra_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_and_extra_njtr_indices_loc[threadIdx.x].target,
                       r31, r32);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r33 = fmaf(r31, r29, r26 * r27);
    ReadIdx4<1024, float, float, float4>(focal_and_extra_jac,
                                         0 * focal_and_extra_jac_num_alloc,
                                         global_thread_idx, r34, r35, r36, r37);
    ReadIdx2<1024, float, float, float2>(focal_and_extra_jac,
                                         8 * focal_and_extra_jac_num_alloc,
                                         global_thread_idx, r38, r39);
    r33 = fmaf(r23, r34, r33);
    r33 = fmaf(r25, r36, r33);
    r33 = fmaf(r32, r38, r33);
    r23 = r18 + r33;
    r11 = fmaf(r11, r17, r5 * r9);
    r11 = fmaf(r12, r20, r11);
    r11 = fmaf(r10, r15, r11);
    r11 = fmaf(r4, r7, r11);
    r11 = fmaf(r13, r22, r11);
    r25 = fmaf(r25, r37, r26 * r28);
    r25 = fmaf(r31, r30, r25);
    r25 = fmaf(r24, r35, r25);
    r25 = fmaf(r32, r39, r25);
    r32 = r11 + r25;
    r24 = fmaf(r1, r32, r0 * r23);
    r31 = fmaf(r3, r32, r2 * r23);
    ReadIdx4<1024, float, float, float4>(pose_jac, 4 * pose_jac_num_alloc,
                                         global_thread_idx, r26, r13, r4, r10);
    r12 = fmaf(r13, r32, r26 * r23);
    r5 = fmaf(r10, r32, r4 * r23);
    WriteSum4<float, float>((float *)inout_shared, r24, r31, r12, r5);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(pose_jac, 8 * pose_jac_num_alloc,
                                         global_thread_idx, r5, r12, r31, r24);
    r40 = fmaf(r12, r32, r5 * r23);
    r32 = fmaf(r24, r32, r31 * r23);
    WriteSum2<float, float>((float *)inout_shared, r40, r32);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_njtr_indices_loc, (float *)inout_shared);
  LoadShared<2, float, float>(pose_njtr, 4 * pose_njtr_num_alloc,
                              pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       pose_njtr_indices_loc[threadIdx.x].target, r32, r40);
  };
  __syncthreads();
  LoadShared<4, float, float>(pose_njtr, 0 * pose_njtr_num_alloc,
                              pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_njtr_indices_loc[threadIdx.x].target, r23, r41, r42,
                       r43);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r10 = fmaf(r43, r10, r40 * r24);
    r10 = fmaf(r42, r13, r10);
    r10 = fmaf(r23, r1, r10);
    r10 = fmaf(r41, r3, r10);
    r10 = fmaf(r32, r12, r10);
    r25 = r10 + r25;
    r5 = fmaf(r32, r5, r40 * r31);
    r5 = fmaf(r42, r26, r5);
    r5 = fmaf(r43, r4, r5);
    r5 = fmaf(r23, r0, r5);
    r5 = fmaf(r41, r2, r5);
    r33 = r5 + r33;
    r14 = fmaf(r14, r33, r15 * r25);
    r16 = fmaf(r16, r33, r17 * r25);
    r19 = fmaf(r19, r33, r20 * r25);
    r21 = fmaf(r21, r33, r22 * r25);
    WriteSum4<float, float>((float *)inout_shared, r14, r16, r19, r21);
  };
  FlushSumShared<4, float>(
      out_sensor_from_rig_njtr, 0 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r6 = fmaf(r6, r33, r7 * r25);
    r25 = fmaf(r9, r25, r8 * r33);
    WriteSum2<float, float>((float *)inout_shared, r6, r25);
  };
  FlushSumShared<2, float>(
      out_sensor_from_rig_njtr, 4 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r5 = r18 + r5;
    r34 = r34 * r5;
    r10 = r11 + r10;
    r35 = r35 * r10;
    r36 = fmaf(r36, r5, r37 * r10);
    r27 = fmaf(r27, r5, r28 * r10);
    WriteSum4<float, float>((float *)inout_shared, r34, r35, r36, r27);
  };
  FlushSumShared<4, float>(
      out_focal_and_extra_njtr, 0 * out_focal_and_extra_njtr_num_alloc,
      focal_and_extra_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r29 = fmaf(r29, r5, r30 * r10);
    r10 = fmaf(r39, r10, r38 * r5);
    WriteSum2<float, float>((float *)inout_shared, r29, r10);
  };
  FlushSumShared<2, float>(
      out_focal_and_extra_njtr, 4 * out_focal_and_extra_njtr_num_alloc,
      focal_and_extra_njtr_indices_loc, (float *)inout_shared);
}

void OpencvFisheyeRigSplitFixedPrincipalPointFixedPointJtjnjtrDirect(
    float *pose_njtr, unsigned int pose_njtr_num_alloc,
    SharedIndex *pose_njtr_indices, float *pose_jac,
    unsigned int pose_jac_num_alloc, float *sensor_from_rig_njtr,
    unsigned int sensor_from_rig_njtr_num_alloc,
    SharedIndex *sensor_from_rig_njtr_indices, float *sensor_from_rig_jac,
    unsigned int sensor_from_rig_jac_num_alloc, float *focal_and_extra_njtr,
    unsigned int focal_and_extra_njtr_num_alloc,
    SharedIndex *focal_and_extra_njtr_indices, float *focal_and_extra_jac,
    unsigned int focal_and_extra_jac_num_alloc, float *const out_pose_njtr,
    unsigned int out_pose_njtr_num_alloc, float *const out_sensor_from_rig_njtr,
    unsigned int out_sensor_from_rig_njtr_num_alloc,
    float *const out_focal_and_extra_njtr,
    unsigned int out_focal_and_extra_njtr_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeRigSplitFixedPrincipalPointFixedPointJtjnjtrDirectKernel<<<
      n_blocks, 1024>>>(
      pose_njtr, pose_njtr_num_alloc, pose_njtr_indices, pose_jac,
      pose_jac_num_alloc, sensor_from_rig_njtr, sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices, sensor_from_rig_jac,
      sensor_from_rig_jac_num_alloc, focal_and_extra_njtr,
      focal_and_extra_njtr_num_alloc, focal_and_extra_njtr_indices,
      focal_and_extra_jac, focal_and_extra_jac_num_alloc, out_pose_njtr,
      out_pose_njtr_num_alloc, out_sensor_from_rig_njtr,
      out_sensor_from_rig_njtr_num_alloc, out_focal_and_extra_njtr,
      out_focal_and_extra_njtr_num_alloc, problem_size);
}

} // namespace caspar