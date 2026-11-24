#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_rig_split_fixed_principal_point_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialRigSplitFixedPrincipalPointJtjnjtrDirectKernel(
        float *pose_njtr, unsigned int pose_njtr_num_alloc,
        SharedIndex *pose_njtr_indices, float *pose_jac,
        unsigned int pose_jac_num_alloc, float *sensor_from_rig_njtr,
        unsigned int sensor_from_rig_njtr_num_alloc,
        SharedIndex *sensor_from_rig_njtr_indices, float *sensor_from_rig_jac,
        unsigned int sensor_from_rig_jac_num_alloc, float *focal_and_extra_njtr,
        unsigned int focal_and_extra_njtr_num_alloc,
        SharedIndex *focal_and_extra_njtr_indices, float *focal_and_extra_jac,
        unsigned int focal_and_extra_jac_num_alloc, float *point_njtr,
        unsigned int point_njtr_num_alloc, SharedIndex *point_njtr_indices,
        float *point_jac, unsigned int point_jac_num_alloc,
        float *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
        float *const out_sensor_from_rig_njtr,
        unsigned int out_sensor_from_rig_njtr_num_alloc,
        float *const out_focal_and_extra_njtr,
        unsigned int out_focal_and_extra_njtr_num_alloc,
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

  __shared__ SharedIndex focal_and_extra_njtr_indices_loc[1024];
  focal_and_extra_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? focal_and_extra_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ SharedIndex point_njtr_indices_loc[1024];
  point_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? point_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46;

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
  LoadShared<3, float, float>(point_njtr, 0 * point_njtr_num_alloc,
                              point_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_njtr_indices_loc[threadIdx.x].target, r23, r24,
                       r25);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(point_jac, 4 * point_jac_num_alloc,
                                         global_thread_idx, r26, r27);
    ReadIdx4<1024, float, float, float4>(point_jac, 0 * point_jac_num_alloc,
                                         global_thread_idx, r28, r29, r30, r31);
    r32 = fmaf(r24, r30, r25 * r26);
    r32 = fmaf(r23, r28, r32);
  };
  LoadShared<2, float, float>(
      focal_and_extra_njtr, 0 * focal_and_extra_njtr_num_alloc,
      focal_and_extra_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_and_extra_njtr_indices_loc[threadIdx.x].target,
                       r33, r34);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(focal_and_extra_jac,
                                         0 * focal_and_extra_jac_num_alloc,
                                         global_thread_idx, r35, r36, r37, r38);
    r39 = fmaf(r34, r37, r33 * r35);
    r40 = r32 + r39;
    r41 = r18 + r40;
    r11 = fmaf(r11, r17, r5 * r9);
    r11 = fmaf(r12, r20, r11);
    r11 = fmaf(r10, r15, r11);
    r11 = fmaf(r4, r7, r11);
    r11 = fmaf(r13, r22, r11);
    r24 = fmaf(r24, r31, r25 * r27);
    r24 = fmaf(r23, r29, r24);
    r34 = fmaf(r34, r38, r33 * r36);
    r33 = r24 + r34;
    r23 = r11 + r33;
    r25 = fmaf(r1, r23, r0 * r41);
    r13 = fmaf(r3, r23, r2 * r41);
    ReadIdx4<1024, float, float, float4>(pose_jac, 4 * pose_jac_num_alloc,
                                         global_thread_idx, r4, r10, r12, r5);
    r42 = fmaf(r10, r23, r4 * r41);
    r43 = fmaf(r5, r23, r12 * r41);
    WriteSum4<float, float>((float *)inout_shared, r25, r13, r42, r43);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(pose_jac, 8 * pose_jac_num_alloc,
                                         global_thread_idx, r43, r42, r13, r25);
    r44 = fmaf(r42, r23, r43 * r41);
    r41 = fmaf(r13, r41, r25 * r23);
    WriteSum2<float, float>((float *)inout_shared, r44, r41);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_njtr_indices_loc, (float *)inout_shared);
  LoadShared<2, float, float>(pose_njtr, 4 * pose_njtr_num_alloc,
                              pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       pose_njtr_indices_loc[threadIdx.x].target, r41, r44);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r43 = fmaf(r41, r43, r44 * r13);
  };
  LoadShared<4, float, float>(pose_njtr, 0 * pose_njtr_num_alloc,
                              pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_njtr_indices_loc[threadIdx.x].target, r13, r23, r45,
                       r46);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r43 = fmaf(r45, r4, r43);
    r43 = fmaf(r46, r12, r43);
    r43 = fmaf(r13, r0, r43);
    r43 = fmaf(r23, r2, r43);
    r40 = r43 + r40;
    r5 = fmaf(r46, r5, r44 * r25);
    r5 = fmaf(r45, r10, r5);
    r5 = fmaf(r13, r1, r5);
    r5 = fmaf(r23, r3, r5);
    r5 = fmaf(r41, r42, r5);
    r33 = r5 + r33;
    r15 = fmaf(r15, r33, r14 * r40);
    r17 = fmaf(r17, r33, r16 * r40);
    r20 = fmaf(r20, r33, r19 * r40);
    r22 = fmaf(r22, r33, r21 * r40);
    WriteSum4<float, float>((float *)inout_shared, r15, r17, r20, r22);
  };
  FlushSumShared<4, float>(
      out_sensor_from_rig_njtr, 0 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r7 = fmaf(r7, r33, r6 * r40);
    r33 = fmaf(r9, r33, r8 * r40);
    WriteSum2<float, float>((float *)inout_shared, r7, r33);
  };
  FlushSumShared<2, float>(
      out_sensor_from_rig_njtr, 4 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r5 = r11 + r5;
    r24 = r24 + r5;
    r43 = r18 + r43;
    r32 = r32 + r43;
    r35 = fmaf(r35, r32, r36 * r24);
    r32 = fmaf(r37, r32, r38 * r24);
    WriteSum2<float, float>((float *)inout_shared, r35, r32);
  };
  FlushSumShared<2, float>(
      out_focal_and_extra_njtr, 0 * out_focal_and_extra_njtr_num_alloc,
      focal_and_extra_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r43 = r39 + r43;
    r5 = r34 + r5;
    r29 = fmaf(r29, r5, r28 * r43);
    r31 = fmaf(r31, r5, r30 * r43);
    r5 = fmaf(r27, r5, r26 * r43);
    WriteSum3<float, float>((float *)inout_shared, r29, r31, r5);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_njtr_indices_loc, (float *)inout_shared);
}

void SimpleRadialRigSplitFixedPrincipalPointJtjnjtrDirect(
    float *pose_njtr, unsigned int pose_njtr_num_alloc,
    SharedIndex *pose_njtr_indices, float *pose_jac,
    unsigned int pose_jac_num_alloc, float *sensor_from_rig_njtr,
    unsigned int sensor_from_rig_njtr_num_alloc,
    SharedIndex *sensor_from_rig_njtr_indices, float *sensor_from_rig_jac,
    unsigned int sensor_from_rig_jac_num_alloc, float *focal_and_extra_njtr,
    unsigned int focal_and_extra_njtr_num_alloc,
    SharedIndex *focal_and_extra_njtr_indices, float *focal_and_extra_jac,
    unsigned int focal_and_extra_jac_num_alloc, float *point_njtr,
    unsigned int point_njtr_num_alloc, SharedIndex *point_njtr_indices,
    float *point_jac, unsigned int point_jac_num_alloc,
    float *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
    float *const out_sensor_from_rig_njtr,
    unsigned int out_sensor_from_rig_njtr_num_alloc,
    float *const out_focal_and_extra_njtr,
    unsigned int out_focal_and_extra_njtr_num_alloc,
    float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  SimpleRadialRigSplitFixedPrincipalPointJtjnjtrDirectKernel<<<n_blocks,
                                                               1024>>>(
      pose_njtr, pose_njtr_num_alloc, pose_njtr_indices, pose_jac,
      pose_jac_num_alloc, sensor_from_rig_njtr, sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices, sensor_from_rig_jac,
      sensor_from_rig_jac_num_alloc, focal_and_extra_njtr,
      focal_and_extra_njtr_num_alloc, focal_and_extra_njtr_indices,
      focal_and_extra_jac, focal_and_extra_jac_num_alloc, point_njtr,
      point_njtr_num_alloc, point_njtr_indices, point_jac, point_jac_num_alloc,
      out_pose_njtr, out_pose_njtr_num_alloc, out_sensor_from_rig_njtr,
      out_sensor_from_rig_njtr_num_alloc, out_focal_and_extra_njtr,
      out_focal_and_extra_njtr_num_alloc, out_point_njtr,
      out_point_njtr_num_alloc, problem_size);
}

} // namespace caspar