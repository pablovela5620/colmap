#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_pinhole_rig_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) PinholeRigJtjnjtrDirectKernel(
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
    ReadIdx2<1024, float, float, float2>(sensor_from_rig_jac,
                                         8 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r6, r7);
  };
  LoadShared<4, float, float>(
      sensor_from_rig_njtr, 0 * sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_njtr_indices_loc[threadIdx.x].target, r8,
                       r9, r10, r11);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         0 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r12, r13, r14, r15);
    r16 = fmaf(r8, r12, r5 * r6);
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         4 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r17, r18, r19, r20);
    r16 = fmaf(r10, r17, r16);
    r16 = fmaf(r9, r14, r16);
    r16 = fmaf(r11, r19, r16);
  };
  LoadShared<3, float, float>(point_njtr, 0 * point_njtr_num_alloc,
                              point_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_njtr_indices_loc[threadIdx.x].target, r11, r21,
                       r22);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(point_jac, 4 * point_jac_num_alloc,
                                         global_thread_idx, r23, r24);
    ReadIdx4<1024, float, float, float4>(point_jac, 0 * point_jac_num_alloc,
                                         global_thread_idx, r25, r26, r27, r28);
    r29 = fmaf(r21, r27, r22 * r23);
    r29 = fmaf(r11, r25, r29);
  };
  LoadShared<4, float, float>(calib_njtr, 0 * calib_njtr_num_alloc,
                              calib_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       calib_njtr_indices_loc[threadIdx.x].target, r30, r31,
                       r32, r33);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(calib_jac, 0 * calib_jac_num_alloc,
                                         global_thread_idx, r34, r35);
    r30 = fmaf(r30, r34, r32);
    r32 = r29 + r30;
    r36 = r16 + r32;
    r9 = fmaf(r9, r15, r5 * r7);
    r9 = fmaf(r10, r18, r9);
    r9 = fmaf(r8, r13, r9);
    r9 = fmaf(r4, r20, r9);
    r21 = fmaf(r21, r28, r22 * r24);
    r21 = fmaf(r11, r26, r21);
    r31 = fmaf(r31, r35, r33);
    r33 = r21 + r31;
    r11 = r9 + r33;
    r22 = fmaf(r1, r11, r0 * r36);
    r4 = fmaf(r3, r11, r2 * r36);
    ReadIdx4<1024, float, float, float4>(pose_jac, 4 * pose_jac_num_alloc,
                                         global_thread_idx, r8, r10, r5, r37);
    r38 = fmaf(r10, r11, r8 * r36);
    r39 = fmaf(r37, r11, r5 * r36);
    WriteSum4<float, float>((float *)inout_shared, r22, r4, r38, r39);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(pose_jac, 8 * pose_jac_num_alloc,
                                         global_thread_idx, r39, r38, r4, r22);
    r40 = fmaf(r38, r11, r39 * r36);
    r11 = fmaf(r22, r11, r4 * r36);
    WriteSum2<float, float>((float *)inout_shared, r40, r11);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_njtr_indices_loc, (float *)inout_shared);
  LoadShared<2, float, float>(pose_njtr, 4 * pose_njtr_num_alloc,
                              pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       pose_njtr_indices_loc[threadIdx.x].target, r11, r40);
  };
  __syncthreads();
  LoadShared<4, float, float>(pose_njtr, 0 * pose_njtr_num_alloc,
                              pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_njtr_indices_loc[threadIdx.x].target, r36, r41, r42,
                       r43);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r37 = fmaf(r43, r37, r40 * r22);
    r37 = fmaf(r42, r10, r37);
    r37 = fmaf(r36, r1, r37);
    r37 = fmaf(r41, r3, r37);
    r37 = fmaf(r11, r38, r37);
    r33 = r37 + r33;
    r39 = fmaf(r11, r39, r40 * r4);
    r39 = fmaf(r42, r8, r39);
    r39 = fmaf(r43, r5, r39);
    r39 = fmaf(r36, r0, r39);
    r39 = fmaf(r41, r2, r39);
    r32 = r39 + r32;
    r12 = fmaf(r12, r32, r13 * r33);
    r14 = fmaf(r14, r32, r15 * r33);
    r17 = fmaf(r17, r32, r18 * r33);
    r19 = r19 * r32;
    WriteSum4<float, float>((float *)inout_shared, r12, r14, r17, r19);
  };
  FlushSumShared<4, float>(
      out_sensor_from_rig_njtr, 0 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r20 = r20 * r33;
    r33 = fmaf(r7, r33, r6 * r32);
    WriteSum2<float, float>((float *)inout_shared, r20, r33);
  };
  FlushSumShared<2, float>(
      out_sensor_from_rig_njtr, 4 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r16 = r39 + r16;
    r29 = r29 + r16;
    r34 = r34 * r29;
    r9 = r37 + r9;
    r21 = r21 + r9;
    r35 = r35 * r21;
    WriteSum4<float, float>((float *)inout_shared, r34, r35, r29, r21);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r16 = r30 + r16;
    r9 = r31 + r9;
    r26 = fmaf(r26, r9, r25 * r16);
    r28 = fmaf(r28, r9, r27 * r16);
    r9 = fmaf(r24, r9, r23 * r16);
    WriteSum3<float, float>((float *)inout_shared, r26, r28, r9);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_njtr_indices_loc, (float *)inout_shared);
}

void PinholeRigJtjnjtrDirect(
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
  PinholeRigJtjnjtrDirectKernel<<<n_blocks, 1024>>>(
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