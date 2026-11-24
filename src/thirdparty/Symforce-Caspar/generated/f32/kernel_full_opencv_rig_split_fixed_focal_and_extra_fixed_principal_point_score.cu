#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_score.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointScoreKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc, float *principal_point,
        unsigned int principal_point_num_alloc, float *const out_rTr,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

  __shared__ SharedIndex pose_indices_loc[1024];
  pose_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? pose_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});
  __shared__ SharedIndex sensor_from_rig_indices_loc[1024];
  sensor_from_rig_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? sensor_from_rig_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});
  __shared__ SharedIndex point_indices_loc[1024];
  point_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? point_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ float out_rTr_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(principal_point,
                                         0 * principal_point_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx4<1024, float, float, float4>(focal_and_extra,
                                         0 * focal_and_extra_num_alloc,
                                         global_thread_idx, r2, r3, r4, r5);
    ReadIdx4<1024, float, float, float4>(focal_and_extra,
                                         4 * focal_and_extra_num_alloc,
                                         global_thread_idx, r6, r7, r8, r9);
    r10 = 9.99999999999999955e-07;
  };
  LoadShared<3, float, float>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r11,
                       r12, r13);
  };
  __syncthreads();
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r14, r15, r16);
  };
  __syncthreads();
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r17, r18, r19,
                       r20);
  };
  __syncthreads();
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r21,
                       r22, r23, r24);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r25 = fmaf(r18, r21, r19 * r24);
    r26 = r17 * r22;
    r27 = -1.00000000000000000e+00;
    r25 = fmaf(r27, r26, r25);
    r25 = fmaf(r20, r23, r25);
    r26 = 2.00000000000000000e+00;
    r28 = fmaf(r20, r21, r17 * r24);
    r29 = r18 * r23;
    r28 = fmaf(r27, r29, r28);
    r28 = fmaf(r19, r22, r28);
    r29 = r26 * r28;
    r30 = r25 * r29;
    r31 = r19 * r21;
    r31 = fmaf(r27, r31, r18 * r24);
    r31 = fmaf(r20, r22, r31);
    r31 = fmaf(r17, r23, r31);
    r32 = -2.00000000000000000e+00;
    r33 = fmaf(r18, r22, r17 * r21);
    r33 = fmaf(r19, r23, r33);
    r33 = fmaf(r27, r33, r20 * r24);
    r20 = r32 * r33;
    r34 = fmaf(r31, r20, r30);
    r34 = fmaf(r14, r34, r13);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r13, r35, r36);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r37 = r21 * r23;
    r37 = r37 * r26;
    r38 = r22 * r24;
    r39 = fmaf(r32, r38, r37);
    r40 = r21 * r21;
    r40 = r32 * r40;
    r41 = 1.00000000000000000e+00;
    r42 = r22 * r22;
    r42 = fmaf(r32, r42, r41);
    r43 = r40 + r42;
    r44 = r22 * r23;
    r44 = r44 * r26;
    r45 = r21 * r24;
    r45 = fmaf(r26, r45, r44);
    r46 = r26 * r25;
    r46 = r46 * r31;
    r47 = fmaf(r33, r29, r46);
    r48 = r31 * r31;
    r48 = r32 * r48;
    r49 = r41 + r48;
    r50 = r28 * r28;
    r50 = r50 * r32;
    r49 = r49 + r50;
    r34 = fmaf(r13, r39, r34);
    r34 = fmaf(r36, r43, r34);
    r34 = fmaf(r35, r45, r34);
    r34 = fmaf(r15, r47, r34);
    r34 = fmaf(r16, r49, r34);
    r49 = copysign(1.0, r34);
    r49 = fmaf(r10, r49, r34);
    r10 = r49 * r49;
    r10 = 1.0 / r10;
    r48 = r41 + r48;
    r34 = r25 * r25;
    r34 = r32 * r34;
    r48 = r48 + r34;
    r48 = fmaf(r14, r48, r11);
    r29 = r31 * r29;
    r11 = fmaf(r25, r20, r29);
    r47 = r26 * r31;
    r47 = fmaf(r33, r47, r30);
    r38 = fmaf(r26, r38, r37);
    r37 = r23 * r24;
    r30 = r21 * r22;
    r30 = r30 * r26;
    r37 = fmaf(r32, r37, r30);
    r45 = r23 * r23;
    r45 = r32 * r45;
    r42 = r45 + r42;
    r48 = fmaf(r15, r11, r48);
    r48 = fmaf(r16, r47, r48);
    r48 = fmaf(r36, r38, r48);
    r48 = fmaf(r35, r37, r48);
    r48 = fmaf(r13, r42, r48);
    r42 = r48 * r48;
    r42 = r10 * r42;
    r37 = 3.00000000000000000e+00;
    r38 = r26 * r25;
    r38 = fmaf(r33, r38, r29);
    r38 = fmaf(r14, r38, r12);
    r14 = r23 * r24;
    r14 = fmaf(r26, r14, r30);
    r45 = r41 + r45;
    r45 = r45 + r40;
    r40 = r21 * r24;
    r40 = fmaf(r32, r40, r44);
    r20 = fmaf(r28, r20, r46);
    r34 = r41 + r34;
    r34 = r34 + r50;
    r38 = fmaf(r13, r14, r38);
    r38 = fmaf(r35, r45, r38);
    r38 = fmaf(r36, r40, r38);
    r38 = fmaf(r16, r20, r38);
    r38 = fmaf(r15, r34, r38);
    r34 = r38 * r38;
    r34 = r10 * r34;
    r15 = fmaf(r37, r34, r42);
    r20 = r7 * r26;
    r10 = r48 * r10;
    r20 = r20 * r38;
    r20 = fmaf(r10, r20, r6 * r15);
    r15 = r42 + r34;
    r4 = fmaf(r4, r15, r41);
    r16 = r15 * r15;
    r40 = r15 * r16;
    r4 = fmaf(r5, r16, r4);
    r4 = fmaf(r8, r40, r4);
    r49 = 1.0 / r49;
    r49 = r4 * r49;
    r15 = fmaf(r9, r15, r41);
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         8 * focal_and_extra_num_alloc,
                                         global_thread_idx, r9, r41);
    r15 = fmaf(r9, r16, r15);
    r15 = fmaf(r41, r40, r15);
    r15 = 1.0 / r15;
    r49 = r49 * r15;
    r20 = fmaf(r38, r49, r20);
    r20 = fmaf(r3, r20, r1);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r3, r1);
    r20 = fmaf(r1, r27, r20);
    r42 = fmaf(r37, r42, r34);
    r49 = fmaf(r48, r49, r7 * r42);
    r48 = r6 * r26;
    r48 = r48 * r38;
    r49 = fmaf(r10, r48, r49);
    r49 = fmaf(r2, r49, r0);
    r49 = fmaf(r3, r27, r49);
    r49 = fmaf(r49, r49, r20 * r20);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r49 : static_cast<float>(0)));
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointScore(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc, float *principal_point,
    unsigned int principal_point_num_alloc, float *const out_rTr,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointScoreKernel<<<n_blocks,
                                                                       1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, sensor_from_rig_indices, point,
      point_num_alloc, point_indices, pixel, pixel_num_alloc, focal_and_extra,
      focal_and_extra_num_alloc, principal_point, principal_point_num_alloc,
      out_rTr, problem_size);
}

} // namespace caspar