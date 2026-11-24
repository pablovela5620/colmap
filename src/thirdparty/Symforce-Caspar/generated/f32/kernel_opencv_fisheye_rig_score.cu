#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_score.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) OpencvFisheyeRigScoreKernel(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *calib,
    unsigned int calib_num_alloc, SharedIndex *calib_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *const out_rTr, size_t problem_size) {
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
  __shared__ SharedIndex calib_indices_loc[1024];
  calib_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? calib_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});
  __shared__ SharedIndex point_indices_loc[1024];
  point_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? point_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51;
  LoadShared<4, float, float>(calib, 4 * calib_num_alloc, calib_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       calib_indices_loc[threadIdx.x].target, r0, r1, r2, r3);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r4, r5);
    r6 = -1.00000000000000000e+00;
    r4 = fmaf(r4, r6, r2);
  };
  LoadShared<4, float, float>(calib, 0 * calib_num_alloc, calib_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       calib_indices_loc[threadIdx.x].target, r2, r7, r8, r9);
  };
  __syncthreads();
  LoadShared<3, float, float>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r10,
                       r11, r12);
  };
  __syncthreads();
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r13, r14, r15);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r16 = -2.00000000000000000e+00;
  };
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
    r25 = r19 * r21;
    r25 = fmaf(r6, r25, r18 * r24);
    r25 = fmaf(r20, r22, r25);
    r25 = fmaf(r17, r23, r25);
    r26 = r16 * r25;
    r26 = r26 * r25;
    r27 = 1.00000000000000000e+00;
    r28 = fmaf(r18, r21, r19 * r24);
    r29 = r17 * r22;
    r28 = fmaf(r6, r29, r28);
    r28 = fmaf(r20, r23, r28);
    r29 = r28 * r28;
    r29 = fmaf(r16, r29, r27);
    r30 = r26 + r29;
    r30 = fmaf(r13, r30, r10);
    r10 = fmaf(r20, r21, r17 * r24);
    r31 = r18 * r23;
    r10 = fmaf(r6, r31, r10);
    r10 = fmaf(r19, r22, r10);
    r31 = 2.00000000000000000e+00;
    r32 = r31 * r25;
    r33 = r10 * r32;
    r34 = fmaf(r18, r22, r17 * r21);
    r34 = fmaf(r19, r23, r34);
    r34 = fmaf(r6, r34, r20 * r24);
    r20 = r16 * r34;
    r35 = fmaf(r28, r20, r33);
    r36 = r28 * r31;
    r36 = r36 * r10;
    r37 = fmaf(r34, r32, r36);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r38, r39, r40);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r41 = r21 * r23;
    r41 = r41 * r31;
    r42 = r22 * r24;
    r43 = fmaf(r31, r42, r41);
    r44 = r23 * r24;
    r45 = r21 * r22;
    r45 = r45 * r31;
    r44 = fmaf(r16, r44, r45);
    r46 = r23 * r23;
    r46 = r16 * r46;
    r47 = r27 + r46;
    r48 = r22 * r22;
    r48 = r48 * r16;
    r47 = r47 + r48;
    r30 = fmaf(r14, r35, r30);
    r30 = fmaf(r15, r37, r30);
    r30 = fmaf(r40, r43, r30);
    r30 = fmaf(r39, r44, r30);
    r30 = fmaf(r38, r47, r30);
    r47 = r2 * r30;
    r44 = 9.99999999999999955e-07;
    r43 = r30 * r30;
    r37 = r44 + r43;
    r35 = r28 * r31;
    r35 = fmaf(r34, r35, r33);
    r35 = fmaf(r13, r35, r11);
    r11 = r23 * r24;
    r11 = fmaf(r31, r11, r45);
    r46 = r27 + r46;
    r45 = r21 * r21;
    r45 = r16 * r45;
    r46 = r46 + r45;
    r33 = r22 * r23;
    r33 = r33 * r31;
    r49 = r21 * r24;
    r49 = fmaf(r16, r49, r33);
    r32 = r28 * r32;
    r50 = fmaf(r10, r20, r32);
    r51 = r10 * r10;
    r51 = r16 * r51;
    r29 = r51 + r29;
    r35 = fmaf(r38, r11, r35);
    r35 = fmaf(r39, r46, r35);
    r35 = fmaf(r40, r49, r35);
    r35 = fmaf(r15, r50, r35);
    r35 = fmaf(r14, r29, r35);
    r29 = r35 * r35;
    r20 = fmaf(r25, r20, r36);
    r20 = fmaf(r13, r20, r12);
    r42 = fmaf(r16, r42, r41);
    r48 = r27 + r48;
    r48 = r48 + r45;
    r45 = r21 * r24;
    r45 = fmaf(r31, r45, r33);
    r33 = r31 * r10;
    r33 = fmaf(r34, r33, r32);
    r26 = r27 + r26;
    r26 = r26 + r51;
    r20 = fmaf(r38, r42, r20);
    r20 = fmaf(r40, r48, r20);
    r20 = fmaf(r39, r45, r20);
    r20 = fmaf(r14, r33, r20);
    r20 = fmaf(r15, r26, r20);
    r37 = r37 + r29;
    r37 = fmaf(r20, r20, r37);
    r26 = 1.0 / r37;
    r43 = fmaf(r26, r43, r44);
    r43 = fmaf(r26, r29, r43);
    r29 = sqrtf(r43);
    r37 = rsqrtf(r37);
    r20 = r20 * r37;
    r44 = copysignf(r44, r20);
    r20 = r44 + r20;
    r20 = atan2f(r29, r20);
    r29 = r20 * r20;
    r1 = fmaf(r1, r29, r0);
    r1 = fmaf(r1, r29, r9);
    r1 = fmaf(r1, r29, r8);
    r29 = fmaf(r1, r29, r27);
    r29 = r20 * r29;
    r43 = rsqrtf(r43);
    r29 = r29 * r43;
    r29 = r29 * r37;
    r4 = fmaf(r29, r47, r4);
    r6 = fmaf(r5, r6, r3);
    r5 = r7 * r35;
    r6 = fmaf(r29, r5, r6);
    r6 = fmaf(r6, r6, r4 * r4);
  };
  {
    auto group = cg::tiled_partition<32>(cg::this_thread_block());
    __syncthreads();
    float tot = cg::reduce(
        group, global_thread_idx < problem_size ? r6 : static_cast<float>(0),
        cg::plus<float>());
    if (group.thread_rank() == 0) {
      ((float *)inout_shared)[group.meta_group_rank()] = tot;
    }
    __syncthreads();
    if (group.meta_group_rank() == 0) {
      tot = cg::reduce(group, ((float *)inout_shared)[group.thread_rank()],
                       cg::plus<float>());
      if (group.thread_rank() == 0) {
        atomicAdd(&out_rTr[0], tot);
      }
    }
  }
}

void OpencvFisheyeRigScore(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *calib,
    unsigned int calib_num_alloc, SharedIndex *calib_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *const out_rTr, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeRigScoreKernel<<<n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, sensor_from_rig_indices, calib,
      calib_num_alloc, calib_indices, point, point_num_alloc, point_indices,
      pixel, pixel_num_alloc, out_rTr, problem_size);
}

} // namespace caspar