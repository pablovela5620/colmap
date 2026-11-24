#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_split_fixed_principal_point_score.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeRigSplitFixedPrincipalPointScoreKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc,
        SharedIndex *focal_and_extra_indices, float *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *principal_point,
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
  __shared__ SharedIndex focal_and_extra_indices_loc[1024];
  focal_and_extra_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? focal_and_extra_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});
  __shared__ SharedIndex point_indices_loc[1024];
  point_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? point_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(principal_point,
                                         0 * principal_point_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r3 = fmaf(r3, r4, r1);
  };
  LoadShared<4, float, float>(focal_and_extra, 0 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r1, r5,
                       r6, r7);
  };
  __syncthreads();
  LoadShared<3, float, float>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r8, r9,
                       r10);
  };
  __syncthreads();
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r11, r12, r13);
  };
  __syncthreads();
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r14, r15, r16,
                       r17);
  };
  __syncthreads();
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r18,
                       r19, r20, r21);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r22 = fmaf(r17, r18, r14 * r21);
    r23 = r15 * r20;
    r22 = fmaf(r4, r23, r22);
    r22 = fmaf(r16, r19, r22);
    r23 = 2.00000000000000000e+00;
    r24 = r16 * r18;
    r24 = fmaf(r4, r24, r15 * r21);
    r24 = fmaf(r17, r19, r24);
    r24 = fmaf(r14, r20, r24);
    r25 = r23 * r24;
    r26 = r22 * r25;
    r27 = fmaf(r15, r18, r16 * r21);
    r28 = r14 * r19;
    r27 = fmaf(r4, r28, r27);
    r27 = fmaf(r17, r20, r27);
    r28 = fmaf(r15, r19, r14 * r18);
    r28 = fmaf(r16, r20, r28);
    r28 = fmaf(r4, r28, r17 * r21);
    r17 = r27 * r28;
    r29 = fmaf(r23, r17, r26);
    r29 = fmaf(r11, r29, r9);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r9, r30, r31);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r32 = r18 * r19;
    r32 = r32 * r23;
    r33 = r20 * r21;
    r33 = fmaf(r23, r33, r32);
    r34 = -2.00000000000000000e+00;
    r35 = r18 * r18;
    r35 = r34 * r35;
    r36 = 1.00000000000000000e+00;
    r37 = r20 * r20;
    r37 = fmaf(r34, r37, r36);
    r38 = r35 + r37;
    r39 = r19 * r20;
    r39 = r39 * r23;
    r40 = r21 * r34;
    r41 = fmaf(r18, r40, r39);
    r42 = r34 * r22;
    r43 = r27 * r25;
    r42 = fmaf(r28, r42, r43);
    r44 = r34 * r27;
    r44 = r44 * r27;
    r45 = r36 + r44;
    r46 = r22 * r22;
    r46 = r34 * r46;
    r45 = r45 + r46;
    r29 = fmaf(r9, r33, r29);
    r29 = fmaf(r30, r38, r29);
    r29 = fmaf(r31, r41, r29);
    r29 = fmaf(r13, r42, r29);
    r29 = fmaf(r12, r45, r29);
    r45 = r5 * r29;
    r42 = 9.99999999999999955e-07;
    r44 = r36 + r44;
    r41 = r34 * r24;
    r41 = r41 * r24;
    r44 = r44 + r41;
    r44 = fmaf(r11, r44, r8);
    r17 = fmaf(r34, r17, r26);
    r27 = r27 * r23;
    r27 = r27 * r22;
    r25 = fmaf(r28, r25, r27);
    r26 = r18 * r20;
    r26 = r26 * r23;
    r8 = r19 * r21;
    r8 = fmaf(r23, r8, r26);
    r32 = fmaf(r20, r40, r32);
    r38 = r19 * r19;
    r38 = r34 * r38;
    r37 = r38 + r37;
    r44 = fmaf(r12, r17, r44);
    r44 = fmaf(r13, r25, r44);
    r44 = fmaf(r31, r8, r44);
    r44 = fmaf(r30, r32, r44);
    r44 = fmaf(r9, r37, r44);
    r37 = r44 * r44;
    r32 = r42 + r37;
    r8 = r29 * r29;
    r25 = r34 * r24;
    r25 = fmaf(r28, r25, r27);
    r25 = fmaf(r11, r25, r10);
    r40 = fmaf(r19, r40, r26);
    r35 = r36 + r35;
    r35 = r35 + r38;
    r38 = r18 * r21;
    r38 = fmaf(r23, r38, r39);
    r39 = r23 * r22;
    r39 = fmaf(r28, r39, r43);
    r46 = r36 + r46;
    r46 = r46 + r41;
    r25 = fmaf(r9, r40, r25);
    r25 = fmaf(r31, r35, r25);
    r25 = fmaf(r30, r38, r25);
    r25 = fmaf(r12, r39, r25);
    r25 = fmaf(r13, r46, r25);
    r32 = r32 + r8;
    r32 = fmaf(r25, r25, r32);
    r46 = 1.0 / r32;
    r37 = fmaf(r46, r37, r42);
    r37 = fmaf(r46, r8, r37);
    r8 = sqrtf(r37);
    r32 = rsqrtf(r32);
    r25 = r25 * r32;
    r42 = copysignf(r42, r25);
    r25 = r42 + r25;
    r25 = atan2f(r8, r25);
    r8 = r25 * r25;
  };
  LoadShared<2, float, float>(focal_and_extra, 4 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r42,
                       r46);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r46 = fmaf(r46, r8, r42);
    r46 = fmaf(r46, r8, r7);
    r46 = fmaf(r46, r8, r6);
    r8 = fmaf(r46, r8, r36);
    r8 = r25 * r8;
    r37 = rsqrtf(r37);
    r8 = r8 * r32;
    r8 = r8 * r37;
    r3 = fmaf(r8, r45, r3);
    r4 = fmaf(r2, r4, r0);
    r2 = r1 * r44;
    r4 = fmaf(r8, r2, r4);
    r4 = fmaf(r4, r4, r3 * r3);
  };
  {
    auto group = cg::tiled_partition<32>(cg::this_thread_block());
    __syncthreads();
    float tot = cg::reduce(
        group, global_thread_idx < problem_size ? r4 : static_cast<float>(0),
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

void OpencvFisheyeRigSplitFixedPrincipalPointScore(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc,
    SharedIndex *focal_and_extra_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *principal_point,
    unsigned int principal_point_num_alloc, float *const out_rTr,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeRigSplitFixedPrincipalPointScoreKernel<<<n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, sensor_from_rig_indices, focal_and_extra,
      focal_and_extra_num_alloc, focal_and_extra_indices, point,
      point_num_alloc, point_indices, pixel, pixel_num_alloc, principal_point,
      principal_point_num_alloc, out_rTr, problem_size);
}

} // namespace caspar