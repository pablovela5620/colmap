#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
        SharedIndex *focal_and_extra_indices, float *pixel,
        unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
        float *principal_point, unsigned int principal_point_num_alloc,
        float *point, unsigned int point_num_alloc, float *out_res,
        unsigned int out_res_num_alloc, float *const out_rTr,
        float *const out_focal_and_extra_njtr,
        unsigned int out_focal_and_extra_njtr_num_alloc,
        float *const out_focal_and_extra_precond_diag,
        unsigned int out_focal_and_extra_precond_diag_num_alloc,
        float *const out_focal_and_extra_precond_tril,
        unsigned int out_focal_and_extra_precond_tril_num_alloc,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

  __shared__ SharedIndex focal_and_extra_indices_loc[1024];
  focal_and_extra_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? focal_and_extra_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ float out_rTr_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(principal_point,
                                         0 * principal_point_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r2 = fmaf(r2, r4, r0);
    r0 = 9.99999999999999955e-07;
    ReadIdx3<1024, float, float, float4>(sensor_from_rig,
                                         4 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r5, r6, r7);
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r8, r9, r10);
    r11 = 1.00000000000000000e+00;
    r12 = -2.00000000000000000e+00;
    ReadIdx4<1024, float, float, float4>(sensor_from_rig,
                                         0 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r13, r14, r15, r16);
    ReadIdx4<1024, float, float, float4>(pose, 0 * pose_num_alloc,
                                         global_thread_idx, r17, r18, r19, r20);
    r21 = fmaf(r13, r18, r16 * r19);
    r22 = r14 * r17;
    r21 = fmaf(r4, r22, r21);
    r21 = fmaf(r15, r20, r21);
    r22 = r21 * r21;
    r22 = r12 * r22;
    r23 = r11 + r22;
    r24 = r13 * r19;
    r24 = fmaf(r4, r24, r16 * r18);
    r24 = fmaf(r14, r20, r24);
    r24 = fmaf(r15, r17, r24);
    r25 = r12 * r24;
    r25 = r25 * r24;
    r23 = r23 + r25;
    r23 = fmaf(r8, r23, r5);
    r5 = fmaf(r13, r20, r16 * r17);
    r26 = r15 * r18;
    r5 = fmaf(r4, r26, r5);
    r5 = fmaf(r14, r19, r5);
    r26 = 2.00000000000000000e+00;
    r27 = r26 * r24;
    r28 = r5 * r27;
    r29 = fmaf(r14, r18, r13 * r17);
    r29 = fmaf(r15, r19, r29);
    r29 = fmaf(r4, r29, r16 * r20);
    r20 = r12 * r29;
    r30 = fmaf(r21, r20, r28);
    r31 = r21 * r26;
    r31 = r31 * r5;
    r32 = fmaf(r29, r27, r31);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r33, r34, r35);
    r36 = r13 * r15;
    r36 = r36 * r26;
    r37 = r14 * r16;
    r38 = fmaf(r26, r37, r36);
    r39 = r15 * r16;
    r40 = r13 * r14;
    r40 = r40 * r26;
    r39 = fmaf(r12, r39, r40);
    r41 = r15 * r15;
    r41 = r12 * r41;
    r42 = r14 * r14;
    r42 = fmaf(r12, r42, r11);
    r43 = r41 + r42;
    r23 = fmaf(r9, r30, r23);
    r23 = fmaf(r10, r32, r23);
    r23 = fmaf(r35, r38, r23);
    r23 = fmaf(r34, r39, r23);
    r23 = fmaf(r33, r43, r23);
    r43 = r23 * r23;
    r39 = fmaf(r23, r23, r0);
    r38 = r21 * r26;
    r38 = fmaf(r29, r38, r28);
    r38 = fmaf(r8, r38, r6);
    r6 = r15 * r16;
    r6 = fmaf(r26, r6, r40);
    r41 = r11 + r41;
    r40 = r13 * r13;
    r40 = r12 * r40;
    r41 = r41 + r40;
    r28 = r14 * r15;
    r28 = r28 * r26;
    r32 = r13 * r16;
    r32 = fmaf(r12, r32, r28);
    r27 = r21 * r27;
    r30 = fmaf(r5, r20, r27);
    r22 = r11 + r22;
    r44 = r5 * r5;
    r44 = r12 * r44;
    r22 = r22 + r44;
    r38 = fmaf(r33, r6, r38);
    r38 = fmaf(r34, r41, r38);
    r38 = fmaf(r35, r32, r38);
    r38 = fmaf(r10, r30, r38);
    r38 = fmaf(r9, r22, r38);
    r20 = fmaf(r24, r20, r31);
    r20 = fmaf(r8, r20, r7);
    r37 = fmaf(r12, r37, r36);
    r42 = r40 + r42;
    r40 = r13 * r16;
    r40 = fmaf(r26, r40, r28);
    r28 = r26 * r5;
    r28 = fmaf(r29, r28, r27);
    r25 = r11 + r25;
    r25 = r25 + r44;
    r20 = fmaf(r33, r37, r20);
    r20 = fmaf(r35, r42, r20);
    r20 = fmaf(r34, r40, r20);
    r20 = fmaf(r9, r28, r20);
    r20 = fmaf(r10, r25, r20);
    r39 = fmaf(r38, r38, r39);
    r39 = fmaf(r20, r20, r39);
    r25 = 1.0 / r39;
    r43 = fmaf(r25, r43, r0);
    r10 = r38 * r38;
    r43 = fmaf(r25, r10, r43);
    r10 = sqrtf(r43);
    r39 = rsqrtf(r39);
    r20 = r20 * r39;
    r0 = copysignf(r0, r20);
    r20 = r0 + r20;
    r20 = atan2f(r10, r20);
    r10 = r20 * r20;
  };
  LoadShared<4, float, float>(focal_and_extra, 0 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r0, r28,
                       r9, r40);
  };
  __syncthreads();
  LoadShared<2, float, float>(focal_and_extra, 4 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r34,
                       r42);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r42 = fmaf(r42, r10, r34);
    r42 = fmaf(r42, r10, r40);
    r42 = fmaf(r42, r10, r9);
    r42 = fmaf(r42, r10, r11);
    r11 = r20 * r42;
    r9 = r0 * r23;
    r40 = rsqrtf(r43);
    r40 = r39 * r40;
    r11 = r11 * r9;
    r2 = fmaf(r40, r11, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r20 * r42;
    r11 = r28 * r38;
    r1 = r1 * r11;
    r3 = fmaf(r40, r1, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r1 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r1 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r1 = r23 * r20;
    r40 = r4 * r40;
    r1 = r1 * r42;
    r1 = r1 * r2;
    r1 = r1 * r40;
    r4 = r38 * r20;
    r3 = r3 * r40;
    r4 = r4 * r42;
    r4 = r4 * r3;
    r39 = r20 * r10;
    r3 = r11 * r3;
    r2 = r2 * r9;
    r2 = r2 * r40;
    r40 = fmaf(r39, r2, r39 * r3);
    r34 = r10 * r10;
    r35 = r20 * r34;
    r37 = fmaf(r35, r2, r35 * r3);
    WriteSum4<float, float>((float *)inout_shared, r1, r4, r40, r37);
  };
  FlushSumShared<4, float>(out_focal_and_extra_njtr,
                           0 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r39 = r39 * r39;
    r37 = r20 * r39;
    r40 = fmaf(r37, r2, r37 * r3);
    r4 = r34 * r34;
    r1 = r20 * r4;
    r2 = fmaf(r1, r2, r1 * r3);
    WriteSum2<float, float>((float *)inout_shared, r40, r2);
  };
  FlushSumShared<2, float>(out_focal_and_extra_njtr,
                           4 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r2 = r23 * r23;
    r43 = 1.0 / r43;
    r43 = r25 * r43;
    r10 = r10 * r43;
    r25 = r42 * r42;
    r10 = r10 * r25;
    r2 = r2 * r10;
    r25 = r38 * r38;
    r25 = r25 * r10;
    r10 = r38 * r43;
    r10 = r10 * r11;
    r28 = r28 * r10;
    r43 = r23 * r43;
    r43 = r43 * r9;
    r0 = r0 * r43;
    r9 = fmaf(r39, r0, r39 * r28);
    r35 = r35 * r35;
    r11 = fmaf(r35, r0, r35 * r28);
    WriteSum4<float, float>((float *)inout_shared, r2, r25, r9, r11);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_diag,
                           0 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r37 = r37 * r37;
    r37 = fmaf(r37, r0, r37 * r28);
    r1 = r1 * r1;
    r1 = fmaf(r0, r1, r28 * r1);
    WriteSum2<float, float>((float *)inout_shared, r37, r1);
  };
  FlushSumShared<2, float>(out_focal_and_extra_precond_diag,
                           4 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r1 = 0.00000000000000000e+00;
    r9 = r42 * r34;
    r9 = r9 * r43;
    r25 = r42 * r39;
    r25 = r25 * r43;
    r2 = r42 * r4;
    r2 = r2 * r43;
    WriteSum4<float, float>((float *)inout_shared, r1, r9, r25, r2);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           0 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r2 = r42 * r35;
    r2 = r2 * r43;
    r34 = r42 * r34;
    r34 = r34 * r10;
    r43 = r42 * r39;
    r43 = r43 * r10;
    r25 = r42 * r4;
    r25 = r25 * r10;
    WriteSum4<float, float>((float *)inout_shared, r2, r34, r43, r25);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           4 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r35 = r42 * r35;
    r35 = r35 * r10;
    r10 = fmaf(r4, r0, r4 * r28);
    r39 = r39 * r39;
    r39 = fmaf(r39, r0, r39 * r28);
    WriteSum4<float, float>((float *)inout_shared, r35, r10, r11, r39);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           8 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r4 = r4 * r4;
    r4 = fmaf(r0, r4, r28 * r4);
    WriteSum3<float, float>((float *)inout_shared, r39, r37, r4);
  };
  FlushSumShared<3, float>(out_focal_and_extra_precond_tril,
                           12 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
    SharedIndex *focal_and_extra_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
    float *principal_point, unsigned int principal_point_num_alloc,
    float *point, unsigned int point_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr,
    float *const out_focal_and_extra_njtr,
    unsigned int out_focal_and_extra_njtr_num_alloc,
    float *const out_focal_and_extra_precond_diag,
    unsigned int out_focal_and_extra_precond_diag_num_alloc,
    float *const out_focal_and_extra_precond_tril,
    unsigned int out_focal_and_extra_precond_tril_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointResJacFirstKernel<<<
      n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, focal_and_extra,
      focal_and_extra_num_alloc, focal_and_extra_indices, pixel,
      pixel_num_alloc, pose, pose_num_alloc, principal_point,
      principal_point_num_alloc, point, point_num_alloc, out_res,
      out_res_num_alloc, out_rTr, out_focal_and_extra_njtr,
      out_focal_and_extra_njtr_num_alloc, out_focal_and_extra_precond_diag,
      out_focal_and_extra_precond_diag_num_alloc,
      out_focal_and_extra_precond_tril,
      out_focal_and_extra_precond_tril_num_alloc, problem_size);
}

} // namespace caspar