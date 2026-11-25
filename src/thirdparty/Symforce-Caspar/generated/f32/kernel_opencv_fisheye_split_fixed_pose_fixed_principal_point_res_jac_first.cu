#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_split_fixed_pose_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeSplitFixedPoseFixedPrincipalPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
        SharedIndex *focal_and_extra_indices, float *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
        float *principal_point, unsigned int principal_point_num_alloc,
        float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
        float *out_focal_and_extra_jac,
        unsigned int out_focal_and_extra_jac_num_alloc,
        float *const out_focal_and_extra_njtr,
        unsigned int out_focal_and_extra_njtr_num_alloc,
        float *const out_focal_and_extra_precond_diag,
        unsigned int out_focal_and_extra_precond_diag_num_alloc,
        float *const out_focal_and_extra_precond_tril,
        unsigned int out_focal_and_extra_precond_tril_num_alloc,
        float *out_point_jac, unsigned int out_point_jac_num_alloc,
        float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
        float *const out_point_precond_diag,
        unsigned int out_point_precond_diag_num_alloc,
        float *const out_point_precond_tril,
        unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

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

  __shared__ float out_rTr_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63;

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
  };
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r8, r9, r10);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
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
    r25 = r24 * r24;
    r25 = r12 * r25;
    r23 = r23 + r25;
    r5 = fmaf(r8, r23, r5);
    r26 = 2.00000000000000000e+00;
    r27 = r26 * r24;
    r28 = fmaf(r13, r20, r16 * r17);
    r29 = r15 * r18;
    r28 = fmaf(r4, r29, r28);
    r28 = fmaf(r14, r19, r28);
    r27 = r27 * r28;
    r29 = fmaf(r14, r18, r13 * r17);
    r29 = fmaf(r15, r19, r29);
    r29 = fmaf(r4, r29, r16 * r20);
    r20 = r12 * r29;
    r30 = fmaf(r21, r20, r27);
    r31 = r21 * r26;
    r31 = r31 * r28;
    r32 = r26 * r24;
    r32 = fmaf(r29, r32, r31);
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
    r5 = fmaf(r9, r30, r5);
    r5 = fmaf(r10, r32, r5);
    r5 = fmaf(r35, r38, r5);
    r5 = fmaf(r34, r39, r5);
    r5 = fmaf(r33, r43, r5);
    r43 = r5 * r5;
    r39 = fmaf(r5, r5, r0);
    r38 = r21 * r26;
    r38 = fmaf(r29, r38, r27);
    r6 = fmaf(r8, r38, r6);
    r27 = r15 * r16;
    r27 = fmaf(r26, r27, r40);
    r41 = r11 + r41;
    r40 = r13 * r13;
    r40 = r12 * r40;
    r41 = r41 + r40;
    r44 = r14 * r15;
    r44 = r44 * r26;
    r45 = r13 * r16;
    r45 = fmaf(r12, r45, r44);
    r46 = r21 * r26;
    r46 = r46 * r24;
    r47 = fmaf(r28, r20, r46);
    r22 = r11 + r22;
    r48 = r28 * r28;
    r48 = r12 * r48;
    r22 = r22 + r48;
    r6 = fmaf(r33, r27, r6);
    r6 = fmaf(r34, r41, r6);
    r6 = fmaf(r35, r45, r6);
    r6 = fmaf(r10, r47, r6);
    r6 = fmaf(r9, r22, r6);
    r45 = r6 * r6;
    r20 = fmaf(r24, r20, r31);
    r8 = fmaf(r8, r20, r7);
    r37 = fmaf(r12, r37, r36);
    r42 = r40 + r42;
    r40 = r13 * r16;
    r40 = fmaf(r26, r40, r44);
    r44 = r26 * r28;
    r44 = fmaf(r29, r44, r46);
    r25 = r11 + r25;
    r25 = r25 + r48;
    r8 = fmaf(r33, r37, r8);
    r8 = fmaf(r35, r42, r8);
    r8 = fmaf(r34, r40, r8);
    r8 = fmaf(r9, r44, r8);
    r8 = fmaf(r10, r25, r8);
    r39 = r39 + r45;
    r39 = fmaf(r8, r8, r39);
    r10 = 1.0 / r39;
    r43 = fmaf(r10, r43, r0);
    r9 = r6 * r6;
    r43 = fmaf(r10, r9, r43);
    r9 = sqrtf(r43);
    r40 = rsqrtf(r39);
    r34 = r8 * r40;
    r0 = copysignf(r0, r34);
    r34 = r0 + r34;
    r0 = atan2f(r9, r34);
  };
  LoadShared<4, float, float>(focal_and_extra, 0 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r42,
                       r35, r37, r33);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r48 = r42 * r5;
    r46 = r0 * r48;
    r29 = r0 * r0;
  };
  LoadShared<2, float, float>(focal_and_extra, 4 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r12,
                       r36);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r12 = fmaf(r36, r29, r12);
    r33 = fmaf(r12, r29, r33);
    r37 = fmaf(r33, r29, r37);
    r11 = fmaf(r37, r29, r11);
    r7 = rsqrtf(r43);
    r31 = r40 * r7;
    r41 = r11 * r31;
    r2 = fmaf(r41, r46, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r35 * r6;
    r46 = r0 * r1;
    r3 = fmaf(r41, r46, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r46 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r46 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r46 = r5 * r0;
    r46 = r46 * r41;
    r27 = r6 * r0;
    r27 = r27 * r41;
    r49 = r0 * r29;
    r50 = r49 * r31;
    r50 = r50 * r48;
    r51 = r49 * r31;
    r51 = r51 * r1;
    WriteIdx4<1024, float, float, float4>(
        out_focal_and_extra_jac, 0 * out_focal_and_extra_jac_num_alloc,
        global_thread_idx, r46, r27, r50, r51);
    r51 = r29 * r29;
    r50 = r0 * r51;
    r27 = r50 * r31;
    r27 = r27 * r48;
    r46 = r50 * r31;
    r46 = r46 * r1;
    r52 = r49 * r49;
    r53 = r0 * r52;
    r54 = r31 * r53;
    r54 = r54 * r48;
    r55 = r31 * r53;
    r55 = r55 * r1;
    WriteIdx4<1024, float, float, float4>(
        out_focal_and_extra_jac, 4 * out_focal_and_extra_jac_num_alloc,
        global_thread_idx, r27, r46, r54, r55);
    r55 = r31 * r48;
    r54 = r51 * r51;
    r46 = r0 * r54;
    r55 = r55 * r46;
    r27 = r31 * r1;
    r27 = r27 * r46;
    WriteIdx2<1024, float, float, float2>(out_focal_and_extra_jac,
                                          8 * out_focal_and_extra_jac_num_alloc,
                                          global_thread_idx, r55, r27);
    r27 = r5 * r0;
    r2 = r4 * r2;
    r27 = r27 * r41;
    r27 = r27 * r2;
    r55 = r4 * r6;
    r55 = r55 * r0;
    r55 = r55 * r3;
    r55 = r55 * r41;
    r56 = r4 * r3;
    r56 = r56 * r49;
    r56 = r56 * r31;
    r57 = r31 * r48;
    r57 = r57 * r2;
    r56 = fmaf(r49, r57, r1 * r56);
    r58 = r4 * r3;
    r58 = r58 * r50;
    r58 = r58 * r31;
    r58 = fmaf(r50, r57, r1 * r58);
    WriteSum4<float, float>((float *)inout_shared, r27, r55, r56, r58);
  };
  FlushSumShared<4, float>(out_focal_and_extra_njtr,
                           0 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r58 = r4 * r3;
    r58 = r58 * r31;
    r58 = r58 * r53;
    r58 = fmaf(r53, r57, r1 * r58);
    r56 = r4 * r3;
    r56 = r56 * r31;
    r56 = r56 * r1;
    r57 = fmaf(r46, r57, r46 * r56);
    WriteSum2<float, float>((float *)inout_shared, r58, r57);
  };
  FlushSumShared<2, float>(out_focal_and_extra_njtr,
                           4 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r57 = r5 * r11;
    r58 = 1.0 / r43;
    r46 = r10 * r58;
    r56 = r5 * r46;
    r57 = r57 * r11;
    r57 = r57 * r29;
    r57 = r57 * r56;
    r55 = r6 * r6;
    r55 = r55 * r11;
    r55 = r55 * r11;
    r55 = r55 * r29;
    r55 = r55 * r46;
    r27 = r6 * r1;
    r27 = r27 * r46;
    r46 = r35 * r27;
    r56 = r48 * r56;
    r59 = r42 * r56;
    r60 = fmaf(r52, r59, r52 * r46);
    r50 = r50 * r50;
    r61 = fmaf(r50, r59, r50 * r46);
    WriteSum4<float, float>((float *)inout_shared, r57, r55, r60, r61);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_diag,
                           0 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r45 = r45 * r10;
    r60 = r35 * r35;
    r53 = r53 * r53;
    r45 = r45 * r58;
    r45 = r45 * r60;
    r45 = r45 * r53;
    r60 = fmaf(r53, r59, r45);
    r58 = r0 * r0;
    r58 = r58 * r0;
    r58 = r58 * r0;
    r55 = r0 * r0;
    r55 = r55 * r0;
    r55 = r55 * r0;
    r55 = r55 * r53;
    r55 = fmaf(r59, r55, r45 * r58);
    WriteSum2<float, float>((float *)inout_shared, r60, r55);
  };
  FlushSumShared<2, float>(out_focal_and_extra_precond_diag,
                           4 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r55 = 0.00000000000000000e+00;
    r58 = r11 * r51;
    r58 = r58 * r56;
    r57 = r11 * r52;
    r57 = r57 * r56;
    r62 = r11 * r54;
    r62 = r62 * r56;
    WriteSum4<float, float>((float *)inout_shared, r55, r58, r57, r62);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           0 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r62 = r11 * r50;
    r62 = r62 * r56;
    r51 = r11 * r51;
    r51 = r51 * r27;
    r56 = r11 * r52;
    r56 = r56 * r27;
    r57 = r11 * r54;
    r57 = r57 * r27;
    WriteSum4<float, float>((float *)inout_shared, r62, r51, r56, r57);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           4 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r50 = r11 * r50;
    r50 = r50 * r27;
    r54 = fmaf(r54, r59, r54 * r46);
    r52 = r52 * r52;
    r52 = fmaf(r52, r59, r52 * r46);
    WriteSum4<float, float>((float *)inout_shared, r50, r54, r61, r52);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           8 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r61 = r0 * r0;
    r54 = r0 * r0;
    r54 = r54 * r53;
    r54 = fmaf(r59, r54, r45 * r61);
    WriteSum3<float, float>((float *)inout_shared, r52, r60, r54);
  };
  FlushSumShared<3, float>(out_focal_and_extra_precond_tril,
                           12 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r54 = r26 * r38;
    r54 = r54 * r6;
    r60 = r6 * r6;
    r52 = r26 * r23;
    r61 = r26 * r38;
    r61 = fmaf(r6, r61, r5 * r52);
    r52 = r26 * r20;
    r61 = fmaf(r8, r52, r61);
    r52 = r4 * r61;
    r59 = r39 * r39;
    r45 = 1.0 / r59;
    r52 = r52 * r45;
    r60 = fmaf(r52, r60, r10 * r54);
    r54 = r26 * r23;
    r54 = r54 * r5;
    r60 = fmaf(r10, r54, r60);
    r53 = r5 * r5;
    r60 = fmaf(r52, r53, r60);
    r53 = r60 * r48;
    r54 = -5.00000000000000000e-01;
    r52 = r54 * r0;
    r50 = r43 * r43;
    r50 = r43 * r50;
    r50 = rsqrtf(r50);
    r52 = r52 * r11;
    r52 = r52 * r40;
    r52 = r52 * r50;
    r9 = r4 * r9;
    r50 = r34 * r34;
    r46 = 1.0 / r50;
    r9 = r9 * r46;
    r46 = r8 * r61;
    r59 = r39 * r59;
    r59 = rsqrtf(r59);
    r59 = r54 * r59;
    r46 = fmaf(r20, r40, r59 * r46);
    r54 = 5.00000000000000000e-01;
    r54 = r54 * r7;
    r34 = 1.0 / r34;
    r54 = r54 * r34;
    r46 = fmaf(r60, r54, r46 * r9);
    r34 = r46 * r48;
    r43 = r50 + r43;
    r43 = 1.0 / r43;
    r50 = r43 * r50;
    r34 = r34 * r41;
    r34 = fmaf(r50, r34, r52 * r53);
    r53 = r61 * r48;
    r11 = r0 * r11;
    r11 = r11 * r7;
    r11 = r11 * r59;
    r34 = fmaf(r11, r53, r34);
    r7 = r0 * r37;
    r43 = r26 * r50;
    r7 = r7 * r46;
    r49 = r36 * r49;
    r36 = r43 * r49;
    r39 = r0 * r12;
    r39 = r39 * r46;
    r39 = fmaf(r43, r39, r46 * r36);
    r27 = r0 * r33;
    r27 = r27 * r46;
    r27 = fmaf(r43, r27, r39 * r29);
    r27 = fmaf(r27, r29, r43 * r7);
    r7 = r0 * r27;
    r7 = r7 * r31;
    r34 = fmaf(r48, r7, r34);
    r39 = r42 * r23;
    r39 = r39 * r0;
    r34 = fmaf(r41, r39, r34);
    r39 = r1 * r52;
    r7 = r46 * r1;
    r7 = r7 * r41;
    r7 = fmaf(r50, r7, r60 * r39);
    r53 = r35 * r38;
    r53 = r53 * r0;
    r7 = fmaf(r41, r53, r7);
    r57 = r0 * r27;
    r57 = r57 * r31;
    r7 = fmaf(r1, r57, r7);
    r56 = r61 * r1;
    r7 = fmaf(r11, r56, r7);
    r56 = r26 * r22;
    r57 = r26 * r44;
    r57 = fmaf(r8, r57, r6 * r56);
    r56 = r26 * r30;
    r57 = fmaf(r5, r56, r57);
    r56 = r57 * r48;
    r53 = r26 * r22;
    r53 = r53 * r6;
    r51 = r4 * r6;
    r51 = r51 * r6;
    r51 = r51 * r57;
    r51 = fmaf(r45, r51, r10 * r53);
    r53 = r26 * r30;
    r53 = r53 * r5;
    r51 = fmaf(r10, r53, r51);
    r62 = r4 * r5;
    r62 = r62 * r5;
    r62 = r62 * r57;
    r51 = fmaf(r45, r62, r51);
    r62 = r51 * r48;
    r62 = fmaf(r52, r62, r11 * r56);
    r56 = r8 * r57;
    r56 = fmaf(r59, r56, r44 * r40);
    r56 = fmaf(r51, r54, r56 * r9);
    r53 = r56 * r43;
    r58 = r0 * r53;
    r49 = fmaf(r12, r58, r53 * r49);
    r49 = fmaf(r33, r58, r49 * r29);
    r58 = fmaf(r37, r58, r49 * r29);
    r49 = r0 * r58;
    r49 = r49 * r31;
    r62 = fmaf(r48, r49, r62);
    r53 = r42 * r30;
    r53 = r53 * r0;
    r62 = fmaf(r41, r53, r62);
    r55 = r56 * r48;
    r55 = r55 * r41;
    r62 = fmaf(r50, r55, r62);
    r55 = r0 * r58;
    r55 = r55 * r31;
    r53 = r35 * r22;
    r53 = r53 * r0;
    r53 = fmaf(r41, r53, r1 * r55);
    r55 = r56 * r1;
    r55 = r55 * r41;
    r53 = fmaf(r50, r55, r53);
    r49 = r57 * r1;
    r53 = fmaf(r11, r49, r53);
    r53 = fmaf(r51, r39, r53);
    WriteIdx4<1024, float, float, float4>(out_point_jac,
                                          0 * out_point_jac_num_alloc,
                                          global_thread_idx, r34, r7, r62, r53);
    r49 = r0 * r33;
    r55 = r26 * r32;
    r63 = r26 * r25;
    r63 = fmaf(r8, r63, r5 * r55);
    r55 = r26 * r47;
    r63 = fmaf(r6, r55, r63);
    r55 = r8 * r63;
    r40 = fmaf(r25, r40, r59 * r55);
    r55 = r4 * r6;
    r55 = r55 * r6;
    r55 = r55 * r63;
    r59 = r26 * r32;
    r59 = r59 * r5;
    r59 = fmaf(r10, r59, r45 * r55);
    r55 = r26 * r47;
    r55 = r55 * r6;
    r59 = fmaf(r10, r55, r59);
    r10 = r4 * r5;
    r10 = r10 * r5;
    r10 = r10 * r63;
    r59 = fmaf(r45, r10, r59);
    r54 = fmaf(r59, r54, r40 * r9);
    r49 = r49 * r54;
    r9 = r0 * r12;
    r9 = r9 * r54;
    r36 = fmaf(r54, r36, r43 * r9);
    r36 = fmaf(r36, r29, r43 * r49);
    r49 = r0 * r37;
    r49 = r49 * r54;
    r49 = fmaf(r43, r49, r36 * r29);
    r29 = r0 * r49;
    r29 = r29 * r31;
    r11 = r63 * r11;
    r29 = fmaf(r48, r11, r48 * r29);
    r36 = r59 * r48;
    r29 = fmaf(r52, r36, r29);
    r52 = r42 * r32;
    r52 = r52 * r0;
    r29 = fmaf(r41, r52, r29);
    r54 = r54 * r41;
    r54 = r54 * r50;
    r29 = fmaf(r48, r54, r29);
    r54 = fmaf(r1, r54, r59 * r39);
    r39 = r35 * r47;
    r39 = r39 * r0;
    r54 = fmaf(r41, r39, r54);
    r41 = r0 * r49;
    r41 = r41 * r31;
    r54 = fmaf(r1, r41, r54);
    r54 = fmaf(r1, r11, r54);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r29, r54);
    r41 = r4 * r3;
    r41 = fmaf(r34, r2, r7 * r41);
    r39 = r4 * r3;
    r39 = fmaf(r62, r2, r53 * r39);
    r11 = r4 * r3;
    r2 = fmaf(r29, r2, r54 * r11);
    WriteSum3<float, float>((float *)inout_shared, r41, r39, r2);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r2 = fmaf(r34, r34, r7 * r7);
    r39 = fmaf(r62, r62, r53 * r53);
    r41 = fmaf(r29, r29, r54 * r54);
    WriteSum3<float, float>((float *)inout_shared, r2, r39, r41);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r41 = fmaf(r34, r62, r7 * r53);
    r7 = fmaf(r7, r54, r34 * r29);
    r54 = fmaf(r53, r54, r62 * r29);
    WriteSum3<float, float>((float *)inout_shared, r41, r7, r54);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeSplitFixedPoseFixedPrincipalPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
    SharedIndex *focal_and_extra_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
    float *principal_point, unsigned int principal_point_num_alloc,
    float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
    float *out_focal_and_extra_jac,
    unsigned int out_focal_and_extra_jac_num_alloc,
    float *const out_focal_and_extra_njtr,
    unsigned int out_focal_and_extra_njtr_num_alloc,
    float *const out_focal_and_extra_precond_diag,
    unsigned int out_focal_and_extra_precond_diag_num_alloc,
    float *const out_focal_and_extra_precond_tril,
    unsigned int out_focal_and_extra_precond_tril_num_alloc,
    float *out_point_jac, unsigned int out_point_jac_num_alloc,
    float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
    float *const out_point_precond_diag,
    unsigned int out_point_precond_diag_num_alloc,
    float *const out_point_precond_tril,
    unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeSplitFixedPoseFixedPrincipalPointResJacFirstKernel<<<n_blocks,
                                                                    1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, focal_and_extra,
      focal_and_extra_num_alloc, focal_and_extra_indices, point,
      point_num_alloc, point_indices, pixel, pixel_num_alloc, pose,
      pose_num_alloc, principal_point, principal_point_num_alloc, out_res,
      out_res_num_alloc, out_rTr, out_focal_and_extra_jac,
      out_focal_and_extra_jac_num_alloc, out_focal_and_extra_njtr,
      out_focal_and_extra_njtr_num_alloc, out_focal_and_extra_precond_diag,
      out_focal_and_extra_precond_diag_num_alloc,
      out_focal_and_extra_precond_tril,
      out_focal_and_extra_precond_tril_num_alloc, out_point_jac,
      out_point_jac_num_alloc, out_point_njtr, out_point_njtr_num_alloc,
      out_point_precond_diag, out_point_precond_diag_num_alloc,
      out_point_precond_tril, out_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar