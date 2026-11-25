#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_fixed_pose_res_jac.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) OpencvFisheyeFixedPoseResJacKernel(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *calib, unsigned int calib_num_alloc, SharedIndex *calib_indices,
    float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
    float *pixel, unsigned int pixel_num_alloc, float *pose,
    unsigned int pose_num_alloc, float *out_res, unsigned int out_res_num_alloc,
    float *out_calib_jac, unsigned int out_calib_jac_num_alloc,
    float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
    float *const out_calib_precond_diag,
    unsigned int out_calib_precond_diag_num_alloc,
    float *const out_calib_precond_tril,
    unsigned int out_calib_precond_tril_num_alloc, float *out_point_jac,
    unsigned int out_point_jac_num_alloc, float *const out_point_njtr,
    unsigned int out_point_njtr_num_alloc, float *const out_point_precond_diag,
    unsigned int out_point_precond_diag_num_alloc,
    float *const out_point_precond_tril,
    unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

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
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72;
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
    r2 = 9.99999999999999955e-07;
    ReadIdx3<1024, float, float, float4>(sensor_from_rig,
                                         4 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r7, r8, r9);
  };
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r10, r11, r12);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r13 = 1.00000000000000000e+00;
    r14 = -2.00000000000000000e+00;
    ReadIdx4<1024, float, float, float4>(sensor_from_rig,
                                         0 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r15, r16, r17, r18);
    ReadIdx4<1024, float, float, float4>(pose, 0 * pose_num_alloc,
                                         global_thread_idx, r19, r20, r21, r22);
    r23 = fmaf(r15, r20, r18 * r21);
    r24 = r16 * r19;
    r23 = fmaf(r6, r24, r23);
    r23 = fmaf(r17, r22, r23);
    r24 = r23 * r23;
    r24 = r14 * r24;
    r25 = r13 + r24;
    r26 = r15 * r21;
    r26 = fmaf(r6, r26, r18 * r20);
    r26 = fmaf(r16, r22, r26);
    r26 = fmaf(r17, r19, r26);
    r27 = r26 * r26;
    r27 = r14 * r27;
    r25 = r25 + r27;
    r7 = fmaf(r10, r25, r7);
    r28 = 2.00000000000000000e+00;
    r29 = r28 * r26;
    r30 = fmaf(r15, r22, r18 * r19);
    r31 = r17 * r20;
    r30 = fmaf(r6, r31, r30);
    r30 = fmaf(r16, r21, r30);
    r29 = r29 * r30;
    r31 = fmaf(r16, r20, r15 * r19);
    r31 = fmaf(r17, r21, r31);
    r31 = fmaf(r6, r31, r18 * r22);
    r22 = r14 * r31;
    r32 = fmaf(r23, r22, r29);
    r33 = r23 * r28;
    r33 = r33 * r30;
    r34 = r28 * r26;
    r34 = fmaf(r31, r34, r33);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r35, r36, r37);
    r38 = r15 * r17;
    r38 = r38 * r28;
    r39 = r16 * r18;
    r40 = fmaf(r28, r39, r38);
    r41 = r17 * r18;
    r42 = r15 * r16;
    r42 = r42 * r28;
    r41 = fmaf(r14, r41, r42);
    r43 = r17 * r17;
    r43 = r14 * r43;
    r44 = r16 * r16;
    r44 = fmaf(r14, r44, r13);
    r45 = r43 + r44;
    r7 = fmaf(r11, r32, r7);
    r7 = fmaf(r12, r34, r7);
    r7 = fmaf(r37, r40, r7);
    r7 = fmaf(r36, r41, r7);
    r7 = fmaf(r35, r45, r7);
    r45 = r7 * r7;
    r41 = fmaf(r7, r7, r2);
    r40 = r23 * r28;
    r40 = fmaf(r31, r40, r29);
    r8 = fmaf(r10, r40, r8);
    r29 = r17 * r18;
    r29 = fmaf(r28, r29, r42);
    r43 = r13 + r43;
    r42 = r15 * r15;
    r42 = r14 * r42;
    r43 = r43 + r42;
    r46 = r16 * r17;
    r46 = r46 * r28;
    r47 = r15 * r18;
    r47 = fmaf(r14, r47, r46);
    r48 = r23 * r28;
    r48 = r48 * r26;
    r49 = fmaf(r30, r22, r48);
    r24 = r13 + r24;
    r50 = r30 * r30;
    r50 = r14 * r50;
    r24 = r24 + r50;
    r8 = fmaf(r35, r29, r8);
    r8 = fmaf(r36, r43, r8);
    r8 = fmaf(r37, r47, r8);
    r8 = fmaf(r12, r49, r8);
    r8 = fmaf(r11, r24, r8);
    r47 = r8 * r8;
    r22 = fmaf(r26, r22, r33);
    r10 = fmaf(r10, r22, r9);
    r39 = fmaf(r14, r39, r38);
    r44 = r42 + r44;
    r42 = r15 * r18;
    r42 = fmaf(r28, r42, r46);
    r46 = r28 * r30;
    r46 = fmaf(r31, r46, r48);
    r27 = r13 + r27;
    r27 = r27 + r50;
    r10 = fmaf(r35, r39, r10);
    r10 = fmaf(r37, r44, r10);
    r10 = fmaf(r36, r42, r10);
    r10 = fmaf(r11, r46, r10);
    r10 = fmaf(r12, r27, r10);
    r41 = r41 + r47;
    r41 = fmaf(r10, r10, r41);
    r12 = 1.0 / r41;
    r45 = fmaf(r12, r45, r2);
    r11 = r8 * r8;
    r45 = fmaf(r12, r11, r45);
    r11 = sqrtf(r45);
    r42 = rsqrtf(r41);
    r36 = r10 * r42;
    r2 = copysignf(r2, r36);
    r36 = r2 + r36;
    r2 = atan2f(r11, r36);
  };
  LoadShared<4, float, float>(calib, 0 * calib_num_alloc, calib_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       calib_indices_loc[threadIdx.x].target, r44, r37, r39,
                       r35);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r50 = r44 * r7;
    r48 = r2 * r50;
    r31 = r2 * r2;
    r0 = fmaf(r1, r31, r0);
    r35 = fmaf(r0, r31, r35);
    r39 = fmaf(r35, r31, r39);
    r14 = fmaf(r39, r31, r13);
    r38 = rsqrtf(r45);
    r9 = r38 * r42;
    r33 = r14 * r9;
    r4 = fmaf(r33, r48, r4);
    r5 = fmaf(r5, r6, r3);
    r3 = r37 * r8;
    r48 = r2 * r3;
    r5 = fmaf(r33, r48, r5);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r4, r5);
    r48 = r7 * r2;
    r48 = r48 * r33;
    r43 = r8 * r2;
    r43 = r43 * r33;
    r29 = r2 * r31;
    r51 = r29 * r9;
    r51 = r51 * r50;
    r52 = r29 * r9;
    r52 = r52 * r3;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 0 * out_calib_jac_num_alloc, global_thread_idx, r48, r43,
        r51, r52);
    r53 = r31 * r31;
    r54 = r2 * r53;
    r55 = r54 * r9;
    r55 = r55 * r50;
    r56 = r54 * r9;
    r56 = r56 * r3;
    r57 = r29 * r29;
    r58 = r2 * r57;
    r59 = r9 * r58;
    r59 = r59 * r50;
    r60 = r9 * r58;
    r60 = r60 * r3;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 4 * out_calib_jac_num_alloc, global_thread_idx, r55, r56,
        r59, r60);
    r61 = r9 * r50;
    r62 = r53 * r53;
    r63 = r2 * r62;
    r61 = r61 * r63;
    r64 = r9 * r3;
    r64 = r64 * r63;
    WriteIdx2<1024, float, float, float2>(out_calib_jac,
                                          8 * out_calib_jac_num_alloc,
                                          global_thread_idx, r61, r64);
    r65 = r7 * r2;
    r4 = r6 * r4;
    r65 = r65 * r33;
    r65 = r65 * r4;
    r66 = r6 * r8;
    r66 = r66 * r2;
    r66 = r66 * r5;
    r66 = r66 * r33;
    r67 = r6 * r5;
    r67 = r67 * r29;
    r67 = r67 * r9;
    r68 = r9 * r50;
    r68 = r68 * r4;
    r67 = fmaf(r29, r68, r3 * r67);
    r69 = r6 * r5;
    r69 = r69 * r54;
    r69 = r69 * r9;
    r69 = fmaf(r54, r68, r3 * r69);
    WriteSum4<float, float>((float *)inout_shared, r65, r66, r67, r69);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r69 = r6 * r5;
    r67 = r6 * r5;
    r67 = r67 * r9;
    r67 = r67 * r58;
    r67 = fmaf(r58, r68, r3 * r67);
    r66 = r6 * r5;
    r66 = r66 * r9;
    r66 = r66 * r3;
    r68 = fmaf(r63, r68, r63 * r66);
    WriteSum4<float, float>((float *)inout_shared, r67, r68, r4, r69);
  };
  FlushSumShared<4, float>(out_calib_njtr, 4 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r69 = r7 * r14;
    r68 = 1.0 / r45;
    r67 = r12 * r68;
    r63 = r7 * r67;
    r69 = r69 * r14;
    r69 = r69 * r31;
    r69 = r69 * r63;
    r66 = r8 * r8;
    r66 = r66 * r14;
    r66 = r66 * r14;
    r66 = r66 * r31;
    r66 = r66 * r67;
    r63 = r50 * r63;
    r65 = r44 * r63;
    r70 = r8 * r3;
    r70 = r70 * r67;
    r67 = r37 * r70;
    r71 = fmaf(r57, r67, r57 * r65);
    r54 = r54 * r54;
    r72 = fmaf(r54, r67, r54 * r65);
    WriteSum4<float, float>((float *)inout_shared, r69, r66, r71, r72);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r47 = r47 * r12;
    r71 = r37 * r37;
    r58 = r58 * r58;
    r47 = r47 * r68;
    r47 = r47 * r71;
    r47 = r47 * r58;
    r71 = fmaf(r58, r65, r47);
    r68 = r2 * r2;
    r68 = r68 * r2;
    r68 = r68 * r2;
    r68 = r68 * r58;
    r66 = r2 * r2;
    r66 = r66 * r2;
    r66 = r66 * r2;
    r66 = fmaf(r47, r66, r65 * r68);
    WriteSum4<float, float>((float *)inout_shared, r71, r66, r13, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           4 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = 0.00000000000000000e+00;
    r66 = r14 * r53;
    r66 = r66 * r63;
    r68 = r14 * r57;
    r68 = r68 * r63;
    r69 = r14 * r62;
    r69 = r69 * r63;
    WriteSum4<float, float>((float *)inout_shared, r13, r66, r68, r69);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r69 = r14 * r54;
    r69 = r69 * r63;
    r53 = r14 * r53;
    r53 = r53 * r70;
    WriteSum4<float, float>((float *)inout_shared, r69, r48, r13, r53);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r53 = r14 * r57;
    r53 = r53 * r70;
    r48 = r14 * r62;
    r48 = r48 * r70;
    r54 = r14 * r54;
    r54 = r54 * r70;
    WriteSum4<float, float>((float *)inout_shared, r53, r48, r54, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           8 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r62 = fmaf(r62, r67, r62 * r65);
    r57 = r57 * r57;
    r67 = fmaf(r57, r67, r57 * r65);
    WriteSum4<float, float>((float *)inout_shared, r43, r62, r72, r67);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           12 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r51, r52, r67, r71);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           16 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r71 = r2 * r2;
    r71 = r71 * r58;
    r58 = r2 * r2;
    r58 = fmaf(r47, r58, r65 * r71);
    WriteSum4<float, float>((float *)inout_shared, r55, r56, r58, r59);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           20 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r60, r61, r64, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           24 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = r36 * r36;
    r64 = r13 + r45;
    r64 = 1.0 / r64;
    r64 = r64 * r13;
    r61 = r28 * r64;
    r29 = r1 * r29;
    r1 = r61 * r29;
    r11 = r6 * r11;
    r13 = 1.0 / r13;
    r11 = r11 * r13;
    r13 = r28 * r25;
    r60 = r28 * r40;
    r60 = fmaf(r8, r60, r7 * r13);
    r13 = r28 * r22;
    r60 = fmaf(r10, r13, r60);
    r13 = r10 * r60;
    r59 = -5.00000000000000000e-01;
    r58 = r41 * r41;
    r41 = r41 * r58;
    r41 = rsqrtf(r41);
    r41 = r59 * r41;
    r13 = fmaf(r22, r42, r41 * r13);
    r56 = 5.00000000000000000e-01;
    r56 = r56 * r38;
    r36 = 1.0 / r36;
    r56 = r56 * r36;
    r36 = r28 * r40;
    r36 = r36 * r8;
    r55 = r8 * r8;
    r71 = r6 * r60;
    r58 = 1.0 / r58;
    r71 = r71 * r58;
    r55 = fmaf(r71, r55, r12 * r36);
    r36 = r28 * r25;
    r36 = r36 * r7;
    r55 = fmaf(r12, r36, r55);
    r47 = r7 * r7;
    r55 = fmaf(r71, r47, r55);
    r13 = fmaf(r55, r56, r13 * r11);
    r47 = r2 * r0;
    r47 = r47 * r13;
    r47 = fmaf(r61, r47, r13 * r1);
    r36 = r2 * r35;
    r36 = r36 * r13;
    r36 = fmaf(r61, r36, r47 * r31);
    r47 = r2 * r39;
    r47 = r47 * r13;
    r47 = fmaf(r61, r47, r36 * r31);
    r36 = r2 * r47;
    r36 = r36 * r9;
    r71 = r44 * r25;
    r71 = r71 * r2;
    r71 = fmaf(r33, r71, r50 * r36);
    r36 = r55 * r50;
    r59 = r59 * r2;
    r65 = r45 * r45;
    r65 = r45 * r65;
    r65 = rsqrtf(r65);
    r59 = r59 * r14;
    r59 = r59 * r42;
    r59 = r59 * r65;
    r71 = fmaf(r59, r36, r71);
    r65 = r60 * r50;
    r14 = r2 * r14;
    r14 = r14 * r38;
    r14 = r14 * r41;
    r71 = fmaf(r14, r65, r71);
    r38 = r13 * r50;
    r38 = r38 * r33;
    r71 = fmaf(r64, r38, r71);
    r38 = r13 * r3;
    r38 = r38 * r33;
    r65 = r37 * r40;
    r65 = r65 * r2;
    r65 = fmaf(r33, r65, r64 * r38);
    r38 = r2 * r47;
    r38 = r38 * r9;
    r65 = fmaf(r3, r38, r65);
    r36 = r60 * r3;
    r65 = fmaf(r14, r36, r65);
    r45 = r3 * r59;
    r65 = fmaf(r55, r45, r65);
    r36 = r28 * r24;
    r38 = r28 * r46;
    r38 = fmaf(r10, r38, r8 * r36);
    r36 = r28 * r32;
    r38 = fmaf(r7, r36, r38);
    r36 = r38 * r50;
    r67 = r44 * r32;
    r67 = r67 * r2;
    r67 = fmaf(r33, r67, r14 * r36);
    r36 = r28 * r24;
    r36 = r36 * r8;
    r52 = r6 * r8;
    r52 = r52 * r8;
    r52 = r52 * r38;
    r52 = fmaf(r58, r52, r12 * r36);
    r36 = r28 * r32;
    r36 = r36 * r7;
    r52 = fmaf(r12, r36, r52);
    r51 = r6 * r7;
    r51 = r51 * r7;
    r51 = r51 * r38;
    r52 = fmaf(r58, r51, r52);
    r51 = r52 * r50;
    r67 = fmaf(r59, r51, r67);
    r36 = r10 * r38;
    r36 = fmaf(r41, r36, r46 * r42);
    r36 = fmaf(r52, r56, r36 * r11);
    r72 = r36 * r61;
    r62 = r2 * r72;
    r29 = fmaf(r72, r29, r0 * r62);
    r29 = fmaf(r35, r62, r29 * r31);
    r29 = fmaf(r29, r31, r39 * r62);
    r62 = r2 * r29;
    r62 = r62 * r9;
    r67 = fmaf(r50, r62, r67);
    r72 = r36 * r50;
    r72 = r72 * r33;
    r67 = fmaf(r64, r72, r67);
    r72 = r36 * r3;
    r72 = r72 * r33;
    r62 = r2 * r29;
    r62 = r62 * r9;
    r62 = fmaf(r3, r62, r64 * r72);
    r72 = r37 * r24;
    r72 = r72 * r2;
    r62 = fmaf(r33, r72, r62);
    r51 = r38 * r3;
    r62 = fmaf(r14, r51, r62);
    r62 = fmaf(r52, r45, r62);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r71, r65,
        r67, r62);
    r51 = r28 * r34;
    r72 = r28 * r27;
    r72 = fmaf(r10, r72, r7 * r51);
    r51 = r28 * r49;
    r72 = fmaf(r8, r51, r72);
    r51 = r10 * r72;
    r42 = fmaf(r27, r42, r41 * r51);
    r51 = r6 * r8;
    r51 = r51 * r8;
    r51 = r51 * r72;
    r41 = r28 * r34;
    r41 = r41 * r7;
    r41 = fmaf(r12, r41, r58 * r51);
    r51 = r28 * r49;
    r51 = r51 * r8;
    r41 = fmaf(r12, r51, r41);
    r12 = r6 * r7;
    r12 = r12 * r7;
    r12 = r12 * r72;
    r41 = fmaf(r58, r12, r41);
    r56 = fmaf(r41, r56, r42 * r11);
    r11 = r2 * r0;
    r11 = r11 * r56;
    r11 = fmaf(r61, r11, r56 * r1);
    r1 = r2 * r35;
    r1 = r1 * r56;
    r1 = fmaf(r61, r1, r11 * r31);
    r11 = r2 * r39;
    r11 = r11 * r56;
    r11 = fmaf(r61, r11, r1 * r31);
    r31 = r2 * r11;
    r31 = r31 * r9;
    r14 = r72 * r14;
    r31 = fmaf(r50, r14, r50 * r31);
    r56 = r56 * r33;
    r56 = r56 * r64;
    r64 = r44 * r34;
    r64 = r64 * r2;
    r31 = fmaf(r33, r64, r31);
    r1 = r41 * r50;
    r31 = fmaf(r59, r1, r31);
    r31 = fmaf(r50, r56, r31);
    r45 = fmaf(r41, r45, r3 * r56);
    r56 = r2 * r11;
    r56 = r56 * r9;
    r45 = fmaf(r3, r56, r45);
    r9 = r37 * r49;
    r9 = r9 * r2;
    r45 = fmaf(r33, r9, r45);
    r45 = fmaf(r3, r14, r45);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r31, r45);
    r9 = r6 * r5;
    r9 = fmaf(r71, r4, r65 * r9);
    r56 = r6 * r5;
    r56 = fmaf(r67, r4, r62 * r56);
    r14 = r6 * r5;
    r4 = fmaf(r31, r4, r45 * r14);
    WriteSum3<float, float>((float *)inout_shared, r9, r56, r4);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r4 = fmaf(r65, r65, r71 * r71);
    r56 = fmaf(r62, r62, r67 * r67);
    r9 = fmaf(r31, r31, r45 * r45);
    WriteSum3<float, float>((float *)inout_shared, r4, r56, r9);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r9 = fmaf(r71, r67, r65 * r62);
    r71 = fmaf(r71, r31, r65 * r45);
    r45 = fmaf(r62, r45, r67 * r31);
    WriteSum3<float, float>((float *)inout_shared, r9, r71, r45);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
}

void OpencvFisheyeFixedPoseResJac(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *calib, unsigned int calib_num_alloc, SharedIndex *calib_indices,
    float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
    float *pixel, unsigned int pixel_num_alloc, float *pose,
    unsigned int pose_num_alloc, float *out_res, unsigned int out_res_num_alloc,
    float *out_calib_jac, unsigned int out_calib_jac_num_alloc,
    float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
    float *const out_calib_precond_diag,
    unsigned int out_calib_precond_diag_num_alloc,
    float *const out_calib_precond_tril,
    unsigned int out_calib_precond_tril_num_alloc, float *out_point_jac,
    unsigned int out_point_jac_num_alloc, float *const out_point_njtr,
    unsigned int out_point_njtr_num_alloc, float *const out_point_precond_diag,
    unsigned int out_point_precond_diag_num_alloc,
    float *const out_point_precond_tril,
    unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeFixedPoseResJacKernel<<<n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, calib, calib_num_alloc,
      calib_indices, point, point_num_alloc, point_indices, pixel,
      pixel_num_alloc, pose, pose_num_alloc, out_res, out_res_num_alloc,
      out_calib_jac, out_calib_jac_num_alloc, out_calib_njtr,
      out_calib_njtr_num_alloc, out_calib_precond_diag,
      out_calib_precond_diag_num_alloc, out_calib_precond_tril,
      out_calib_precond_tril_num_alloc, out_point_jac, out_point_jac_num_alloc,
      out_point_njtr, out_point_njtr_num_alloc, out_point_precond_diag,
      out_point_precond_diag_num_alloc, out_point_precond_tril,
      out_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar