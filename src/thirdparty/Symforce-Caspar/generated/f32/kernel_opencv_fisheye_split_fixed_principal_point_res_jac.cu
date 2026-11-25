#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_split_fixed_principal_point_res_jac.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeSplitFixedPrincipalPointResJacKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
        SharedIndex *focal_and_extra_indices, float *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *principal_point,
        unsigned int principal_point_num_alloc, float *out_res,
        unsigned int out_res_num_alloc, float *out_pose_jac,
        unsigned int out_pose_jac_num_alloc, float *const out_pose_njtr,
        unsigned int out_pose_njtr_num_alloc,
        float *const out_pose_precond_diag,
        unsigned int out_pose_precond_diag_num_alloc,
        float *const out_pose_precond_tril,
        unsigned int out_pose_precond_tril_num_alloc,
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

  __shared__ SharedIndex pose_indices_loc[1024];
  pose_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? pose_indices[global_thread_idx]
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
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75,
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90,
      r91, r92, r93, r94, r95, r96, r97, r98, r99, r100, r101, r102, r103, r104,
      r105;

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
  };
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r13, r14, r15,
                       r16);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig,
                                         0 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r17, r18, r19, r20);
    r21 = r15 * r20;
    r22 = r14 * r17;
    r23 = r21 + r22;
    r24 = r16 * r19;
    r25 = r13 * r18;
    r23 = r23 + r24;
    r23 = fmaf(r4, r25, r23);
    r26 = r12 * r23;
    r26 = r26 * r23;
    r27 = r11 + r26;
    r28 = r15 * r17;
    r28 = fmaf(r4, r28, r14 * r20);
    r28 = fmaf(r16, r18, r28);
    r28 = fmaf(r13, r19, r28);
    r29 = r12 * r28;
    r29 = r29 * r28;
    r27 = r27 + r29;
    r5 = fmaf(r8, r27, r5);
    r30 = 2.00000000000000000e+00;
    r31 = r30 * r28;
    r32 = fmaf(r16, r17, r13 * r20);
    r33 = r14 * r19;
    r32 = fmaf(r4, r33, r32);
    r32 = fmaf(r15, r18, r32);
    r31 = r31 * r32;
    r33 = fmaf(r14, r18, r13 * r17);
    r33 = fmaf(r15, r19, r33);
    r33 = fmaf(r4, r33, r16 * r20);
    r34 = r12 * r33;
    r35 = fmaf(r23, r34, r31);
    r36 = r23 * r30;
    r36 = r36 * r32;
    r37 = r30 * r28;
    r37 = fmaf(r33, r37, r36);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r38, r39, r40);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r41 = r17 * r19;
    r41 = r41 * r30;
    r42 = r18 * r20;
    r42 = fmaf(r30, r42, r41);
    r43 = r19 * r20;
    r44 = r17 * r18;
    r44 = r44 * r30;
    r43 = fmaf(r12, r43, r44);
    r45 = r19 * r19;
    r45 = r45 * r12;
    r46 = r18 * r18;
    r46 = fmaf(r12, r46, r11);
    r47 = r45 + r46;
    r5 = fmaf(r9, r35, r5);
    r5 = fmaf(r10, r37, r5);
    r5 = fmaf(r40, r42, r5);
    r5 = fmaf(r39, r43, r5);
    r5 = fmaf(r38, r47, r5);
    r48 = r5 * r5;
    r49 = r5 * r5;
    r50 = r0 + r49;
    r51 = r23 * r30;
    r51 = fmaf(r33, r51, r31);
    r6 = fmaf(r8, r51, r6);
    r31 = r19 * r20;
    r31 = fmaf(r30, r31, r44);
    r45 = r11 + r45;
    r44 = r17 * r17;
    r44 = r44 * r12;
    r45 = r45 + r44;
    r52 = r18 * r19;
    r52 = r52 * r30;
    r53 = r17 * r20;
    r53 = fmaf(r12, r53, r52);
    r54 = r23 * r30;
    r54 = r54 * r28;
    r55 = fmaf(r32, r34, r54);
    r26 = r11 + r26;
    r56 = r12 * r32;
    r56 = r56 * r32;
    r26 = r26 + r56;
    r6 = fmaf(r38, r31, r6);
    r6 = fmaf(r39, r45, r6);
    r6 = fmaf(r40, r53, r6);
    r6 = fmaf(r10, r55, r6);
    r6 = fmaf(r9, r26, r6);
    r36 = fmaf(r28, r34, r36);
    r7 = fmaf(r8, r36, r7);
    r57 = r18 * r20;
    r57 = fmaf(r12, r57, r41);
    r46 = r44 + r46;
    r44 = r17 * r20;
    r44 = fmaf(r30, r44, r52);
    r52 = r30 * r32;
    r52 = fmaf(r33, r52, r54);
    r29 = r11 + r29;
    r29 = r29 + r56;
    r7 = fmaf(r38, r57, r7);
    r7 = fmaf(r40, r46, r7);
    r7 = fmaf(r39, r44, r7);
    r7 = fmaf(r9, r52, r7);
    r7 = fmaf(r10, r29, r7);
    r50 = fmaf(r6, r6, r50);
    r50 = fmaf(r7, r7, r50);
    r39 = 1.0 / r50;
    r48 = fmaf(r39, r48, r0);
    r40 = r6 * r6;
    r48 = fmaf(r39, r40, r48);
    r40 = sqrtf(r48);
    r38 = rsqrtf(r50);
    r56 = r7 * r38;
    r0 = copysignf(r0, r56);
    r56 = r0 + r56;
    r0 = atan2f(r40, r56);
  };
  LoadShared<4, float, float>(focal_and_extra, 0 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r54,
                       r41, r58, r59);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r60 = r54 * r5;
    r61 = r0 * r60;
    r62 = r0 * r0;
  };
  LoadShared<2, float, float>(focal_and_extra, 4 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r63,
                       r64);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r63 = fmaf(r64, r62, r63);
    r59 = fmaf(r63, r62, r59);
    r58 = fmaf(r59, r62, r58);
    r11 = fmaf(r58, r62, r11);
    r65 = rsqrtf(r48);
    r66 = r38 * r65;
    r67 = r11 * r66;
    r2 = fmaf(r67, r61, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r41 * r6;
    r61 = r0 * r1;
    r3 = fmaf(r67, r61, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r61 = r30 * r33;
    r68 = 5.00000000000000000e-01;
    r69 = fmaf(r68, r22, r68 * r21);
    r70 = -5.00000000000000000e-01;
    r69 = fmaf(r70, r25, r69);
    r69 = fmaf(r68, r24, r69);
    r71 = r13 * r20;
    r72 = r16 * r17;
    r72 = fmaf(r70, r72, r70 * r71);
    r71 = r15 * r18;
    r72 = fmaf(r70, r71, r72);
    r73 = r14 * r19;
    r72 = fmaf(r68, r73, r72);
    r73 = r28 * r72;
    r61 = fmaf(r30, r73, r69 * r61);
    r71 = r30 * r32;
    r74 = r14 * r20;
    r75 = r15 * r17;
    r75 = fmaf(r68, r75, r70 * r74);
    r74 = r16 * r18;
    r75 = fmaf(r70, r74, r75);
    r76 = r13 * r19;
    r75 = fmaf(r70, r76, r75);
    r76 = r23 * r30;
    r74 = r16 * r20;
    r77 = r13 * r17;
    r77 = fmaf(r70, r77, r68 * r74);
    r74 = r14 * r18;
    r77 = fmaf(r70, r74, r77);
    r78 = r15 * r19;
    r77 = fmaf(r70, r78, r77);
    r76 = r76 * r77;
    r71 = fmaf(r75, r71, r76);
    r61 = r61 + r71;
    r78 = r30 * r28;
    r78 = r78 * r77;
    r74 = r30 * r32;
    r74 = r74 * r69;
    r79 = r78 + r74;
    r80 = r12 * r23;
    r79 = fmaf(r72, r80, r79);
    r79 = fmaf(r75, r34, r79);
    r79 = fmaf(r9, r79, r10 * r61);
    r61 = r28 * r69;
    r80 = -4.00000000000000000e+00;
    r61 = r61 * r80;
    r81 = r23 * r75;
    r82 = r80 * r81;
    r83 = r61 + r82;
    r79 = fmaf(r8, r83, r79);
    r83 = r54 * r0;
    r83 = r83 * r67;
    r84 = r68 * r65;
    r85 = 1.0 / r56;
    r84 = r84 * r85;
    r85 = r5 * r5;
    r86 = r30 * r5;
    r87 = r30 * r6;
    r88 = r12 * r32;
    r89 = r77 * r34;
    r88 = fmaf(r72, r88, r89);
    r90 = r30 * r28;
    r90 = r90 * r75;
    r91 = r23 * r30;
    r91 = fmaf(r69, r91, r90);
    r88 = r88 + r91;
    r92 = r32 * r80;
    r93 = r77 * r92;
    r82 = r82 + r93;
    r82 = fmaf(r9, r82, r10 * r88);
    r88 = r30 * r33;
    r88 = fmaf(r75, r88, r74);
    r74 = r23 * r30;
    r74 = fmaf(r72, r74, r78);
    r88 = r88 + r74;
    r82 = fmaf(r8, r88, r82);
    r87 = fmaf(r82, r87, r79 * r86);
    r86 = r30 * r7;
    r88 = r30 * r32;
    r88 = r88 * r72;
    r78 = r30 * r33;
    r78 = r78 * r77;
    r94 = r88 + r78;
    r91 = r91 + r94;
    r69 = fmaf(r69, r34, r12 * r73);
    r69 = r69 + r71;
    r69 = fmaf(r8, r69, r9 * r91);
    r93 = r61 + r93;
    r69 = fmaf(r10, r93, r69);
    r87 = fmaf(r69, r86, r87);
    r86 = r50 * r50;
    r93 = 1.0 / r86;
    r93 = r4 * r93;
    r85 = r85 * r87;
    r61 = r30 * r6;
    r61 = r61 * r82;
    r61 = fmaf(r39, r61, r93 * r85);
    r85 = r6 * r6;
    r85 = r85 * r87;
    r61 = fmaf(r93, r85, r61);
    r91 = r30 * r5;
    r91 = r91 * r79;
    r61 = fmaf(r39, r91, r61);
    r40 = r4 * r40;
    r56 = r56 * r56;
    r91 = 1.0 / r56;
    r40 = r40 * r91;
    r91 = r7 * r87;
    r86 = r50 * r86;
    r86 = rsqrtf(r86);
    r86 = r70 * r86;
    r69 = fmaf(r69, r38, r86 * r91);
    r69 = fmaf(r69, r40, r61 * r84);
    r91 = r69 * r60;
    r50 = r56 + r48;
    r50 = 1.0 / r50;
    r56 = r50 * r56;
    r91 = r91 * r56;
    r91 = fmaf(r67, r91, r79 * r83);
    r79 = r61 * r60;
    r50 = r70 * r0;
    r85 = r48 * r48;
    r85 = r48 * r85;
    r85 = rsqrtf(r85);
    r50 = r50 * r11;
    r50 = r50 * r38;
    r50 = r50 * r85;
    r91 = fmaf(r50, r79, r91);
    r85 = r0 * r62;
    r64 = r64 * r85;
    r95 = r30 * r56;
    r64 = r64 * r95;
    r63 = r0 * r63;
    r63 = r63 * r95;
    r96 = fmaf(r69, r63, r69 * r64);
    r97 = r0 * r59;
    r97 = r97 * r69;
    r97 = fmaf(r95, r97, r96 * r62);
    r96 = r0 * r58;
    r96 = r96 * r69;
    r96 = fmaf(r95, r96, r97 * r62);
    r97 = r0 * r96;
    r97 = r97 * r66;
    r91 = fmaf(r60, r97, r91);
    r98 = r87 * r60;
    r99 = r0 * r11;
    r99 = r99 * r65;
    r99 = r99 * r86;
    r91 = fmaf(r99, r98, r91);
    r98 = r87 * r1;
    r97 = r0 * r96;
    r97 = r97 * r66;
    r97 = fmaf(r1, r97, r99 * r98);
    r98 = r61 * r1;
    r97 = fmaf(r50, r98, r97);
    r79 = r41 * r0;
    r79 = r79 * r82;
    r97 = fmaf(r67, r79, r97);
    r82 = r69 * r1;
    r82 = r82 * r56;
    r97 = fmaf(r67, r82, r97);
    r78 = r90 + r78;
    r90 = r23 * r30;
    r22 = fmaf(r70, r22, r70 * r21);
    r22 = fmaf(r68, r25, r22);
    r22 = fmaf(r70, r24, r22);
    r90 = r90 * r22;
    r24 = r30 * r32;
    r25 = r13 * r20;
    r21 = r16 * r17;
    r21 = fmaf(r68, r21, r68 * r25);
    r25 = r15 * r18;
    r21 = fmaf(r68, r25, r21);
    r82 = r14 * r19;
    r21 = fmaf(r70, r82, r21);
    r24 = fmaf(r21, r24, r90);
    r78 = r78 + r24;
    r82 = r28 * r77;
    r82 = r82 * r80;
    r25 = r23 * r80;
    r25 = r25 * r21;
    r79 = r82 + r25;
    r79 = fmaf(r8, r79, r10 * r78);
    r78 = fmaf(r21, r34, r12 * r81);
    r98 = r30 * r32;
    r98 = r98 * r77;
    r65 = r30 * r28;
    r65 = fmaf(r22, r65, r98);
    r78 = r78 + r65;
    r79 = fmaf(r9, r78, r79);
    r78 = r30 * r5;
    r78 = r78 * r79;
    r100 = r6 * r6;
    r101 = r30 * r6;
    r102 = r12 * r32;
    r102 = fmaf(r75, r102, r76);
    r76 = r30 * r28;
    r76 = r76 * r21;
    r102 = r102 + r76;
    r102 = fmaf(r22, r34, r102);
    r103 = r30 * r33;
    r81 = fmaf(r30, r81, r21 * r103);
    r81 = r81 + r65;
    r81 = fmaf(r8, r81, r10 * r102);
    r102 = r22 * r92;
    r25 = r25 + r102;
    r81 = fmaf(r9, r25, r81);
    r25 = r30 * r5;
    r25 = fmaf(r79, r25, r81 * r101);
    r101 = r30 * r7;
    r103 = r12 * r28;
    r103 = fmaf(r75, r103, r89);
    r103 = r103 + r24;
    r24 = r30 * r33;
    r24 = fmaf(r22, r24, r76);
    r24 = r24 + r71;
    r24 = fmaf(r9, r24, r8 * r103);
    r102 = r82 + r102;
    r24 = fmaf(r10, r102, r24);
    r25 = fmaf(r24, r101, r25);
    r100 = r100 * r25;
    r100 = fmaf(r93, r100, r39 * r78);
    r78 = r30 * r6;
    r78 = r78 * r81;
    r100 = fmaf(r39, r78, r100);
    r101 = r5 * r5;
    r101 = r101 * r25;
    r100 = fmaf(r93, r101, r100);
    r101 = r100 * r60;
    r101 = fmaf(r50, r101, r79 * r83);
    r79 = r7 * r25;
    r79 = fmaf(r86, r79, r24 * r38);
    r79 = fmaf(r100, r84, r79 * r40);
    r24 = r79 * r60;
    r24 = r24 * r56;
    r101 = fmaf(r67, r24, r101);
    r78 = r0 * r58;
    r78 = r78 * r79;
    r102 = fmaf(r79, r63, r79 * r64);
    r82 = r0 * r59;
    r82 = r82 * r79;
    r82 = fmaf(r95, r82, r102 * r62);
    r82 = fmaf(r82, r62, r95 * r78);
    r78 = r0 * r82;
    r78 = r78 * r66;
    r101 = fmaf(r60, r78, r101);
    r102 = r25 * r60;
    r101 = fmaf(r99, r102, r101);
    r102 = r25 * r1;
    r78 = r79 * r1;
    r78 = r78 * r56;
    r78 = fmaf(r67, r78, r99 * r102);
    r102 = r41 * r0;
    r102 = r102 * r81;
    r78 = fmaf(r67, r102, r78);
    r81 = r100 * r1;
    r78 = fmaf(r50, r81, r78);
    r24 = r0 * r82;
    r24 = r24 * r66;
    r78 = fmaf(r1, r24, r78);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r91, r97,
        r101, r78);
    r24 = r6 * r6;
    r81 = r30 * r7;
    r102 = r14 * r20;
    r103 = r15 * r17;
    r103 = fmaf(r70, r103, r68 * r102);
    r102 = r16 * r18;
    r103 = fmaf(r68, r102, r103);
    r70 = r13 * r19;
    r103 = fmaf(r68, r70, r103);
    r92 = r103 * r92;
    r73 = r80 * r73;
    r70 = r92 + r73;
    r102 = r23 * r30;
    r102 = r102 * r103;
    r98 = r98 + r102;
    r68 = r12 * r28;
    r98 = fmaf(r22, r68, r98);
    r98 = fmaf(r72, r34, r98);
    r98 = fmaf(r8, r98, r10 * r70);
    r70 = r30 * r32;
    r68 = r30 * r33;
    r68 = fmaf(r103, r68, r22 * r70);
    r68 = r68 + r74;
    r98 = fmaf(r9, r68, r98);
    r68 = r30 * r6;
    r70 = r30 * r28;
    r70 = r70 * r103;
    r90 = r90 + r70;
    r90 = r90 + r94;
    r94 = r12 * r32;
    r34 = fmaf(r103, r34, r22 * r94);
    r34 = r34 + r74;
    r34 = fmaf(r10, r34, r8 * r90);
    r77 = r23 * r77;
    r77 = r77 * r80;
    r92 = r77 + r92;
    r34 = fmaf(r9, r92, r34);
    r68 = fmaf(r34, r68, r98 * r81);
    r81 = r30 * r5;
    r70 = r88 + r70;
    r88 = r12 * r23;
    r70 = fmaf(r22, r88, r70);
    r70 = r70 + r89;
    r73 = r77 + r73;
    r73 = fmaf(r8, r73, r9 * r70);
    r8 = r30 * r33;
    r8 = fmaf(r72, r8, r102);
    r8 = r8 + r65;
    r73 = fmaf(r10, r8, r73);
    r68 = fmaf(r73, r81, r68);
    r24 = r24 * r68;
    r81 = r5 * r5;
    r81 = r81 * r68;
    r81 = fmaf(r93, r81, r93 * r24);
    r24 = r30 * r6;
    r24 = r24 * r34;
    r81 = fmaf(r39, r24, r81);
    r8 = r30 * r5;
    r8 = r8 * r73;
    r81 = fmaf(r39, r8, r81);
    r8 = r7 * r68;
    r98 = fmaf(r98, r38, r86 * r8);
    r98 = fmaf(r98, r40, r81 * r84);
    r8 = fmaf(r98, r64, r98 * r63);
    r24 = r0 * r59;
    r24 = r24 * r98;
    r24 = fmaf(r95, r24, r8 * r62);
    r8 = r0 * r58;
    r8 = r8 * r98;
    r8 = fmaf(r95, r8, r24 * r62);
    r24 = r0 * r8;
    r24 = r24 * r66;
    r73 = fmaf(r73, r83, r60 * r24);
    r24 = r98 * r60;
    r24 = r24 * r56;
    r73 = fmaf(r67, r24, r73);
    r10 = r81 * r60;
    r73 = fmaf(r50, r10, r73);
    r65 = r68 * r60;
    r73 = fmaf(r99, r65, r73);
    r65 = r41 * r0;
    r65 = r65 * r34;
    r34 = r68 * r1;
    r34 = fmaf(r99, r34, r67 * r65);
    r65 = r98 * r1;
    r65 = r65 * r56;
    r34 = fmaf(r67, r65, r34);
    r10 = r81 * r1;
    r34 = fmaf(r50, r10, r34);
    r24 = r0 * r8;
    r24 = r24 * r66;
    r34 = fmaf(r1, r24, r34);
    r24 = r30 * r47;
    r10 = r30 * r31;
    r10 = fmaf(r6, r10, r5 * r24);
    r24 = r30 * r57;
    r10 = fmaf(r7, r24, r10);
    r24 = r7 * r10;
    r24 = fmaf(r57, r38, r86 * r24);
    r65 = r6 * r6;
    r102 = r10 * r93;
    r72 = r30 * r47;
    r72 = r72 * r5;
    r72 = fmaf(r39, r72, r102 * r65);
    r65 = r5 * r5;
    r72 = fmaf(r102, r65, r72);
    r102 = r30 * r31;
    r102 = r102 * r6;
    r72 = fmaf(r39, r102, r72);
    r24 = fmaf(r72, r84, r24 * r40);
    r102 = r24 * r60;
    r102 = r102 * r56;
    r65 = r72 * r60;
    r65 = fmaf(r50, r65, r67 * r102);
    r102 = r0 * r59;
    r102 = r102 * r24;
    r70 = fmaf(r24, r63, r24 * r64);
    r70 = fmaf(r70, r62, r95 * r102);
    r102 = r0 * r58;
    r102 = r102 * r24;
    r102 = fmaf(r95, r102, r70 * r62);
    r70 = r0 * r102;
    r70 = r70 * r66;
    r65 = fmaf(r60, r70, r65);
    r9 = r10 * r60;
    r65 = fmaf(r99, r9, r65);
    r65 = fmaf(r47, r83, r65);
    r9 = r24 * r1;
    r9 = r9 * r56;
    r70 = r72 * r1;
    r70 = fmaf(r50, r70, r67 * r9);
    r9 = r10 * r1;
    r70 = fmaf(r99, r9, r70);
    r77 = r0 * r102;
    r77 = r77 * r66;
    r70 = fmaf(r1, r77, r70);
    r89 = r41 * r31;
    r89 = r89 * r0;
    r70 = fmaf(r67, r89, r70);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r73, r34,
        r65, r70);
    r89 = r6 * r6;
    r77 = r30 * r43;
    r9 = r30 * r45;
    r9 = fmaf(r6, r9, r5 * r77);
    r77 = r30 * r44;
    r9 = fmaf(r7, r77, r9);
    r89 = r89 * r9;
    r77 = r30 * r43;
    r77 = r77 * r5;
    r77 = fmaf(r39, r77, r93 * r89);
    r89 = r30 * r45;
    r89 = r89 * r6;
    r77 = fmaf(r39, r89, r77);
    r88 = r5 * r5;
    r88 = r88 * r9;
    r77 = fmaf(r93, r88, r77);
    r88 = r77 * r60;
    r89 = r7 * r9;
    r89 = fmaf(r44, r38, r86 * r89);
    r89 = fmaf(r89, r40, r77 * r84);
    r22 = r89 * r60;
    r22 = r22 * r56;
    r22 = fmaf(r67, r22, r50 * r88);
    r88 = r9 * r60;
    r22 = fmaf(r99, r88, r22);
    r92 = r0 * r58;
    r92 = r92 * r89;
    r80 = r0 * r59;
    r80 = r80 * r89;
    r90 = fmaf(r89, r64, r89 * r63);
    r90 = fmaf(r90, r62, r95 * r80);
    r90 = fmaf(r90, r62, r95 * r92);
    r92 = r0 * r90;
    r92 = r92 * r66;
    r22 = fmaf(r60, r92, r22);
    r22 = fmaf(r43, r83, r22);
    r92 = r41 * r45;
    r92 = r92 * r0;
    r88 = r9 * r1;
    r88 = fmaf(r99, r88, r67 * r92);
    r92 = r89 * r1;
    r92 = r92 * r56;
    r88 = fmaf(r67, r92, r88);
    r80 = r77 * r1;
    r88 = fmaf(r50, r80, r88);
    r74 = r0 * r90;
    r74 = r74 * r66;
    r88 = fmaf(r1, r74, r88);
    r74 = r5 * r5;
    r80 = r30 * r42;
    r92 = r30 * r53;
    r92 = fmaf(r6, r92, r5 * r80);
    r80 = r30 * r46;
    r92 = fmaf(r7, r80, r92);
    r74 = r74 * r92;
    r80 = r6 * r6;
    r80 = r80 * r92;
    r80 = fmaf(r93, r80, r93 * r74);
    r74 = r30 * r42;
    r74 = r74 * r5;
    r80 = fmaf(r39, r74, r80);
    r103 = r30 * r53;
    r103 = r103 * r6;
    r80 = fmaf(r39, r103, r80);
    r103 = r80 * r60;
    r103 = fmaf(r50, r103, r42 * r83);
    r74 = r7 * r92;
    r74 = fmaf(r46, r38, r86 * r74);
    r74 = fmaf(r74, r40, r80 * r84);
    r94 = r74 * r60;
    r94 = r94 * r56;
    r103 = fmaf(r67, r94, r103);
    r71 = r0 * r58;
    r71 = r71 * r74;
    r76 = r0 * r59;
    r76 = r76 * r74;
    r75 = fmaf(r74, r63, r74 * r64);
    r75 = fmaf(r75, r62, r95 * r76);
    r75 = fmaf(r75, r62, r95 * r71);
    r71 = r0 * r75;
    r71 = r71 * r66;
    r103 = fmaf(r60, r71, r103);
    r76 = r92 * r60;
    r103 = fmaf(r99, r76, r103);
    r76 = r41 * r53;
    r76 = r76 * r0;
    r71 = r80 * r1;
    r71 = fmaf(r50, r71, r67 * r76);
    r76 = r92 * r1;
    r71 = fmaf(r99, r76, r71);
    r94 = r0 * r75;
    r94 = r94 * r66;
    r71 = fmaf(r1, r94, r71);
    r21 = r74 * r1;
    r21 = r21 * r56;
    r71 = fmaf(r67, r21, r71);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r22, r88,
        r103, r71);
    r21 = r4 * r3;
    r94 = r4 * r2;
    r94 = fmaf(r91, r94, r97 * r21);
    r21 = r4 * r3;
    r76 = r4 * r2;
    r76 = fmaf(r101, r76, r78 * r21);
    r21 = r4 * r2;
    r104 = r4 * r3;
    r104 = fmaf(r34, r104, r73 * r21);
    r21 = r4 * r3;
    r105 = r4 * r2;
    r105 = fmaf(r65, r105, r70 * r21);
    WriteSum4<float, float>((float *)inout_shared, r94, r76, r104, r105);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r105 = r4 * r2;
    r104 = r4 * r3;
    r104 = fmaf(r88, r104, r22 * r105);
    r105 = r4 * r3;
    r76 = r4 * r2;
    r76 = fmaf(r103, r76, r71 * r105);
    WriteSum2<float, float>((float *)inout_shared, r104, r76);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r76 = fmaf(r91, r91, r97 * r97);
    r104 = fmaf(r101, r101, r78 * r78);
    r105 = fmaf(r73, r73, r34 * r34);
    r94 = fmaf(r65, r65, r70 * r70);
    WriteSum4<float, float>((float *)inout_shared, r76, r104, r105, r94);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r94 = fmaf(r22, r22, r88 * r88);
    r105 = fmaf(r71, r71, r103 * r103);
    WriteSum2<float, float>((float *)inout_shared, r94, r105);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r105 = fmaf(r91, r101, r97 * r78);
    r94 = fmaf(r97, r34, r91 * r73);
    r104 = fmaf(r91, r65, r97 * r70);
    r76 = fmaf(r97, r88, r91 * r22);
    WriteSum4<float, float>((float *)inout_shared, r105, r94, r104, r76);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r97 = fmaf(r97, r71, r91 * r103);
    r91 = fmaf(r101, r73, r78 * r34);
    r76 = fmaf(r101, r65, r78 * r70);
    r104 = fmaf(r78, r88, r101 * r22);
    WriteSum4<float, float>((float *)inout_shared, r97, r91, r76, r104);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r78 = fmaf(r78, r71, r101 * r103);
    r101 = fmaf(r73, r65, r34 * r70);
    r104 = fmaf(r73, r22, r34 * r88);
    r73 = fmaf(r73, r103, r34 * r71);
    WriteSum4<float, float>((float *)inout_shared, r78, r101, r104, r73);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r73 = fmaf(r70, r88, r65 * r22);
    r65 = fmaf(r65, r103, r70 * r71);
    r103 = fmaf(r22, r103, r88 * r71);
    WriteSum3<float, float>((float *)inout_shared, r73, r65, r103);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r103 = r5 * r0;
    r103 = r103 * r67;
    r65 = r6 * r0;
    r65 = r65 * r67;
    r73 = r66 * r85;
    r73 = r73 * r60;
    r22 = r66 * r85;
    r22 = r22 * r1;
    WriteIdx4<1024, float, float, float4>(
        out_focal_and_extra_jac, 0 * out_focal_and_extra_jac_num_alloc,
        global_thread_idx, r103, r65, r73, r22);
    r22 = r66 * r60;
    r73 = r62 * r62;
    r65 = r0 * r73;
    r22 = r22 * r65;
    r103 = r66 * r1;
    r103 = r103 * r65;
    r71 = r66 * r60;
    r88 = r85 * r85;
    r70 = r0 * r88;
    r71 = r71 * r70;
    r104 = r66 * r1;
    r104 = r104 * r70;
    WriteIdx4<1024, float, float, float4>(
        out_focal_and_extra_jac, 4 * out_focal_and_extra_jac_num_alloc,
        global_thread_idx, r22, r103, r71, r104);
    r104 = r66 * r60;
    r71 = r73 * r73;
    r103 = r0 * r71;
    r104 = r104 * r103;
    r22 = r66 * r1;
    r22 = r22 * r103;
    WriteIdx2<1024, float, float, float2>(out_focal_and_extra_jac,
                                          8 * out_focal_and_extra_jac_num_alloc,
                                          global_thread_idx, r104, r22);
    r22 = r4 * r5;
    r22 = r22 * r0;
    r22 = r22 * r2;
    r22 = r22 * r67;
    r104 = r4 * r6;
    r104 = r104 * r0;
    r104 = r104 * r3;
    r104 = r104 * r67;
    r101 = r4 * r3;
    r101 = r101 * r66;
    r101 = r101 * r85;
    r78 = r4 * r2;
    r78 = r78 * r66;
    r78 = r78 * r85;
    r78 = fmaf(r60, r78, r1 * r101);
    r101 = r4 * r3;
    r101 = r101 * r66;
    r101 = r101 * r1;
    r85 = r4 * r2;
    r85 = r85 * r66;
    r85 = r85 * r60;
    r85 = fmaf(r65, r85, r65 * r101);
    WriteSum4<float, float>((float *)inout_shared, r22, r104, r78, r85);
  };
  FlushSumShared<4, float>(out_focal_and_extra_njtr,
                           0 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r85 = r4 * r3;
    r85 = r85 * r66;
    r85 = r85 * r1;
    r78 = r4 * r2;
    r78 = r78 * r66;
    r78 = r78 * r60;
    r78 = fmaf(r70, r78, r70 * r85);
    r70 = r4 * r2;
    r70 = r70 * r66;
    r70 = r70 * r60;
    r70 = fmaf(r103, r70, r103 * r85);
    WriteSum2<float, float>((float *)inout_shared, r78, r70);
  };
  FlushSumShared<2, float>(out_focal_and_extra_njtr,
                           4 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r70 = r5 * r5;
    r48 = 1.0 / r48;
    r78 = r39 * r48;
    r70 = r70 * r11;
    r70 = r70 * r11;
    r70 = r70 * r62;
    r70 = r70 * r78;
    r85 = r6 * r6;
    r85 = r85 * r11;
    r85 = r85 * r11;
    r85 = r85 * r62;
    r85 = r85 * r78;
    r104 = r88 * r78;
    r22 = r6 * r1;
    r101 = r41 * r22;
    r65 = r54 * r88;
    r34 = r5 * r60;
    r65 = r65 * r78;
    r65 = fmaf(r34, r65, r101 * r104);
    r49 = r49 * r39;
    r104 = r54 * r54;
    r76 = r0 * r103;
    r49 = r49 * r48;
    r49 = r49 * r104;
    r49 = r49 * r76;
    r76 = r0 * r78;
    r76 = r76 * r103;
    r103 = r76 * r101;
    r104 = r49 + r103;
    WriteSum4<float, float>((float *)inout_shared, r70, r85, r65, r104);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_diag,
                           0 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r65 = r0 * r0;
    r65 = r65 * r62;
    r85 = fmaf(r65, r49, r65 * r103);
    r70 = r0 * r0;
    r48 = r0 * r0;
    r48 = r48 * r65;
    r70 = r70 * r48;
    r70 = fmaf(r49, r70, r103 * r70);
    WriteSum2<float, float>((float *)inout_shared, r85, r70);
  };
  FlushSumShared<2, float>(out_focal_and_extra_precond_diag,
                           4 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r70 = 0.00000000000000000e+00;
    r65 = r11 * r78;
    r91 = r34 * r65;
    r97 = r73 * r91;
    r94 = r88 * r91;
    r91 = r71 * r91;
    WriteSum4<float, float>((float *)inout_shared, r70, r97, r94, r91);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           0 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r91 = r76 * r34;
    r91 = r11 * r91;
    r73 = r73 * r22;
    r73 = r73 * r65;
    r94 = r88 * r22;
    r94 = r94 * r65;
    r97 = r71 * r22;
    r97 = r97 * r65;
    WriteSum4<float, float>((float *)inout_shared, r91, r73, r94, r97);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           4 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r76 = r11 * r76;
    r76 = r76 * r22;
    r22 = r71 * r78;
    r11 = r54 * r71;
    r11 = r11 * r78;
    r11 = fmaf(r34, r11, r101 * r22);
    r22 = fmaf(r62, r49, r62 * r103);
    WriteSum4<float, float>((float *)inout_shared, r76, r11, r104, r22);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           8 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r48 = fmaf(r49, r48, r48 * r103);
    WriteSum3<float, float>((float *)inout_shared, r22, r85, r48);
  };
  FlushSumShared<3, float>(out_focal_and_extra_precond_tril,
                           12 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r48 = r30 * r51;
    r48 = r48 * r6;
    r85 = r6 * r6;
    r22 = r30 * r27;
    r49 = r30 * r51;
    r49 = fmaf(r6, r49, r5 * r22);
    r22 = r30 * r36;
    r49 = fmaf(r7, r22, r49);
    r85 = r85 * r49;
    r85 = fmaf(r93, r85, r39 * r48);
    r48 = r30 * r27;
    r48 = r48 * r5;
    r85 = fmaf(r39, r48, r85);
    r22 = r5 * r5;
    r22 = r22 * r49;
    r85 = fmaf(r93, r22, r85);
    r22 = r85 * r60;
    r48 = r7 * r49;
    r48 = fmaf(r36, r38, r86 * r48);
    r48 = fmaf(r85, r84, r48 * r40);
    r103 = r48 * r60;
    r103 = r103 * r56;
    r103 = fmaf(r67, r103, r50 * r22);
    r22 = r49 * r99;
    r104 = r0 * r58;
    r104 = r104 * r48;
    r11 = fmaf(r48, r63, r48 * r64);
    r76 = r0 * r59;
    r76 = r76 * r48;
    r76 = fmaf(r95, r76, r11 * r62);
    r76 = fmaf(r76, r62, r95 * r104);
    r104 = r0 * r76;
    r104 = r104 * r66;
    r103 = fmaf(r60, r104, r103);
    r103 = fmaf(r60, r22, r103);
    r103 = fmaf(r27, r83, r103);
    r104 = r85 * r1;
    r11 = r48 * r1;
    r11 = r11 * r56;
    r11 = fmaf(r67, r11, r50 * r104);
    r104 = r41 * r51;
    r104 = r104 * r0;
    r11 = fmaf(r67, r104, r11);
    r34 = r0 * r76;
    r34 = r34 * r66;
    r11 = fmaf(r1, r34, r11);
    r11 = fmaf(r1, r22, r11);
    r22 = r30 * r26;
    r34 = r30 * r52;
    r34 = fmaf(r7, r34, r6 * r22);
    r22 = r30 * r35;
    r34 = fmaf(r5, r22, r34);
    r22 = r34 * r60;
    r104 = r30 * r26;
    r104 = r104 * r6;
    r101 = r6 * r6;
    r101 = r101 * r34;
    r101 = fmaf(r93, r101, r39 * r104);
    r104 = r30 * r35;
    r104 = r104 * r5;
    r101 = fmaf(r39, r104, r101);
    r97 = r5 * r5;
    r97 = r97 * r34;
    r101 = fmaf(r93, r97, r101);
    r97 = r101 * r60;
    r97 = fmaf(r50, r97, r99 * r22);
    r22 = r7 * r34;
    r22 = fmaf(r86, r22, r52 * r38);
    r22 = fmaf(r101, r84, r22 * r40);
    r104 = fmaf(r22, r63, r22 * r64);
    r94 = r0 * r59;
    r94 = r94 * r22;
    r94 = fmaf(r95, r94, r104 * r62);
    r104 = r0 * r58;
    r104 = r104 * r22;
    r104 = fmaf(r95, r104, r94 * r62);
    r94 = r0 * r104;
    r94 = r94 * r66;
    r97 = fmaf(r60, r94, r97);
    r73 = r22 * r60;
    r73 = r73 * r56;
    r97 = fmaf(r67, r73, r97);
    r97 = fmaf(r35, r83, r97);
    r73 = r0 * r104;
    r73 = r73 * r66;
    r94 = r41 * r26;
    r94 = r94 * r0;
    r94 = fmaf(r67, r94, r1 * r73);
    r73 = r101 * r1;
    r94 = fmaf(r50, r73, r94);
    r91 = r22 * r1;
    r91 = r91 * r56;
    r94 = fmaf(r67, r91, r94);
    r65 = r34 * r1;
    r94 = fmaf(r99, r65, r94);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r103,
        r11, r97, r94);
    r65 = r0 * r59;
    r91 = r30 * r37;
    r73 = r30 * r29;
    r73 = fmaf(r7, r73, r5 * r91);
    r91 = r30 * r55;
    r73 = fmaf(r6, r91, r73);
    r91 = r7 * r73;
    r38 = fmaf(r29, r38, r86 * r91);
    r91 = r6 * r6;
    r91 = r91 * r73;
    r86 = r30 * r37;
    r86 = r86 * r5;
    r86 = fmaf(r39, r86, r93 * r91);
    r91 = r30 * r55;
    r91 = r91 * r6;
    r86 = fmaf(r39, r91, r86);
    r39 = r5 * r5;
    r39 = r39 * r73;
    r86 = fmaf(r93, r39, r86);
    r84 = fmaf(r86, r84, r38 * r40);
    r65 = r65 * r84;
    r64 = fmaf(r84, r64, r84 * r63);
    r64 = fmaf(r64, r62, r95 * r65);
    r65 = r0 * r58;
    r65 = r65 * r84;
    r65 = fmaf(r95, r65, r64 * r62);
    r62 = r0 * r65;
    r62 = r62 * r66;
    r64 = r73 * r60;
    r64 = fmaf(r99, r64, r60 * r62);
    r50 = r86 * r50;
    r86 = r84 * r60;
    r86 = r86 * r56;
    r64 = fmaf(r67, r86, r64);
    r64 = fmaf(r60, r50, r64);
    r64 = fmaf(r37, r83, r64);
    r86 = r84 * r1;
    r86 = r86 * r56;
    r86 = fmaf(r67, r86, r1 * r50);
    r50 = r73 * r1;
    r86 = fmaf(r99, r50, r86);
    r99 = r41 * r55;
    r99 = r99 * r0;
    r86 = fmaf(r67, r99, r86);
    r67 = r0 * r65;
    r67 = r67 * r66;
    r86 = fmaf(r1, r67, r86);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r64, r86);
    r67 = r4 * r3;
    r99 = r4 * r2;
    r99 = fmaf(r103, r99, r11 * r67);
    r67 = r4 * r3;
    r50 = r4 * r2;
    r50 = fmaf(r97, r50, r94 * r67);
    r67 = r4 * r3;
    r66 = r4 * r2;
    r66 = fmaf(r64, r66, r86 * r67);
    WriteSum3<float, float>((float *)inout_shared, r99, r50, r66);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r66 = fmaf(r103, r103, r11 * r11);
    r50 = fmaf(r97, r97, r94 * r94);
    r99 = fmaf(r64, r64, r86 * r86);
    WriteSum3<float, float>((float *)inout_shared, r66, r50, r99);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r99 = fmaf(r103, r97, r11 * r94);
    r11 = fmaf(r11, r86, r103 * r64);
    r86 = fmaf(r94, r86, r97 * r64);
    WriteSum3<float, float>((float *)inout_shared, r99, r11, r86);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
}

void OpencvFisheyeSplitFixedPrincipalPointResJac(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
    SharedIndex *focal_and_extra_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *principal_point,
    unsigned int principal_point_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *out_pose_jac,
    unsigned int out_pose_jac_num_alloc, float *const out_pose_njtr,
    unsigned int out_pose_njtr_num_alloc, float *const out_pose_precond_diag,
    unsigned int out_pose_precond_diag_num_alloc,
    float *const out_pose_precond_tril,
    unsigned int out_pose_precond_tril_num_alloc,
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
  OpencvFisheyeSplitFixedPrincipalPointResJacKernel<<<n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, focal_and_extra, focal_and_extra_num_alloc,
      focal_and_extra_indices, point, point_num_alloc, point_indices, pixel,
      pixel_num_alloc, principal_point, principal_point_num_alloc, out_res,
      out_res_num_alloc, out_pose_jac, out_pose_jac_num_alloc, out_pose_njtr,
      out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, out_focal_and_extra_jac,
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