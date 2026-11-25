#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
        float *pixel, unsigned int pixel_num_alloc, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc, float *principal_point,
        unsigned int principal_point_num_alloc, float *out_res,
        unsigned int out_res_num_alloc, float *const out_rTr,
        float *out_pose_jac, unsigned int out_pose_jac_num_alloc,
        float *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
        float *const out_pose_precond_diag,
        unsigned int out_pose_precond_diag_num_alloc,
        float *const out_pose_precond_tril,
        unsigned int out_pose_precond_tril_num_alloc, float *out_point_jac,
        unsigned int out_point_jac_num_alloc, float *const out_point_njtr,
        unsigned int out_point_njtr_num_alloc,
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
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75,
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90,
      r91, r92, r93, r94, r95, r96, r97, r98, r99, r100, r101, r102, r103, r104,
      r105, r106, r107, r108, r109, r110, r111;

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
    r49 = fmaf(r5, r5, r0);
    r50 = r23 * r30;
    r50 = fmaf(r33, r50, r31);
    r6 = fmaf(r8, r50, r6);
    r31 = r19 * r20;
    r31 = fmaf(r30, r31, r44);
    r45 = r11 + r45;
    r44 = r17 * r17;
    r44 = r44 * r12;
    r45 = r45 + r44;
    r51 = r18 * r19;
    r51 = r51 * r30;
    r52 = r17 * r20;
    r52 = fmaf(r12, r52, r51);
    r53 = r23 * r30;
    r53 = r53 * r28;
    r54 = fmaf(r32, r34, r53);
    r26 = r11 + r26;
    r55 = r12 * r32;
    r55 = r55 * r32;
    r26 = r26 + r55;
    r6 = fmaf(r38, r31, r6);
    r6 = fmaf(r39, r45, r6);
    r6 = fmaf(r40, r52, r6);
    r6 = fmaf(r10, r54, r6);
    r6 = fmaf(r9, r26, r6);
    r36 = fmaf(r28, r34, r36);
    r7 = fmaf(r8, r36, r7);
    r56 = r18 * r20;
    r56 = fmaf(r12, r56, r41);
    r46 = r44 + r46;
    r44 = r17 * r20;
    r44 = fmaf(r30, r44, r51);
    r51 = r30 * r32;
    r51 = fmaf(r33, r51, r53);
    r29 = r11 + r29;
    r29 = r29 + r55;
    r7 = fmaf(r38, r56, r7);
    r7 = fmaf(r40, r46, r7);
    r7 = fmaf(r39, r44, r7);
    r7 = fmaf(r9, r51, r7);
    r7 = fmaf(r10, r29, r7);
    r49 = fmaf(r6, r6, r49);
    r49 = fmaf(r7, r7, r49);
    r39 = 1.0 / r49;
    r48 = fmaf(r39, r48, r0);
    r40 = r6 * r6;
    r48 = fmaf(r39, r40, r48);
    r40 = sqrtf(r48);
    r38 = rsqrtf(r49);
    r55 = r7 * r38;
    r0 = copysignf(r0, r55);
    r55 = r0 + r55;
    r0 = atan2f(r40, r55);
    r53 = r0 * r0;
    ReadIdx4<1024, float, float, float4>(focal_and_extra,
                                         0 * focal_and_extra_num_alloc,
                                         global_thread_idx, r41, r57, r58, r59);
    r60 = r0 * r0;
    r61 = r0 * r0;
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         4 * focal_and_extra_num_alloc,
                                         global_thread_idx, r62, r63);
    r64 = r63 * r0;
    r64 = fmaf(r0, r64, r62);
    r61 = fmaf(r64, r61, r59);
    r60 = fmaf(r61, r60, r58);
    r53 = fmaf(r60, r53, r11);
    r11 = r0 * r53;
    r58 = rsqrtf(r48);
    r59 = r38 * r58;
    r62 = r41 * r5;
    r65 = r59 * r62;
    r2 = fmaf(r11, r65, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r11 * r59;
    r66 = r57 * r6;
    r3 = fmaf(r66, r1, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r1 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r1 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r1 = r30 * r33;
    r67 = 5.00000000000000000e-01;
    r68 = fmaf(r67, r22, r67 * r21);
    r69 = -5.00000000000000000e-01;
    r68 = fmaf(r69, r25, r68);
    r68 = fmaf(r67, r24, r68);
    r70 = r13 * r20;
    r71 = r16 * r17;
    r71 = fmaf(r69, r71, r69 * r70);
    r70 = r15 * r18;
    r71 = fmaf(r69, r70, r71);
    r72 = r14 * r19;
    r71 = fmaf(r67, r72, r71);
    r72 = r28 * r71;
    r1 = fmaf(r30, r72, r68 * r1);
    r70 = r30 * r32;
    r73 = r14 * r20;
    r74 = r15 * r17;
    r74 = fmaf(r67, r74, r69 * r73);
    r73 = r16 * r18;
    r74 = fmaf(r69, r73, r74);
    r75 = r13 * r19;
    r74 = fmaf(r69, r75, r74);
    r75 = r23 * r30;
    r73 = r16 * r20;
    r76 = r13 * r17;
    r76 = fmaf(r69, r76, r67 * r73);
    r73 = r14 * r18;
    r76 = fmaf(r69, r73, r76);
    r77 = r15 * r19;
    r76 = fmaf(r69, r77, r76);
    r75 = r75 * r76;
    r70 = fmaf(r74, r70, r75);
    r1 = r1 + r70;
    r77 = r30 * r28;
    r77 = r77 * r76;
    r73 = r30 * r32;
    r73 = r73 * r68;
    r78 = r77 + r73;
    r79 = r12 * r23;
    r78 = fmaf(r71, r79, r78);
    r78 = fmaf(r74, r34, r78);
    r78 = fmaf(r9, r78, r10 * r1);
    r1 = r28 * r68;
    r79 = -4.00000000000000000e+00;
    r1 = r1 * r79;
    r80 = r23 * r74;
    r81 = r79 * r80;
    r82 = r1 + r81;
    r78 = fmaf(r8, r82, r78);
    r82 = r41 * r78;
    r82 = r82 * r11;
    r83 = r67 * r58;
    r84 = 1.0 / r55;
    r83 = r83 * r84;
    r84 = r30 * r5;
    r85 = r30 * r6;
    r86 = r12 * r32;
    r87 = r76 * r34;
    r86 = fmaf(r71, r86, r87);
    r88 = r30 * r28;
    r88 = r88 * r74;
    r89 = r23 * r30;
    r89 = fmaf(r68, r89, r88);
    r86 = r86 + r89;
    r90 = r32 * r79;
    r91 = r76 * r90;
    r81 = r81 + r91;
    r81 = fmaf(r9, r81, r10 * r86);
    r86 = r30 * r33;
    r86 = fmaf(r74, r86, r73);
    r73 = r23 * r30;
    r73 = fmaf(r71, r73, r77);
    r86 = r86 + r73;
    r81 = fmaf(r8, r86, r81);
    r85 = fmaf(r81, r85, r78 * r84);
    r84 = r30 * r7;
    r86 = r30 * r32;
    r86 = r86 * r71;
    r77 = r30 * r33;
    r77 = r77 * r76;
    r92 = r86 + r77;
    r89 = r89 + r92;
    r68 = fmaf(r68, r34, r12 * r72);
    r68 = r68 + r70;
    r68 = fmaf(r8, r68, r9 * r89);
    r91 = r1 + r91;
    r68 = fmaf(r10, r91, r68);
    r85 = fmaf(r68, r84, r85);
    r84 = r5 * r5;
    r91 = r49 * r49;
    r1 = 1.0 / r91;
    r1 = r4 * r1;
    r84 = r84 * r1;
    r89 = r30 * r6;
    r89 = r89 * r81;
    r89 = fmaf(r39, r89, r85 * r84);
    r93 = r6 * r6;
    r93 = r93 * r1;
    r1 = r30 * r5;
    r1 = r1 * r78;
    r89 = fmaf(r39, r1, r89);
    r89 = fmaf(r85, r93, r89);
    r40 = r4 * r40;
    r55 = r55 * r55;
    r1 = 1.0 / r55;
    r40 = r40 * r1;
    r1 = r7 * r69;
    r91 = r49 * r91;
    r91 = rsqrtf(r91);
    r1 = r1 * r85;
    r68 = fmaf(r68, r38, r91 * r1);
    r68 = fmaf(r68, r40, r89 * r83);
    r1 = r53 * r68;
    r49 = r55 + r48;
    r49 = 1.0 / r49;
    r55 = r49 * r55;
    r1 = r1 * r55;
    r1 = fmaf(r65, r1, r59 * r82);
    r82 = r48 * r48;
    r82 = r48 * r82;
    r82 = rsqrtf(r82);
    r82 = r38 * r82;
    r48 = r69 * r11;
    r82 = r82 * r48;
    r49 = r62 * r82;
    r94 = r0 * r0;
    r95 = r0 * r0;
    r96 = r63 * r0;
    r97 = r30 * r0;
    r97 = r97 * r55;
    r96 = r96 * r0;
    r96 = r96 * r97;
    r98 = r64 * r68;
    r98 = fmaf(r97, r98, r68 * r96);
    r99 = r61 * r68;
    r99 = fmaf(r97, r99, r98 * r95);
    r95 = r60 * r68;
    r95 = fmaf(r97, r95, r99 * r94);
    r94 = r0 * r95;
    r1 = fmaf(r65, r94, r1);
    r99 = r85 * r62;
    r58 = r58 * r91;
    r58 = r58 * r48;
    r1 = fmaf(r58, r99, r1);
    r1 = fmaf(r89, r49, r1);
    r99 = r85 * r66;
    r94 = r0 * r95;
    r94 = r94 * r59;
    r94 = fmaf(r66, r94, r58 * r99);
    r99 = r89 * r66;
    r94 = fmaf(r82, r99, r94);
    r48 = r57 * r81;
    r48 = r48 * r11;
    r94 = fmaf(r59, r48, r94);
    r98 = r53 * r59;
    r98 = r98 * r55;
    r98 = r98 * r66;
    r94 = fmaf(r68, r98, r94);
    r77 = r88 + r77;
    r88 = r23 * r30;
    r22 = fmaf(r69, r22, r69 * r21);
    r22 = fmaf(r67, r25, r22);
    r22 = fmaf(r69, r24, r22);
    r88 = r88 * r22;
    r24 = r30 * r32;
    r25 = r13 * r20;
    r21 = r16 * r17;
    r21 = fmaf(r67, r21, r67 * r25);
    r25 = r15 * r18;
    r21 = fmaf(r67, r25, r21);
    r48 = r14 * r19;
    r21 = fmaf(r69, r48, r21);
    r24 = fmaf(r21, r24, r88);
    r77 = r77 + r24;
    r48 = r28 * r76;
    r48 = r48 * r79;
    r25 = r23 * r79;
    r25 = r25 * r21;
    r99 = r48 + r25;
    r99 = fmaf(r8, r99, r10 * r77);
    r77 = fmaf(r21, r34, r12 * r80);
    r100 = r30 * r32;
    r100 = r100 * r76;
    r101 = r30 * r28;
    r101 = fmaf(r22, r101, r100);
    r77 = r77 + r101;
    r99 = fmaf(r9, r77, r99);
    r77 = r41 * r99;
    r77 = r77 * r11;
    r102 = r30 * r5;
    r102 = r102 * r99;
    r103 = r30 * r6;
    r104 = r12 * r32;
    r104 = fmaf(r74, r104, r75);
    r75 = r30 * r28;
    r75 = r75 * r21;
    r104 = r104 + r75;
    r104 = fmaf(r22, r34, r104);
    r105 = r30 * r33;
    r80 = fmaf(r30, r80, r21 * r105);
    r80 = r80 + r101;
    r80 = fmaf(r8, r80, r10 * r104);
    r104 = r22 * r90;
    r25 = r25 + r104;
    r80 = fmaf(r9, r25, r80);
    r25 = r30 * r5;
    r25 = fmaf(r99, r25, r80 * r103);
    r103 = r30 * r7;
    r105 = r12 * r28;
    r105 = fmaf(r74, r105, r87);
    r105 = r105 + r24;
    r24 = r30 * r33;
    r24 = fmaf(r22, r24, r75);
    r24 = r24 + r70;
    r24 = fmaf(r9, r24, r8 * r105);
    r104 = r48 + r104;
    r24 = fmaf(r10, r104, r24);
    r25 = fmaf(r24, r103, r25);
    r102 = fmaf(r25, r93, r39 * r102);
    r103 = r30 * r6;
    r103 = r103 * r80;
    r102 = fmaf(r39, r103, r102);
    r102 = fmaf(r25, r84, r102);
    r77 = fmaf(r102, r49, r59 * r77);
    r103 = r7 * r69;
    r103 = r103 * r25;
    r103 = fmaf(r91, r103, r24 * r38);
    r103 = fmaf(r102, r83, r103 * r40);
    r24 = r53 * r103;
    r24 = r24 * r55;
    r77 = fmaf(r65, r24, r77);
    r104 = r60 * r103;
    r48 = r0 * r0;
    r105 = r0 * r0;
    r70 = r64 * r103;
    r70 = fmaf(r97, r70, r103 * r96);
    r75 = r61 * r103;
    r75 = fmaf(r97, r75, r70 * r105);
    r48 = fmaf(r75, r48, r97 * r104);
    r104 = r0 * r48;
    r77 = fmaf(r65, r104, r77);
    r75 = r25 * r62;
    r77 = fmaf(r58, r75, r77);
    r75 = r25 * r66;
    r75 = fmaf(r103, r98, r58 * r75);
    r104 = r57 * r80;
    r104 = r104 * r11;
    r75 = fmaf(r59, r104, r75);
    r24 = r102 * r66;
    r75 = fmaf(r82, r24, r75);
    r105 = r0 * r48;
    r105 = r105 * r59;
    r75 = fmaf(r66, r105, r75);
    WriteIdx4<1024, float, float, float4>(out_pose_jac,
                                          0 * out_pose_jac_num_alloc,
                                          global_thread_idx, r1, r94, r77, r75);
    r105 = r0 * r0;
    r24 = r0 * r0;
    r104 = r30 * r7;
    r70 = r14 * r20;
    r74 = r15 * r17;
    r74 = fmaf(r69, r74, r67 * r70);
    r70 = r16 * r18;
    r74 = fmaf(r67, r70, r74);
    r21 = r13 * r19;
    r74 = fmaf(r67, r21, r74);
    r90 = r74 * r90;
    r72 = r79 * r72;
    r21 = r90 + r72;
    r70 = r23 * r30;
    r70 = r70 * r74;
    r100 = r100 + r70;
    r67 = r12 * r28;
    r100 = fmaf(r22, r67, r100);
    r100 = fmaf(r71, r34, r100);
    r100 = fmaf(r8, r100, r10 * r21);
    r21 = r30 * r32;
    r67 = r30 * r33;
    r67 = fmaf(r74, r67, r22 * r21);
    r67 = r67 + r73;
    r100 = fmaf(r9, r67, r100);
    r67 = r30 * r6;
    r21 = r30 * r28;
    r21 = r21 * r74;
    r88 = r88 + r21;
    r88 = r88 + r92;
    r92 = r12 * r32;
    r34 = fmaf(r74, r34, r22 * r92);
    r34 = r34 + r73;
    r34 = fmaf(r10, r34, r8 * r88);
    r76 = r23 * r76;
    r76 = r76 * r79;
    r90 = r76 + r90;
    r34 = fmaf(r9, r90, r34);
    r67 = fmaf(r34, r67, r100 * r104);
    r104 = r30 * r5;
    r21 = r86 + r21;
    r86 = r12 * r23;
    r21 = fmaf(r22, r86, r21);
    r21 = r21 + r87;
    r72 = r76 + r72;
    r72 = fmaf(r8, r72, r9 * r21);
    r8 = r30 * r33;
    r8 = fmaf(r71, r8, r70);
    r8 = r8 + r101;
    r72 = fmaf(r10, r8, r72);
    r67 = fmaf(r72, r104, r67);
    r104 = fmaf(r67, r84, r67 * r93);
    r8 = r30 * r6;
    r8 = r8 * r34;
    r104 = fmaf(r39, r8, r104);
    r10 = r30 * r5;
    r10 = r10 * r72;
    r104 = fmaf(r39, r10, r104);
    r10 = r7 * r69;
    r10 = r10 * r67;
    r100 = fmaf(r100, r38, r91 * r10);
    r100 = fmaf(r100, r40, r104 * r83);
    r10 = r64 * r100;
    r10 = fmaf(r100, r96, r97 * r10);
    r8 = r61 * r100;
    r8 = fmaf(r97, r8, r10 * r24);
    r24 = r60 * r100;
    r24 = fmaf(r97, r24, r8 * r105);
    r105 = r0 * r24;
    r8 = r41 * r72;
    r8 = r8 * r11;
    r8 = fmaf(r59, r8, r65 * r105);
    r105 = r53 * r100;
    r105 = r105 * r55;
    r8 = fmaf(r65, r105, r8);
    r10 = r67 * r62;
    r8 = fmaf(r58, r10, r8);
    r8 = fmaf(r104, r49, r8);
    r10 = r57 * r34;
    r10 = r10 * r11;
    r105 = r67 * r66;
    r105 = fmaf(r58, r105, r59 * r10);
    r10 = r104 * r66;
    r105 = fmaf(r82, r10, r105);
    r101 = r0 * r24;
    r101 = r101 * r59;
    r105 = fmaf(r66, r101, r105);
    r105 = fmaf(r100, r98, r105);
    r101 = r7 * r69;
    r10 = r30 * r47;
    r70 = r30 * r31;
    r70 = fmaf(r6, r70, r5 * r10);
    r10 = r30 * r56;
    r70 = fmaf(r7, r10, r70);
    r101 = r101 * r70;
    r101 = fmaf(r56, r38, r91 * r101);
    r10 = r30 * r47;
    r10 = r10 * r5;
    r10 = fmaf(r39, r10, r70 * r93);
    r71 = r30 * r31;
    r71 = r71 * r6;
    r10 = fmaf(r39, r71, r10);
    r10 = fmaf(r70, r84, r10);
    r101 = fmaf(r10, r83, r101 * r40);
    r71 = r53 * r101;
    r71 = r71 * r55;
    r71 = fmaf(r10, r49, r65 * r71);
    r21 = r0 * r0;
    r9 = r61 * r101;
    r76 = r0 * r0;
    r87 = r64 * r101;
    r87 = fmaf(r97, r87, r101 * r96);
    r76 = fmaf(r87, r76, r97 * r9);
    r9 = r60 * r101;
    r9 = fmaf(r97, r9, r76 * r21);
    r21 = r0 * r9;
    r71 = fmaf(r65, r21, r71);
    r76 = r70 * r62;
    r71 = fmaf(r58, r76, r71);
    r87 = r41 * r47;
    r87 = r87 * r11;
    r71 = fmaf(r59, r87, r71);
    r87 = r10 * r66;
    r87 = fmaf(r82, r87, r101 * r98);
    r76 = r70 * r66;
    r87 = fmaf(r58, r76, r87);
    r21 = r0 * r9;
    r21 = r21 * r59;
    r87 = fmaf(r66, r21, r87);
    r86 = r57 * r31;
    r86 = r86 * r11;
    r87 = fmaf(r59, r86, r87);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r8, r105,
        r71, r87);
    r86 = r30 * r43;
    r21 = r30 * r45;
    r21 = fmaf(r6, r21, r5 * r86);
    r86 = r30 * r44;
    r21 = fmaf(r7, r86, r21);
    r86 = r30 * r43;
    r86 = r86 * r5;
    r86 = fmaf(r39, r86, r21 * r93);
    r76 = r30 * r45;
    r76 = r76 * r6;
    r86 = fmaf(r39, r76, r86);
    r86 = fmaf(r21, r84, r86);
    r76 = r7 * r69;
    r76 = r76 * r21;
    r76 = fmaf(r44, r38, r91 * r76);
    r76 = fmaf(r76, r40, r86 * r83);
    r22 = r53 * r76;
    r22 = r22 * r55;
    r22 = fmaf(r65, r22, r86 * r49);
    r90 = r21 * r62;
    r22 = fmaf(r58, r90, r22);
    r79 = r41 * r43;
    r79 = r79 * r11;
    r22 = fmaf(r59, r79, r22);
    r88 = r60 * r76;
    r73 = r0 * r0;
    r74 = r61 * r76;
    r92 = r0 * r0;
    r106 = r64 * r76;
    r106 = fmaf(r76, r96, r97 * r106);
    r92 = fmaf(r106, r92, r97 * r74);
    r73 = fmaf(r92, r73, r97 * r88);
    r88 = r0 * r73;
    r22 = fmaf(r65, r88, r22);
    r88 = r57 * r45;
    r88 = r88 * r11;
    r79 = r21 * r66;
    r79 = fmaf(r58, r79, r59 * r88);
    r88 = r86 * r66;
    r79 = fmaf(r82, r88, r79);
    r90 = r0 * r73;
    r90 = r90 * r59;
    r79 = fmaf(r66, r90, r79);
    r79 = fmaf(r76, r98, r79);
    r90 = r41 * r42;
    r90 = r90 * r11;
    r88 = r30 * r42;
    r92 = r30 * r52;
    r92 = fmaf(r6, r92, r5 * r88);
    r88 = r30 * r46;
    r92 = fmaf(r7, r88, r92);
    r88 = fmaf(r92, r93, r92 * r84);
    r74 = r30 * r42;
    r74 = r74 * r5;
    r88 = fmaf(r39, r74, r88);
    r106 = r30 * r52;
    r106 = r106 * r6;
    r88 = fmaf(r39, r106, r88);
    r90 = fmaf(r88, r49, r59 * r90);
    r106 = r7 * r69;
    r106 = r106 * r92;
    r106 = fmaf(r46, r38, r91 * r106);
    r106 = fmaf(r106, r40, r88 * r83);
    r74 = r53 * r106;
    r74 = r74 * r55;
    r90 = fmaf(r65, r74, r90);
    r107 = r60 * r106;
    r108 = r0 * r0;
    r109 = r61 * r106;
    r110 = r0 * r0;
    r111 = r64 * r106;
    r111 = fmaf(r97, r111, r106 * r96);
    r110 = fmaf(r111, r110, r97 * r109);
    r108 = fmaf(r110, r108, r97 * r107);
    r107 = r0 * r108;
    r90 = fmaf(r65, r107, r90);
    r92 = r92 * r58;
    r90 = fmaf(r62, r92, r90);
    r107 = r57 * r52;
    r107 = r107 * r11;
    r74 = r88 * r66;
    r74 = fmaf(r82, r74, r59 * r107);
    r107 = r0 * r108;
    r107 = r107 * r59;
    r74 = fmaf(r66, r107, r74);
    r74 = fmaf(r66, r92, r74);
    r74 = fmaf(r106, r98, r74);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r22, r79,
        r90, r74);
    r107 = r4 * r3;
    r92 = r4 * r2;
    r92 = fmaf(r1, r92, r94 * r107);
    r107 = r4 * r3;
    r110 = r4 * r2;
    r110 = fmaf(r77, r110, r75 * r107);
    r107 = r4 * r2;
    r109 = r4 * r3;
    r109 = fmaf(r105, r109, r8 * r107);
    r107 = r4 * r3;
    r111 = r4 * r2;
    r111 = fmaf(r71, r111, r87 * r107);
    WriteSum4<float, float>((float *)inout_shared, r92, r110, r109, r111);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r111 = r4 * r2;
    r109 = r4 * r3;
    r109 = fmaf(r79, r109, r22 * r111);
    r111 = r4 * r3;
    r110 = r4 * r2;
    r110 = fmaf(r90, r110, r74 * r111);
    WriteSum2<float, float>((float *)inout_shared, r109, r110);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r110 = fmaf(r1, r1, r94 * r94);
    r109 = fmaf(r77, r77, r75 * r75);
    r111 = fmaf(r8, r8, r105 * r105);
    r92 = fmaf(r71, r71, r87 * r87);
    WriteSum4<float, float>((float *)inout_shared, r110, r109, r111, r92);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r92 = fmaf(r22, r22, r79 * r79);
    r111 = fmaf(r74, r74, r90 * r90);
    WriteSum2<float, float>((float *)inout_shared, r92, r111);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r111 = fmaf(r1, r77, r94 * r75);
    r92 = fmaf(r94, r105, r1 * r8);
    r109 = fmaf(r1, r71, r94 * r87);
    r110 = fmaf(r94, r79, r1 * r22);
    WriteSum4<float, float>((float *)inout_shared, r111, r92, r109, r110);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r94 = fmaf(r94, r74, r1 * r90);
    r1 = fmaf(r77, r8, r75 * r105);
    r110 = fmaf(r77, r71, r75 * r87);
    r109 = fmaf(r75, r79, r77 * r22);
    WriteSum4<float, float>((float *)inout_shared, r94, r1, r110, r109);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r75 = fmaf(r75, r74, r77 * r90);
    r77 = fmaf(r8, r71, r105 * r87);
    r109 = fmaf(r8, r22, r105 * r79);
    r8 = fmaf(r8, r90, r105 * r74);
    WriteSum4<float, float>((float *)inout_shared, r75, r77, r109, r8);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r8 = fmaf(r87, r79, r71 * r22);
    r71 = fmaf(r71, r90, r87 * r74);
    r90 = fmaf(r22, r90, r79 * r74);
    WriteSum3<float, float>((float *)inout_shared, r8, r71, r90);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r90 = r30 * r50;
    r90 = r90 * r6;
    r71 = r30 * r27;
    r8 = r30 * r50;
    r8 = fmaf(r6, r8, r5 * r71);
    r71 = r30 * r36;
    r8 = fmaf(r7, r71, r8);
    r90 = fmaf(r8, r93, r39 * r90);
    r71 = r30 * r27;
    r71 = r71 * r5;
    r90 = fmaf(r39, r71, r90);
    r90 = fmaf(r8, r84, r90);
    r71 = r7 * r69;
    r71 = r71 * r8;
    r71 = fmaf(r36, r38, r91 * r71);
    r71 = fmaf(r90, r83, r71 * r40);
    r22 = r53 * r71;
    r22 = r22 * r55;
    r22 = fmaf(r65, r22, r90 * r49);
    r74 = r8 * r62;
    r22 = fmaf(r58, r74, r22);
    r79 = r60 * r71;
    r87 = r0 * r0;
    r109 = r0 * r0;
    r77 = r64 * r71;
    r77 = fmaf(r97, r77, r71 * r96);
    r75 = r61 * r71;
    r75 = fmaf(r97, r75, r77 * r109);
    r87 = fmaf(r75, r87, r97 * r79);
    r79 = r0 * r87;
    r22 = fmaf(r65, r79, r22);
    r75 = r41 * r27;
    r75 = r75 * r11;
    r22 = fmaf(r59, r75, r22);
    r75 = r90 * r66;
    r75 = fmaf(r71, r98, r82 * r75);
    r79 = r57 * r50;
    r79 = r79 * r11;
    r75 = fmaf(r59, r79, r75);
    r74 = r0 * r87;
    r74 = r74 * r59;
    r75 = fmaf(r66, r74, r75);
    r109 = r8 * r66;
    r75 = fmaf(r58, r109, r75);
    r109 = r30 * r26;
    r74 = r30 * r51;
    r74 = fmaf(r7, r74, r6 * r109);
    r109 = r30 * r35;
    r74 = fmaf(r5, r109, r74);
    r109 = r74 * r62;
    r79 = r30 * r26;
    r79 = r79 * r6;
    r79 = fmaf(r74, r93, r39 * r79);
    r77 = r30 * r35;
    r77 = r77 * r5;
    r79 = fmaf(r39, r77, r79);
    r79 = fmaf(r74, r84, r79);
    r109 = fmaf(r79, r49, r58 * r109);
    r77 = r0 * r0;
    r105 = r0 * r0;
    r110 = r7 * r69;
    r110 = r110 * r74;
    r110 = fmaf(r91, r110, r51 * r38);
    r110 = fmaf(r79, r83, r110 * r40);
    r1 = r64 * r110;
    r1 = fmaf(r97, r1, r110 * r96);
    r94 = r61 * r110;
    r94 = fmaf(r97, r94, r1 * r105);
    r105 = r60 * r110;
    r105 = fmaf(r97, r105, r94 * r77);
    r77 = r0 * r105;
    r109 = fmaf(r65, r77, r109);
    r94 = r41 * r35;
    r94 = r94 * r11;
    r109 = fmaf(r59, r94, r109);
    r1 = r53 * r110;
    r1 = r1 * r55;
    r109 = fmaf(r65, r1, r109);
    r1 = r0 * r105;
    r1 = r1 * r59;
    r94 = r57 * r26;
    r94 = r94 * r11;
    r94 = fmaf(r59, r94, r66 * r1);
    r1 = r79 * r66;
    r94 = fmaf(r82, r1, r94);
    r77 = r74 * r66;
    r94 = fmaf(r58, r77, r94);
    r94 = fmaf(r110, r98, r94);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r22, r75,
        r109, r94);
    r77 = r0 * r0;
    r1 = r7 * r69;
    r92 = r30 * r37;
    r111 = r30 * r29;
    r111 = fmaf(r7, r111, r5 * r92);
    r92 = r30 * r54;
    r111 = fmaf(r6, r92, r111);
    r1 = r1 * r111;
    r38 = fmaf(r29, r38, r91 * r1);
    r1 = r30 * r37;
    r1 = r1 * r5;
    r1 = fmaf(r39, r1, r111 * r93);
    r93 = r30 * r54;
    r93 = r93 * r6;
    r1 = fmaf(r39, r93, r1);
    r1 = fmaf(r111, r84, r1);
    r83 = fmaf(r1, r83, r38 * r40);
    r40 = r61 * r83;
    r38 = r0 * r0;
    r84 = r64 * r83;
    r96 = fmaf(r83, r96, r97 * r84);
    r38 = fmaf(r96, r38, r97 * r40);
    r40 = r60 * r83;
    r40 = fmaf(r97, r40, r38 * r77);
    r77 = r0 * r40;
    r97 = r111 * r62;
    r97 = fmaf(r58, r97, r65 * r77);
    r77 = r41 * r37;
    r77 = r77 * r11;
    r97 = fmaf(r59, r77, r97);
    r38 = r53 * r83;
    r38 = r38 * r55;
    r97 = fmaf(r65, r38, r97);
    r97 = fmaf(r1, r49, r97);
    r38 = r1 * r66;
    r98 = fmaf(r83, r98, r82 * r38);
    r38 = r111 * r66;
    r98 = fmaf(r58, r38, r98);
    r58 = r57 * r54;
    r58 = r58 * r11;
    r98 = fmaf(r59, r58, r98);
    r82 = r0 * r40;
    r82 = r82 * r59;
    r98 = fmaf(r66, r82, r98);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r97, r98);
    r82 = r4 * r3;
    r58 = r4 * r2;
    r58 = fmaf(r22, r58, r75 * r82);
    r82 = r4 * r3;
    r38 = r4 * r2;
    r38 = fmaf(r109, r38, r94 * r82);
    r82 = r4 * r3;
    r77 = r4 * r2;
    r77 = fmaf(r97, r77, r98 * r82);
    WriteSum3<float, float>((float *)inout_shared, r58, r38, r77);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r77 = fmaf(r22, r22, r75 * r75);
    r38 = fmaf(r109, r109, r94 * r94);
    r58 = fmaf(r97, r97, r98 * r98);
    WriteSum3<float, float>((float *)inout_shared, r77, r38, r58);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r58 = fmaf(r22, r109, r75 * r94);
    r75 = fmaf(r75, r98, r22 * r97);
    r98 = fmaf(r94, r98, r109 * r97);
    WriteSum3<float, float>((float *)inout_shared, r58, r75, r98);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
    float *pixel, unsigned int pixel_num_alloc, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc, float *principal_point,
    unsigned int principal_point_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr, float *out_pose_jac,
    unsigned int out_pose_jac_num_alloc, float *const out_pose_njtr,
    unsigned int out_pose_njtr_num_alloc, float *const out_pose_precond_diag,
    unsigned int out_pose_precond_diag_num_alloc,
    float *const out_pose_precond_tril,
    unsigned int out_pose_precond_tril_num_alloc, float *out_point_jac,
    unsigned int out_point_jac_num_alloc, float *const out_point_njtr,
    unsigned int out_point_njtr_num_alloc, float *const out_point_precond_diag,
    unsigned int out_point_precond_diag_num_alloc,
    float *const out_point_precond_tril,
    unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel<<<
      n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, point, point_num_alloc, point_indices, pixel,
      pixel_num_alloc, focal_and_extra, focal_and_extra_num_alloc,
      principal_point, principal_point_num_alloc, out_res, out_res_num_alloc,
      out_rTr, out_pose_jac, out_pose_jac_num_alloc, out_pose_njtr,
      out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, out_point_jac, out_point_jac_num_alloc,
      out_point_njtr, out_point_njtr_num_alloc, out_point_precond_diag,
      out_point_precond_diag_num_alloc, out_point_precond_tril,
      out_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar