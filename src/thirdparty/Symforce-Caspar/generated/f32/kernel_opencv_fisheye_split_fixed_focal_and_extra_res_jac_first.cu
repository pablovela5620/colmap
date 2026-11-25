#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_split_fixed_focal_and_extra_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeSplitFixedFocalAndExtraResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *principal_point, unsigned int principal_point_num_alloc,
        SharedIndex *principal_point_indices, float *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc, float *out_res,
        unsigned int out_res_num_alloc, float *const out_rTr,
        float *out_pose_jac, unsigned int out_pose_jac_num_alloc,
        float *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
        float *const out_pose_precond_diag,
        unsigned int out_pose_precond_diag_num_alloc,
        float *const out_pose_precond_tril,
        unsigned int out_pose_precond_tril_num_alloc,
        float *out_principal_point_jac,
        unsigned int out_principal_point_jac_num_alloc,
        float *const out_principal_point_njtr,
        unsigned int out_principal_point_njtr_num_alloc,
        float *const out_principal_point_precond_diag,
        unsigned int out_principal_point_precond_diag_num_alloc,
        float *const out_principal_point_precond_tril,
        unsigned int out_principal_point_precond_tril_num_alloc,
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

  __shared__ SharedIndex principal_point_indices_loc[1024];
  principal_point_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? principal_point_indices[global_thread_idx]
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
      r105, r106, r107, r108, r109, r110, r111, r112;
  LoadShared<2, float, float>(principal_point, 0 * principal_point_num_alloc,
                              principal_point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       principal_point_indices_loc[threadIdx.x].target, r0, r1);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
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
    r58 = r0 * r53;
    r59 = rsqrtf(r48);
    r62 = r38 * r59;
    r65 = r41 * r5;
    r66 = r62 * r65;
    r2 = fmaf(r58, r66, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r58 * r62;
    r67 = r57 * r6;
    r3 = fmaf(r67, r1, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r1 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r1 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r1 = r30 * r33;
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
    r1 = fmaf(r30, r73, r69 * r1);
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
    r1 = r1 + r71;
    r78 = r30 * r28;
    r78 = r78 * r77;
    r74 = r30 * r32;
    r74 = r74 * r69;
    r79 = r78 + r74;
    r80 = r12 * r23;
    r79 = fmaf(r72, r80, r79);
    r79 = fmaf(r75, r34, r79);
    r79 = fmaf(r9, r79, r10 * r1);
    r1 = r28 * r69;
    r80 = -4.00000000000000000e+00;
    r1 = r1 * r80;
    r81 = r23 * r75;
    r82 = r80 * r81;
    r83 = r1 + r82;
    r79 = fmaf(r8, r83, r79);
    r83 = r41 * r79;
    r83 = r83 * r58;
    r84 = r68 * r59;
    r85 = 1.0 / r55;
    r84 = r84 * r85;
    r85 = r30 * r5;
    r86 = r30 * r6;
    r87 = r12 * r32;
    r88 = r77 * r34;
    r87 = fmaf(r72, r87, r88);
    r89 = r30 * r28;
    r89 = r89 * r75;
    r90 = r23 * r30;
    r90 = fmaf(r69, r90, r89);
    r87 = r87 + r90;
    r91 = r32 * r80;
    r92 = r77 * r91;
    r82 = r82 + r92;
    r82 = fmaf(r9, r82, r10 * r87);
    r87 = r30 * r33;
    r87 = fmaf(r75, r87, r74);
    r74 = r23 * r30;
    r74 = fmaf(r72, r74, r78);
    r87 = r87 + r74;
    r82 = fmaf(r8, r87, r82);
    r86 = fmaf(r82, r86, r79 * r85);
    r85 = r30 * r7;
    r87 = r30 * r32;
    r87 = r87 * r72;
    r78 = r30 * r33;
    r78 = r78 * r77;
    r93 = r87 + r78;
    r90 = r90 + r93;
    r69 = fmaf(r69, r34, r12 * r73);
    r69 = r69 + r71;
    r69 = fmaf(r8, r69, r9 * r90);
    r92 = r1 + r92;
    r69 = fmaf(r10, r92, r69);
    r86 = fmaf(r69, r85, r86);
    r85 = r5 * r5;
    r92 = r49 * r49;
    r1 = 1.0 / r92;
    r1 = r4 * r1;
    r85 = r85 * r1;
    r90 = r30 * r6;
    r90 = r90 * r82;
    r90 = fmaf(r39, r90, r86 * r85);
    r94 = r6 * r6;
    r94 = r94 * r1;
    r1 = r30 * r5;
    r1 = r1 * r79;
    r90 = fmaf(r39, r1, r90);
    r90 = fmaf(r86, r94, r90);
    r40 = r4 * r40;
    r55 = r55 * r55;
    r1 = 1.0 / r55;
    r40 = r40 * r1;
    r1 = r7 * r70;
    r92 = r49 * r92;
    r92 = rsqrtf(r92);
    r1 = r1 * r86;
    r69 = fmaf(r69, r38, r92 * r1);
    r69 = fmaf(r69, r40, r90 * r84);
    r1 = r53 * r69;
    r49 = r55 + r48;
    r49 = 1.0 / r49;
    r55 = r49 * r55;
    r1 = r1 * r55;
    r1 = fmaf(r66, r1, r62 * r83);
    r83 = r48 * r48;
    r83 = r48 * r83;
    r83 = rsqrtf(r83);
    r83 = r38 * r83;
    r48 = r70 * r58;
    r83 = r83 * r48;
    r49 = r65 * r83;
    r95 = r0 * r0;
    r96 = r0 * r0;
    r97 = r63 * r0;
    r98 = r30 * r0;
    r98 = r98 * r55;
    r97 = r97 * r0;
    r97 = r97 * r98;
    r99 = r64 * r69;
    r99 = fmaf(r98, r99, r69 * r97);
    r100 = r61 * r69;
    r100 = fmaf(r98, r100, r99 * r96);
    r96 = r60 * r69;
    r96 = fmaf(r98, r96, r100 * r95);
    r95 = r0 * r96;
    r1 = fmaf(r66, r95, r1);
    r100 = r86 * r65;
    r59 = r59 * r92;
    r59 = r59 * r48;
    r1 = fmaf(r59, r100, r1);
    r1 = fmaf(r90, r49, r1);
    r100 = r86 * r67;
    r95 = r0 * r96;
    r95 = r95 * r62;
    r95 = fmaf(r67, r95, r59 * r100);
    r100 = r90 * r67;
    r95 = fmaf(r83, r100, r95);
    r48 = r57 * r82;
    r48 = r48 * r58;
    r95 = fmaf(r62, r48, r95);
    r99 = r53 * r62;
    r99 = r99 * r55;
    r99 = r99 * r67;
    r95 = fmaf(r69, r99, r95);
    r78 = r89 + r78;
    r89 = r23 * r30;
    r22 = fmaf(r70, r22, r70 * r21);
    r22 = fmaf(r68, r25, r22);
    r22 = fmaf(r70, r24, r22);
    r89 = r89 * r22;
    r24 = r30 * r32;
    r25 = r13 * r20;
    r21 = r16 * r17;
    r21 = fmaf(r68, r21, r68 * r25);
    r25 = r15 * r18;
    r21 = fmaf(r68, r25, r21);
    r48 = r14 * r19;
    r21 = fmaf(r70, r48, r21);
    r24 = fmaf(r21, r24, r89);
    r78 = r78 + r24;
    r48 = r28 * r77;
    r48 = r48 * r80;
    r25 = r23 * r80;
    r25 = r25 * r21;
    r100 = r48 + r25;
    r100 = fmaf(r8, r100, r10 * r78);
    r78 = fmaf(r21, r34, r12 * r81);
    r101 = r30 * r32;
    r101 = r101 * r77;
    r102 = r30 * r28;
    r102 = fmaf(r22, r102, r101);
    r78 = r78 + r102;
    r100 = fmaf(r9, r78, r100);
    r78 = r41 * r100;
    r78 = r78 * r58;
    r103 = r30 * r5;
    r103 = r103 * r100;
    r104 = r30 * r6;
    r105 = r12 * r32;
    r105 = fmaf(r75, r105, r76);
    r76 = r30 * r28;
    r76 = r76 * r21;
    r105 = r105 + r76;
    r105 = fmaf(r22, r34, r105);
    r106 = r30 * r33;
    r81 = fmaf(r30, r81, r21 * r106);
    r81 = r81 + r102;
    r81 = fmaf(r8, r81, r10 * r105);
    r105 = r22 * r91;
    r25 = r25 + r105;
    r81 = fmaf(r9, r25, r81);
    r25 = r30 * r5;
    r25 = fmaf(r100, r25, r81 * r104);
    r104 = r30 * r7;
    r106 = r12 * r28;
    r106 = fmaf(r75, r106, r88);
    r106 = r106 + r24;
    r24 = r30 * r33;
    r24 = fmaf(r22, r24, r76);
    r24 = r24 + r71;
    r24 = fmaf(r9, r24, r8 * r106);
    r105 = r48 + r105;
    r24 = fmaf(r10, r105, r24);
    r25 = fmaf(r24, r104, r25);
    r103 = fmaf(r25, r94, r39 * r103);
    r104 = r30 * r6;
    r104 = r104 * r81;
    r103 = fmaf(r39, r104, r103);
    r103 = fmaf(r25, r85, r103);
    r78 = fmaf(r103, r49, r62 * r78);
    r104 = r7 * r70;
    r104 = r104 * r25;
    r104 = fmaf(r92, r104, r24 * r38);
    r104 = fmaf(r103, r84, r104 * r40);
    r24 = r53 * r104;
    r24 = r24 * r55;
    r78 = fmaf(r66, r24, r78);
    r105 = r60 * r104;
    r48 = r0 * r0;
    r106 = r0 * r0;
    r71 = r64 * r104;
    r71 = fmaf(r98, r71, r104 * r97);
    r76 = r61 * r104;
    r76 = fmaf(r98, r76, r71 * r106);
    r48 = fmaf(r76, r48, r98 * r105);
    r105 = r0 * r48;
    r78 = fmaf(r66, r105, r78);
    r76 = r25 * r65;
    r78 = fmaf(r59, r76, r78);
    r76 = r25 * r67;
    r76 = fmaf(r104, r99, r59 * r76);
    r105 = r57 * r81;
    r105 = r105 * r58;
    r76 = fmaf(r62, r105, r76);
    r24 = r103 * r67;
    r76 = fmaf(r83, r24, r76);
    r106 = r0 * r48;
    r106 = r106 * r62;
    r76 = fmaf(r67, r106, r76);
    WriteIdx4<1024, float, float, float4>(out_pose_jac,
                                          0 * out_pose_jac_num_alloc,
                                          global_thread_idx, r1, r95, r78, r76);
    r106 = r0 * r0;
    r24 = r0 * r0;
    r105 = r30 * r7;
    r71 = r14 * r20;
    r75 = r15 * r17;
    r75 = fmaf(r70, r75, r68 * r71);
    r71 = r16 * r18;
    r75 = fmaf(r68, r71, r75);
    r21 = r13 * r19;
    r75 = fmaf(r68, r21, r75);
    r91 = r75 * r91;
    r73 = r80 * r73;
    r21 = r91 + r73;
    r71 = r23 * r30;
    r71 = r71 * r75;
    r101 = r101 + r71;
    r68 = r12 * r28;
    r101 = fmaf(r22, r68, r101);
    r101 = fmaf(r72, r34, r101);
    r101 = fmaf(r8, r101, r10 * r21);
    r21 = r30 * r32;
    r68 = r30 * r33;
    r68 = fmaf(r75, r68, r22 * r21);
    r68 = r68 + r74;
    r101 = fmaf(r9, r68, r101);
    r68 = r30 * r6;
    r21 = r30 * r28;
    r21 = r21 * r75;
    r89 = r89 + r21;
    r89 = r89 + r93;
    r93 = r12 * r32;
    r34 = fmaf(r75, r34, r22 * r93);
    r34 = r34 + r74;
    r34 = fmaf(r10, r34, r8 * r89);
    r77 = r23 * r77;
    r77 = r77 * r80;
    r91 = r77 + r91;
    r34 = fmaf(r9, r91, r34);
    r68 = fmaf(r34, r68, r101 * r105);
    r105 = r30 * r5;
    r21 = r87 + r21;
    r87 = r12 * r23;
    r21 = fmaf(r22, r87, r21);
    r21 = r21 + r88;
    r73 = r77 + r73;
    r73 = fmaf(r8, r73, r9 * r21);
    r8 = r30 * r33;
    r8 = fmaf(r72, r8, r71);
    r8 = r8 + r102;
    r73 = fmaf(r10, r8, r73);
    r68 = fmaf(r73, r105, r68);
    r105 = fmaf(r68, r85, r68 * r94);
    r8 = r30 * r6;
    r8 = r8 * r34;
    r105 = fmaf(r39, r8, r105);
    r10 = r30 * r5;
    r10 = r10 * r73;
    r105 = fmaf(r39, r10, r105);
    r10 = r7 * r70;
    r10 = r10 * r68;
    r101 = fmaf(r101, r38, r92 * r10);
    r101 = fmaf(r101, r40, r105 * r84);
    r10 = r64 * r101;
    r10 = fmaf(r101, r97, r98 * r10);
    r8 = r61 * r101;
    r8 = fmaf(r98, r8, r10 * r24);
    r24 = r60 * r101;
    r24 = fmaf(r98, r24, r8 * r106);
    r106 = r0 * r24;
    r8 = r41 * r73;
    r8 = r8 * r58;
    r8 = fmaf(r62, r8, r66 * r106);
    r106 = r53 * r101;
    r106 = r106 * r55;
    r8 = fmaf(r66, r106, r8);
    r10 = r68 * r65;
    r8 = fmaf(r59, r10, r8);
    r8 = fmaf(r105, r49, r8);
    r10 = r57 * r34;
    r10 = r10 * r58;
    r106 = r68 * r67;
    r106 = fmaf(r59, r106, r62 * r10);
    r10 = r105 * r67;
    r106 = fmaf(r83, r10, r106);
    r102 = r0 * r24;
    r102 = r102 * r62;
    r106 = fmaf(r67, r102, r106);
    r106 = fmaf(r101, r99, r106);
    r102 = r7 * r70;
    r10 = r30 * r47;
    r71 = r30 * r31;
    r71 = fmaf(r6, r71, r5 * r10);
    r10 = r30 * r56;
    r71 = fmaf(r7, r10, r71);
    r102 = r102 * r71;
    r102 = fmaf(r56, r38, r92 * r102);
    r10 = r30 * r47;
    r10 = r10 * r5;
    r10 = fmaf(r39, r10, r71 * r94);
    r72 = r30 * r31;
    r72 = r72 * r6;
    r10 = fmaf(r39, r72, r10);
    r10 = fmaf(r71, r85, r10);
    r102 = fmaf(r10, r84, r102 * r40);
    r72 = r53 * r102;
    r72 = r72 * r55;
    r72 = fmaf(r10, r49, r66 * r72);
    r21 = r0 * r0;
    r9 = r61 * r102;
    r77 = r0 * r0;
    r88 = r64 * r102;
    r88 = fmaf(r98, r88, r102 * r97);
    r77 = fmaf(r88, r77, r98 * r9);
    r9 = r60 * r102;
    r9 = fmaf(r98, r9, r77 * r21);
    r21 = r0 * r9;
    r72 = fmaf(r66, r21, r72);
    r77 = r71 * r65;
    r72 = fmaf(r59, r77, r72);
    r88 = r41 * r47;
    r88 = r88 * r58;
    r72 = fmaf(r62, r88, r72);
    r88 = r10 * r67;
    r88 = fmaf(r83, r88, r102 * r99);
    r77 = r71 * r67;
    r88 = fmaf(r59, r77, r88);
    r21 = r0 * r9;
    r21 = r21 * r62;
    r88 = fmaf(r67, r21, r88);
    r87 = r57 * r31;
    r87 = r87 * r58;
    r88 = fmaf(r62, r87, r88);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r8, r106,
        r72, r88);
    r87 = r30 * r43;
    r21 = r30 * r45;
    r21 = fmaf(r6, r21, r5 * r87);
    r87 = r30 * r44;
    r21 = fmaf(r7, r87, r21);
    r87 = r30 * r43;
    r87 = r87 * r5;
    r87 = fmaf(r39, r87, r21 * r94);
    r77 = r30 * r45;
    r77 = r77 * r6;
    r87 = fmaf(r39, r77, r87);
    r87 = fmaf(r21, r85, r87);
    r77 = r7 * r70;
    r77 = r77 * r21;
    r77 = fmaf(r44, r38, r92 * r77);
    r77 = fmaf(r77, r40, r87 * r84);
    r22 = r53 * r77;
    r22 = r22 * r55;
    r22 = fmaf(r66, r22, r87 * r49);
    r91 = r21 * r65;
    r22 = fmaf(r59, r91, r22);
    r80 = r41 * r43;
    r80 = r80 * r58;
    r22 = fmaf(r62, r80, r22);
    r89 = r60 * r77;
    r74 = r0 * r0;
    r75 = r61 * r77;
    r93 = r0 * r0;
    r107 = r64 * r77;
    r107 = fmaf(r77, r97, r98 * r107);
    r93 = fmaf(r107, r93, r98 * r75);
    r74 = fmaf(r93, r74, r98 * r89);
    r89 = r0 * r74;
    r22 = fmaf(r66, r89, r22);
    r89 = r57 * r45;
    r89 = r89 * r58;
    r80 = r21 * r67;
    r80 = fmaf(r59, r80, r62 * r89);
    r89 = r87 * r67;
    r80 = fmaf(r83, r89, r80);
    r91 = r0 * r74;
    r91 = r91 * r62;
    r80 = fmaf(r67, r91, r80);
    r80 = fmaf(r77, r99, r80);
    r91 = r41 * r42;
    r91 = r91 * r58;
    r89 = r30 * r42;
    r93 = r30 * r52;
    r93 = fmaf(r6, r93, r5 * r89);
    r89 = r30 * r46;
    r93 = fmaf(r7, r89, r93);
    r89 = fmaf(r93, r94, r93 * r85);
    r75 = r30 * r42;
    r75 = r75 * r5;
    r89 = fmaf(r39, r75, r89);
    r107 = r30 * r52;
    r107 = r107 * r6;
    r89 = fmaf(r39, r107, r89);
    r91 = fmaf(r89, r49, r62 * r91);
    r107 = r7 * r70;
    r107 = r107 * r93;
    r107 = fmaf(r46, r38, r92 * r107);
    r107 = fmaf(r107, r40, r89 * r84);
    r75 = r53 * r107;
    r75 = r75 * r55;
    r91 = fmaf(r66, r75, r91);
    r108 = r60 * r107;
    r109 = r0 * r0;
    r110 = r61 * r107;
    r111 = r0 * r0;
    r112 = r64 * r107;
    r112 = fmaf(r98, r112, r107 * r97);
    r111 = fmaf(r112, r111, r98 * r110);
    r109 = fmaf(r111, r109, r98 * r108);
    r108 = r0 * r109;
    r91 = fmaf(r66, r108, r91);
    r93 = r93 * r59;
    r91 = fmaf(r65, r93, r91);
    r108 = r57 * r52;
    r108 = r108 * r58;
    r75 = r89 * r67;
    r75 = fmaf(r83, r75, r62 * r108);
    r108 = r0 * r109;
    r108 = r108 * r62;
    r75 = fmaf(r67, r108, r75);
    r75 = fmaf(r67, r93, r75);
    r75 = fmaf(r107, r99, r75);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r22, r80,
        r91, r75);
    r108 = r4 * r3;
    r93 = r4 * r2;
    r93 = fmaf(r1, r93, r95 * r108);
    r108 = r4 * r3;
    r111 = r4 * r2;
    r111 = fmaf(r78, r111, r76 * r108);
    r108 = r4 * r2;
    r110 = r4 * r3;
    r110 = fmaf(r106, r110, r8 * r108);
    r108 = r4 * r3;
    r112 = r4 * r2;
    r112 = fmaf(r72, r112, r88 * r108);
    WriteSum4<float, float>((float *)inout_shared, r93, r111, r110, r112);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r112 = r4 * r2;
    r110 = r4 * r3;
    r110 = fmaf(r80, r110, r22 * r112);
    r112 = r4 * r3;
    r111 = r4 * r2;
    r111 = fmaf(r91, r111, r75 * r112);
    WriteSum2<float, float>((float *)inout_shared, r110, r111);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r111 = fmaf(r1, r1, r95 * r95);
    r110 = fmaf(r78, r78, r76 * r76);
    r112 = fmaf(r8, r8, r106 * r106);
    r93 = fmaf(r72, r72, r88 * r88);
    WriteSum4<float, float>((float *)inout_shared, r111, r110, r112, r93);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r93 = fmaf(r22, r22, r80 * r80);
    r112 = fmaf(r75, r75, r91 * r91);
    WriteSum2<float, float>((float *)inout_shared, r93, r112);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r112 = fmaf(r1, r78, r95 * r76);
    r93 = fmaf(r95, r106, r1 * r8);
    r110 = fmaf(r1, r72, r95 * r88);
    r111 = fmaf(r95, r80, r1 * r22);
    WriteSum4<float, float>((float *)inout_shared, r112, r93, r110, r111);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r95 = fmaf(r95, r75, r1 * r91);
    r1 = fmaf(r78, r8, r76 * r106);
    r111 = fmaf(r78, r72, r76 * r88);
    r110 = fmaf(r76, r80, r78 * r22);
    WriteSum4<float, float>((float *)inout_shared, r95, r1, r111, r110);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r76 = fmaf(r76, r75, r78 * r91);
    r78 = fmaf(r8, r72, r106 * r88);
    r110 = fmaf(r8, r22, r106 * r80);
    r8 = fmaf(r8, r91, r106 * r75);
    WriteSum4<float, float>((float *)inout_shared, r76, r78, r110, r8);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r8 = fmaf(r88, r80, r72 * r22);
    r72 = fmaf(r72, r91, r88 * r75);
    r91 = fmaf(r22, r91, r80 * r75);
    WriteSum3<float, float>((float *)inout_shared, r8, r72, r91);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r91 = r4 * r2;
    r72 = r4 * r3;
    WriteSum2<float, float>((float *)inout_shared, r91, r72);
  };
  FlushSumShared<2, float>(out_principal_point_njtr,
                           0 * out_principal_point_njtr_num_alloc,
                           principal_point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum2<float, float>((float *)inout_shared, r11, r11);
  };
  FlushSumShared<2, float>(out_principal_point_precond_diag,
                           0 * out_principal_point_precond_diag_num_alloc,
                           principal_point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r11 = r30 * r50;
    r11 = r11 * r6;
    r72 = r30 * r27;
    r91 = r30 * r50;
    r91 = fmaf(r6, r91, r5 * r72);
    r72 = r30 * r36;
    r91 = fmaf(r7, r72, r91);
    r11 = fmaf(r91, r94, r39 * r11);
    r72 = r30 * r27;
    r72 = r72 * r5;
    r11 = fmaf(r39, r72, r11);
    r11 = fmaf(r91, r85, r11);
    r72 = r7 * r70;
    r72 = r72 * r91;
    r72 = fmaf(r36, r38, r92 * r72);
    r72 = fmaf(r11, r84, r72 * r40);
    r8 = r53 * r72;
    r8 = r8 * r55;
    r8 = fmaf(r66, r8, r11 * r49);
    r22 = r91 * r65;
    r8 = fmaf(r59, r22, r8);
    r75 = r60 * r72;
    r80 = r0 * r0;
    r88 = r0 * r0;
    r110 = r64 * r72;
    r110 = fmaf(r98, r110, r72 * r97);
    r78 = r61 * r72;
    r78 = fmaf(r98, r78, r110 * r88);
    r80 = fmaf(r78, r80, r98 * r75);
    r75 = r0 * r80;
    r8 = fmaf(r66, r75, r8);
    r78 = r41 * r27;
    r78 = r78 * r58;
    r8 = fmaf(r62, r78, r8);
    r78 = r11 * r67;
    r78 = fmaf(r72, r99, r83 * r78);
    r75 = r57 * r50;
    r75 = r75 * r58;
    r78 = fmaf(r62, r75, r78);
    r22 = r0 * r80;
    r22 = r22 * r62;
    r78 = fmaf(r67, r22, r78);
    r88 = r91 * r67;
    r78 = fmaf(r59, r88, r78);
    r88 = r30 * r26;
    r22 = r30 * r51;
    r22 = fmaf(r7, r22, r6 * r88);
    r88 = r30 * r35;
    r22 = fmaf(r5, r88, r22);
    r88 = r22 * r65;
    r75 = r30 * r26;
    r75 = r75 * r6;
    r75 = fmaf(r22, r94, r39 * r75);
    r110 = r30 * r35;
    r110 = r110 * r5;
    r75 = fmaf(r39, r110, r75);
    r75 = fmaf(r22, r85, r75);
    r88 = fmaf(r75, r49, r59 * r88);
    r110 = r0 * r0;
    r76 = r0 * r0;
    r106 = r7 * r70;
    r106 = r106 * r22;
    r106 = fmaf(r92, r106, r51 * r38);
    r106 = fmaf(r75, r84, r106 * r40);
    r111 = r64 * r106;
    r111 = fmaf(r98, r111, r106 * r97);
    r1 = r61 * r106;
    r1 = fmaf(r98, r1, r111 * r76);
    r76 = r60 * r106;
    r76 = fmaf(r98, r76, r1 * r110);
    r110 = r0 * r76;
    r88 = fmaf(r66, r110, r88);
    r1 = r41 * r35;
    r1 = r1 * r58;
    r88 = fmaf(r62, r1, r88);
    r111 = r53 * r106;
    r111 = r111 * r55;
    r88 = fmaf(r66, r111, r88);
    r111 = r0 * r76;
    r111 = r111 * r62;
    r1 = r57 * r26;
    r1 = r1 * r58;
    r1 = fmaf(r62, r1, r67 * r111);
    r111 = r75 * r67;
    r1 = fmaf(r83, r111, r1);
    r110 = r22 * r67;
    r1 = fmaf(r59, r110, r1);
    r1 = fmaf(r106, r99, r1);
    WriteIdx4<1024, float, float, float4>(out_point_jac,
                                          0 * out_point_jac_num_alloc,
                                          global_thread_idx, r8, r78, r88, r1);
    r110 = r0 * r0;
    r111 = r7 * r70;
    r95 = r30 * r37;
    r93 = r30 * r29;
    r93 = fmaf(r7, r93, r5 * r95);
    r95 = r30 * r54;
    r93 = fmaf(r6, r95, r93);
    r111 = r111 * r93;
    r38 = fmaf(r29, r38, r92 * r111);
    r111 = r30 * r37;
    r111 = r111 * r5;
    r111 = fmaf(r39, r111, r93 * r94);
    r94 = r30 * r54;
    r94 = r94 * r6;
    r111 = fmaf(r39, r94, r111);
    r111 = fmaf(r93, r85, r111);
    r84 = fmaf(r111, r84, r38 * r40);
    r40 = r61 * r84;
    r38 = r0 * r0;
    r85 = r64 * r84;
    r97 = fmaf(r84, r97, r98 * r85);
    r38 = fmaf(r97, r38, r98 * r40);
    r40 = r60 * r84;
    r40 = fmaf(r98, r40, r38 * r110);
    r110 = r0 * r40;
    r98 = r93 * r65;
    r98 = fmaf(r59, r98, r66 * r110);
    r110 = r41 * r37;
    r110 = r110 * r58;
    r98 = fmaf(r62, r110, r98);
    r38 = r53 * r84;
    r38 = r38 * r55;
    r98 = fmaf(r66, r38, r98);
    r98 = fmaf(r111, r49, r98);
    r38 = r111 * r67;
    r99 = fmaf(r84, r99, r83 * r38);
    r38 = r93 * r67;
    r99 = fmaf(r59, r38, r99);
    r59 = r57 * r54;
    r59 = r59 * r58;
    r99 = fmaf(r62, r59, r99);
    r83 = r0 * r40;
    r83 = r83 * r62;
    r99 = fmaf(r67, r83, r99);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r98, r99);
    r83 = r4 * r3;
    r59 = r4 * r2;
    r59 = fmaf(r8, r59, r78 * r83);
    r83 = r4 * r3;
    r38 = r4 * r2;
    r38 = fmaf(r88, r38, r1 * r83);
    r83 = r4 * r3;
    r110 = r4 * r2;
    r110 = fmaf(r98, r110, r99 * r83);
    WriteSum3<float, float>((float *)inout_shared, r59, r38, r110);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r110 = fmaf(r8, r8, r78 * r78);
    r38 = fmaf(r88, r88, r1 * r1);
    r59 = fmaf(r98, r98, r99 * r99);
    WriteSum3<float, float>((float *)inout_shared, r110, r38, r59);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r59 = fmaf(r8, r88, r78 * r1);
    r78 = fmaf(r78, r99, r8 * r98);
    r99 = fmaf(r1, r99, r88 * r98);
    WriteSum3<float, float>((float *)inout_shared, r59, r78, r99);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeSplitFixedFocalAndExtraResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *principal_point, unsigned int principal_point_num_alloc,
    SharedIndex *principal_point_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr, float *out_pose_jac,
    unsigned int out_pose_jac_num_alloc, float *const out_pose_njtr,
    unsigned int out_pose_njtr_num_alloc, float *const out_pose_precond_diag,
    unsigned int out_pose_precond_diag_num_alloc,
    float *const out_pose_precond_tril,
    unsigned int out_pose_precond_tril_num_alloc,
    float *out_principal_point_jac,
    unsigned int out_principal_point_jac_num_alloc,
    float *const out_principal_point_njtr,
    unsigned int out_principal_point_njtr_num_alloc,
    float *const out_principal_point_precond_diag,
    unsigned int out_principal_point_precond_diag_num_alloc,
    float *const out_principal_point_precond_tril,
    unsigned int out_principal_point_precond_tril_num_alloc,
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
  OpencvFisheyeSplitFixedFocalAndExtraResJacFirstKernel<<<n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, principal_point, principal_point_num_alloc,
      principal_point_indices, point, point_num_alloc, point_indices, pixel,
      pixel_num_alloc, focal_and_extra, focal_and_extra_num_alloc, out_res,
      out_res_num_alloc, out_rTr, out_pose_jac, out_pose_jac_num_alloc,
      out_pose_njtr, out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, out_principal_point_jac,
      out_principal_point_jac_num_alloc, out_principal_point_njtr,
      out_principal_point_njtr_num_alloc, out_principal_point_precond_diag,
      out_principal_point_precond_diag_num_alloc,
      out_principal_point_precond_tril,
      out_principal_point_precond_tril_num_alloc, out_point_jac,
      out_point_jac_num_alloc, out_point_njtr, out_point_njtr_num_alloc,
      out_point_precond_diag, out_point_precond_diag_num_alloc,
      out_point_precond_tril, out_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar