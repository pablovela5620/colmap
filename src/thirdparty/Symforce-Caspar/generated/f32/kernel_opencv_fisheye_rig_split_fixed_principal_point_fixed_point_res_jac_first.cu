#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_split_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeRigSplitFixedPrincipalPointFixedPointResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc,
        SharedIndex *focal_and_extra_indices, float *pixel,
        unsigned int pixel_num_alloc, float *principal_point,
        unsigned int principal_point_num_alloc, float *point,
        unsigned int point_num_alloc, float *out_res,
        unsigned int out_res_num_alloc, float *const out_rTr,
        float *out_pose_jac, unsigned int out_pose_jac_num_alloc,
        float *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
        float *const out_pose_precond_diag,
        unsigned int out_pose_precond_diag_num_alloc,
        float *const out_pose_precond_tril,
        unsigned int out_pose_precond_tril_num_alloc,
        float *out_sensor_from_rig_jac,
        unsigned int out_sensor_from_rig_jac_num_alloc,
        float *const out_sensor_from_rig_njtr,
        unsigned int out_sensor_from_rig_njtr_num_alloc,
        float *const out_sensor_from_rig_precond_diag,
        unsigned int out_sensor_from_rig_precond_diag_num_alloc,
        float *const out_sensor_from_rig_precond_tril,
        unsigned int out_sensor_from_rig_precond_tril_num_alloc,
        float *out_focal_and_extra_jac,
        unsigned int out_focal_and_extra_jac_num_alloc,
        float *const out_focal_and_extra_njtr,
        unsigned int out_focal_and_extra_njtr_num_alloc,
        float *const out_focal_and_extra_precond_diag,
        unsigned int out_focal_and_extra_precond_diag_num_alloc,
        float *const out_focal_and_extra_precond_tril,
        unsigned int out_focal_and_extra_precond_tril_num_alloc,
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

  __shared__ float out_rTr_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75,
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90,
      r91, r92, r93, r94, r95, r96, r97, r98, r99, r100, r101, r102, r103, r104,
      r105, r106, r107, r108, r109, r110, r111, r112, r113, r114, r115, r116,
      r117, r118, r119, r120, r121, r122, r123, r124, r125, r126, r127, r128,
      r129, r130, r131, r132, r133, r134, r135, r136, r137, r138, r139, r140,
      r141, r142, r143, r144, r145, r146, r147, r148, r149, r150;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(principal_point,
                                         0 * principal_point_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r2 = fmaf(r2, r4, r0);
    r0 = 9.99999999999999955e-07;
  };
  LoadShared<3, float, float>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r5, r6,
                       r7);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r8, r9, r10);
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
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r17,
                       r18, r19, r20);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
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
    r27 = fmaf(r8, r27, r5);
    r5 = 2.00000000000000000e+00;
    r30 = r5 * r28;
    r31 = fmaf(r16, r17, r13 * r20);
    r32 = r14 * r19;
    r31 = fmaf(r4, r32, r31);
    r31 = fmaf(r15, r18, r31);
    r30 = r30 * r31;
    r32 = fmaf(r14, r18, r13 * r17);
    r32 = fmaf(r15, r19, r32);
    r32 = fmaf(r4, r32, r16 * r20);
    r33 = r12 * r32;
    r34 = fmaf(r23, r33, r30);
    r35 = r23 * r5;
    r35 = r35 * r31;
    r36 = r5 * r28;
    r36 = fmaf(r32, r36, r35);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r37, r38, r39);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r40 = r17 * r19;
    r40 = r40 * r5;
    r41 = r18 * r20;
    r41 = r41 * r5;
    r42 = r40 + r41;
    r43 = r19 * r20;
    r43 = r43 * r12;
    r44 = r17 * r18;
    r44 = r44 * r5;
    r45 = r43 + r44;
    r46 = r19 * r19;
    r46 = r46 * r12;
    r47 = r18 * r18;
    r47 = fmaf(r12, r47, r11);
    r48 = r46 + r47;
    r27 = fmaf(r9, r34, r27);
    r27 = fmaf(r10, r36, r27);
    r27 = fmaf(r39, r42, r27);
    r27 = fmaf(r38, r45, r27);
    r27 = fmaf(r37, r48, r27);
    r36 = r27 * r27;
    r34 = fmaf(r27, r27, r0);
    r49 = r23 * r5;
    r49 = fmaf(r32, r49, r30);
    r49 = fmaf(r8, r49, r6);
    r6 = r19 * r20;
    r6 = r6 * r5;
    r44 = r44 + r6;
    r46 = r11 + r46;
    r30 = r17 * r17;
    r30 = r30 * r12;
    r46 = r46 + r30;
    r50 = r18 * r19;
    r50 = r50 * r5;
    r51 = r17 * r20;
    r51 = r51 * r12;
    r52 = r50 + r51;
    r53 = r23 * r5;
    r53 = r53 * r28;
    r54 = fmaf(r31, r33, r53);
    r26 = r11 + r26;
    r55 = r12 * r31;
    r55 = r55 * r31;
    r26 = r26 + r55;
    r49 = fmaf(r37, r44, r49);
    r49 = fmaf(r38, r46, r49);
    r49 = fmaf(r39, r52, r49);
    r49 = fmaf(r10, r54, r49);
    r49 = fmaf(r9, r26, r49);
    r35 = fmaf(r28, r33, r35);
    r35 = fmaf(r8, r35, r7);
    r7 = r18 * r20;
    r7 = r7 * r12;
    r40 = r40 + r7;
    r47 = r30 + r47;
    r30 = r17 * r20;
    r30 = r30 * r5;
    r50 = r50 + r30;
    r26 = r5 * r31;
    r26 = fmaf(r32, r26, r53);
    r29 = r11 + r29;
    r29 = r29 + r55;
    r35 = fmaf(r37, r40, r35);
    r35 = fmaf(r39, r47, r35);
    r35 = fmaf(r38, r50, r35);
    r35 = fmaf(r9, r26, r35);
    r35 = fmaf(r10, r29, r35);
    r34 = fmaf(r49, r49, r34);
    r34 = fmaf(r35, r35, r34);
    r29 = 1.0 / r34;
    r36 = fmaf(r29, r36, r0);
    r26 = r49 * r49;
    r36 = fmaf(r29, r26, r36);
    r26 = sqrtf(r36);
    r55 = rsqrtf(r34);
    r53 = r35 * r55;
    r0 = copysignf(r0, r53);
    r53 = r0 + r53;
    r0 = atan2f(r26, r53);
    r54 = r0 * r0;
  };
  LoadShared<4, float, float>(focal_and_extra, 0 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r56,
                       r57, r58, r59);
  };
  __syncthreads();
  LoadShared<2, float, float>(focal_and_extra, 4 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r60,
                       r61);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r60 = fmaf(r61, r54, r60);
    r59 = fmaf(r60, r54, r59);
    r58 = fmaf(r59, r54, r58);
    r11 = fmaf(r58, r54, r11);
    r62 = r0 * r11;
    r63 = rsqrtf(r36);
    r64 = r55 * r63;
    r65 = r56 * r27;
    r66 = r64 * r65;
    r2 = fmaf(r62, r66, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r57 * r49;
    r67 = r64 * r1;
    r3 = fmaf(r62, r67, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r67 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r67 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r67 = r5 * r32;
    r68 = 5.00000000000000000e-01;
    r69 = r68 * r22;
    r70 = r68 * r24;
    r71 = r69 + r70;
    r72 = -5.00000000000000000e-01;
    r73 = r72 * r25;
    r74 = fmaf(r68, r21, r73);
    r71 = r71 + r74;
    r75 = r15 * r18;
    r75 = r75 * r72;
    r76 = r14 * r19;
    r76 = fmaf(r68, r76, r75);
    r77 = r13 * r20;
    r77 = r77 * r72;
    r78 = r16 * r17;
    r78 = r78 * r72;
    r79 = r77 + r78;
    r76 = r76 + r79;
    r80 = r28 * r76;
    r67 = fmaf(r5, r80, r71 * r67);
    r81 = r5 * r31;
    r82 = r15 * r17;
    r83 = r13 * r19;
    r83 = r83 * r72;
    r82 = fmaf(r68, r82, r83);
    r84 = r14 * r20;
    r84 = r84 * r72;
    r85 = r16 * r18;
    r85 = r85 * r72;
    r86 = r84 + r85;
    r82 = r82 + r86;
    r87 = r23 * r5;
    r88 = r14 * r18;
    r88 = r88 * r72;
    r89 = r15 * r19;
    r89 = r89 * r72;
    r90 = r88 + r89;
    r91 = r16 * r20;
    r91 = r91 * r68;
    r92 = r13 * r17;
    r92 = fmaf(r72, r92, r91);
    r90 = r90 + r92;
    r87 = r87 * r90;
    r81 = fmaf(r82, r81, r87);
    r67 = r67 + r81;
    r93 = r5 * r28;
    r93 = r93 * r90;
    r94 = r5 * r31;
    r94 = r94 * r71;
    r95 = r93 + r94;
    r96 = r12 * r23;
    r95 = fmaf(r76, r96, r95);
    r95 = fmaf(r82, r33, r95);
    r95 = fmaf(r9, r95, r10 * r67);
    r67 = r28 * r71;
    r96 = -4.00000000000000000e+00;
    r67 = r67 * r96;
    r97 = r23 * r96;
    r98 = r82 * r97;
    r99 = r67 + r98;
    r95 = fmaf(r8, r99, r95);
    r99 = r56 * r95;
    r99 = r99 * r64;
    r100 = r53 * r53;
    r101 = r100 + r36;
    r101 = 1.0 / r101;
    r101 = r101 * r100;
    r102 = r11 * r101;
    r102 = r102 * r66;
    r103 = r68 * r63;
    r53 = 1.0 / r53;
    r103 = r103 * r53;
    r53 = r27 * r27;
    r104 = r5 * r27;
    r105 = r5 * r49;
    r106 = r12 * r31;
    r107 = r90 * r33;
    r106 = fmaf(r76, r106, r107);
    r108 = r5 * r28;
    r108 = r108 * r82;
    r109 = r23 * r5;
    r109 = fmaf(r71, r109, r108);
    r106 = r106 + r109;
    r110 = r31 * r90;
    r110 = r110 * r96;
    r98 = r110 + r98;
    r98 = fmaf(r9, r98, r10 * r106);
    r106 = r5 * r32;
    r106 = fmaf(r82, r106, r94);
    r94 = r23 * r5;
    r94 = fmaf(r76, r94, r93);
    r106 = r106 + r94;
    r98 = fmaf(r8, r106, r98);
    r105 = fmaf(r98, r105, r95 * r104);
    r104 = r5 * r35;
    r106 = r5 * r31;
    r106 = r106 * r76;
    r93 = r5 * r32;
    r93 = r93 * r90;
    r111 = r106 + r93;
    r109 = r109 + r111;
    r71 = fmaf(r71, r33, r12 * r80);
    r71 = r71 + r81;
    r71 = fmaf(r8, r71, r9 * r109);
    r110 = r67 + r110;
    r71 = fmaf(r10, r110, r71);
    r105 = fmaf(r71, r104, r105);
    r104 = r34 * r34;
    r110 = 1.0 / r104;
    r67 = r4 * r110;
    r109 = r105 * r67;
    r112 = r5 * r49;
    r112 = r112 * r98;
    r112 = fmaf(r29, r112, r109 * r53);
    r53 = r49 * r49;
    r112 = fmaf(r109, r53, r112);
    r109 = r5 * r27;
    r109 = r109 * r95;
    r112 = fmaf(r29, r109, r112);
    r100 = 1.0 / r100;
    r100 = r26 * r100;
    r26 = r4 * r100;
    r109 = r35 * r72;
    r104 = r34 * r104;
    r104 = rsqrtf(r104);
    r109 = r109 * r105;
    r71 = fmaf(r71, r55, r104 * r109);
    r71 = fmaf(r71, r26, r112 * r103);
    r99 = fmaf(r71, r102, r62 * r99);
    r109 = r112 * r65;
    r34 = r36 * r36;
    r34 = r36 * r34;
    r34 = rsqrtf(r34);
    r34 = r55 * r34;
    r53 = r72 * r62;
    r34 = r34 * r53;
    r99 = fmaf(r34, r109, r99);
    r61 = r61 * r54;
    r113 = r5 * r0;
    r113 = r113 * r101;
    r61 = r61 * r113;
    r114 = r60 * r71;
    r114 = fmaf(r113, r114, r71 * r61);
    r115 = r59 * r71;
    r115 = fmaf(r113, r115, r114 * r54);
    r114 = r58 * r71;
    r114 = fmaf(r113, r114, r115 * r54);
    r115 = r0 * r114;
    r99 = fmaf(r66, r115, r99);
    r116 = r105 * r65;
    r63 = r63 * r104;
    r53 = r53 * r63;
    r99 = fmaf(r53, r116, r99);
    r116 = r105 * r1;
    r115 = r0 * r114;
    r115 = r115 * r64;
    r115 = fmaf(r1, r115, r53 * r116);
    r116 = r112 * r1;
    r115 = fmaf(r34, r116, r115);
    r109 = r57 * r98;
    r109 = r109 * r64;
    r115 = fmaf(r62, r109, r115);
    r117 = r11 * r71;
    r117 = r117 * r64;
    r117 = r117 * r101;
    r115 = fmaf(r1, r117, r115);
    r93 = r108 + r93;
    r108 = r23 * r5;
    r24 = r72 * r24;
    r25 = fmaf(r68, r25, r24);
    r21 = r72 * r21;
    r22 = r72 * r22;
    r117 = r21 + r22;
    r25 = r25 + r117;
    r108 = r108 * r25;
    r109 = r5 * r31;
    r116 = r16 * r17;
    r116 = r116 * r68;
    r118 = r15 * r18;
    r118 = r118 * r68;
    r119 = r116 + r118;
    r120 = r13 * r20;
    r121 = r14 * r19;
    r121 = r121 * r72;
    r120 = fmaf(r68, r120, r121);
    r119 = r119 + r120;
    r109 = fmaf(r119, r109, r108);
    r93 = r93 + r109;
    r122 = r28 * r90;
    r122 = r122 * r96;
    r123 = r119 * r97;
    r124 = r122 + r123;
    r124 = fmaf(r8, r124, r10 * r93);
    r93 = r12 * r23;
    r93 = fmaf(r119, r33, r82 * r93);
    r125 = r5 * r31;
    r125 = r125 * r90;
    r126 = r5 * r28;
    r126 = fmaf(r25, r126, r125);
    r93 = r93 + r126;
    r124 = fmaf(r9, r93, r124);
    r93 = r56 * r124;
    r93 = r93 * r64;
    r127 = r5 * r27;
    r127 = r127 * r124;
    r128 = r49 * r49;
    r129 = r5 * r49;
    r130 = r12 * r31;
    r130 = fmaf(r82, r130, r87);
    r87 = r5 * r28;
    r87 = r87 * r119;
    r130 = r130 + r87;
    r130 = fmaf(r25, r33, r130);
    r131 = r23 * r5;
    r132 = r5 * r32;
    r132 = fmaf(r119, r132, r82 * r131);
    r132 = r132 + r126;
    r132 = fmaf(r8, r132, r10 * r130);
    r130 = r31 * r25;
    r131 = r96 * r130;
    r123 = r123 + r131;
    r132 = fmaf(r9, r123, r132);
    r123 = r5 * r27;
    r123 = fmaf(r124, r123, r132 * r129);
    r129 = r5 * r35;
    r119 = r12 * r28;
    r119 = fmaf(r82, r119, r107);
    r119 = r119 + r109;
    r109 = r5 * r32;
    r109 = fmaf(r25, r109, r87);
    r109 = r109 + r81;
    r109 = fmaf(r9, r109, r8 * r119);
    r131 = r122 + r131;
    r109 = fmaf(r10, r131, r109);
    r123 = fmaf(r109, r129, r123);
    r128 = r128 * r123;
    r128 = fmaf(r67, r128, r29 * r127);
    r127 = r5 * r49;
    r127 = r127 * r132;
    r128 = fmaf(r29, r127, r128);
    r129 = r27 * r27;
    r129 = r129 * r123;
    r128 = fmaf(r67, r129, r128);
    r129 = r128 * r65;
    r129 = fmaf(r34, r129, r62 * r93);
    r93 = r35 * r72;
    r93 = r93 * r123;
    r93 = fmaf(r104, r93, r109 * r55);
    r93 = fmaf(r128, r103, r93 * r26);
    r109 = r58 * r93;
    r127 = r60 * r93;
    r127 = fmaf(r113, r127, r93 * r61);
    r131 = r59 * r93;
    r131 = fmaf(r113, r131, r127 * r54);
    r131 = fmaf(r131, r54, r113 * r109);
    r109 = r0 * r131;
    r129 = fmaf(r66, r109, r129);
    r127 = r123 * r65;
    r129 = fmaf(r53, r127, r129);
    r129 = fmaf(r93, r102, r129);
    r127 = r123 * r1;
    r109 = r11 * r93;
    r109 = r109 * r64;
    r109 = r109 * r101;
    r109 = fmaf(r1, r109, r53 * r127);
    r127 = r57 * r132;
    r127 = r127 * r64;
    r109 = fmaf(r62, r127, r109);
    r122 = r128 * r1;
    r109 = fmaf(r34, r122, r109);
    r119 = r0 * r131;
    r119 = r119 * r64;
    r109 = fmaf(r1, r119, r109);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r99, r115,
        r129, r109);
    r119 = r49 * r49;
    r122 = r5 * r35;
    r127 = r31 * r96;
    r16 = r16 * r18;
    r16 = r16 * r68;
    r81 = r13 * r19;
    r81 = r81 * r68;
    r87 = r16 + r81;
    r82 = r14 * r20;
    r133 = r15 * r17;
    r133 = r133 * r72;
    r82 = fmaf(r68, r82, r133);
    r87 = r87 + r82;
    r127 = r127 * r87;
    r80 = r96 * r80;
    r134 = r127 + r80;
    r135 = r23 * r5;
    r135 = r135 * r87;
    r125 = r125 + r135;
    r136 = r12 * r28;
    r125 = fmaf(r25, r136, r125);
    r125 = fmaf(r76, r33, r125);
    r125 = fmaf(r8, r125, r10 * r134);
    r134 = r5 * r32;
    r134 = fmaf(r5, r130, r87 * r134);
    r134 = r134 + r94;
    r125 = fmaf(r9, r134, r125);
    r134 = r5 * r49;
    r136 = r5 * r28;
    r136 = r136 * r87;
    r108 = r108 + r136;
    r108 = r108 + r111;
    r87 = fmaf(r87, r33, r12 * r130);
    r87 = r87 + r94;
    r87 = fmaf(r10, r87, r8 * r108);
    r90 = r90 * r97;
    r127 = r127 + r90;
    r87 = fmaf(r9, r127, r87);
    r134 = fmaf(r87, r134, r125 * r122);
    r122 = r5 * r27;
    r136 = r106 + r136;
    r106 = r12 * r23;
    r136 = fmaf(r25, r106, r136);
    r136 = r136 + r107;
    r90 = r80 + r90;
    r90 = fmaf(r8, r90, r9 * r136);
    r136 = r5 * r32;
    r136 = fmaf(r76, r136, r135);
    r136 = r136 + r126;
    r90 = fmaf(r10, r136, r90);
    r134 = fmaf(r90, r122, r134);
    r119 = r119 * r134;
    r122 = r27 * r27;
    r122 = r122 * r134;
    r122 = fmaf(r67, r122, r67 * r119);
    r119 = r5 * r49;
    r119 = r119 * r87;
    r122 = fmaf(r29, r119, r122);
    r136 = r5 * r27;
    r136 = r136 * r90;
    r122 = fmaf(r29, r136, r122);
    r136 = r35 * r72;
    r136 = r136 * r134;
    r125 = fmaf(r125, r55, r104 * r136);
    r125 = fmaf(r125, r26, r122 * r103);
    r136 = r60 * r125;
    r136 = fmaf(r125, r61, r113 * r136);
    r119 = r59 * r125;
    r119 = fmaf(r113, r119, r136 * r54);
    r136 = r58 * r125;
    r136 = fmaf(r113, r136, r119 * r54);
    r119 = r0 * r136;
    r126 = r56 * r90;
    r126 = r126 * r64;
    r126 = fmaf(r62, r126, r66 * r119);
    r119 = r122 * r65;
    r126 = fmaf(r34, r119, r126);
    r135 = r134 * r65;
    r126 = fmaf(r53, r135, r126);
    r126 = fmaf(r125, r102, r126);
    r135 = r57 * r87;
    r135 = r135 * r64;
    r119 = r134 * r1;
    r119 = fmaf(r53, r119, r62 * r135);
    r135 = r11 * r125;
    r135 = r135 * r64;
    r135 = r135 * r101;
    r119 = fmaf(r1, r135, r119);
    r76 = r122 * r1;
    r119 = fmaf(r34, r76, r119);
    r80 = r0 * r136;
    r80 = r80 * r64;
    r119 = fmaf(r1, r80, r119);
    r80 = r35 * r72;
    r76 = r5 * r48;
    r135 = r5 * r44;
    r135 = fmaf(r49, r135, r27 * r76);
    r76 = r5 * r40;
    r135 = fmaf(r35, r76, r135);
    r80 = r80 * r135;
    r80 = fmaf(r40, r55, r104 * r80);
    r76 = r49 * r49;
    r76 = r76 * r135;
    r107 = r5 * r48;
    r107 = r107 * r27;
    r107 = fmaf(r29, r107, r67 * r76);
    r76 = r27 * r27;
    r76 = r76 * r135;
    r107 = fmaf(r67, r76, r107);
    r106 = r5 * r44;
    r106 = r106 * r49;
    r107 = fmaf(r29, r106, r107);
    r80 = fmaf(r107, r103, r80 * r26);
    r106 = r107 * r65;
    r106 = fmaf(r34, r106, r80 * r102);
    r76 = r59 * r80;
    r25 = r60 * r80;
    r25 = fmaf(r113, r25, r80 * r61);
    r25 = fmaf(r25, r54, r113 * r76);
    r76 = r58 * r80;
    r76 = fmaf(r113, r76, r25 * r54);
    r25 = r0 * r76;
    r106 = fmaf(r66, r25, r106);
    r127 = r135 * r65;
    r106 = fmaf(r53, r127, r106);
    r108 = r56 * r48;
    r108 = r108 * r64;
    r106 = fmaf(r62, r108, r106);
    r108 = r11 * r80;
    r108 = r108 * r64;
    r108 = r108 * r101;
    r127 = r107 * r1;
    r127 = fmaf(r34, r127, r1 * r108);
    r108 = r135 * r1;
    r127 = fmaf(r53, r108, r127);
    r25 = r0 * r76;
    r25 = r25 * r64;
    r127 = fmaf(r1, r25, r127);
    r94 = r57 * r44;
    r94 = r94 * r64;
    r127 = fmaf(r62, r94, r127);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r126, r119,
        r106, r127);
    r94 = r49 * r49;
    r25 = r5 * r45;
    r108 = r5 * r46;
    r108 = fmaf(r49, r108, r27 * r25);
    r25 = r5 * r50;
    r108 = fmaf(r35, r25, r108);
    r94 = r94 * r108;
    r25 = r5 * r45;
    r25 = r25 * r27;
    r25 = fmaf(r29, r25, r67 * r94);
    r94 = r5 * r46;
    r94 = r94 * r49;
    r25 = fmaf(r29, r94, r25);
    r130 = r27 * r27;
    r130 = r130 * r108;
    r25 = fmaf(r67, r130, r25);
    r130 = r25 * r65;
    r94 = r35 * r72;
    r94 = r94 * r108;
    r94 = fmaf(r50, r55, r104 * r94);
    r94 = fmaf(r94, r26, r25 * r103);
    r130 = fmaf(r94, r102, r34 * r130);
    r111 = r108 * r65;
    r130 = fmaf(r53, r111, r130);
    r137 = r56 * r45;
    r137 = r137 * r64;
    r130 = fmaf(r62, r137, r130);
    r138 = r58 * r94;
    r139 = r59 * r94;
    r140 = r60 * r94;
    r140 = fmaf(r94, r61, r113 * r140);
    r140 = fmaf(r140, r54, r113 * r139);
    r140 = fmaf(r140, r54, r113 * r138);
    r138 = r0 * r140;
    r130 = fmaf(r66, r138, r130);
    r138 = r57 * r46;
    r138 = r138 * r64;
    r137 = r108 * r1;
    r137 = fmaf(r53, r137, r62 * r138);
    r138 = r11 * r94;
    r138 = r138 * r64;
    r138 = r138 * r101;
    r137 = fmaf(r1, r138, r137);
    r111 = r25 * r1;
    r137 = fmaf(r34, r111, r137);
    r139 = r0 * r140;
    r139 = r139 * r64;
    r137 = fmaf(r1, r139, r137);
    r139 = r56 * r42;
    r139 = r139 * r64;
    r111 = r27 * r27;
    r138 = r5 * r42;
    r141 = r5 * r52;
    r141 = fmaf(r49, r141, r27 * r138);
    r138 = r5 * r47;
    r141 = fmaf(r35, r138, r141);
    r111 = r111 * r141;
    r138 = r49 * r49;
    r138 = r138 * r141;
    r138 = fmaf(r67, r138, r67 * r111);
    r111 = r5 * r42;
    r111 = r111 * r27;
    r138 = fmaf(r29, r111, r138);
    r142 = r5 * r52;
    r142 = r142 * r49;
    r138 = fmaf(r29, r142, r138);
    r142 = r138 * r65;
    r142 = fmaf(r34, r142, r62 * r139);
    r139 = r35 * r72;
    r139 = r139 * r141;
    r139 = fmaf(r47, r55, r104 * r139);
    r139 = fmaf(r139, r26, r138 * r103);
    r111 = r58 * r139;
    r143 = r59 * r139;
    r144 = r60 * r139;
    r144 = fmaf(r113, r144, r139 * r61);
    r144 = fmaf(r144, r54, r113 * r143);
    r144 = fmaf(r144, r54, r113 * r111);
    r111 = r0 * r144;
    r142 = fmaf(r66, r111, r142);
    r143 = r141 * r65;
    r142 = fmaf(r53, r143, r142);
    r142 = fmaf(r139, r102, r142);
    r143 = r57 * r52;
    r143 = r143 * r64;
    r111 = r138 * r1;
    r111 = fmaf(r34, r111, r62 * r143);
    r143 = r141 * r1;
    r111 = fmaf(r53, r143, r111);
    r145 = r0 * r144;
    r145 = r145 * r64;
    r111 = fmaf(r1, r145, r111);
    r146 = r11 * r139;
    r146 = r146 * r64;
    r146 = r146 * r101;
    r111 = fmaf(r1, r146, r111);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r130, r137,
        r142, r111);
    r146 = r4 * r3;
    r145 = r4 * r2;
    r145 = fmaf(r99, r145, r115 * r146);
    r146 = r4 * r3;
    r143 = r4 * r2;
    r143 = fmaf(r129, r143, r109 * r146);
    r146 = r4 * r2;
    r147 = r4 * r3;
    r147 = fmaf(r119, r147, r126 * r146);
    r146 = r4 * r3;
    r148 = r4 * r2;
    r148 = fmaf(r106, r148, r127 * r146);
    WriteSum4<float, float>((float *)inout_shared, r145, r143, r147, r148);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r148 = r4 * r2;
    r147 = r4 * r3;
    r147 = fmaf(r137, r147, r130 * r148);
    r148 = r4 * r3;
    r143 = r4 * r2;
    r143 = fmaf(r142, r143, r111 * r148);
    WriteSum2<float, float>((float *)inout_shared, r147, r143);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r143 = fmaf(r99, r99, r115 * r115);
    r147 = fmaf(r129, r129, r109 * r109);
    r148 = fmaf(r126, r126, r119 * r119);
    r145 = fmaf(r106, r106, r127 * r127);
    WriteSum4<float, float>((float *)inout_shared, r143, r147, r148, r145);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r145 = fmaf(r130, r130, r137 * r137);
    r148 = fmaf(r111, r111, r142 * r142);
    WriteSum2<float, float>((float *)inout_shared, r145, r148);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r148 = fmaf(r99, r129, r115 * r109);
    r145 = fmaf(r115, r119, r99 * r126);
    r147 = fmaf(r99, r106, r115 * r127);
    r143 = fmaf(r115, r137, r99 * r130);
    WriteSum4<float, float>((float *)inout_shared, r148, r145, r147, r143);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r115 = fmaf(r115, r111, r99 * r142);
    r99 = fmaf(r129, r126, r109 * r119);
    r143 = fmaf(r129, r106, r109 * r127);
    r147 = fmaf(r109, r137, r129 * r130);
    WriteSum4<float, float>((float *)inout_shared, r115, r99, r143, r147);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r109 = fmaf(r109, r111, r129 * r142);
    r129 = fmaf(r126, r106, r119 * r127);
    r147 = fmaf(r126, r130, r119 * r137);
    r126 = fmaf(r126, r142, r119 * r111);
    WriteSum4<float, float>((float *)inout_shared, r109, r129, r147, r126);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r126 = fmaf(r127, r137, r106 * r130);
    r106 = fmaf(r106, r142, r127 * r111);
    r142 = fmaf(r130, r142, r137 * r111);
    WriteSum3<float, float>((float *)inout_shared, r126, r106, r142);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r142 = r5 * r27;
    r106 = r5 * r28;
    r118 = r118 + r121;
    r118 = r118 + r79;
    r79 = r5 * r32;
    r70 = r73 + r70;
    r70 = r70 + r117;
    r79 = fmaf(r70, r79, r118 * r106);
    r106 = r23 * r5;
    r117 = r14 * r18;
    r117 = r117 * r68;
    r126 = r15 * r19;
    r126 = r126 * r68;
    r130 = r117 + r126;
    r130 = r130 + r92;
    r92 = r5 * r31;
    r85 = r85 + r83;
    r85 = r85 + r82;
    r92 = fmaf(r85, r92, r130 * r106);
    r79 = r79 + r92;
    r79 = fmaf(r38, r42, r10 * r79);
    r106 = r17 * r18;
    r106 = r106 * r12;
    r6 = r6 + r106;
    r82 = r28 * r96;
    r82 = r82 * r70;
    r111 = r85 * r97;
    r137 = r82 + r111;
    r127 = r12 * r23;
    r127 = fmaf(r85, r33, r118 * r127);
    r147 = r5 * r28;
    r129 = r5 * r31;
    r129 = fmaf(r70, r129, r130 * r147);
    r127 = r127 + r129;
    r79 = fmaf(r39, r6, r79);
    r79 = fmaf(r8, r137, r79);
    r79 = fmaf(r9, r127, r79);
    r142 = r142 * r79;
    r127 = r27 * r27;
    r137 = r5 * r27;
    r6 = r5 * r49;
    r147 = r31 * r96;
    r147 = r147 * r130;
    r111 = r147 + r111;
    r109 = r12 * r31;
    r109 = fmaf(r130, r33, r118 * r109);
    r119 = r5 * r28;
    r143 = r23 * r5;
    r143 = fmaf(r70, r143, r85 * r119);
    r109 = r109 + r143;
    r109 = fmaf(r10, r109, r9 * r111);
    r111 = r19 * r19;
    r119 = r20 * r20;
    r119 = r119 * r4;
    r99 = r111 + r119;
    r115 = r17 * r17;
    r145 = r18 * r18;
    r145 = r145 * r4;
    r148 = r115 + r145;
    r146 = r99 + r148;
    r149 = r23 * r5;
    r150 = r5 * r32;
    r150 = fmaf(r85, r150, r118 * r149);
    r150 = r150 + r129;
    r109 = fmaf(r39, r146, r109);
    r109 = fmaf(r38, r52, r109);
    r109 = fmaf(r8, r150, r109);
    r6 = fmaf(r109, r6, r79 * r137);
    r137 = r5 * r35;
    r150 = r5 * r31;
    r146 = r5 * r32;
    r146 = fmaf(r130, r146, r118 * r150);
    r146 = r146 + r143;
    r143 = r12 * r28;
    r70 = fmaf(r70, r33, r118 * r143);
    r70 = r70 + r92;
    r70 = fmaf(r8, r70, r9 * r146);
    r145 = r111 + r145;
    r111 = r20 * r20;
    r146 = r17 * r17;
    r146 = r146 * r4;
    r92 = r111 + r146;
    r145 = r145 + r92;
    r143 = r18 * r19;
    r143 = r143 * r12;
    r51 = r51 + r143;
    r147 = r82 + r147;
    r70 = fmaf(r38, r145, r70);
    r70 = fmaf(r39, r51, r70);
    r70 = fmaf(r10, r147, r70);
    r6 = fmaf(r70, r137, r6);
    r127 = r127 * r6;
    r127 = fmaf(r67, r127, r29 * r142);
    r142 = r49 * r49;
    r142 = r142 * r6;
    r127 = fmaf(r67, r142, r127);
    r137 = r5 * r49;
    r137 = r137 * r109;
    r127 = fmaf(r29, r137, r127);
    r137 = r35 * r72;
    r137 = r137 * r6;
    r70 = fmaf(r70, r55, r104 * r137);
    r70 = fmaf(r70, r26, r127 * r103);
    r137 = r60 * r70;
    r137 = fmaf(r70, r61, r113 * r137);
    r142 = r59 * r70;
    r142 = fmaf(r113, r142, r137 * r54);
    r137 = r58 * r70;
    r137 = fmaf(r113, r137, r142 * r54);
    r142 = r0 * r137;
    r147 = r127 * r65;
    r147 = fmaf(r34, r147, r66 * r142);
    r142 = r6 * r65;
    r147 = fmaf(r53, r142, r147);
    r51 = r56 * r79;
    r51 = r51 * r64;
    r147 = fmaf(r62, r51, r147);
    r147 = fmaf(r70, r102, r147);
    r51 = r11 * r70;
    r51 = r51 * r64;
    r51 = r51 * r101;
    r142 = r0 * r137;
    r142 = r142 * r64;
    r142 = fmaf(r1, r142, r1 * r51);
    r51 = r6 * r1;
    r142 = fmaf(r53, r51, r142);
    r145 = r127 * r1;
    r142 = fmaf(r34, r145, r142);
    r82 = r57 * r109;
    r82 = r82 * r64;
    r142 = fmaf(r62, r82, r142);
    r82 = r5 * r31;
    r81 = r133 + r81;
    r81 = r81 + r86;
    r86 = r5 * r32;
    r22 = r22 + r24;
    r22 = r22 + r74;
    r86 = fmaf(r22, r86, r81 * r82);
    r82 = r23 * r5;
    r88 = r91 + r88;
    r74 = r13 * r17;
    r74 = r74 * r68;
    r88 = r88 + r126;
    r88 = r88 + r74;
    r126 = r5 * r28;
    r77 = r77 + r75;
    r77 = r77 + r116;
    r77 = r77 + r121;
    r126 = fmaf(r77, r126, r88 * r82);
    r86 = r86 + r126;
    r82 = r12 * r28;
    r82 = fmaf(r88, r33, r81 * r82);
    r121 = r23 * r5;
    r116 = r5 * r31;
    r116 = fmaf(r77, r116, r22 * r121);
    r82 = r82 + r116;
    r82 = fmaf(r8, r82, r9 * r86);
    r119 = r115 + r119;
    r115 = r18 * r18;
    r86 = r19 * r19;
    r86 = r86 * r4;
    r121 = r115 + r86;
    r119 = r119 + r121;
    r68 = r28 * r96;
    r68 = r68 * r88;
    r145 = r31 * r96;
    r145 = r145 * r22;
    r51 = r68 + r145;
    r82 = fmaf(r39, r40, r82);
    r82 = fmaf(r37, r119, r82);
    r82 = fmaf(r10, r51, r82);
    r51 = r35 * r72;
    r119 = r5 * r35;
    r118 = r5 * r27;
    r150 = r5 * r28;
    r130 = r5 * r32;
    r130 = fmaf(r88, r130, r81 * r150);
    r130 = r130 + r116;
    r116 = r17 * r19;
    r116 = r116 * r12;
    r7 = r7 + r116;
    r7 = fmaf(r37, r7, r10 * r130);
    r86 = r111 + r86;
    r86 = r86 + r148;
    r148 = r77 * r97;
    r68 = r68 + r148;
    r111 = r12 * r23;
    r111 = fmaf(r77, r33, r81 * r111);
    r130 = r5 * r31;
    r150 = r5 * r28;
    r150 = fmaf(r22, r150, r88 * r130);
    r111 = r111 + r150;
    r7 = fmaf(r39, r86, r7);
    r7 = fmaf(r8, r68, r7);
    r7 = fmaf(r9, r111, r7);
    r118 = fmaf(r7, r118, r82 * r119);
    r119 = r5 * r49;
    r111 = r12 * r31;
    r22 = fmaf(r22, r33, r81 * r111);
    r22 = r22 + r126;
    r39 = fmaf(r39, r44, r10 * r22);
    r143 = r30 + r143;
    r30 = r23 * r5;
    r22 = r5 * r32;
    r22 = fmaf(r77, r22, r81 * r30);
    r22 = r22 + r150;
    r148 = r145 + r148;
    r39 = fmaf(r37, r143, r39);
    r39 = fmaf(r8, r22, r39);
    r39 = fmaf(r9, r148, r39);
    r118 = fmaf(r39, r119, r118);
    r51 = r51 * r118;
    r51 = fmaf(r104, r51, r82 * r55);
    r82 = r5 * r27;
    r82 = r82 * r7;
    r119 = r49 * r49;
    r119 = r119 * r118;
    r119 = fmaf(r67, r119, r29 * r82);
    r82 = r5 * r49;
    r82 = r82 * r39;
    r119 = fmaf(r29, r82, r119);
    r148 = r27 * r27;
    r148 = r148 * r118;
    r119 = fmaf(r67, r148, r119);
    r51 = fmaf(r119, r103, r51 * r26);
    r148 = r60 * r51;
    r148 = fmaf(r51, r61, r113 * r148);
    r82 = r59 * r51;
    r82 = fmaf(r113, r82, r148 * r54);
    r148 = r58 * r51;
    r148 = fmaf(r113, r148, r82 * r54);
    r82 = r0 * r148;
    r22 = r56 * r7;
    r22 = r22 * r64;
    r22 = fmaf(r62, r22, r66 * r82);
    r118 = r118 * r53;
    r82 = r119 * r65;
    r22 = fmaf(r34, r82, r22);
    r22 = fmaf(r65, r118, r22);
    r22 = fmaf(r51, r102, r22);
    r82 = r0 * r148;
    r82 = r82 * r64;
    r143 = r57 * r39;
    r143 = r143 * r64;
    r143 = fmaf(r62, r143, r1 * r82);
    r82 = r11 * r51;
    r82 = r82 * r64;
    r82 = r82 * r101;
    r143 = fmaf(r1, r82, r143);
    r145 = r119 * r1;
    r143 = fmaf(r34, r145, r143);
    r143 = fmaf(r1, r118, r143);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r147, r142, r22, r143);
    r145 = r27 * r27;
    r118 = r5 * r35;
    r82 = r31 * r96;
    r83 = r84 + r83;
    r83 = r83 + r133;
    r83 = r83 + r16;
    r82 = r82 * r83;
    r96 = r28 * r96;
    r75 = r78 + r75;
    r75 = r75 + r120;
    r96 = r96 * r75;
    r120 = r82 + r96;
    r78 = r5 * r31;
    r73 = r69 + r73;
    r73 = r73 + r21;
    r73 = r73 + r24;
    r24 = r5 * r32;
    r24 = fmaf(r83, r24, r73 * r78);
    r78 = r5 * r28;
    r89 = r91 + r89;
    r89 = r89 + r117;
    r89 = r89 + r74;
    r74 = r23 * r5;
    r74 = fmaf(r75, r74, r89 * r78);
    r24 = r24 + r74;
    r24 = fmaf(r9, r24, r10 * r120);
    r116 = r41 + r116;
    r41 = r12 * r28;
    r41 = fmaf(r75, r33, r73 * r41);
    r120 = r5 * r31;
    r78 = r23 * r5;
    r78 = fmaf(r83, r78, r89 * r120);
    r41 = r41 + r78;
    r24 = fmaf(r38, r116, r24);
    r24 = fmaf(r37, r50, r24);
    r24 = fmaf(r8, r41, r24);
    r41 = r5 * r27;
    r116 = r12 * r23;
    r116 = fmaf(r89, r33, r73 * r116);
    r120 = r5 * r28;
    r117 = r5 * r31;
    r117 = fmaf(r75, r117, r83 * r120);
    r116 = r116 + r117;
    r97 = r89 * r97;
    r96 = r96 + r97;
    r96 = fmaf(r8, r96, r9 * r116);
    r146 = r115 + r146;
    r146 = r146 + r99;
    r99 = r5 * r28;
    r115 = r5 * r32;
    r115 = fmaf(r75, r115, r73 * r99);
    r115 = r115 + r78;
    r96 = fmaf(r37, r45, r96);
    r96 = fmaf(r38, r146, r96);
    r96 = fmaf(r10, r115, r96);
    r41 = fmaf(r96, r41, r24 * r118);
    r118 = r5 * r49;
    r97 = r82 + r97;
    r82 = r23 * r5;
    r115 = r5 * r32;
    r115 = fmaf(r89, r115, r73 * r82);
    r115 = r115 + r117;
    r115 = fmaf(r8, r115, r9 * r97);
    r8 = r12 * r31;
    r33 = fmaf(r83, r33, r73 * r8);
    r33 = r33 + r74;
    r106 = r43 + r106;
    r121 = r92 + r121;
    r115 = fmaf(r10, r33, r115);
    r115 = fmaf(r38, r106, r115);
    r115 = fmaf(r37, r121, r115);
    r41 = fmaf(r115, r118, r41);
    r145 = r145 * r41;
    r118 = r5 * r27;
    r118 = r118 * r96;
    r118 = fmaf(r29, r118, r67 * r145);
    r145 = r49 * r49;
    r145 = r145 * r41;
    r118 = fmaf(r67, r145, r118);
    r67 = r5 * r49;
    r67 = r67 * r115;
    r118 = fmaf(r29, r67, r118);
    r67 = r35 * r72;
    r67 = r67 * r41;
    r67 = fmaf(r104, r67, r24 * r55);
    r67 = fmaf(r67, r26, r118 * r103);
    r24 = r58 * r67;
    r145 = r59 * r67;
    r121 = r60 * r67;
    r121 = fmaf(r113, r121, r67 * r61);
    r121 = fmaf(r121, r54, r113 * r145);
    r121 = fmaf(r121, r54, r113 * r24);
    r24 = r0 * r121;
    r145 = r56 * r96;
    r145 = r145 * r64;
    r145 = fmaf(r62, r145, r66 * r24);
    r24 = r41 * r65;
    r145 = fmaf(r53, r24, r145);
    r37 = r118 * r65;
    r145 = fmaf(r34, r37, r145);
    r145 = fmaf(r67, r102, r145);
    r37 = r118 * r1;
    r24 = r11 * r67;
    r24 = r24 * r64;
    r24 = r24 * r101;
    r24 = fmaf(r1, r24, r34 * r37);
    r37 = r57 * r115;
    r37 = r37 * r64;
    r24 = fmaf(r62, r37, r24);
    r106 = r41 * r1;
    r24 = fmaf(r53, r106, r24);
    r53 = r0 * r121;
    r53 = r53 * r64;
    r24 = fmaf(r1, r53, r24);
    r53 = r56 * r64;
    r106 = r4 * r62;
    r37 = r27 * r65;
    r106 = r106 * r63;
    r106 = fmaf(r37, r106, r62 * r53);
    r53 = r12 * r27;
    r53 = r53 * r49;
    r53 = r53 * r49;
    r38 = r5 * r27;
    r38 = fmaf(r29, r38, r110 * r53);
    r53 = r12 * r27;
    r53 = r53 * r27;
    r53 = r53 * r27;
    r38 = fmaf(r110, r53, r38);
    r53 = r38 * r65;
    r106 = fmaf(r34, r53, r106);
    r33 = r27 * r35;
    r33 = r33 * r104;
    r33 = fmaf(r38, r103, r100 * r33);
    r10 = r58 * r33;
    r92 = r59 * r33;
    r43 = r60 * r33;
    r43 = fmaf(r33, r61, r113 * r43);
    r43 = fmaf(r43, r54, r113 * r92);
    r43 = fmaf(r43, r54, r113 * r10);
    r10 = r0 * r43;
    r106 = fmaf(r66, r10, r106);
    r106 = fmaf(r33, r102, r106);
    r10 = r4 * r27;
    r10 = r10 * r1;
    r10 = r10 * r62;
    r53 = r38 * r1;
    r53 = fmaf(r34, r53, r63 * r10);
    r10 = r0 * r43;
    r10 = r10 * r64;
    r53 = fmaf(r1, r10, r53);
    r92 = r11 * r33;
    r92 = r92 * r64;
    r92 = r92 * r101;
    r53 = fmaf(r1, r92, r53);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r145, r24, r106, r53);
    r92 = r4 * r49;
    r92 = r92 * r65;
    r92 = r92 * r62;
    r10 = r12 * r27;
    r10 = r10 * r27;
    r10 = r10 * r49;
    r74 = r12 * r49;
    r74 = r74 * r49;
    r74 = r74 * r49;
    r74 = fmaf(r110, r74, r110 * r10);
    r10 = r5 * r49;
    r74 = fmaf(r29, r10, r74);
    r10 = r74 * r34;
    r92 = fmaf(r65, r10, r63 * r92);
    r83 = r49 * r35;
    r83 = r83 * r104;
    r74 = fmaf(r74, r103, r100 * r83);
    r83 = r60 * r74;
    r83 = fmaf(r113, r83, r74 * r61);
    r100 = r59 * r74;
    r100 = fmaf(r113, r100, r83 * r54);
    r83 = r58 * r74;
    r83 = fmaf(r113, r83, r100 * r54);
    r100 = r0 * r83;
    r92 = fmaf(r66, r100, r92);
    r92 = fmaf(r74, r102, r92);
    r100 = r57 * r64;
    r8 = r4 * r62;
    r73 = r49 * r1;
    r8 = r8 * r63;
    r8 = fmaf(r73, r8, r62 * r100);
    r100 = r11 * r74;
    r100 = r100 * r64;
    r100 = r100 * r101;
    r8 = fmaf(r1, r100, r8);
    r97 = r0 * r83;
    r97 = r97 * r64;
    r8 = fmaf(r1, r97, r8);
    r8 = fmaf(r1, r10, r8);
    r97 = r12 * r49;
    r97 = r97 * r49;
    r97 = r97 * r35;
    r100 = r12 * r27;
    r100 = r100 * r27;
    r100 = r100 * r35;
    r100 = fmaf(r110, r100, r110 * r97);
    r97 = r100 * r65;
    r110 = r4 * r35;
    r110 = r110 * r35;
    r110 = fmaf(r104, r110, r55);
    r26 = fmaf(r110, r26, r100 * r103);
    r102 = fmaf(r26, r102, r34 * r97);
    r97 = r4 * r35;
    r97 = r97 * r62;
    r97 = r97 * r63;
    r63 = r58 * r26;
    r110 = r59 * r26;
    r103 = r60 * r26;
    r103 = fmaf(r113, r103, r26 * r61);
    r103 = fmaf(r103, r54, r113 * r110);
    r103 = fmaf(r103, r54, r113 * r63);
    r63 = r0 * r103;
    r102 = fmaf(r66, r63, r102);
    r102 = fmaf(r65, r97, r102);
    r63 = r11 * r26;
    r63 = r63 * r64;
    r63 = r63 * r101;
    r63 = fmaf(r1, r63, r1 * r97);
    r97 = r0 * r103;
    r97 = r97 * r64;
    r63 = fmaf(r1, r97, r63);
    r101 = r100 * r1;
    r63 = fmaf(r34, r101, r63);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r92, r8, r102, r63);
    r101 = r4 * r3;
    r97 = r4 * r2;
    r97 = fmaf(r147, r97, r142 * r101);
    r101 = r4 * r2;
    r34 = r4 * r3;
    r34 = fmaf(r143, r34, r22 * r101);
    r101 = r4 * r2;
    r113 = r4 * r3;
    r113 = fmaf(r24, r113, r145 * r101);
    r101 = r4 * r2;
    r110 = r4 * r3;
    r110 = fmaf(r53, r110, r106 * r101);
    WriteSum4<float, float>((float *)inout_shared, r97, r34, r113, r110);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r110 = r4 * r3;
    r113 = r4 * r2;
    r113 = fmaf(r92, r113, r8 * r110);
    r110 = r4 * r3;
    r34 = r4 * r2;
    r34 = fmaf(r102, r34, r63 * r110);
    WriteSum2<float, float>((float *)inout_shared, r113, r34);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r34 = fmaf(r142, r142, r147 * r147);
    r113 = fmaf(r143, r143, r22 * r22);
    r110 = fmaf(r24, r24, r145 * r145);
    r97 = fmaf(r53, r53, r106 * r106);
    WriteSum4<float, float>((float *)inout_shared, r34, r113, r110, r97);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r97 = fmaf(r8, r8, r92 * r92);
    r110 = fmaf(r102, r102, r63 * r63);
    WriteSum2<float, float>((float *)inout_shared, r97, r110);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r110 = fmaf(r142, r143, r147 * r22);
    r97 = fmaf(r147, r145, r142 * r24);
    r113 = fmaf(r142, r53, r147 * r106);
    r34 = fmaf(r142, r8, r147 * r92);
    WriteSum4<float, float>((float *)inout_shared, r110, r97, r113, r34);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r147 = fmaf(r147, r102, r142 * r63);
    r142 = fmaf(r143, r24, r22 * r145);
    r34 = fmaf(r22, r106, r143 * r53);
    r113 = fmaf(r22, r92, r143 * r8);
    WriteSum4<float, float>((float *)inout_shared, r147, r142, r34, r113);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r143 = fmaf(r143, r63, r22 * r102);
    r22 = fmaf(r145, r106, r24 * r53);
    r113 = fmaf(r24, r8, r145 * r92);
    r24 = fmaf(r24, r63, r145 * r102);
    WriteSum4<float, float>((float *)inout_shared, r143, r22, r113, r24);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r24 = fmaf(r106, r92, r53 * r8);
    r53 = fmaf(r53, r63, r106 * r102);
    r63 = fmaf(r8, r63, r92 * r102);
    WriteSum3<float, float>((float *)inout_shared, r24, r53, r63);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r63 = r27 * r64;
    r63 = r63 * r62;
    r53 = r49 * r64;
    r53 = r53 * r62;
    r24 = r0 * r54;
    r24 = r24 * r66;
    r8 = r0 * r54;
    r8 = r8 * r64;
    r8 = r8 * r1;
    WriteIdx4<1024, float, float, float4>(out_focal_and_extra_jac,
                                          0 * out_focal_and_extra_jac_num_alloc,
                                          global_thread_idx, r63, r53, r24, r8);
    r8 = r54 * r66;
    r24 = r0 * r54;
    r8 = r8 * r24;
    r53 = r0 * r0;
    r53 = r53 * r0;
    r53 = r53 * r54;
    r53 = r53 * r64;
    r53 = r53 * r1;
    r63 = r54 * r66;
    r102 = r0 * r24;
    r92 = r0 * r102;
    r63 = r63 * r92;
    r106 = r0 * r0;
    r106 = r106 * r0;
    r106 = r106 * r0;
    r106 = r106 * r0;
    r106 = r106 * r54;
    r106 = r106 * r64;
    r106 = r106 * r1;
    WriteIdx4<1024, float, float, float4>(
        out_focal_and_extra_jac, 4 * out_focal_and_extra_jac_num_alloc,
        global_thread_idx, r8, r53, r63, r106);
    r106 = r54 * r66;
    r63 = r0 * r92;
    r53 = r0 * r63;
    r106 = r106 * r53;
    r8 = r0 * r0;
    r8 = r8 * r0;
    r8 = r8 * r0;
    r8 = r8 * r0;
    r8 = r8 * r0;
    r8 = r8 * r0;
    r8 = r8 * r54;
    r8 = r8 * r64;
    r8 = r8 * r1;
    WriteIdx2<1024, float, float, float2>(out_focal_and_extra_jac,
                                          8 * out_focal_and_extra_jac_num_alloc,
                                          global_thread_idx, r106, r8);
    r8 = r4 * r27;
    r8 = r8 * r2;
    r8 = r8 * r64;
    r8 = r8 * r62;
    r106 = r4 * r49;
    r106 = r106 * r3;
    r106 = r106 * r64;
    r106 = r106 * r62;
    r113 = r4 * r0;
    r113 = r113 * r3;
    r113 = r113 * r54;
    r113 = r113 * r64;
    r22 = r4 * r0;
    r22 = r22 * r2;
    r22 = r22 * r54;
    r22 = fmaf(r66, r22, r1 * r113);
    r113 = r4 * r0;
    r113 = r113 * r0;
    r113 = r113 * r0;
    r113 = r113 * r3;
    r113 = r113 * r54;
    r113 = r113 * r64;
    r143 = r4 * r2;
    r143 = r143 * r54;
    r143 = r143 * r66;
    r143 = fmaf(r24, r143, r1 * r113);
    WriteSum4<float, float>((float *)inout_shared, r8, r106, r22, r143);
  };
  FlushSumShared<4, float>(out_focal_and_extra_njtr,
                           0 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r143 = r4 * r0;
    r143 = r143 * r0;
    r143 = r143 * r0;
    r143 = r143 * r0;
    r143 = r143 * r0;
    r143 = r143 * r3;
    r143 = r143 * r54;
    r143 = r143 * r64;
    r22 = r4 * r2;
    r22 = r22 * r54;
    r22 = r22 * r66;
    r22 = fmaf(r92, r22, r1 * r143);
    r143 = r4 * r0;
    r143 = r143 * r0;
    r143 = r143 * r0;
    r143 = r143 * r0;
    r143 = r143 * r0;
    r143 = r143 * r0;
    r143 = r143 * r0;
    r143 = r143 * r3;
    r143 = r143 * r54;
    r143 = r143 * r64;
    r106 = r4 * r2;
    r106 = r106 * r54;
    r106 = r106 * r66;
    r106 = fmaf(r53, r106, r1 * r143);
    WriteSum2<float, float>((float *)inout_shared, r22, r106);
  };
  FlushSumShared<2, float>(out_focal_and_extra_njtr,
                           4 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r106 = r27 * r27;
    r36 = 1.0 / r36;
    r36 = r29 * r36;
    r36 = r36 * r54;
    r106 = r106 * r11;
    r106 = r106 * r11;
    r106 = r106 * r36;
    r54 = r49 * r49;
    r54 = r54 * r11;
    r54 = r54 * r11;
    r54 = r54 * r36;
    r29 = r36 * r102;
    r22 = r57 * r73;
    r143 = r36 * r102;
    r66 = r56 * r37;
    r143 = fmaf(r66, r143, r22 * r29);
    r29 = r0 * r36;
    r8 = r53 * r29;
    r113 = fmaf(r8, r66, r8 * r22);
    WriteSum4<float, float>((float *)inout_shared, r106, r54, r143, r113);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_diag,
                           0 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r143 = r0 * r0;
    r54 = r0 * r0;
    r54 = r54 * r8;
    r143 = r143 * r54;
    r8 = fmaf(r66, r143, r22 * r143);
    r106 = r0 * r0;
    r145 = r0 * r0;
    r145 = r145 * r143;
    r106 = r106 * r145;
    r106 = fmaf(r66, r106, r22 * r106);
    WriteSum2<float, float>((float *)inout_shared, r8, r106);
  };
  FlushSumShared<2, float>(out_focal_and_extra_precond_diag,
                           4 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r106 = 0.00000000000000000e+00;
    r143 = r62 * r37;
    r143 = r143 * r29;
    r34 = r62 * r36;
    r34 = r34 * r24;
    r34 = r34 * r37;
    r142 = r62 * r36;
    r142 = r142 * r92;
    r142 = r142 * r37;
    WriteSum4<float, float>((float *)inout_shared, r106, r143, r34, r142);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           0 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r142 = r62 * r36;
    r142 = r142 * r53;
    r142 = r142 * r37;
    r37 = r62 * r73;
    r37 = r37 * r29;
    r29 = r62 * r36;
    r29 = r29 * r24;
    r29 = r29 * r73;
    r24 = r62 * r36;
    r24 = r24 * r92;
    r24 = r24 * r73;
    WriteSum4<float, float>((float *)inout_shared, r142, r37, r29, r24);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           4 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r24 = r62 * r36;
    r24 = r24 * r53;
    r24 = r24 * r73;
    r63 = r36 * r63;
    r63 = fmaf(r66, r63, r22 * r63);
    r54 = fmaf(r54, r66, r54 * r22);
    WriteSum4<float, float>((float *)inout_shared, r24, r63, r113, r54);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           8 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r145 = fmaf(r66, r145, r22 * r145);
    WriteSum3<float, float>((float *)inout_shared, r54, r8, r145);
  };
  FlushSumShared<3, float>(out_focal_and_extra_precond_tril,
                           12 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeRigSplitFixedPrincipalPointFixedPointResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc,
    SharedIndex *focal_and_extra_indices, float *pixel,
    unsigned int pixel_num_alloc, float *principal_point,
    unsigned int principal_point_num_alloc, float *point,
    unsigned int point_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr, float *out_pose_jac,
    unsigned int out_pose_jac_num_alloc, float *const out_pose_njtr,
    unsigned int out_pose_njtr_num_alloc, float *const out_pose_precond_diag,
    unsigned int out_pose_precond_diag_num_alloc,
    float *const out_pose_precond_tril,
    unsigned int out_pose_precond_tril_num_alloc,
    float *out_sensor_from_rig_jac,
    unsigned int out_sensor_from_rig_jac_num_alloc,
    float *const out_sensor_from_rig_njtr,
    unsigned int out_sensor_from_rig_njtr_num_alloc,
    float *const out_sensor_from_rig_precond_diag,
    unsigned int out_sensor_from_rig_precond_diag_num_alloc,
    float *const out_sensor_from_rig_precond_tril,
    unsigned int out_sensor_from_rig_precond_tril_num_alloc,
    float *out_focal_and_extra_jac,
    unsigned int out_focal_and_extra_jac_num_alloc,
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
  OpencvFisheyeRigSplitFixedPrincipalPointFixedPointResJacFirstKernel<<<
      n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, sensor_from_rig_indices, focal_and_extra,
      focal_and_extra_num_alloc, focal_and_extra_indices, pixel,
      pixel_num_alloc, principal_point, principal_point_num_alloc, point,
      point_num_alloc, out_res, out_res_num_alloc, out_rTr, out_pose_jac,
      out_pose_jac_num_alloc, out_pose_njtr, out_pose_njtr_num_alloc,
      out_pose_precond_diag, out_pose_precond_diag_num_alloc,
      out_pose_precond_tril, out_pose_precond_tril_num_alloc,
      out_sensor_from_rig_jac, out_sensor_from_rig_jac_num_alloc,
      out_sensor_from_rig_njtr, out_sensor_from_rig_njtr_num_alloc,
      out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, out_focal_and_extra_jac,
      out_focal_and_extra_jac_num_alloc, out_focal_and_extra_njtr,
      out_focal_and_extra_njtr_num_alloc, out_focal_and_extra_precond_diag,
      out_focal_and_extra_precond_diag_num_alloc,
      out_focal_and_extra_precond_tril,
      out_focal_and_extra_precond_tril_num_alloc, problem_size);
}

} // namespace caspar