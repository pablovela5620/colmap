#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeRigFixedPointResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *calib,
        unsigned int calib_num_alloc, SharedIndex *calib_indices, float *pixel,
        unsigned int pixel_num_alloc, float *point,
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
        float *out_calib_jac, unsigned int out_calib_jac_num_alloc,
        float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
        float *const out_calib_precond_diag,
        unsigned int out_calib_precond_diag_num_alloc,
        float *const out_calib_precond_tril,
        unsigned int out_calib_precond_tril_num_alloc, size_t problem_size) {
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
      r141, r142, r143, r144, r145, r146, r147, r148, r149;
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
  };
  LoadShared<3, float, float>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r7, r8,
                       r9);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r10, r11, r12);
    r13 = 1.00000000000000000e+00;
    r14 = -2.00000000000000000e+00;
  };
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r15, r16, r17,
                       r18);
  };
  __syncthreads();
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r19,
                       r20, r21, r22);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r23 = r17 * r22;
    r24 = r16 * r19;
    r25 = r23 + r24;
    r26 = r18 * r21;
    r27 = r15 * r20;
    r25 = r25 + r26;
    r25 = fmaf(r6, r27, r25);
    r28 = r14 * r25;
    r28 = r28 * r25;
    r29 = r13 + r28;
    r30 = r17 * r19;
    r30 = fmaf(r6, r30, r16 * r22);
    r30 = fmaf(r18, r20, r30);
    r30 = fmaf(r15, r21, r30);
    r31 = r14 * r30;
    r31 = r31 * r30;
    r29 = r29 + r31;
    r29 = fmaf(r10, r29, r7);
    r7 = 2.00000000000000000e+00;
    r32 = r7 * r30;
    r33 = fmaf(r18, r19, r15 * r22);
    r34 = r16 * r21;
    r33 = fmaf(r6, r34, r33);
    r33 = fmaf(r17, r20, r33);
    r32 = r32 * r33;
    r34 = fmaf(r16, r20, r15 * r19);
    r34 = fmaf(r17, r21, r34);
    r34 = fmaf(r6, r34, r18 * r22);
    r35 = r14 * r34;
    r36 = fmaf(r25, r35, r32);
    r37 = r25 * r7;
    r37 = r37 * r33;
    r38 = r7 * r30;
    r38 = fmaf(r34, r38, r37);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r39, r40, r41);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r42 = r19 * r21;
    r42 = r42 * r7;
    r43 = r20 * r22;
    r43 = r43 * r7;
    r44 = r42 + r43;
    r45 = r21 * r22;
    r45 = r45 * r14;
    r46 = r19 * r20;
    r46 = r46 * r7;
    r47 = r45 + r46;
    r48 = r21 * r21;
    r48 = r48 * r14;
    r49 = r20 * r20;
    r49 = fmaf(r14, r49, r13);
    r50 = r48 + r49;
    r29 = fmaf(r11, r36, r29);
    r29 = fmaf(r12, r38, r29);
    r29 = fmaf(r41, r44, r29);
    r29 = fmaf(r40, r47, r29);
    r29 = fmaf(r39, r50, r29);
    r38 = r29 * r29;
    r36 = fmaf(r29, r29, r2);
    r51 = r25 * r7;
    r51 = fmaf(r34, r51, r32);
    r51 = fmaf(r10, r51, r8);
    r8 = r21 * r22;
    r8 = r8 * r7;
    r46 = r46 + r8;
    r48 = r13 + r48;
    r32 = r19 * r19;
    r32 = r32 * r14;
    r48 = r48 + r32;
    r52 = r20 * r21;
    r52 = r52 * r7;
    r53 = r19 * r22;
    r53 = r53 * r14;
    r54 = r52 + r53;
    r55 = r25 * r7;
    r55 = r55 * r30;
    r56 = fmaf(r33, r35, r55);
    r28 = r13 + r28;
    r57 = r14 * r33;
    r57 = r57 * r33;
    r28 = r28 + r57;
    r51 = fmaf(r39, r46, r51);
    r51 = fmaf(r40, r48, r51);
    r51 = fmaf(r41, r54, r51);
    r51 = fmaf(r12, r56, r51);
    r51 = fmaf(r11, r28, r51);
    r37 = fmaf(r30, r35, r37);
    r37 = fmaf(r10, r37, r9);
    r9 = r20 * r22;
    r9 = r9 * r14;
    r42 = r42 + r9;
    r49 = r32 + r49;
    r32 = r19 * r22;
    r32 = r32 * r7;
    r52 = r52 + r32;
    r28 = r7 * r33;
    r28 = fmaf(r34, r28, r55);
    r31 = r13 + r31;
    r31 = r31 + r57;
    r37 = fmaf(r39, r42, r37);
    r37 = fmaf(r41, r49, r37);
    r37 = fmaf(r40, r52, r37);
    r37 = fmaf(r11, r28, r37);
    r37 = fmaf(r12, r31, r37);
    r36 = fmaf(r51, r51, r36);
    r36 = fmaf(r37, r37, r36);
    r31 = 1.0 / r36;
    r38 = fmaf(r31, r38, r2);
    r28 = r51 * r51;
    r38 = fmaf(r31, r28, r38);
    r28 = sqrtf(r38);
    r57 = rsqrtf(r36);
    r55 = r37 * r57;
    r2 = copysignf(r2, r55);
    r55 = r2 + r55;
    r2 = atan2f(r28, r55);
    r56 = r2 * r2;
  };
  LoadShared<4, float, float>(calib, 0 * calib_num_alloc, calib_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       calib_indices_loc[threadIdx.x].target, r58, r59, r60,
                       r61);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r0 = fmaf(r1, r56, r0);
    r61 = fmaf(r0, r56, r61);
    r60 = fmaf(r61, r56, r60);
    r62 = fmaf(r60, r56, r13);
    r63 = r2 * r62;
    r64 = rsqrtf(r38);
    r65 = r64 * r57;
    r66 = r58 * r29;
    r67 = r65 * r66;
    r4 = fmaf(r63, r67, r4);
    r5 = fmaf(r5, r6, r3);
    r3 = r59 * r51;
    r68 = r65 * r3;
    r5 = fmaf(r63, r68, r5);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r4, r5);
    r68 = fmaf(r5, r5, r4 * r4);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r68 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r68 = r7 * r29;
    r69 = r7 * r34;
    r70 = 5.00000000000000000e-01;
    r71 = r70 * r24;
    r72 = r70 * r26;
    r73 = r71 + r72;
    r74 = -5.00000000000000000e-01;
    r75 = r74 * r27;
    r76 = fmaf(r70, r23, r75);
    r73 = r73 + r76;
    r77 = r17 * r20;
    r77 = r77 * r74;
    r78 = r16 * r21;
    r78 = fmaf(r70, r78, r77);
    r79 = r15 * r22;
    r79 = r79 * r74;
    r80 = r18 * r19;
    r80 = r80 * r74;
    r81 = r79 + r80;
    r78 = r78 + r81;
    r82 = r30 * r78;
    r69 = fmaf(r7, r82, r73 * r69);
    r83 = r7 * r33;
    r84 = r17 * r19;
    r85 = r15 * r21;
    r85 = r85 * r74;
    r84 = fmaf(r70, r84, r85);
    r86 = r16 * r22;
    r86 = r86 * r74;
    r87 = r18 * r20;
    r87 = r87 * r74;
    r88 = r86 + r87;
    r84 = r84 + r88;
    r89 = r25 * r7;
    r90 = r16 * r20;
    r90 = r90 * r74;
    r91 = r17 * r21;
    r91 = r91 * r74;
    r92 = r90 + r91;
    r93 = r18 * r22;
    r93 = r93 * r70;
    r94 = r15 * r19;
    r94 = fmaf(r74, r94, r93);
    r92 = r92 + r94;
    r89 = r89 * r92;
    r83 = fmaf(r84, r83, r89);
    r69 = r69 + r83;
    r95 = r7 * r30;
    r95 = r95 * r92;
    r96 = r7 * r33;
    r96 = r96 * r73;
    r97 = r95 + r96;
    r98 = r14 * r25;
    r97 = fmaf(r78, r98, r97);
    r97 = fmaf(r84, r35, r97);
    r97 = fmaf(r11, r97, r12 * r69);
    r69 = r30 * r73;
    r98 = -4.00000000000000000e+00;
    r69 = r69 * r98;
    r99 = r25 * r98;
    r100 = r84 * r99;
    r101 = r69 + r100;
    r97 = fmaf(r10, r101, r97);
    r101 = r7 * r51;
    r102 = r14 * r33;
    r103 = r92 * r35;
    r102 = fmaf(r78, r102, r103);
    r104 = r7 * r30;
    r104 = r104 * r84;
    r105 = r25 * r7;
    r105 = fmaf(r73, r105, r104);
    r102 = r102 + r105;
    r106 = r33 * r92;
    r106 = r106 * r98;
    r100 = r106 + r100;
    r100 = fmaf(r11, r100, r12 * r102);
    r102 = r7 * r34;
    r102 = fmaf(r84, r102, r96);
    r96 = r25 * r7;
    r96 = fmaf(r78, r96, r95);
    r102 = r102 + r96;
    r100 = fmaf(r10, r102, r100);
    r101 = fmaf(r100, r101, r97 * r68);
    r68 = r7 * r37;
    r102 = r7 * r33;
    r102 = r102 * r78;
    r95 = r7 * r34;
    r95 = r95 * r92;
    r107 = r102 + r95;
    r105 = r105 + r107;
    r73 = fmaf(r73, r35, r14 * r82);
    r73 = r73 + r83;
    r73 = fmaf(r10, r73, r11 * r105);
    r106 = r69 + r106;
    r73 = fmaf(r12, r106, r73);
    r101 = fmaf(r73, r68, r101);
    r68 = r101 * r66;
    r106 = r74 * r63;
    r69 = r36 * r36;
    r36 = r36 * r69;
    r36 = rsqrtf(r36);
    r105 = r64 * r36;
    r108 = r106 * r105;
    r64 = r70 * r64;
    r109 = 1.0 / r55;
    r64 = r64 * r109;
    r109 = r29 * r29;
    r69 = 1.0 / r69;
    r110 = r6 * r69;
    r111 = r101 * r110;
    r112 = r7 * r51;
    r112 = r112 * r100;
    r112 = fmaf(r31, r112, r111 * r109);
    r109 = r51 * r51;
    r112 = fmaf(r111, r109, r112);
    r111 = r7 * r29;
    r111 = r111 * r97;
    r112 = fmaf(r31, r111, r112);
    r55 = r55 * r55;
    r111 = 1.0 / r55;
    r111 = r28 * r111;
    r28 = r6 * r111;
    r109 = r37 * r74;
    r109 = r109 * r101;
    r73 = fmaf(r73, r57, r36 * r109);
    r73 = fmaf(r73, r28, r112 * r64);
    r109 = r61 * r73;
    r113 = r7 * r2;
    r114 = r55 + r38;
    r114 = 1.0 / r114;
    r55 = r114 * r55;
    r113 = r113 * r55;
    r114 = r0 * r73;
    r1 = r1 * r56;
    r1 = r1 * r113;
    r114 = fmaf(r73, r1, r113 * r114);
    r114 = fmaf(r114, r56, r113 * r109);
    r109 = r60 * r73;
    r109 = fmaf(r113, r109, r114 * r56);
    r114 = r2 * r109;
    r114 = fmaf(r67, r114, r108 * r68);
    r68 = r62 * r55;
    r68 = r68 * r67;
    r115 = r112 * r66;
    r116 = r38 * r38;
    r116 = r38 * r116;
    r116 = rsqrtf(r116);
    r116 = r57 * r116;
    r116 = r116 * r106;
    r114 = fmaf(r116, r115, r114);
    r106 = r58 * r97;
    r106 = r106 * r65;
    r114 = fmaf(r63, r106, r114);
    r114 = fmaf(r73, r68, r114);
    r106 = r59 * r100;
    r106 = r106 * r65;
    r115 = r112 * r3;
    r115 = fmaf(r116, r115, r63 * r106);
    r106 = r62 * r73;
    r106 = r106 * r65;
    r106 = r106 * r55;
    r115 = fmaf(r3, r106, r115);
    r117 = r2 * r109;
    r117 = r117 * r65;
    r115 = fmaf(r3, r117, r115);
    r118 = r101 * r3;
    r115 = fmaf(r108, r118, r115);
    r95 = r104 + r95;
    r104 = r25 * r7;
    r26 = r74 * r26;
    r27 = fmaf(r70, r27, r26);
    r23 = r74 * r23;
    r24 = r74 * r24;
    r118 = r23 + r24;
    r27 = r27 + r118;
    r104 = r104 * r27;
    r117 = r7 * r33;
    r106 = r18 * r19;
    r106 = r106 * r70;
    r119 = r17 * r20;
    r119 = r119 * r70;
    r120 = r106 + r119;
    r121 = r15 * r22;
    r122 = r16 * r21;
    r122 = r122 * r74;
    r121 = fmaf(r70, r121, r122);
    r120 = r120 + r121;
    r117 = fmaf(r120, r117, r104);
    r95 = r95 + r117;
    r123 = r30 * r92;
    r123 = r123 * r98;
    r124 = r120 * r99;
    r125 = r123 + r124;
    r125 = fmaf(r10, r125, r12 * r95);
    r95 = r14 * r25;
    r95 = fmaf(r120, r35, r84 * r95);
    r126 = r7 * r33;
    r126 = r126 * r92;
    r127 = r7 * r30;
    r127 = fmaf(r27, r127, r126);
    r95 = r95 + r127;
    r125 = fmaf(r11, r95, r125);
    r95 = r58 * r125;
    r95 = r95 * r65;
    r128 = r7 * r51;
    r129 = r14 * r33;
    r129 = fmaf(r84, r129, r89);
    r89 = r7 * r30;
    r89 = r89 * r120;
    r129 = r129 + r89;
    r129 = fmaf(r27, r35, r129);
    r130 = r25 * r7;
    r131 = r7 * r34;
    r131 = fmaf(r120, r131, r84 * r130);
    r131 = r131 + r127;
    r131 = fmaf(r10, r131, r12 * r129);
    r129 = r33 * r27;
    r130 = r98 * r129;
    r124 = r124 + r130;
    r131 = fmaf(r11, r124, r131);
    r124 = r7 * r29;
    r124 = fmaf(r125, r124, r131 * r128);
    r128 = r7 * r37;
    r120 = r14 * r30;
    r120 = fmaf(r84, r120, r103);
    r120 = r120 + r117;
    r117 = r7 * r34;
    r117 = fmaf(r27, r117, r89);
    r117 = r117 + r83;
    r117 = fmaf(r11, r117, r10 * r120);
    r130 = r123 + r130;
    r117 = fmaf(r12, r130, r117);
    r124 = fmaf(r117, r128, r124);
    r128 = r124 * r66;
    r128 = fmaf(r108, r128, r63 * r95);
    r95 = r37 * r74;
    r95 = r95 * r124;
    r95 = fmaf(r36, r95, r117 * r57);
    r117 = r7 * r29;
    r117 = r117 * r125;
    r130 = r51 * r51;
    r130 = r130 * r124;
    r130 = fmaf(r110, r130, r31 * r117);
    r117 = r7 * r51;
    r117 = r117 * r131;
    r130 = fmaf(r31, r117, r130);
    r123 = r29 * r29;
    r123 = r123 * r124;
    r130 = fmaf(r110, r123, r130);
    r95 = fmaf(r130, r64, r95 * r28);
    r123 = r130 * r66;
    r128 = fmaf(r116, r123, r128);
    r117 = r60 * r95;
    r120 = r61 * r95;
    r83 = r0 * r95;
    r83 = fmaf(r95, r1, r113 * r83);
    r83 = fmaf(r83, r56, r113 * r120);
    r83 = fmaf(r83, r56, r113 * r117);
    r117 = r2 * r83;
    r128 = fmaf(r67, r117, r128);
    r128 = fmaf(r95, r68, r128);
    r117 = r2 * r83;
    r117 = r117 * r65;
    r123 = r130 * r3;
    r123 = fmaf(r116, r123, r3 * r117);
    r117 = r62 * r95;
    r117 = r117 * r65;
    r117 = r117 * r55;
    r123 = fmaf(r3, r117, r123);
    r120 = r124 * r3;
    r123 = fmaf(r108, r120, r123);
    r89 = r59 * r131;
    r89 = r89 * r65;
    r123 = fmaf(r63, r89, r123);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r114, r115,
        r128, r123);
    r89 = r51 * r51;
    r120 = r7 * r37;
    r117 = r33 * r98;
    r18 = r18 * r20;
    r18 = r18 * r70;
    r84 = r15 * r21;
    r84 = r84 * r70;
    r132 = r18 + r84;
    r133 = r16 * r22;
    r134 = r17 * r19;
    r134 = r134 * r74;
    r133 = fmaf(r70, r133, r134);
    r132 = r132 + r133;
    r117 = r117 * r132;
    r82 = r98 * r82;
    r135 = r117 + r82;
    r136 = r25 * r7;
    r136 = r136 * r132;
    r126 = r126 + r136;
    r137 = r14 * r30;
    r126 = fmaf(r27, r137, r126);
    r126 = fmaf(r78, r35, r126);
    r126 = fmaf(r10, r126, r12 * r135);
    r135 = r7 * r34;
    r135 = fmaf(r7, r129, r132 * r135);
    r135 = r135 + r96;
    r126 = fmaf(r11, r135, r126);
    r135 = r7 * r51;
    r137 = r7 * r30;
    r137 = r137 * r132;
    r104 = r104 + r137;
    r104 = r104 + r107;
    r132 = fmaf(r132, r35, r14 * r129);
    r132 = r132 + r96;
    r132 = fmaf(r12, r132, r10 * r104);
    r92 = r92 * r99;
    r117 = r117 + r92;
    r132 = fmaf(r11, r117, r132);
    r135 = fmaf(r132, r135, r126 * r120);
    r120 = r7 * r29;
    r137 = r102 + r137;
    r102 = r14 * r25;
    r137 = fmaf(r27, r102, r137);
    r137 = r137 + r103;
    r92 = r82 + r92;
    r92 = fmaf(r10, r92, r11 * r137);
    r137 = r7 * r34;
    r137 = fmaf(r78, r137, r136);
    r137 = r137 + r127;
    r92 = fmaf(r12, r137, r92);
    r135 = fmaf(r92, r120, r135);
    r89 = r89 * r135;
    r120 = r29 * r29;
    r120 = r120 * r135;
    r120 = fmaf(r110, r120, r110 * r89);
    r89 = r7 * r51;
    r89 = r89 * r132;
    r120 = fmaf(r31, r89, r120);
    r137 = r7 * r29;
    r137 = r137 * r92;
    r120 = fmaf(r31, r137, r120);
    r137 = r37 * r74;
    r137 = r137 * r135;
    r126 = fmaf(r126, r57, r36 * r137);
    r126 = fmaf(r126, r28, r120 * r64);
    r137 = r61 * r126;
    r89 = r0 * r126;
    r89 = fmaf(r113, r89, r126 * r1);
    r89 = fmaf(r89, r56, r113 * r137);
    r137 = r60 * r126;
    r137 = fmaf(r113, r137, r89 * r56);
    r89 = r2 * r137;
    r127 = r58 * r92;
    r127 = r127 * r65;
    r127 = fmaf(r63, r127, r67 * r89);
    r89 = r135 * r66;
    r127 = fmaf(r108, r89, r127);
    r136 = r120 * r66;
    r127 = fmaf(r116, r136, r127);
    r127 = fmaf(r126, r68, r127);
    r136 = r120 * r3;
    r89 = r62 * r126;
    r89 = r89 * r65;
    r89 = r89 * r55;
    r89 = fmaf(r3, r89, r116 * r136);
    r136 = r59 * r132;
    r136 = r136 * r65;
    r89 = fmaf(r63, r136, r89);
    r78 = r135 * r3;
    r89 = fmaf(r108, r78, r89);
    r82 = r2 * r137;
    r82 = r82 * r65;
    r89 = fmaf(r3, r82, r89);
    r82 = r37 * r74;
    r78 = r7 * r50;
    r136 = r7 * r46;
    r136 = fmaf(r51, r136, r29 * r78);
    r78 = r7 * r42;
    r136 = fmaf(r37, r78, r136);
    r82 = r82 * r136;
    r82 = fmaf(r42, r57, r36 * r82);
    r78 = r51 * r51;
    r78 = r78 * r136;
    r103 = r7 * r50;
    r103 = r103 * r29;
    r103 = fmaf(r31, r103, r110 * r78);
    r78 = r29 * r29;
    r78 = r78 * r136;
    r103 = fmaf(r110, r78, r103);
    r102 = r7 * r46;
    r102 = r102 * r51;
    r103 = fmaf(r31, r102, r103);
    r82 = fmaf(r103, r64, r82 * r28);
    r102 = r58 * r50;
    r102 = r102 * r65;
    r102 = fmaf(r63, r102, r82 * r68);
    r78 = r136 * r66;
    r102 = fmaf(r108, r78, r102);
    r27 = r103 * r66;
    r102 = fmaf(r116, r27, r102);
    r117 = r60 * r82;
    r104 = r0 * r82;
    r104 = fmaf(r113, r104, r82 * r1);
    r96 = r61 * r82;
    r96 = fmaf(r113, r96, r104 * r56);
    r96 = fmaf(r96, r56, r113 * r117);
    r117 = r2 * r96;
    r102 = fmaf(r67, r117, r102);
    r117 = r59 * r46;
    r117 = r117 * r65;
    r27 = r62 * r82;
    r27 = r27 * r65;
    r27 = r27 * r55;
    r27 = fmaf(r3, r27, r63 * r117);
    r117 = r136 * r3;
    r27 = fmaf(r108, r117, r27);
    r78 = r103 * r3;
    r27 = fmaf(r116, r78, r27);
    r104 = r2 * r96;
    r104 = r104 * r65;
    r27 = fmaf(r3, r104, r27);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r127, r89,
        r102, r27);
    r104 = r51 * r51;
    r78 = r7 * r47;
    r117 = r7 * r48;
    r117 = fmaf(r51, r117, r29 * r78);
    r78 = r7 * r52;
    r117 = fmaf(r37, r78, r117);
    r104 = r104 * r117;
    r78 = r7 * r47;
    r78 = r78 * r29;
    r78 = fmaf(r31, r78, r110 * r104);
    r104 = r7 * r48;
    r104 = r104 * r51;
    r78 = fmaf(r31, r104, r78);
    r129 = r29 * r29;
    r129 = r129 * r117;
    r78 = fmaf(r110, r129, r78);
    r129 = r78 * r66;
    r104 = r117 * r66;
    r104 = fmaf(r108, r104, r116 * r129);
    r129 = r37 * r74;
    r129 = r129 * r117;
    r129 = fmaf(r52, r57, r36 * r129);
    r129 = fmaf(r129, r28, r78 * r64);
    r107 = r60 * r129;
    r138 = r0 * r129;
    r138 = fmaf(r113, r138, r129 * r1);
    r139 = r61 * r129;
    r139 = fmaf(r113, r139, r138 * r56);
    r139 = fmaf(r139, r56, r113 * r107);
    r107 = r2 * r139;
    r104 = fmaf(r67, r107, r104);
    r138 = r58 * r47;
    r138 = r138 * r65;
    r104 = fmaf(r63, r138, r104);
    r104 = fmaf(r129, r68, r104);
    r138 = r117 * r3;
    r107 = r2 * r139;
    r107 = r107 * r65;
    r107 = fmaf(r3, r107, r108 * r138);
    r138 = r59 * r48;
    r138 = r138 * r65;
    r107 = fmaf(r63, r138, r107);
    r140 = r62 * r129;
    r140 = r140 * r65;
    r140 = r140 * r55;
    r107 = fmaf(r3, r140, r107);
    r141 = r78 * r3;
    r107 = fmaf(r116, r141, r107);
    r141 = r29 * r29;
    r140 = r7 * r44;
    r138 = r7 * r54;
    r138 = fmaf(r51, r138, r29 * r140);
    r140 = r7 * r49;
    r138 = fmaf(r37, r140, r138);
    r141 = r141 * r138;
    r140 = r51 * r51;
    r140 = r140 * r138;
    r140 = fmaf(r110, r140, r110 * r141);
    r141 = r7 * r44;
    r141 = r141 * r29;
    r140 = fmaf(r31, r141, r140);
    r142 = r7 * r54;
    r142 = r142 * r51;
    r140 = fmaf(r31, r142, r140);
    r142 = r37 * r74;
    r142 = r142 * r138;
    r142 = fmaf(r49, r57, r36 * r142);
    r142 = fmaf(r142, r28, r140 * r64);
    r141 = r60 * r142;
    r143 = r0 * r142;
    r143 = fmaf(r113, r143, r142 * r1);
    r144 = r61 * r142;
    r144 = fmaf(r113, r144, r143 * r56);
    r144 = fmaf(r144, r56, r113 * r141);
    r141 = r2 * r144;
    r141 = fmaf(r67, r141, r142 * r68);
    r143 = r58 * r44;
    r143 = r143 * r65;
    r141 = fmaf(r63, r143, r141);
    r145 = r138 * r66;
    r141 = fmaf(r108, r145, r141);
    r146 = r140 * r66;
    r141 = fmaf(r116, r146, r141);
    r146 = r138 * r3;
    r145 = r62 * r142;
    r145 = r145 * r65;
    r145 = r145 * r55;
    r145 = fmaf(r3, r145, r108 * r146);
    r146 = r2 * r144;
    r146 = r146 * r65;
    r145 = fmaf(r3, r146, r145);
    r143 = r140 * r3;
    r145 = fmaf(r116, r143, r145);
    r147 = r59 * r54;
    r147 = r147 * r65;
    r145 = fmaf(r63, r147, r145);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r104, r107,
        r141, r145);
    r147 = r6 * r4;
    r143 = r6 * r5;
    r143 = fmaf(r115, r143, r114 * r147);
    r147 = r6 * r5;
    r146 = r6 * r4;
    r146 = fmaf(r128, r146, r123 * r147);
    r147 = r6 * r5;
    r148 = r6 * r4;
    r148 = fmaf(r127, r148, r89 * r147);
    r147 = r6 * r4;
    r149 = r6 * r5;
    r149 = fmaf(r27, r149, r102 * r147);
    WriteSum4<float, float>((float *)inout_shared, r143, r146, r148, r149);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r149 = r6 * r4;
    r148 = r6 * r5;
    r148 = fmaf(r107, r148, r104 * r149);
    r149 = r6 * r5;
    r146 = r6 * r4;
    r146 = fmaf(r141, r146, r145 * r149);
    WriteSum2<float, float>((float *)inout_shared, r148, r146);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r146 = fmaf(r115, r115, r114 * r114);
    r148 = fmaf(r123, r123, r128 * r128);
    r149 = fmaf(r89, r89, r127 * r127);
    r143 = fmaf(r102, r102, r27 * r27);
    WriteSum4<float, float>((float *)inout_shared, r146, r148, r149, r143);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r143 = fmaf(r104, r104, r107 * r107);
    r149 = fmaf(r141, r141, r145 * r145);
    WriteSum2<float, float>((float *)inout_shared, r143, r149);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r149 = fmaf(r114, r128, r115 * r123);
    r143 = fmaf(r114, r127, r115 * r89);
    r148 = fmaf(r114, r102, r115 * r27);
    r146 = fmaf(r114, r104, r115 * r107);
    WriteSum4<float, float>((float *)inout_shared, r149, r143, r148, r146);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r114 = fmaf(r114, r141, r115 * r145);
    r115 = fmaf(r128, r127, r123 * r89);
    r146 = fmaf(r123, r27, r128 * r102);
    r148 = fmaf(r128, r104, r123 * r107);
    WriteSum4<float, float>((float *)inout_shared, r114, r115, r146, r148);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r128 = fmaf(r128, r141, r123 * r145);
    r123 = fmaf(r89, r27, r127 * r102);
    r148 = fmaf(r127, r104, r89 * r107);
    r89 = fmaf(r89, r145, r127 * r141);
    WriteSum4<float, float>((float *)inout_shared, r128, r123, r148, r89);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r89 = fmaf(r102, r104, r27 * r107);
    r27 = fmaf(r27, r145, r102 * r141);
    r145 = fmaf(r107, r145, r104 * r141);
    WriteSum3<float, float>((float *)inout_shared, r89, r27, r145);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r145 = r7 * r29;
    r27 = r7 * r30;
    r119 = r119 + r122;
    r119 = r119 + r81;
    r81 = r7 * r34;
    r72 = r75 + r72;
    r72 = r72 + r118;
    r81 = fmaf(r72, r81, r119 * r27);
    r27 = r25 * r7;
    r118 = r16 * r20;
    r118 = r118 * r70;
    r89 = r17 * r21;
    r89 = r89 * r70;
    r107 = r118 + r89;
    r107 = r107 + r94;
    r94 = r7 * r33;
    r87 = r87 + r85;
    r87 = r87 + r133;
    r94 = fmaf(r87, r94, r107 * r27);
    r81 = r81 + r94;
    r81 = fmaf(r40, r44, r12 * r81);
    r27 = r19 * r20;
    r27 = r27 * r14;
    r8 = r8 + r27;
    r133 = r30 * r98;
    r133 = r133 * r72;
    r141 = r87 * r99;
    r104 = r133 + r141;
    r102 = r14 * r25;
    r102 = fmaf(r87, r35, r119 * r102);
    r148 = r7 * r30;
    r123 = r7 * r33;
    r123 = fmaf(r72, r123, r107 * r148);
    r102 = r102 + r123;
    r81 = fmaf(r41, r8, r81);
    r81 = fmaf(r10, r104, r81);
    r81 = fmaf(r11, r102, r81);
    r102 = r7 * r51;
    r104 = r33 * r98;
    r104 = r104 * r107;
    r141 = r104 + r141;
    r8 = r14 * r33;
    r8 = fmaf(r107, r35, r119 * r8);
    r148 = r7 * r30;
    r128 = r25 * r7;
    r128 = fmaf(r72, r128, r87 * r148);
    r8 = r8 + r128;
    r8 = fmaf(r12, r8, r11 * r141);
    r141 = r21 * r21;
    r148 = r22 * r22;
    r148 = r148 * r6;
    r127 = r141 + r148;
    r146 = r19 * r19;
    r115 = r20 * r20;
    r115 = r115 * r6;
    r114 = r146 + r115;
    r143 = r127 + r114;
    r149 = r25 * r7;
    r147 = r7 * r34;
    r147 = fmaf(r87, r147, r119 * r149);
    r147 = r147 + r123;
    r8 = fmaf(r41, r143, r8);
    r8 = fmaf(r40, r54, r8);
    r8 = fmaf(r10, r147, r8);
    r102 = fmaf(r8, r102, r81 * r145);
    r145 = r7 * r37;
    r147 = r7 * r33;
    r143 = r7 * r34;
    r143 = fmaf(r107, r143, r119 * r147);
    r143 = r143 + r128;
    r128 = r14 * r30;
    r72 = fmaf(r72, r35, r119 * r128);
    r72 = r72 + r94;
    r72 = fmaf(r10, r72, r11 * r143);
    r115 = r141 + r115;
    r141 = r22 * r22;
    r143 = r19 * r19;
    r143 = r143 * r6;
    r94 = r141 + r143;
    r115 = r115 + r94;
    r128 = r20 * r21;
    r128 = r128 * r14;
    r53 = r53 + r128;
    r104 = r133 + r104;
    r72 = fmaf(r40, r115, r72);
    r72 = fmaf(r41, r53, r72);
    r72 = fmaf(r12, r104, r72);
    r102 = fmaf(r72, r145, r102);
    r145 = r102 * r66;
    r104 = r58 * r81;
    r104 = r104 * r65;
    r104 = fmaf(r63, r104, r108 * r145);
    r145 = r7 * r29;
    r145 = r145 * r81;
    r53 = r29 * r29;
    r53 = r53 * r102;
    r53 = fmaf(r110, r53, r31 * r145);
    r145 = r51 * r51;
    r145 = r145 * r102;
    r53 = fmaf(r110, r145, r53);
    r115 = r7 * r51;
    r115 = r115 * r8;
    r53 = fmaf(r31, r115, r53);
    r115 = r37 * r74;
    r115 = r115 * r102;
    r72 = fmaf(r72, r57, r36 * r115);
    r72 = fmaf(r72, r28, r53 * r64);
    r115 = r61 * r72;
    r145 = r0 * r72;
    r145 = fmaf(r72, r1, r113 * r145);
    r145 = fmaf(r145, r56, r113 * r115);
    r115 = r60 * r72;
    r115 = fmaf(r113, r115, r145 * r56);
    r145 = r2 * r115;
    r104 = fmaf(r67, r145, r104);
    r133 = r53 * r66;
    r104 = fmaf(r116, r133, r104);
    r104 = fmaf(r72, r68, r104);
    r133 = r2 * r115;
    r133 = r133 * r65;
    r145 = r62 * r72;
    r145 = r145 * r65;
    r145 = r145 * r55;
    r145 = fmaf(r3, r145, r3 * r133);
    r133 = r102 * r3;
    r145 = fmaf(r108, r133, r145);
    r119 = r59 * r8;
    r119 = r119 * r65;
    r145 = fmaf(r63, r119, r145);
    r147 = r53 * r3;
    r145 = fmaf(r116, r147, r145);
    r147 = r7 * r29;
    r119 = r7 * r30;
    r84 = r134 + r84;
    r84 = r84 + r88;
    r88 = r7 * r34;
    r90 = r93 + r90;
    r133 = r15 * r19;
    r133 = r133 * r70;
    r90 = r90 + r89;
    r90 = r90 + r133;
    r88 = fmaf(r90, r88, r84 * r119);
    r119 = r25 * r7;
    r24 = r24 + r26;
    r24 = r24 + r76;
    r76 = r7 * r33;
    r79 = r79 + r77;
    r79 = r79 + r106;
    r79 = r79 + r122;
    r76 = fmaf(r79, r76, r24 * r119);
    r88 = r88 + r76;
    r119 = r19 * r21;
    r119 = r119 * r14;
    r9 = r9 + r119;
    r9 = fmaf(r39, r9, r12 * r88);
    r88 = r21 * r21;
    r88 = r88 * r6;
    r141 = r141 + r88;
    r141 = r141 + r114;
    r114 = r30 * r98;
    r114 = r114 * r90;
    r122 = r79 * r99;
    r106 = r114 + r122;
    r89 = r14 * r25;
    r89 = fmaf(r79, r35, r84 * r89);
    r70 = r7 * r33;
    r107 = r7 * r30;
    r107 = fmaf(r24, r107, r90 * r70);
    r89 = r89 + r107;
    r9 = fmaf(r41, r141, r9);
    r9 = fmaf(r10, r106, r9);
    r9 = fmaf(r11, r89, r9);
    r147 = r147 * r9;
    r89 = r51 * r51;
    r106 = r7 * r37;
    r141 = r7 * r33;
    r70 = r7 * r34;
    r70 = fmaf(r24, r70, r84 * r141);
    r141 = r25 * r7;
    r123 = r7 * r30;
    r123 = fmaf(r79, r123, r90 * r141);
    r70 = r70 + r123;
    r141 = r14 * r30;
    r90 = fmaf(r90, r35, r84 * r141);
    r90 = r90 + r76;
    r90 = fmaf(r10, r90, r11 * r70);
    r148 = r146 + r148;
    r146 = r20 * r20;
    r88 = r146 + r88;
    r148 = r148 + r88;
    r70 = r33 * r98;
    r70 = r70 * r24;
    r114 = r114 + r70;
    r90 = fmaf(r41, r42, r90);
    r90 = fmaf(r39, r148, r90);
    r90 = fmaf(r12, r114, r90);
    r114 = r7 * r29;
    r114 = fmaf(r9, r114, r90 * r106);
    r106 = r7 * r51;
    r148 = r14 * r33;
    r24 = fmaf(r24, r35, r84 * r148);
    r24 = r24 + r123;
    r41 = fmaf(r41, r46, r12 * r24);
    r128 = r32 + r128;
    r32 = r25 * r7;
    r24 = r7 * r34;
    r24 = fmaf(r79, r24, r84 * r32);
    r24 = r24 + r107;
    r122 = r70 + r122;
    r41 = fmaf(r39, r128, r41);
    r41 = fmaf(r10, r24, r41);
    r41 = fmaf(r11, r122, r41);
    r114 = fmaf(r41, r106, r114);
    r89 = r89 * r114;
    r89 = fmaf(r110, r89, r31 * r147);
    r147 = r7 * r51;
    r147 = r147 * r41;
    r89 = fmaf(r31, r147, r89);
    r106 = r29 * r29;
    r106 = r106 * r114;
    r89 = fmaf(r110, r106, r89);
    r106 = r89 * r66;
    r147 = r37 * r74;
    r147 = r147 * r114;
    r147 = fmaf(r36, r147, r90 * r57);
    r147 = fmaf(r89, r64, r147 * r28);
    r106 = fmaf(r147, r68, r116 * r106);
    r114 = r114 * r108;
    r90 = r60 * r147;
    r122 = r61 * r147;
    r24 = r0 * r147;
    r24 = fmaf(r113, r24, r147 * r1);
    r24 = fmaf(r24, r56, r113 * r122);
    r24 = fmaf(r24, r56, r113 * r90);
    r90 = r2 * r24;
    r106 = fmaf(r67, r90, r106);
    r122 = r58 * r9;
    r122 = r122 * r65;
    r106 = fmaf(r63, r122, r106);
    r106 = fmaf(r66, r114, r106);
    r122 = r59 * r41;
    r122 = r122 * r65;
    r90 = r2 * r24;
    r90 = r90 * r65;
    r90 = fmaf(r3, r90, r63 * r122);
    r122 = r89 * r3;
    r90 = fmaf(r116, r122, r90);
    r128 = r62 * r147;
    r128 = r128 * r65;
    r128 = r128 * r55;
    r90 = fmaf(r3, r128, r90);
    r90 = fmaf(r3, r114, r90);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r104, r145, r106, r90);
    r114 = r14 * r25;
    r75 = r71 + r75;
    r75 = r75 + r23;
    r75 = r75 + r26;
    r91 = r93 + r91;
    r91 = r91 + r118;
    r91 = r91 + r133;
    r114 = fmaf(r91, r35, r75 * r114);
    r133 = r7 * r30;
    r85 = r86 + r85;
    r85 = r85 + r134;
    r85 = r85 + r18;
    r18 = r7 * r33;
    r77 = r80 + r77;
    r77 = r77 + r121;
    r18 = fmaf(r77, r18, r85 * r133);
    r114 = r114 + r18;
    r133 = r30 * r98;
    r133 = r133 * r77;
    r99 = r91 * r99;
    r121 = r133 + r99;
    r121 = fmaf(r10, r121, r11 * r114);
    r143 = r146 + r143;
    r143 = r143 + r127;
    r127 = r7 * r30;
    r146 = r7 * r34;
    r146 = fmaf(r77, r146, r75 * r127);
    r127 = r7 * r33;
    r114 = r25 * r7;
    r114 = fmaf(r85, r114, r91 * r127);
    r146 = r146 + r114;
    r121 = fmaf(r39, r47, r121);
    r121 = fmaf(r40, r143, r121);
    r121 = fmaf(r12, r146, r121);
    r146 = r58 * r121;
    r146 = r146 * r65;
    r143 = r29 * r29;
    r127 = r7 * r37;
    r98 = r33 * r98;
    r98 = r98 * r85;
    r133 = r133 + r98;
    r80 = r7 * r33;
    r134 = r7 * r34;
    r134 = fmaf(r85, r134, r75 * r80);
    r80 = r7 * r30;
    r86 = r25 * r7;
    r86 = fmaf(r77, r86, r91 * r80);
    r134 = r134 + r86;
    r134 = fmaf(r11, r134, r12 * r133);
    r119 = r43 + r119;
    r43 = r14 * r30;
    r77 = fmaf(r77, r35, r75 * r43);
    r77 = r77 + r114;
    r134 = fmaf(r40, r119, r134);
    r134 = fmaf(r39, r52, r134);
    r134 = fmaf(r10, r77, r134);
    r77 = r7 * r29;
    r77 = fmaf(r121, r77, r134 * r127);
    r127 = r7 * r51;
    r99 = r98 + r99;
    r98 = r25 * r7;
    r119 = r7 * r34;
    r119 = fmaf(r91, r119, r75 * r98);
    r119 = r119 + r18;
    r119 = fmaf(r10, r119, r11 * r99);
    r10 = r14 * r33;
    r35 = fmaf(r85, r35, r75 * r10);
    r35 = r35 + r86;
    r27 = r45 + r27;
    r88 = r94 + r88;
    r119 = fmaf(r12, r35, r119);
    r119 = fmaf(r40, r27, r119);
    r119 = fmaf(r39, r88, r119);
    r77 = fmaf(r119, r127, r77);
    r143 = r143 * r77;
    r127 = r7 * r29;
    r127 = r127 * r121;
    r127 = fmaf(r31, r127, r110 * r143);
    r143 = r51 * r51;
    r143 = r143 * r77;
    r127 = fmaf(r110, r143, r127);
    r110 = r7 * r51;
    r110 = r110 * r119;
    r127 = fmaf(r31, r110, r127);
    r110 = r37 * r74;
    r110 = r110 * r77;
    r110 = fmaf(r36, r110, r134 * r57);
    r110 = fmaf(r110, r28, r127 * r64);
    r146 = fmaf(r110, r68, r63 * r146);
    r134 = r127 * r66;
    r146 = fmaf(r116, r134, r146);
    r143 = r60 * r110;
    r88 = r61 * r110;
    r39 = r0 * r110;
    r39 = fmaf(r110, r1, r113 * r39);
    r39 = fmaf(r39, r56, r113 * r88);
    r39 = fmaf(r39, r56, r113 * r143);
    r143 = r2 * r39;
    r146 = fmaf(r67, r143, r146);
    r88 = r77 * r66;
    r146 = fmaf(r108, r88, r146);
    r88 = r59 * r119;
    r88 = r88 * r65;
    r143 = r2 * r39;
    r143 = r143 * r65;
    r143 = fmaf(r3, r143, r63 * r88);
    r88 = r77 * r3;
    r143 = fmaf(r108, r88, r143);
    r108 = r62 * r110;
    r108 = r108 * r65;
    r108 = r108 * r55;
    r143 = fmaf(r3, r108, r143);
    r134 = r127 * r3;
    r143 = fmaf(r116, r134, r143);
    r134 = r6 * r63;
    r108 = r29 * r66;
    r134 = r134 * r105;
    r88 = r29 * r37;
    r88 = r88 * r36;
    r27 = r14 * r29;
    r27 = r27 * r51;
    r27 = r27 * r51;
    r40 = r7 * r29;
    r40 = fmaf(r31, r40, r69 * r27);
    r27 = r14 * r29;
    r27 = r27 * r29;
    r27 = r27 * r29;
    r40 = fmaf(r69, r27, r40);
    r88 = fmaf(r40, r64, r111 * r88);
    r27 = r60 * r88;
    r35 = r0 * r88;
    r35 = fmaf(r88, r1, r113 * r35);
    r12 = r61 * r88;
    r12 = fmaf(r113, r12, r35 * r56);
    r12 = fmaf(r12, r56, r113 * r27);
    r27 = r2 * r12;
    r27 = fmaf(r67, r27, r108 * r134);
    r134 = r58 * r65;
    r27 = fmaf(r63, r134, r27);
    r35 = r40 * r66;
    r27 = fmaf(r116, r35, r27);
    r27 = fmaf(r88, r68, r27);
    r35 = r62 * r88;
    r35 = r35 * r65;
    r35 = r35 * r55;
    r134 = r6 * r29;
    r134 = r134 * r3;
    r134 = r134 * r63;
    r134 = fmaf(r105, r134, r3 * r35);
    r35 = r40 * r3;
    r134 = fmaf(r116, r35, r134);
    r94 = r2 * r12;
    r94 = r94 * r65;
    r134 = fmaf(r3, r94, r134);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r146, r143, r27, r134);
    r94 = r51 * r37;
    r94 = r94 * r36;
    r35 = r14 * r29;
    r35 = r35 * r29;
    r35 = r35 * r51;
    r45 = r14 * r51;
    r45 = r45 * r51;
    r45 = r45 * r51;
    r45 = fmaf(r69, r45, r69 * r35);
    r35 = r7 * r51;
    r45 = fmaf(r31, r35, r45);
    r94 = fmaf(r45, r64, r111 * r94);
    r111 = r6 * r51;
    r111 = r111 * r66;
    r111 = r111 * r63;
    r111 = fmaf(r105, r111, r94 * r68);
    r35 = r60 * r94;
    r86 = r0 * r94;
    r86 = fmaf(r94, r1, r113 * r86);
    r85 = r61 * r94;
    r85 = fmaf(r113, r85, r86 * r56);
    r85 = fmaf(r85, r56, r113 * r35);
    r35 = r2 * r85;
    r111 = fmaf(r67, r35, r111);
    r45 = r45 * r116;
    r111 = fmaf(r66, r45, r111);
    r35 = r2 * r85;
    r35 = r35 * r65;
    r35 = fmaf(r3, r35, r3 * r45);
    r45 = r59 * r65;
    r35 = fmaf(r63, r45, r35);
    r86 = r6 * r63;
    r10 = r51 * r3;
    r86 = r86 * r105;
    r35 = fmaf(r10, r86, r35);
    r75 = r62 * r94;
    r75 = r75 * r65;
    r75 = r75 * r55;
    r35 = fmaf(r3, r75, r35);
    r75 = r14 * r51;
    r75 = r75 * r51;
    r75 = r75 * r37;
    r86 = r14 * r29;
    r86 = r86 * r29;
    r86 = r86 * r37;
    r86 = fmaf(r69, r86, r69 * r75);
    r75 = r86 * r66;
    r69 = r6 * r37;
    r69 = r69 * r63;
    r69 = r69 * r105;
    r75 = fmaf(r66, r69, r116 * r75);
    r105 = r6 * r37;
    r105 = r105 * r37;
    r105 = fmaf(r36, r105, r57);
    r28 = fmaf(r105, r28, r86 * r64);
    r105 = r61 * r28;
    r64 = r0 * r28;
    r64 = fmaf(r113, r64, r28 * r1);
    r64 = fmaf(r64, r56, r113 * r105);
    r105 = r60 * r28;
    r105 = fmaf(r113, r105, r64 * r56);
    r64 = r2 * r105;
    r75 = fmaf(r67, r64, r75);
    r75 = fmaf(r28, r68, r75);
    r68 = r86 * r3;
    r64 = r62 * r28;
    r64 = r64 * r65;
    r64 = r64 * r55;
    r64 = fmaf(r3, r64, r116 * r68);
    r68 = r2 * r105;
    r68 = r68 * r65;
    r64 = fmaf(r3, r68, r64);
    r64 = fmaf(r3, r69, r64);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r111, r35, r75, r64);
    r69 = r6 * r4;
    r68 = r6 * r5;
    r68 = fmaf(r145, r68, r104 * r69);
    r69 = r6 * r4;
    r116 = r6 * r5;
    r116 = fmaf(r90, r116, r106 * r69);
    r69 = r6 * r4;
    r55 = r6 * r5;
    r55 = fmaf(r143, r55, r146 * r69);
    r69 = r6 * r5;
    r113 = r6 * r4;
    r113 = fmaf(r27, r113, r134 * r69);
    WriteSum4<float, float>((float *)inout_shared, r68, r116, r55, r113);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r113 = r6 * r5;
    r55 = r6 * r4;
    r55 = fmaf(r111, r55, r35 * r113);
    r113 = r6 * r5;
    r116 = r6 * r4;
    r116 = fmaf(r75, r116, r64 * r113);
    WriteSum2<float, float>((float *)inout_shared, r55, r116);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r116 = fmaf(r104, r104, r145 * r145);
    r55 = fmaf(r106, r106, r90 * r90);
    r113 = fmaf(r143, r143, r146 * r146);
    r68 = fmaf(r27, r27, r134 * r134);
    WriteSum4<float, float>((float *)inout_shared, r116, r55, r113, r68);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r68 = fmaf(r111, r111, r35 * r35);
    r113 = fmaf(r75, r75, r64 * r64);
    WriteSum2<float, float>((float *)inout_shared, r68, r113);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r113 = fmaf(r145, r90, r104 * r106);
    r68 = fmaf(r104, r146, r145 * r143);
    r55 = fmaf(r104, r27, r145 * r134);
    r116 = fmaf(r145, r35, r104 * r111);
    WriteSum4<float, float>((float *)inout_shared, r113, r68, r55, r116);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r145 = fmaf(r145, r64, r104 * r75);
    r104 = fmaf(r90, r143, r106 * r146);
    r116 = fmaf(r106, r27, r90 * r134);
    r55 = fmaf(r90, r35, r106 * r111);
    WriteSum4<float, float>((float *)inout_shared, r145, r104, r116, r55);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r106 = fmaf(r106, r75, r90 * r64);
    r90 = fmaf(r146, r27, r143 * r134);
    r55 = fmaf(r143, r35, r146 * r111);
    r146 = fmaf(r146, r75, r143 * r64);
    WriteSum4<float, float>((float *)inout_shared, r106, r90, r55, r146);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r146 = fmaf(r134, r35, r27 * r111);
    r134 = fmaf(r134, r64, r27 * r75);
    r64 = fmaf(r35, r64, r111 * r75);
    WriteSum3<float, float>((float *)inout_shared, r146, r134, r64);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r64 = r29 * r65;
    r64 = r64 * r63;
    r134 = r51 * r65;
    r134 = r134 * r63;
    r146 = r2 * r56;
    r146 = r146 * r67;
    r35 = r2 * r56;
    r35 = r35 * r65;
    r35 = r35 * r3;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 0 * out_calib_jac_num_alloc, global_thread_idx, r64,
        r134, r146, r35);
    r75 = r56 * r67;
    r111 = r2 * r56;
    r75 = r75 * r111;
    r27 = r2 * r2;
    r27 = r27 * r2;
    r27 = r27 * r56;
    r27 = r27 * r65;
    r27 = r27 * r3;
    r55 = r56 * r67;
    r90 = r2 * r111;
    r106 = r2 * r90;
    r55 = r55 * r106;
    r143 = r2 * r2;
    r143 = r143 * r2;
    r143 = r143 * r2;
    r143 = r143 * r2;
    r143 = r143 * r56;
    r143 = r143 * r65;
    r143 = r143 * r3;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 4 * out_calib_jac_num_alloc, global_thread_idx, r75, r27,
        r55, r143);
    r116 = r56 * r67;
    r104 = r2 * r106;
    r145 = r2 * r104;
    r116 = r116 * r145;
    r68 = r2 * r2;
    r68 = r68 * r2;
    r68 = r68 * r2;
    r68 = r68 * r2;
    r68 = r68 * r2;
    r68 = r68 * r2;
    r68 = r68 * r56;
    r68 = r68 * r65;
    r68 = r68 * r3;
    WriteIdx2<1024, float, float, float2>(out_calib_jac,
                                          8 * out_calib_jac_num_alloc,
                                          global_thread_idx, r116, r68);
    r113 = r6 * r29;
    r113 = r113 * r4;
    r113 = r113 * r65;
    r113 = r113 * r63;
    r69 = r6 * r51;
    r69 = r69 * r5;
    r69 = r69 * r65;
    r69 = r69 * r63;
    r1 = r6 * r2;
    r1 = r1 * r5;
    r1 = r1 * r56;
    r1 = r1 * r65;
    r57 = r6 * r2;
    r57 = r57 * r4;
    r57 = r57 * r56;
    r57 = fmaf(r67, r57, r3 * r1);
    r1 = r6 * r2;
    r1 = r1 * r2;
    r1 = r1 * r2;
    r1 = r1 * r5;
    r1 = r1 * r56;
    r1 = r1 * r65;
    r36 = r6 * r4;
    r36 = r36 * r56;
    r36 = r36 * r67;
    r36 = fmaf(r111, r36, r3 * r1);
    WriteSum4<float, float>((float *)inout_shared, r113, r69, r57, r36);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r36 = r6 * r4;
    r57 = r6 * r5;
    r69 = r6 * r2;
    r69 = r69 * r2;
    r69 = r69 * r2;
    r69 = r69 * r2;
    r69 = r69 * r2;
    r69 = r69 * r5;
    r69 = r69 * r56;
    r69 = r69 * r65;
    r113 = r6 * r4;
    r113 = r113 * r56;
    r113 = r113 * r67;
    r113 = fmaf(r106, r113, r3 * r69);
    r69 = r6 * r2;
    r69 = r69 * r2;
    r69 = r69 * r2;
    r69 = r69 * r2;
    r69 = r69 * r2;
    r69 = r69 * r2;
    r69 = r69 * r2;
    r69 = r69 * r5;
    r69 = r69 * r56;
    r69 = r69 * r65;
    r1 = r6 * r4;
    r1 = r1 * r56;
    r1 = r1 * r67;
    r1 = fmaf(r145, r1, r3 * r69);
    WriteSum4<float, float>((float *)inout_shared, r113, r1, r36, r57);
  };
  FlushSumShared<4, float>(out_calib_njtr, 4 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r57 = r29 * r29;
    r38 = 1.0 / r38;
    r38 = r31 * r38;
    r38 = r38 * r56;
    r57 = r57 * r62;
    r57 = r57 * r62;
    r57 = r57 * r38;
    r56 = r51 * r51;
    r56 = r56 * r62;
    r56 = r56 * r62;
    r56 = r56 * r38;
    r31 = r38 * r90;
    r36 = r58 * r108;
    r1 = r38 * r90;
    r113 = r59 * r10;
    r1 = fmaf(r113, r1, r36 * r31);
    r31 = r2 * r38;
    r69 = r145 * r31;
    r67 = fmaf(r69, r113, r69 * r36);
    WriteSum4<float, float>((float *)inout_shared, r57, r56, r1, r67);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r1 = r2 * r2;
    r56 = r2 * r2;
    r56 = r56 * r69;
    r1 = r1 * r56;
    r69 = fmaf(r113, r1, r36 * r1);
    r57 = r2 * r2;
    r45 = r2 * r2;
    r45 = r45 * r1;
    r57 = r57 * r45;
    r57 = fmaf(r113, r57, r36 * r57);
    WriteSum4<float, float>((float *)inout_shared, r69, r57, r13, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           4 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = 0.00000000000000000e+00;
    r57 = r63 * r108;
    r57 = r57 * r31;
    r1 = r63 * r38;
    r1 = r1 * r111;
    r1 = r1 * r108;
    r99 = r63 * r38;
    r99 = r99 * r106;
    r99 = r99 * r108;
    WriteSum4<float, float>((float *)inout_shared, r13, r57, r1, r99);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r99 = r63 * r38;
    r99 = r99 * r145;
    r99 = r99 * r108;
    r108 = r63 * r10;
    r108 = r108 * r31;
    WriteSum4<float, float>((float *)inout_shared, r99, r64, r13, r108);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r108 = r63 * r38;
    r108 = r108 * r111;
    r108 = r108 * r10;
    r111 = r63 * r38;
    r111 = r111 * r106;
    r111 = r111 * r10;
    r106 = r63 * r38;
    r106 = r106 * r145;
    r106 = r106 * r10;
    WriteSum4<float, float>((float *)inout_shared, r108, r111, r106, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           8 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r104 = r38 * r104;
    r104 = fmaf(r113, r104, r36 * r104);
    r56 = fmaf(r56, r113, r56 * r36);
    WriteSum4<float, float>((float *)inout_shared, r134, r104, r67, r56);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           12 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r146, r35, r56, r69);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           16 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r45 = fmaf(r113, r45, r36 * r45);
    WriteSum4<float, float>((float *)inout_shared, r75, r27, r45, r55);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           20 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r143, r116, r68, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           24 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeRigFixedPointResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *calib,
    unsigned int calib_num_alloc, SharedIndex *calib_indices, float *pixel,
    unsigned int pixel_num_alloc, float *point, unsigned int point_num_alloc,
    float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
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
    float *out_calib_jac, unsigned int out_calib_jac_num_alloc,
    float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
    float *const out_calib_precond_diag,
    unsigned int out_calib_precond_diag_num_alloc,
    float *const out_calib_precond_tril,
    unsigned int out_calib_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeRigFixedPointResJacFirstKernel<<<n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, sensor_from_rig_indices, calib,
      calib_num_alloc, calib_indices, pixel, pixel_num_alloc, point,
      point_num_alloc, out_res, out_res_num_alloc, out_rTr, out_pose_jac,
      out_pose_jac_num_alloc, out_pose_njtr, out_pose_njtr_num_alloc,
      out_pose_precond_diag, out_pose_precond_diag_num_alloc,
      out_pose_precond_tril, out_pose_precond_tril_num_alloc,
      out_sensor_from_rig_jac, out_sensor_from_rig_jac_num_alloc,
      out_sensor_from_rig_njtr, out_sensor_from_rig_njtr_num_alloc,
      out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, out_calib_jac,
      out_calib_jac_num_alloc, out_calib_njtr, out_calib_njtr_num_alloc,
      out_calib_precond_diag, out_calib_precond_diag_num_alloc,
      out_calib_precond_tril, out_calib_precond_tril_num_alloc, problem_size);
}

} // namespace caspar