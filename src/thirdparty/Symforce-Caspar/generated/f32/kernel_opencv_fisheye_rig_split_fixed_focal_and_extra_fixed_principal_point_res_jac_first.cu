#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc, float *principal_point,
        unsigned int principal_point_num_alloc, float *out_res,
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
  __shared__ SharedIndex sensor_from_rig_indices_loc[1024];
  sensor_from_rig_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? sensor_from_rig_indices[global_thread_idx]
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
      r105, r106, r107, r108, r109, r110, r111, r112, r113, r114, r115, r116,
      r117, r118, r119, r120, r121, r122, r123, r124, r125, r126, r127, r128,
      r129, r130, r131, r132, r133, r134, r135, r136, r137, r138, r139, r140,
      r141, r142, r143, r144, r145, r146, r147, r148, r149, r150, r151, r152,
      r153, r154, r155, r156, r157, r158, r159, r160, r161;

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
    r42 = r42 * r30;
    r43 = r41 + r42;
    r44 = r19 * r20;
    r44 = r44 * r12;
    r45 = r17 * r18;
    r45 = r45 * r30;
    r46 = r44 + r45;
    r47 = r19 * r19;
    r47 = r47 * r12;
    r48 = r18 * r18;
    r48 = fmaf(r12, r48, r11);
    r49 = r47 + r48;
    r5 = fmaf(r9, r35, r5);
    r5 = fmaf(r10, r37, r5);
    r5 = fmaf(r40, r43, r5);
    r5 = fmaf(r39, r46, r5);
    r5 = fmaf(r38, r49, r5);
    r50 = r5 * r5;
    r51 = fmaf(r5, r5, r0);
    r52 = r23 * r30;
    r52 = fmaf(r33, r52, r31);
    r6 = fmaf(r8, r52, r6);
    r31 = r19 * r20;
    r31 = r31 * r30;
    r45 = r45 + r31;
    r47 = r11 + r47;
    r53 = r17 * r17;
    r53 = r53 * r12;
    r47 = r47 + r53;
    r54 = r18 * r19;
    r54 = r54 * r30;
    r55 = r17 * r20;
    r55 = r55 * r12;
    r56 = r54 + r55;
    r57 = r23 * r30;
    r57 = r57 * r28;
    r58 = fmaf(r32, r34, r57);
    r26 = r11 + r26;
    r59 = r12 * r32;
    r59 = r59 * r32;
    r26 = r26 + r59;
    r6 = fmaf(r38, r45, r6);
    r6 = fmaf(r39, r47, r6);
    r6 = fmaf(r40, r56, r6);
    r6 = fmaf(r10, r58, r6);
    r6 = fmaf(r9, r26, r6);
    r36 = fmaf(r28, r34, r36);
    r7 = fmaf(r8, r36, r7);
    r60 = r18 * r20;
    r60 = r60 * r12;
    r41 = r41 + r60;
    r48 = r53 + r48;
    r53 = r17 * r20;
    r53 = r53 * r30;
    r54 = r54 + r53;
    r61 = r30 * r32;
    r61 = fmaf(r33, r61, r57);
    r29 = r11 + r29;
    r29 = r29 + r59;
    r7 = fmaf(r38, r41, r7);
    r7 = fmaf(r40, r48, r7);
    r7 = fmaf(r39, r54, r7);
    r7 = fmaf(r9, r61, r7);
    r7 = fmaf(r10, r29, r7);
    r51 = fmaf(r6, r6, r51);
    r51 = fmaf(r7, r7, r51);
    r59 = 1.0 / r51;
    r50 = fmaf(r59, r50, r0);
    r57 = r6 * r6;
    r50 = fmaf(r59, r57, r50);
    r57 = sqrtf(r50);
    r62 = rsqrtf(r51);
    r63 = r7 * r62;
    r0 = copysignf(r0, r63);
    r63 = r0 + r63;
    r0 = atan2f(r57, r63);
    r64 = r0 * r0;
    ReadIdx4<1024, float, float, float4>(focal_and_extra,
                                         0 * focal_and_extra_num_alloc,
                                         global_thread_idx, r65, r66, r67, r68);
    r69 = r0 * r0;
    r70 = r0 * r0;
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         4 * focal_and_extra_num_alloc,
                                         global_thread_idx, r71, r72);
    r73 = r72 * r0;
    r73 = fmaf(r0, r73, r71);
    r70 = fmaf(r73, r70, r68);
    r69 = fmaf(r70, r69, r67);
    r64 = fmaf(r69, r64, r11);
    r11 = r0 * r64;
    r67 = rsqrtf(r50);
    r68 = r62 * r67;
    r71 = r65 * r5;
    r74 = r68 * r71;
    r2 = fmaf(r11, r74, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r11 * r68;
    r75 = r66 * r6;
    r3 = fmaf(r75, r1, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r1 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r1 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r1 = r30 * r33;
    r76 = 5.00000000000000000e-01;
    r77 = r76 * r22;
    r78 = r76 * r24;
    r79 = r77 + r78;
    r80 = -5.00000000000000000e-01;
    r81 = r80 * r25;
    r82 = fmaf(r76, r21, r81);
    r79 = r79 + r82;
    r83 = r15 * r18;
    r83 = r83 * r80;
    r84 = r14 * r19;
    r84 = fmaf(r76, r84, r83);
    r85 = r13 * r20;
    r85 = r85 * r80;
    r86 = r16 * r17;
    r86 = r86 * r80;
    r87 = r85 + r86;
    r84 = r84 + r87;
    r88 = r28 * r84;
    r1 = fmaf(r30, r88, r79 * r1);
    r89 = r30 * r32;
    r90 = r15 * r17;
    r91 = r13 * r19;
    r91 = r91 * r80;
    r90 = fmaf(r76, r90, r91);
    r92 = r14 * r20;
    r92 = r92 * r80;
    r93 = r16 * r18;
    r93 = r93 * r80;
    r94 = r92 + r93;
    r90 = r90 + r94;
    r95 = r23 * r30;
    r96 = r14 * r18;
    r96 = r96 * r80;
    r97 = r15 * r19;
    r97 = r97 * r80;
    r98 = r96 + r97;
    r99 = r16 * r20;
    r99 = r99 * r76;
    r100 = r13 * r17;
    r100 = fmaf(r80, r100, r99);
    r98 = r98 + r100;
    r95 = r95 * r98;
    r89 = fmaf(r90, r89, r95);
    r1 = r1 + r89;
    r101 = r30 * r28;
    r101 = r101 * r98;
    r102 = r30 * r32;
    r102 = r102 * r79;
    r103 = r101 + r102;
    r104 = r12 * r23;
    r103 = fmaf(r84, r104, r103);
    r103 = fmaf(r90, r34, r103);
    r103 = fmaf(r9, r103, r10 * r1);
    r1 = r28 * r79;
    r104 = -4.00000000000000000e+00;
    r1 = r1 * r104;
    r105 = r23 * r104;
    r106 = r90 * r105;
    r107 = r1 + r106;
    r103 = fmaf(r8, r107, r103);
    r107 = r65 * r103;
    r107 = r107 * r11;
    r108 = r76 * r67;
    r109 = 1.0 / r63;
    r108 = r108 * r109;
    r109 = r30 * r5;
    r110 = r30 * r6;
    r111 = r12 * r32;
    r112 = r98 * r34;
    r111 = fmaf(r84, r111, r112);
    r113 = r30 * r28;
    r113 = r113 * r90;
    r114 = r23 * r30;
    r114 = fmaf(r79, r114, r113);
    r111 = r111 + r114;
    r115 = r32 * r98;
    r115 = r115 * r104;
    r106 = r115 + r106;
    r106 = fmaf(r9, r106, r10 * r111);
    r111 = r30 * r33;
    r111 = fmaf(r90, r111, r102);
    r102 = r23 * r30;
    r102 = fmaf(r84, r102, r101);
    r111 = r111 + r102;
    r106 = fmaf(r8, r111, r106);
    r110 = fmaf(r106, r110, r103 * r109);
    r109 = r30 * r7;
    r111 = r30 * r32;
    r111 = r111 * r84;
    r101 = r30 * r33;
    r101 = r101 * r98;
    r116 = r111 + r101;
    r114 = r114 + r116;
    r79 = fmaf(r79, r34, r12 * r88);
    r79 = r79 + r89;
    r79 = fmaf(r8, r79, r9 * r114);
    r115 = r1 + r115;
    r79 = fmaf(r10, r115, r79);
    r110 = fmaf(r79, r109, r110);
    r109 = r5 * r5;
    r115 = r51 * r51;
    r1 = 1.0 / r115;
    r114 = r4 * r1;
    r109 = r109 * r114;
    r117 = r30 * r6;
    r117 = r117 * r106;
    r117 = fmaf(r59, r117, r110 * r109);
    r118 = r6 * r6;
    r118 = r118 * r114;
    r114 = r30 * r5;
    r114 = r114 * r103;
    r117 = fmaf(r59, r114, r117);
    r117 = fmaf(r110, r118, r117);
    r63 = r63 * r63;
    r114 = 1.0 / r63;
    r114 = r57 * r114;
    r57 = r4 * r114;
    r119 = r7 * r80;
    r115 = r51 * r115;
    r115 = rsqrtf(r115);
    r119 = r119 * r110;
    r79 = fmaf(r79, r62, r115 * r119);
    r79 = fmaf(r79, r57, r117 * r108);
    r119 = r64 * r79;
    r51 = r63 + r50;
    r51 = 1.0 / r51;
    r63 = r51 * r63;
    r119 = r119 * r63;
    r119 = fmaf(r74, r119, r68 * r107);
    r107 = r50 * r50;
    r107 = r50 * r107;
    r107 = rsqrtf(r107);
    r107 = r62 * r107;
    r50 = r80 * r11;
    r107 = r107 * r50;
    r51 = r71 * r107;
    r120 = r0 * r0;
    r121 = r0 * r0;
    r122 = r72 * r0;
    r123 = r30 * r0;
    r123 = r123 * r63;
    r122 = r122 * r0;
    r122 = r122 * r123;
    r124 = r73 * r79;
    r124 = fmaf(r123, r124, r79 * r122);
    r125 = r70 * r79;
    r125 = fmaf(r123, r125, r124 * r121);
    r121 = r69 * r79;
    r121 = fmaf(r123, r121, r125 * r120);
    r120 = r0 * r121;
    r119 = fmaf(r74, r120, r119);
    r125 = r110 * r71;
    r67 = r67 * r115;
    r50 = r50 * r67;
    r119 = fmaf(r50, r125, r119);
    r119 = fmaf(r117, r51, r119);
    r125 = r110 * r75;
    r120 = r0 * r121;
    r120 = r120 * r68;
    r120 = fmaf(r75, r120, r50 * r125);
    r125 = r117 * r75;
    r120 = fmaf(r107, r125, r120);
    r124 = r66 * r106;
    r124 = r124 * r11;
    r120 = fmaf(r68, r124, r120);
    r126 = r64 * r63;
    r126 = r126 * r68;
    r126 = r126 * r75;
    r120 = fmaf(r79, r126, r120);
    r101 = r113 + r101;
    r113 = r23 * r30;
    r24 = r80 * r24;
    r25 = fmaf(r76, r25, r24);
    r21 = r80 * r21;
    r22 = r80 * r22;
    r124 = r21 + r22;
    r25 = r25 + r124;
    r113 = r113 * r25;
    r125 = r30 * r32;
    r127 = r16 * r17;
    r127 = r127 * r76;
    r128 = r15 * r18;
    r128 = r128 * r76;
    r129 = r127 + r128;
    r130 = r13 * r20;
    r131 = r14 * r19;
    r131 = r131 * r80;
    r130 = fmaf(r76, r130, r131);
    r129 = r129 + r130;
    r125 = fmaf(r129, r125, r113);
    r101 = r101 + r125;
    r132 = r28 * r98;
    r132 = r132 * r104;
    r133 = r129 * r105;
    r134 = r132 + r133;
    r134 = fmaf(r8, r134, r10 * r101);
    r101 = r12 * r23;
    r101 = fmaf(r129, r34, r90 * r101);
    r135 = r30 * r32;
    r135 = r135 * r98;
    r136 = r30 * r28;
    r136 = fmaf(r25, r136, r135);
    r101 = r101 + r136;
    r134 = fmaf(r9, r101, r134);
    r101 = r65 * r134;
    r101 = r101 * r11;
    r137 = r30 * r5;
    r137 = r137 * r134;
    r138 = r30 * r6;
    r139 = r12 * r32;
    r139 = fmaf(r90, r139, r95);
    r95 = r30 * r28;
    r95 = r95 * r129;
    r139 = r139 + r95;
    r139 = fmaf(r25, r34, r139);
    r140 = r23 * r30;
    r141 = r30 * r33;
    r141 = fmaf(r129, r141, r90 * r140);
    r141 = r141 + r136;
    r141 = fmaf(r8, r141, r10 * r139);
    r139 = r32 * r25;
    r140 = r104 * r139;
    r133 = r133 + r140;
    r141 = fmaf(r9, r133, r141);
    r133 = r30 * r5;
    r133 = fmaf(r134, r133, r141 * r138);
    r138 = r30 * r7;
    r129 = r12 * r28;
    r129 = fmaf(r90, r129, r112);
    r129 = r129 + r125;
    r125 = r30 * r33;
    r125 = fmaf(r25, r125, r95);
    r125 = r125 + r89;
    r125 = fmaf(r9, r125, r8 * r129);
    r140 = r132 + r140;
    r125 = fmaf(r10, r140, r125);
    r133 = fmaf(r125, r138, r133);
    r137 = fmaf(r133, r118, r59 * r137);
    r138 = r30 * r6;
    r138 = r138 * r141;
    r137 = fmaf(r59, r138, r137);
    r137 = fmaf(r133, r109, r137);
    r101 = fmaf(r137, r51, r68 * r101);
    r138 = r7 * r80;
    r138 = r138 * r133;
    r138 = fmaf(r115, r138, r125 * r62);
    r138 = fmaf(r137, r108, r138 * r57);
    r125 = r64 * r138;
    r125 = r125 * r63;
    r101 = fmaf(r74, r125, r101);
    r140 = r69 * r138;
    r132 = r0 * r0;
    r129 = r0 * r0;
    r89 = r73 * r138;
    r89 = fmaf(r123, r89, r138 * r122);
    r95 = r70 * r138;
    r95 = fmaf(r123, r95, r89 * r129);
    r132 = fmaf(r95, r132, r123 * r140);
    r140 = r0 * r132;
    r101 = fmaf(r74, r140, r101);
    r95 = r133 * r71;
    r101 = fmaf(r50, r95, r101);
    r95 = r133 * r75;
    r95 = fmaf(r138, r126, r50 * r95);
    r140 = r66 * r141;
    r140 = r140 * r11;
    r95 = fmaf(r68, r140, r95);
    r125 = r137 * r75;
    r95 = fmaf(r107, r125, r95);
    r129 = r0 * r132;
    r129 = r129 * r68;
    r95 = fmaf(r75, r129, r95);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r119, r120,
        r101, r95);
    r129 = r0 * r0;
    r125 = r0 * r0;
    r140 = r30 * r7;
    r89 = r32 * r104;
    r16 = r16 * r18;
    r16 = r16 * r76;
    r90 = r13 * r19;
    r90 = r90 * r76;
    r142 = r16 + r90;
    r143 = r14 * r20;
    r144 = r15 * r17;
    r144 = r144 * r80;
    r143 = fmaf(r76, r143, r144);
    r142 = r142 + r143;
    r89 = r89 * r142;
    r88 = r104 * r88;
    r145 = r89 + r88;
    r146 = r23 * r30;
    r146 = r146 * r142;
    r135 = r135 + r146;
    r147 = r12 * r28;
    r135 = fmaf(r25, r147, r135);
    r135 = fmaf(r84, r34, r135);
    r135 = fmaf(r8, r135, r10 * r145);
    r145 = r30 * r33;
    r145 = fmaf(r30, r139, r142 * r145);
    r145 = r145 + r102;
    r135 = fmaf(r9, r145, r135);
    r145 = r30 * r6;
    r147 = r30 * r28;
    r147 = r147 * r142;
    r113 = r113 + r147;
    r113 = r113 + r116;
    r142 = fmaf(r142, r34, r12 * r139);
    r142 = r142 + r102;
    r142 = fmaf(r10, r142, r8 * r113);
    r98 = r98 * r105;
    r89 = r89 + r98;
    r142 = fmaf(r9, r89, r142);
    r145 = fmaf(r142, r145, r135 * r140);
    r140 = r30 * r5;
    r147 = r111 + r147;
    r111 = r12 * r23;
    r147 = fmaf(r25, r111, r147);
    r147 = r147 + r112;
    r98 = r88 + r98;
    r98 = fmaf(r8, r98, r9 * r147);
    r147 = r30 * r33;
    r147 = fmaf(r84, r147, r146);
    r147 = r147 + r136;
    r98 = fmaf(r10, r147, r98);
    r145 = fmaf(r98, r140, r145);
    r140 = fmaf(r145, r109, r145 * r118);
    r147 = r30 * r6;
    r147 = r147 * r142;
    r140 = fmaf(r59, r147, r140);
    r136 = r30 * r5;
    r136 = r136 * r98;
    r140 = fmaf(r59, r136, r140);
    r136 = r7 * r80;
    r136 = r136 * r145;
    r135 = fmaf(r135, r62, r115 * r136);
    r135 = fmaf(r135, r57, r140 * r108);
    r136 = r73 * r135;
    r136 = fmaf(r135, r122, r123 * r136);
    r147 = r70 * r135;
    r147 = fmaf(r123, r147, r136 * r125);
    r125 = r69 * r135;
    r125 = fmaf(r123, r125, r147 * r129);
    r129 = r0 * r125;
    r147 = r65 * r98;
    r147 = r147 * r11;
    r147 = fmaf(r68, r147, r74 * r129);
    r129 = r64 * r135;
    r129 = r129 * r63;
    r147 = fmaf(r74, r129, r147);
    r136 = r145 * r71;
    r147 = fmaf(r50, r136, r147);
    r147 = fmaf(r140, r51, r147);
    r136 = r66 * r142;
    r136 = r136 * r11;
    r129 = r145 * r75;
    r129 = fmaf(r50, r129, r68 * r136);
    r136 = r140 * r75;
    r129 = fmaf(r107, r136, r129);
    r146 = r0 * r125;
    r146 = r146 * r68;
    r129 = fmaf(r75, r146, r129);
    r129 = fmaf(r135, r126, r129);
    r146 = r7 * r80;
    r136 = r30 * r49;
    r84 = r30 * r45;
    r84 = fmaf(r6, r84, r5 * r136);
    r136 = r30 * r41;
    r84 = fmaf(r7, r136, r84);
    r146 = r146 * r84;
    r146 = fmaf(r41, r62, r115 * r146);
    r136 = r30 * r49;
    r136 = r136 * r5;
    r136 = fmaf(r59, r136, r84 * r118);
    r88 = r30 * r45;
    r88 = r88 * r6;
    r136 = fmaf(r59, r88, r136);
    r136 = fmaf(r84, r109, r136);
    r146 = fmaf(r136, r108, r146 * r57);
    r88 = r64 * r146;
    r88 = r88 * r63;
    r88 = fmaf(r136, r51, r74 * r88);
    r112 = r0 * r0;
    r111 = r70 * r146;
    r25 = r0 * r0;
    r89 = r73 * r146;
    r89 = fmaf(r123, r89, r146 * r122);
    r25 = fmaf(r89, r25, r123 * r111);
    r111 = r69 * r146;
    r111 = fmaf(r123, r111, r25 * r112);
    r112 = r0 * r111;
    r88 = fmaf(r74, r112, r88);
    r25 = r84 * r71;
    r88 = fmaf(r50, r25, r88);
    r89 = r65 * r49;
    r89 = r89 * r11;
    r88 = fmaf(r68, r89, r88);
    r89 = r136 * r75;
    r89 = fmaf(r107, r89, r146 * r126);
    r25 = r84 * r75;
    r89 = fmaf(r50, r25, r89);
    r112 = r0 * r111;
    r112 = r112 * r68;
    r89 = fmaf(r75, r112, r89);
    r113 = r66 * r45;
    r113 = r113 * r11;
    r89 = fmaf(r68, r113, r89);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r147, r129,
        r88, r89);
    r113 = r30 * r46;
    r112 = r30 * r47;
    r112 = fmaf(r6, r112, r5 * r113);
    r113 = r30 * r54;
    r112 = fmaf(r7, r113, r112);
    r113 = r30 * r46;
    r113 = r113 * r5;
    r113 = fmaf(r59, r113, r112 * r118);
    r25 = r30 * r47;
    r25 = r25 * r6;
    r113 = fmaf(r59, r25, r113);
    r113 = fmaf(r112, r109, r113);
    r25 = r7 * r80;
    r25 = r25 * r112;
    r25 = fmaf(r54, r62, r115 * r25);
    r25 = fmaf(r25, r57, r113 * r108);
    r102 = r64 * r25;
    r102 = r102 * r63;
    r102 = fmaf(r74, r102, r113 * r51);
    r139 = r112 * r71;
    r102 = fmaf(r50, r139, r102);
    r116 = r65 * r46;
    r116 = r116 * r11;
    r102 = fmaf(r68, r116, r102);
    r148 = r69 * r25;
    r149 = r0 * r0;
    r150 = r70 * r25;
    r151 = r0 * r0;
    r152 = r73 * r25;
    r152 = fmaf(r25, r122, r123 * r152);
    r151 = fmaf(r152, r151, r123 * r150);
    r149 = fmaf(r151, r149, r123 * r148);
    r148 = r0 * r149;
    r102 = fmaf(r74, r148, r102);
    r148 = r66 * r47;
    r148 = r148 * r11;
    r116 = r112 * r75;
    r116 = fmaf(r50, r116, r68 * r148);
    r148 = r113 * r75;
    r116 = fmaf(r107, r148, r116);
    r139 = r0 * r149;
    r139 = r139 * r68;
    r116 = fmaf(r75, r139, r116);
    r116 = fmaf(r25, r126, r116);
    r139 = r65 * r43;
    r139 = r139 * r11;
    r148 = r30 * r43;
    r151 = r30 * r56;
    r151 = fmaf(r6, r151, r5 * r148);
    r148 = r30 * r48;
    r151 = fmaf(r7, r148, r151);
    r148 = fmaf(r151, r118, r151 * r109);
    r150 = r30 * r43;
    r150 = r150 * r5;
    r148 = fmaf(r59, r150, r148);
    r152 = r30 * r56;
    r152 = r152 * r6;
    r148 = fmaf(r59, r152, r148);
    r139 = fmaf(r148, r51, r68 * r139);
    r152 = r7 * r80;
    r152 = r152 * r151;
    r152 = fmaf(r48, r62, r115 * r152);
    r152 = fmaf(r152, r57, r148 * r108);
    r150 = r64 * r152;
    r150 = r150 * r63;
    r139 = fmaf(r74, r150, r139);
    r153 = r69 * r152;
    r154 = r0 * r0;
    r155 = r70 * r152;
    r156 = r0 * r0;
    r157 = r73 * r152;
    r157 = fmaf(r123, r157, r152 * r122);
    r156 = fmaf(r157, r156, r123 * r155);
    r154 = fmaf(r156, r154, r123 * r153);
    r153 = r0 * r154;
    r139 = fmaf(r74, r153, r139);
    r156 = r151 * r71;
    r139 = fmaf(r50, r156, r139);
    r156 = r66 * r56;
    r156 = r156 * r11;
    r153 = r148 * r75;
    r153 = fmaf(r107, r153, r68 * r156);
    r156 = r151 * r75;
    r153 = fmaf(r50, r156, r153);
    r150 = r0 * r154;
    r150 = r150 * r68;
    r153 = fmaf(r75, r150, r153);
    r153 = fmaf(r152, r126, r153);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r102, r116,
        r139, r153);
    r150 = r4 * r3;
    r156 = r4 * r2;
    r156 = fmaf(r119, r156, r120 * r150);
    r150 = r4 * r3;
    r155 = r4 * r2;
    r155 = fmaf(r101, r155, r95 * r150);
    r150 = r4 * r2;
    r157 = r4 * r3;
    r157 = fmaf(r129, r157, r147 * r150);
    r150 = r4 * r3;
    r158 = r4 * r2;
    r158 = fmaf(r88, r158, r89 * r150);
    WriteSum4<float, float>((float *)inout_shared, r156, r155, r157, r158);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r158 = r4 * r2;
    r157 = r4 * r3;
    r157 = fmaf(r116, r157, r102 * r158);
    r158 = r4 * r3;
    r155 = r4 * r2;
    r155 = fmaf(r139, r155, r153 * r158);
    WriteSum2<float, float>((float *)inout_shared, r157, r155);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r155 = fmaf(r119, r119, r120 * r120);
    r157 = fmaf(r101, r101, r95 * r95);
    r158 = fmaf(r147, r147, r129 * r129);
    r156 = fmaf(r88, r88, r89 * r89);
    WriteSum4<float, float>((float *)inout_shared, r155, r157, r158, r156);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r156 = fmaf(r102, r102, r116 * r116);
    r158 = fmaf(r153, r153, r139 * r139);
    WriteSum2<float, float>((float *)inout_shared, r156, r158);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r158 = fmaf(r119, r101, r120 * r95);
    r156 = fmaf(r120, r129, r119 * r147);
    r157 = fmaf(r119, r88, r120 * r89);
    r155 = fmaf(r120, r116, r119 * r102);
    WriteSum4<float, float>((float *)inout_shared, r158, r156, r157, r155);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r120 = fmaf(r120, r153, r119 * r139);
    r119 = fmaf(r101, r147, r95 * r129);
    r155 = fmaf(r101, r88, r95 * r89);
    r157 = fmaf(r95, r116, r101 * r102);
    WriteSum4<float, float>((float *)inout_shared, r120, r119, r155, r157);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r95 = fmaf(r95, r153, r101 * r139);
    r101 = fmaf(r147, r88, r129 * r89);
    r157 = fmaf(r147, r102, r129 * r116);
    r147 = fmaf(r147, r139, r129 * r153);
    WriteSum4<float, float>((float *)inout_shared, r95, r101, r157, r147);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r147 = fmaf(r89, r116, r88 * r102);
    r88 = fmaf(r88, r139, r89 * r153);
    r139 = fmaf(r102, r139, r116 * r153);
    WriteSum3<float, float>((float *)inout_shared, r147, r88, r139);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r139 = r0 * r0;
    r88 = r0 * r0;
    r147 = r30 * r5;
    r102 = r30 * r28;
    r128 = r128 + r131;
    r128 = r128 + r87;
    r87 = r30 * r33;
    r78 = r81 + r78;
    r78 = r78 + r124;
    r87 = fmaf(r78, r87, r128 * r102);
    r102 = r23 * r30;
    r124 = r14 * r18;
    r124 = r124 * r76;
    r153 = r15 * r19;
    r153 = r153 * r76;
    r116 = r124 + r153;
    r116 = r116 + r100;
    r100 = r30 * r32;
    r93 = r93 + r91;
    r93 = r93 + r143;
    r100 = fmaf(r93, r100, r116 * r102);
    r87 = r87 + r100;
    r87 = fmaf(r39, r43, r10 * r87);
    r102 = r17 * r18;
    r102 = r102 * r12;
    r31 = r31 + r102;
    r143 = r28 * r104;
    r143 = r143 * r78;
    r89 = r93 * r105;
    r157 = r143 + r89;
    r101 = r12 * r23;
    r101 = fmaf(r93, r34, r128 * r101);
    r95 = r30 * r28;
    r129 = r30 * r32;
    r129 = fmaf(r78, r129, r116 * r95);
    r101 = r101 + r129;
    r87 = fmaf(r40, r31, r87);
    r87 = fmaf(r8, r157, r87);
    r87 = fmaf(r9, r101, r87);
    r147 = r147 * r87;
    r101 = r30 * r5;
    r157 = r30 * r6;
    r31 = r32 * r104;
    r31 = r31 * r116;
    r89 = r31 + r89;
    r95 = r12 * r32;
    r95 = fmaf(r116, r34, r128 * r95);
    r155 = r30 * r28;
    r119 = r23 * r30;
    r119 = fmaf(r78, r119, r93 * r155);
    r95 = r95 + r119;
    r95 = fmaf(r10, r95, r9 * r89);
    r89 = r19 * r19;
    r155 = r20 * r20;
    r155 = r155 * r4;
    r120 = r89 + r155;
    r156 = r17 * r17;
    r158 = r18 * r18;
    r158 = r158 * r4;
    r150 = r156 + r158;
    r159 = r120 + r150;
    r160 = r23 * r30;
    r161 = r30 * r33;
    r161 = fmaf(r93, r161, r128 * r160);
    r161 = r161 + r129;
    r95 = fmaf(r40, r159, r95);
    r95 = fmaf(r39, r56, r95);
    r95 = fmaf(r8, r161, r95);
    r157 = fmaf(r95, r157, r87 * r101);
    r101 = r30 * r7;
    r161 = r30 * r32;
    r159 = r30 * r33;
    r159 = fmaf(r116, r159, r128 * r161);
    r159 = r159 + r119;
    r119 = r12 * r28;
    r78 = fmaf(r78, r34, r128 * r119);
    r78 = r78 + r100;
    r78 = fmaf(r8, r78, r9 * r159);
    r158 = r89 + r158;
    r89 = r20 * r20;
    r159 = r17 * r17;
    r159 = r159 * r4;
    r100 = r89 + r159;
    r158 = r158 + r100;
    r119 = r18 * r19;
    r119 = r119 * r12;
    r55 = r55 + r119;
    r31 = r143 + r31;
    r78 = fmaf(r39, r158, r78);
    r78 = fmaf(r40, r55, r78);
    r78 = fmaf(r10, r31, r78);
    r157 = fmaf(r78, r101, r157);
    r147 = fmaf(r157, r109, r59 * r147);
    r101 = r30 * r6;
    r101 = r101 * r95;
    r147 = fmaf(r59, r101, r147);
    r147 = fmaf(r157, r118, r147);
    r101 = r7 * r80;
    r101 = r101 * r157;
    r78 = fmaf(r78, r62, r115 * r101);
    r78 = fmaf(r78, r57, r147 * r108);
    r101 = r73 * r78;
    r101 = fmaf(r78, r122, r123 * r101);
    r31 = r70 * r78;
    r31 = fmaf(r123, r31, r101 * r88);
    r88 = r69 * r78;
    r88 = fmaf(r123, r88, r31 * r139);
    r139 = r0 * r88;
    r139 = fmaf(r147, r51, r74 * r139);
    r31 = r157 * r71;
    r139 = fmaf(r50, r31, r139);
    r101 = r64 * r78;
    r101 = r101 * r63;
    r139 = fmaf(r74, r101, r139);
    r55 = r65 * r87;
    r55 = r55 * r11;
    r139 = fmaf(r68, r55, r139);
    r55 = r0 * r88;
    r55 = r55 * r68;
    r55 = fmaf(r75, r55, r78 * r126);
    r101 = r157 * r75;
    r55 = fmaf(r50, r101, r55);
    r31 = r147 * r75;
    r55 = fmaf(r107, r31, r55);
    r158 = r66 * r95;
    r158 = r158 * r11;
    r55 = fmaf(r68, r158, r55);
    r158 = r0 * r0;
    r31 = r0 * r0;
    r101 = r30 * r32;
    r90 = r144 + r90;
    r90 = r90 + r94;
    r94 = r30 * r33;
    r22 = r22 + r24;
    r22 = r22 + r82;
    r94 = fmaf(r22, r94, r90 * r101);
    r101 = r23 * r30;
    r96 = r99 + r96;
    r82 = r13 * r17;
    r82 = r82 * r76;
    r96 = r96 + r153;
    r96 = r96 + r82;
    r153 = r30 * r28;
    r85 = r85 + r83;
    r85 = r85 + r127;
    r85 = r85 + r131;
    r153 = fmaf(r85, r153, r96 * r101);
    r94 = r94 + r153;
    r101 = r12 * r28;
    r101 = fmaf(r96, r34, r90 * r101);
    r131 = r23 * r30;
    r127 = r30 * r32;
    r127 = fmaf(r85, r127, r22 * r131);
    r101 = r101 + r127;
    r101 = fmaf(r8, r101, r9 * r94);
    r155 = r156 + r155;
    r156 = r18 * r18;
    r94 = r19 * r19;
    r94 = r94 * r4;
    r131 = r156 + r94;
    r155 = r155 + r131;
    r76 = r28 * r104;
    r76 = r76 * r96;
    r143 = r32 * r104;
    r143 = r143 * r22;
    r128 = r76 + r143;
    r101 = fmaf(r40, r41, r101);
    r101 = fmaf(r38, r155, r101);
    r101 = fmaf(r10, r128, r101);
    r128 = r7 * r80;
    r155 = r30 * r7;
    r161 = r30 * r5;
    r116 = r30 * r28;
    r129 = r30 * r33;
    r129 = fmaf(r96, r129, r90 * r116);
    r129 = r129 + r127;
    r127 = r17 * r19;
    r127 = r127 * r12;
    r60 = r60 + r127;
    r60 = fmaf(r38, r60, r10 * r129);
    r94 = r89 + r94;
    r94 = r94 + r150;
    r150 = r85 * r105;
    r76 = r76 + r150;
    r89 = r12 * r23;
    r89 = fmaf(r85, r34, r90 * r89);
    r129 = r30 * r32;
    r116 = r30 * r28;
    r116 = fmaf(r22, r116, r96 * r129);
    r89 = r89 + r116;
    r60 = fmaf(r40, r94, r60);
    r60 = fmaf(r8, r76, r60);
    r60 = fmaf(r9, r89, r60);
    r161 = fmaf(r60, r161, r101 * r155);
    r155 = r30 * r6;
    r89 = r12 * r32;
    r22 = fmaf(r22, r34, r90 * r89);
    r22 = r22 + r153;
    r40 = fmaf(r40, r45, r10 * r22);
    r119 = r53 + r119;
    r53 = r23 * r30;
    r22 = r30 * r33;
    r22 = fmaf(r85, r22, r90 * r53);
    r22 = r22 + r116;
    r150 = r143 + r150;
    r40 = fmaf(r38, r119, r40);
    r40 = fmaf(r8, r22, r40);
    r40 = fmaf(r9, r150, r40);
    r161 = fmaf(r40, r155, r161);
    r128 = r128 * r161;
    r128 = fmaf(r115, r128, r101 * r62);
    r101 = r30 * r5;
    r101 = r101 * r60;
    r101 = fmaf(r161, r118, r59 * r101);
    r155 = r30 * r6;
    r155 = r155 * r40;
    r101 = fmaf(r59, r155, r101);
    r101 = fmaf(r161, r109, r101);
    r128 = fmaf(r101, r108, r128 * r57);
    r155 = r73 * r128;
    r155 = fmaf(r128, r122, r123 * r155);
    r150 = r70 * r128;
    r150 = fmaf(r123, r150, r155 * r31);
    r31 = r69 * r128;
    r31 = fmaf(r123, r31, r150 * r158);
    r158 = r0 * r31;
    r150 = r65 * r60;
    r150 = r150 * r11;
    r150 = fmaf(r68, r150, r74 * r158);
    r158 = r161 * r71;
    r150 = fmaf(r50, r158, r150);
    r155 = r64 * r128;
    r155 = r155 * r63;
    r150 = fmaf(r74, r155, r150);
    r150 = fmaf(r101, r51, r150);
    r155 = r0 * r31;
    r155 = r155 * r68;
    r158 = r66 * r40;
    r158 = r158 * r11;
    r158 = fmaf(r68, r158, r75 * r155);
    r155 = r161 * r75;
    r158 = fmaf(r50, r155, r158);
    r22 = r101 * r75;
    r158 = fmaf(r107, r22, r158);
    r158 = fmaf(r128, r126, r158);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r139, r55, r150, r158);
    r22 = r30 * r7;
    r155 = r32 * r104;
    r91 = r92 + r91;
    r91 = r91 + r144;
    r91 = r91 + r16;
    r155 = r155 * r91;
    r104 = r28 * r104;
    r83 = r86 + r83;
    r83 = r83 + r130;
    r104 = r104 * r83;
    r130 = r155 + r104;
    r86 = r30 * r32;
    r81 = r77 + r81;
    r81 = r81 + r21;
    r81 = r81 + r24;
    r24 = r30 * r33;
    r24 = fmaf(r91, r24, r81 * r86);
    r86 = r30 * r28;
    r97 = r99 + r97;
    r97 = r97 + r124;
    r97 = r97 + r82;
    r82 = r23 * r30;
    r82 = fmaf(r83, r82, r97 * r86);
    r24 = r24 + r82;
    r24 = fmaf(r9, r24, r10 * r130);
    r127 = r42 + r127;
    r42 = r12 * r28;
    r42 = fmaf(r83, r34, r81 * r42);
    r130 = r30 * r32;
    r86 = r23 * r30;
    r86 = fmaf(r91, r86, r97 * r130);
    r42 = r42 + r86;
    r24 = fmaf(r39, r127, r24);
    r24 = fmaf(r38, r54, r24);
    r24 = fmaf(r8, r42, r24);
    r42 = r30 * r5;
    r127 = r12 * r23;
    r127 = fmaf(r97, r34, r81 * r127);
    r130 = r30 * r28;
    r124 = r30 * r32;
    r124 = fmaf(r83, r124, r91 * r130);
    r127 = r127 + r124;
    r105 = r97 * r105;
    r104 = r104 + r105;
    r104 = fmaf(r8, r104, r9 * r127);
    r159 = r156 + r159;
    r159 = r159 + r120;
    r120 = r30 * r28;
    r156 = r30 * r33;
    r156 = fmaf(r83, r156, r81 * r120);
    r156 = r156 + r86;
    r104 = fmaf(r38, r46, r104);
    r104 = fmaf(r39, r159, r104);
    r104 = fmaf(r10, r156, r104);
    r42 = fmaf(r104, r42, r24 * r22);
    r22 = r30 * r6;
    r105 = r155 + r105;
    r155 = r23 * r30;
    r156 = r30 * r33;
    r156 = fmaf(r97, r156, r81 * r155);
    r156 = r156 + r124;
    r156 = fmaf(r8, r156, r9 * r105);
    r8 = r12 * r32;
    r34 = fmaf(r91, r34, r81 * r8);
    r34 = r34 + r82;
    r102 = r44 + r102;
    r131 = r100 + r131;
    r156 = fmaf(r10, r34, r156);
    r156 = fmaf(r39, r102, r156);
    r156 = fmaf(r38, r131, r156);
    r42 = fmaf(r156, r22, r42);
    r22 = r30 * r5;
    r22 = r22 * r104;
    r22 = fmaf(r59, r22, r42 * r109);
    r131 = r30 * r6;
    r131 = r131 * r156;
    r22 = fmaf(r59, r131, r22);
    r22 = fmaf(r42, r118, r22);
    r131 = r7 * r80;
    r131 = r131 * r42;
    r131 = fmaf(r115, r131, r24 * r62);
    r131 = fmaf(r131, r57, r22 * r108);
    r24 = r69 * r131;
    r38 = r0 * r0;
    r102 = r70 * r131;
    r39 = r0 * r0;
    r34 = r73 * r131;
    r34 = fmaf(r123, r34, r131 * r122);
    r39 = fmaf(r34, r39, r123 * r102);
    r38 = fmaf(r39, r38, r123 * r24);
    r24 = r0 * r38;
    r39 = r65 * r104;
    r39 = r39 * r11;
    r39 = fmaf(r68, r39, r74 * r24);
    r24 = r42 * r71;
    r39 = fmaf(r50, r24, r39);
    r102 = r64 * r131;
    r102 = r102 * r63;
    r39 = fmaf(r74, r102, r39);
    r39 = fmaf(r22, r51, r39);
    r102 = r22 * r75;
    r102 = fmaf(r131, r126, r107 * r102);
    r24 = r66 * r156;
    r24 = r24 * r11;
    r102 = fmaf(r68, r24, r102);
    r34 = r42 * r75;
    r102 = fmaf(r50, r34, r102);
    r10 = r0 * r38;
    r10 = r10 * r68;
    r102 = fmaf(r75, r10, r102);
    r10 = r65 * r11;
    r34 = r4 * r5;
    r34 = r34 * r11;
    r34 = r34 * r71;
    r34 = fmaf(r67, r34, r68 * r10);
    r10 = r12 * r5;
    r10 = r10 * r6;
    r10 = r10 * r6;
    r24 = r30 * r5;
    r24 = fmaf(r59, r24, r1 * r10);
    r10 = r12 * r5;
    r10 = r10 * r5;
    r10 = r10 * r5;
    r24 = fmaf(r1, r10, r24);
    r10 = r5 * r7;
    r10 = r10 * r115;
    r10 = fmaf(r24, r108, r114 * r10);
    r100 = r64 * r10;
    r100 = r100 * r63;
    r34 = fmaf(r74, r100, r34);
    r44 = r69 * r10;
    r82 = r0 * r0;
    r91 = r70 * r10;
    r8 = r0 * r0;
    r81 = r73 * r10;
    r81 = fmaf(r10, r122, r123 * r81);
    r8 = fmaf(r81, r8, r123 * r91);
    r82 = fmaf(r8, r82, r123 * r44);
    r44 = r0 * r82;
    r34 = fmaf(r74, r44, r34);
    r34 = fmaf(r24, r51, r34);
    r44 = r4 * r5;
    r44 = r44 * r11;
    r44 = r44 * r75;
    r100 = r24 * r75;
    r100 = fmaf(r107, r100, r67 * r44);
    r44 = r0 * r82;
    r44 = r44 * r68;
    r100 = fmaf(r75, r44, r100);
    r100 = fmaf(r10, r126, r100);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r39, r102, r34, r100);
    r44 = r4 * r6;
    r44 = r44 * r11;
    r44 = r44 * r71;
    r8 = r12 * r5;
    r8 = r8 * r5;
    r8 = r8 * r6;
    r91 = r12 * r6;
    r91 = r91 * r6;
    r91 = r91 * r6;
    r91 = fmaf(r1, r91, r1 * r8);
    r8 = r30 * r6;
    r91 = fmaf(r59, r8, r91);
    r44 = fmaf(r91, r51, r67 * r44);
    r8 = r0 * r0;
    r81 = r0 * r0;
    r105 = r6 * r7;
    r105 = r105 * r115;
    r105 = fmaf(r91, r108, r114 * r105);
    r114 = r73 * r105;
    r114 = fmaf(r123, r114, r105 * r122);
    r9 = r70 * r105;
    r9 = fmaf(r123, r9, r114 * r81);
    r81 = r69 * r105;
    r81 = fmaf(r123, r81, r9 * r8);
    r8 = r0 * r81;
    r44 = fmaf(r74, r8, r44);
    r9 = r64 * r105;
    r9 = r9 * r63;
    r44 = fmaf(r74, r9, r44);
    r9 = r66 * r11;
    r8 = r4 * r6;
    r8 = r8 * r11;
    r8 = r8 * r75;
    r8 = fmaf(r67, r8, r68 * r9);
    r9 = r91 * r75;
    r8 = fmaf(r107, r9, r8);
    r114 = r0 * r81;
    r114 = r114 * r68;
    r8 = fmaf(r75, r114, r8);
    r8 = fmaf(r105, r126, r8);
    r114 = r12 * r6;
    r114 = r114 * r6;
    r114 = r114 * r7;
    r9 = r12 * r5;
    r9 = r9 * r5;
    r9 = r9 * r7;
    r9 = fmaf(r1, r9, r1 * r114);
    r114 = r4 * r7;
    r114 = r114 * r7;
    r114 = fmaf(r115, r114, r62);
    r114 = fmaf(r114, r57, r9 * r108);
    r1 = r64 * r114;
    r1 = r1 * r63;
    r1 = fmaf(r74, r1, r9 * r51);
    r124 = r4 * r7;
    r124 = r124 * r11;
    r124 = r124 * r67;
    r67 = r69 * r114;
    r155 = r0 * r0;
    r97 = r70 * r114;
    r159 = r0 * r0;
    r86 = r73 * r114;
    r86 = fmaf(r123, r86, r114 * r122);
    r159 = fmaf(r86, r159, r123 * r97);
    r155 = fmaf(r159, r155, r123 * r67);
    r67 = r0 * r155;
    r1 = fmaf(r74, r67, r1);
    r1 = fmaf(r71, r124, r1);
    r124 = fmaf(r114, r126, r75 * r124);
    r67 = r0 * r155;
    r67 = r67 * r68;
    r124 = fmaf(r75, r67, r124);
    r159 = r9 * r75;
    r124 = fmaf(r107, r159, r124);
    WriteIdx4<1024, float, float, float4>(out_sensor_from_rig_jac,
                                          8 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r44, r8, r1, r124);
    r159 = r4 * r3;
    r67 = r4 * r2;
    r67 = fmaf(r139, r67, r55 * r159);
    r159 = r4 * r2;
    r97 = r4 * r3;
    r97 = fmaf(r158, r97, r150 * r159);
    r159 = r4 * r2;
    r86 = r4 * r3;
    r86 = fmaf(r102, r86, r39 * r159);
    r159 = r4 * r2;
    r120 = r4 * r3;
    r120 = fmaf(r100, r120, r34 * r159);
    WriteSum4<float, float>((float *)inout_shared, r67, r97, r86, r120);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r120 = r4 * r3;
    r86 = r4 * r2;
    r86 = fmaf(r44, r86, r8 * r120);
    r120 = r4 * r3;
    r97 = r4 * r2;
    r97 = fmaf(r1, r97, r124 * r120);
    WriteSum2<float, float>((float *)inout_shared, r86, r97);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r97 = fmaf(r55, r55, r139 * r139);
    r86 = fmaf(r158, r158, r150 * r150);
    r120 = fmaf(r102, r102, r39 * r39);
    r67 = fmaf(r100, r100, r34 * r34);
    WriteSum4<float, float>((float *)inout_shared, r97, r86, r120, r67);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r67 = fmaf(r8, r8, r44 * r44);
    r120 = fmaf(r1, r1, r124 * r124);
    WriteSum2<float, float>((float *)inout_shared, r67, r120);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r120 = fmaf(r55, r158, r139 * r150);
    r67 = fmaf(r139, r39, r55 * r102);
    r86 = fmaf(r55, r100, r139 * r34);
    r97 = fmaf(r55, r8, r139 * r44);
    WriteSum4<float, float>((float *)inout_shared, r120, r67, r86, r97);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r139 = fmaf(r139, r1, r55 * r124);
    r55 = fmaf(r158, r102, r150 * r39);
    r97 = fmaf(r150, r34, r158 * r100);
    r86 = fmaf(r150, r44, r158 * r8);
    WriteSum4<float, float>((float *)inout_shared, r139, r55, r97, r86);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r158 = fmaf(r158, r124, r150 * r1);
    r150 = fmaf(r39, r34, r102 * r100);
    r86 = fmaf(r102, r8, r39 * r44);
    r102 = fmaf(r102, r124, r39 * r1);
    WriteSum4<float, float>((float *)inout_shared, r158, r150, r86, r102);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r102 = fmaf(r34, r44, r100 * r8);
    r100 = fmaf(r100, r124, r34 * r1);
    r124 = fmaf(r8, r124, r44 * r1);
    WriteSum3<float, float>((float *)inout_shared, r102, r100, r124);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r124 = r30 * r52;
    r124 = r124 * r6;
    r100 = r30 * r27;
    r102 = r30 * r52;
    r102 = fmaf(r6, r102, r5 * r100);
    r100 = r30 * r36;
    r102 = fmaf(r7, r100, r102);
    r124 = fmaf(r102, r118, r59 * r124);
    r100 = r30 * r27;
    r100 = r100 * r5;
    r124 = fmaf(r59, r100, r124);
    r124 = fmaf(r102, r109, r124);
    r100 = r7 * r80;
    r100 = r100 * r102;
    r100 = fmaf(r36, r62, r115 * r100);
    r100 = fmaf(r124, r108, r100 * r57);
    r8 = r64 * r100;
    r8 = r8 * r63;
    r8 = fmaf(r74, r8, r124 * r51);
    r1 = r102 * r71;
    r8 = fmaf(r50, r1, r8);
    r44 = r69 * r100;
    r34 = r0 * r0;
    r86 = r0 * r0;
    r150 = r73 * r100;
    r150 = fmaf(r123, r150, r100 * r122);
    r158 = r70 * r100;
    r158 = fmaf(r123, r158, r150 * r86);
    r34 = fmaf(r158, r34, r123 * r44);
    r44 = r0 * r34;
    r8 = fmaf(r74, r44, r8);
    r158 = r65 * r27;
    r158 = r158 * r11;
    r8 = fmaf(r68, r158, r8);
    r158 = r124 * r75;
    r158 = fmaf(r100, r126, r107 * r158);
    r44 = r66 * r52;
    r44 = r44 * r11;
    r158 = fmaf(r68, r44, r158);
    r1 = r0 * r34;
    r1 = r1 * r68;
    r158 = fmaf(r75, r1, r158);
    r86 = r102 * r75;
    r158 = fmaf(r50, r86, r158);
    r86 = r30 * r26;
    r1 = r30 * r61;
    r1 = fmaf(r7, r1, r6 * r86);
    r86 = r30 * r35;
    r1 = fmaf(r5, r86, r1);
    r86 = r1 * r50;
    r44 = r30 * r26;
    r44 = r44 * r6;
    r44 = fmaf(r1, r118, r59 * r44);
    r150 = r30 * r35;
    r150 = r150 * r5;
    r44 = fmaf(r59, r150, r44);
    r44 = fmaf(r1, r109, r44);
    r150 = fmaf(r44, r51, r71 * r86);
    r39 = r0 * r0;
    r97 = r0 * r0;
    r55 = r7 * r80;
    r55 = r55 * r1;
    r55 = fmaf(r115, r55, r61 * r62);
    r55 = fmaf(r44, r108, r55 * r57);
    r1 = r73 * r55;
    r1 = fmaf(r123, r1, r55 * r122);
    r139 = r70 * r55;
    r139 = fmaf(r123, r139, r1 * r97);
    r97 = r69 * r55;
    r97 = fmaf(r123, r97, r139 * r39);
    r39 = r0 * r97;
    r150 = fmaf(r74, r39, r150);
    r139 = r65 * r35;
    r139 = r139 * r11;
    r150 = fmaf(r68, r139, r150);
    r1 = r64 * r55;
    r1 = r1 * r63;
    r150 = fmaf(r74, r1, r150);
    r1 = r0 * r97;
    r1 = r1 * r68;
    r139 = r66 * r26;
    r139 = r139 * r11;
    r139 = fmaf(r68, r139, r75 * r1);
    r1 = r44 * r75;
    r139 = fmaf(r107, r1, r139);
    r139 = fmaf(r55, r126, r139);
    r139 = fmaf(r75, r86, r139);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r8, r158,
        r150, r139);
    r86 = r0 * r0;
    r1 = r7 * r80;
    r39 = r30 * r37;
    r67 = r30 * r29;
    r67 = fmaf(r7, r67, r5 * r39);
    r39 = r30 * r58;
    r67 = fmaf(r6, r39, r67);
    r1 = r1 * r67;
    r62 = fmaf(r29, r62, r115 * r1);
    r1 = r30 * r37;
    r1 = r1 * r5;
    r1 = fmaf(r59, r1, r67 * r118);
    r118 = r30 * r58;
    r118 = r118 * r6;
    r1 = fmaf(r59, r118, r1);
    r1 = fmaf(r67, r109, r1);
    r108 = fmaf(r1, r108, r62 * r57);
    r57 = r70 * r108;
    r62 = r0 * r0;
    r109 = r73 * r108;
    r122 = fmaf(r108, r122, r123 * r109);
    r62 = fmaf(r122, r62, r123 * r57);
    r57 = r69 * r108;
    r57 = fmaf(r123, r57, r62 * r86);
    r86 = r0 * r57;
    r123 = r67 * r71;
    r123 = fmaf(r50, r123, r74 * r86);
    r86 = r65 * r37;
    r86 = r86 * r11;
    r123 = fmaf(r68, r86, r123);
    r62 = r64 * r108;
    r62 = r62 * r63;
    r123 = fmaf(r74, r62, r123);
    r123 = fmaf(r1, r51, r123);
    r62 = r1 * r75;
    r126 = fmaf(r108, r126, r107 * r62);
    r62 = r67 * r75;
    r126 = fmaf(r50, r62, r126);
    r50 = r66 * r58;
    r50 = r50 * r11;
    r126 = fmaf(r68, r50, r126);
    r107 = r0 * r57;
    r107 = r107 * r68;
    r126 = fmaf(r75, r107, r126);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r123, r126);
    r107 = r4 * r3;
    r50 = r4 * r2;
    r50 = fmaf(r8, r50, r158 * r107);
    r107 = r4 * r3;
    r62 = r4 * r2;
    r62 = fmaf(r150, r62, r139 * r107);
    r107 = r4 * r3;
    r86 = r4 * r2;
    r86 = fmaf(r123, r86, r126 * r107);
    WriteSum3<float, float>((float *)inout_shared, r50, r62, r86);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r86 = fmaf(r8, r8, r158 * r158);
    r62 = fmaf(r150, r150, r139 * r139);
    r50 = fmaf(r123, r123, r126 * r126);
    WriteSum3<float, float>((float *)inout_shared, r86, r62, r50);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r50 = fmaf(r8, r150, r158 * r139);
    r158 = fmaf(r158, r126, r8 * r123);
    r126 = fmaf(r139, r126, r150 * r123);
    WriteSum3<float, float>((float *)inout_shared, r50, r158, r126);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc, float *principal_point,
    unsigned int principal_point_num_alloc, float *out_res,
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
  OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel<<<
      n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, sensor_from_rig_indices, point,
      point_num_alloc, point_indices, pixel, pixel_num_alloc, focal_and_extra,
      focal_and_extra_num_alloc, principal_point, principal_point_num_alloc,
      out_res, out_res_num_alloc, out_rTr, out_pose_jac, out_pose_jac_num_alloc,
      out_pose_njtr, out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, out_sensor_from_rig_jac,
      out_sensor_from_rig_jac_num_alloc, out_sensor_from_rig_njtr,
      out_sensor_from_rig_njtr_num_alloc, out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, out_point_jac,
      out_point_jac_num_alloc, out_point_njtr, out_point_njtr_num_alloc,
      out_point_precond_diag, out_point_precond_diag_num_alloc,
      out_point_precond_tril, out_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar