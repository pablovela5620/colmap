#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *pixel,
        unsigned int pixel_num_alloc, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc, float *principal_point,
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
      r141, r142, r143, r144, r145, r146, r147, r148, r149, r150, r151, r152;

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
    ReadIdx4<1024, float, float, float4>(focal_and_extra,
                                         0 * focal_and_extra_num_alloc,
                                         global_thread_idx, r56, r57, r58, r59);
    r60 = r0 * r0;
    r61 = r0 * r0;
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         4 * focal_and_extra_num_alloc,
                                         global_thread_idx, r62, r63);
    r64 = r63 * r0;
    r64 = fmaf(r0, r64, r62);
    r61 = fmaf(r64, r61, r59);
    r60 = fmaf(r61, r60, r58);
    r54 = fmaf(r60, r54, r11);
    r11 = r0 * r54;
    r58 = rsqrtf(r36);
    r59 = r55 * r58;
    r62 = r56 * r27;
    r65 = r59 * r62;
    r2 = fmaf(r11, r65, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r11 * r59;
    r66 = r57 * r49;
    r3 = fmaf(r66, r1, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r1 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r1 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r1 = r5 * r32;
    r67 = 5.00000000000000000e-01;
    r68 = r67 * r22;
    r69 = r67 * r24;
    r70 = r68 + r69;
    r71 = -5.00000000000000000e-01;
    r72 = r71 * r25;
    r73 = fmaf(r67, r21, r72);
    r70 = r70 + r73;
    r74 = r15 * r18;
    r74 = r74 * r71;
    r75 = r14 * r19;
    r75 = fmaf(r67, r75, r74);
    r76 = r13 * r20;
    r76 = r76 * r71;
    r77 = r16 * r17;
    r77 = r77 * r71;
    r78 = r76 + r77;
    r75 = r75 + r78;
    r79 = r28 * r75;
    r1 = fmaf(r5, r79, r70 * r1);
    r80 = r5 * r31;
    r81 = r15 * r17;
    r82 = r13 * r19;
    r82 = r82 * r71;
    r81 = fmaf(r67, r81, r82);
    r83 = r14 * r20;
    r83 = r83 * r71;
    r84 = r16 * r18;
    r84 = r84 * r71;
    r85 = r83 + r84;
    r81 = r81 + r85;
    r86 = r23 * r5;
    r87 = r14 * r18;
    r87 = r87 * r71;
    r88 = r15 * r19;
    r88 = r88 * r71;
    r89 = r87 + r88;
    r90 = r16 * r20;
    r90 = r90 * r67;
    r91 = r13 * r17;
    r91 = fmaf(r71, r91, r90);
    r89 = r89 + r91;
    r86 = r86 * r89;
    r80 = fmaf(r81, r80, r86);
    r1 = r1 + r80;
    r92 = r5 * r28;
    r92 = r92 * r89;
    r93 = r5 * r31;
    r93 = r93 * r70;
    r94 = r92 + r93;
    r95 = r12 * r23;
    r94 = fmaf(r75, r95, r94);
    r94 = fmaf(r81, r33, r94);
    r94 = fmaf(r9, r94, r10 * r1);
    r1 = r28 * r70;
    r95 = -4.00000000000000000e+00;
    r1 = r1 * r95;
    r96 = r23 * r95;
    r97 = r81 * r96;
    r98 = r1 + r97;
    r94 = fmaf(r8, r98, r94);
    r98 = r56 * r94;
    r98 = r98 * r11;
    r99 = r67 * r58;
    r100 = 1.0 / r53;
    r99 = r99 * r100;
    r100 = r5 * r27;
    r101 = r5 * r49;
    r102 = r12 * r31;
    r103 = r89 * r33;
    r102 = fmaf(r75, r102, r103);
    r104 = r5 * r28;
    r104 = r104 * r81;
    r105 = r23 * r5;
    r105 = fmaf(r70, r105, r104);
    r102 = r102 + r105;
    r106 = r31 * r89;
    r106 = r106 * r95;
    r97 = r106 + r97;
    r97 = fmaf(r9, r97, r10 * r102);
    r102 = r5 * r32;
    r102 = fmaf(r81, r102, r93);
    r93 = r23 * r5;
    r93 = fmaf(r75, r93, r92);
    r102 = r102 + r93;
    r97 = fmaf(r8, r102, r97);
    r101 = fmaf(r97, r101, r94 * r100);
    r100 = r5 * r35;
    r102 = r5 * r31;
    r102 = r102 * r75;
    r92 = r5 * r32;
    r92 = r92 * r89;
    r107 = r102 + r92;
    r105 = r105 + r107;
    r70 = fmaf(r70, r33, r12 * r79);
    r70 = r70 + r80;
    r70 = fmaf(r8, r70, r9 * r105);
    r106 = r1 + r106;
    r70 = fmaf(r10, r106, r70);
    r101 = fmaf(r70, r100, r101);
    r100 = r27 * r27;
    r106 = r34 * r34;
    r1 = 1.0 / r106;
    r105 = r4 * r1;
    r100 = r100 * r105;
    r108 = r5 * r49;
    r108 = r108 * r97;
    r108 = fmaf(r29, r108, r101 * r100);
    r109 = r49 * r49;
    r109 = r109 * r105;
    r105 = r5 * r27;
    r105 = r105 * r94;
    r108 = fmaf(r29, r105, r108);
    r108 = fmaf(r101, r109, r108);
    r53 = r53 * r53;
    r105 = 1.0 / r53;
    r105 = r26 * r105;
    r26 = r4 * r105;
    r110 = r35 * r71;
    r106 = r34 * r106;
    r106 = rsqrtf(r106);
    r110 = r110 * r101;
    r70 = fmaf(r70, r55, r106 * r110);
    r70 = fmaf(r70, r26, r108 * r99);
    r110 = r54 * r70;
    r34 = r53 + r36;
    r34 = 1.0 / r34;
    r53 = r34 * r53;
    r110 = r110 * r53;
    r110 = fmaf(r65, r110, r59 * r98);
    r98 = r36 * r36;
    r98 = r36 * r98;
    r98 = rsqrtf(r98);
    r98 = r55 * r98;
    r36 = r71 * r11;
    r98 = r98 * r36;
    r34 = r62 * r98;
    r111 = r0 * r0;
    r112 = r0 * r0;
    r113 = r63 * r0;
    r114 = r5 * r0;
    r114 = r114 * r53;
    r113 = r113 * r0;
    r113 = r113 * r114;
    r115 = r64 * r70;
    r115 = fmaf(r114, r115, r70 * r113);
    r116 = r61 * r70;
    r116 = fmaf(r114, r116, r115 * r112);
    r112 = r60 * r70;
    r112 = fmaf(r114, r112, r116 * r111);
    r111 = r0 * r112;
    r110 = fmaf(r65, r111, r110);
    r116 = r101 * r62;
    r58 = r58 * r106;
    r36 = r36 * r58;
    r110 = fmaf(r36, r116, r110);
    r110 = fmaf(r108, r34, r110);
    r116 = r101 * r66;
    r111 = r0 * r112;
    r111 = r111 * r59;
    r111 = fmaf(r66, r111, r36 * r116);
    r116 = r108 * r66;
    r111 = fmaf(r98, r116, r111);
    r115 = r57 * r97;
    r115 = r115 * r11;
    r111 = fmaf(r59, r115, r111);
    r117 = r54 * r53;
    r117 = r117 * r59;
    r117 = r117 * r66;
    r111 = fmaf(r70, r117, r111);
    r92 = r104 + r92;
    r104 = r23 * r5;
    r24 = r71 * r24;
    r25 = fmaf(r67, r25, r24);
    r21 = r71 * r21;
    r22 = r71 * r22;
    r115 = r21 + r22;
    r25 = r25 + r115;
    r104 = r104 * r25;
    r116 = r5 * r31;
    r118 = r16 * r17;
    r118 = r118 * r67;
    r119 = r15 * r18;
    r119 = r119 * r67;
    r120 = r118 + r119;
    r121 = r13 * r20;
    r122 = r14 * r19;
    r122 = r122 * r71;
    r121 = fmaf(r67, r121, r122);
    r120 = r120 + r121;
    r116 = fmaf(r120, r116, r104);
    r92 = r92 + r116;
    r123 = r28 * r89;
    r123 = r123 * r95;
    r124 = r120 * r96;
    r125 = r123 + r124;
    r125 = fmaf(r8, r125, r10 * r92);
    r92 = r12 * r23;
    r92 = fmaf(r120, r33, r81 * r92);
    r126 = r5 * r31;
    r126 = r126 * r89;
    r127 = r5 * r28;
    r127 = fmaf(r25, r127, r126);
    r92 = r92 + r127;
    r125 = fmaf(r9, r92, r125);
    r92 = r56 * r125;
    r92 = r92 * r11;
    r128 = r5 * r27;
    r128 = r128 * r125;
    r129 = r5 * r49;
    r130 = r12 * r31;
    r130 = fmaf(r81, r130, r86);
    r86 = r5 * r28;
    r86 = r86 * r120;
    r130 = r130 + r86;
    r130 = fmaf(r25, r33, r130);
    r131 = r23 * r5;
    r132 = r5 * r32;
    r132 = fmaf(r120, r132, r81 * r131);
    r132 = r132 + r127;
    r132 = fmaf(r8, r132, r10 * r130);
    r130 = r31 * r25;
    r131 = r95 * r130;
    r124 = r124 + r131;
    r132 = fmaf(r9, r124, r132);
    r124 = r5 * r27;
    r124 = fmaf(r125, r124, r132 * r129);
    r129 = r5 * r35;
    r120 = r12 * r28;
    r120 = fmaf(r81, r120, r103);
    r120 = r120 + r116;
    r116 = r5 * r32;
    r116 = fmaf(r25, r116, r86);
    r116 = r116 + r80;
    r116 = fmaf(r9, r116, r8 * r120);
    r131 = r123 + r131;
    r116 = fmaf(r10, r131, r116);
    r124 = fmaf(r116, r129, r124);
    r128 = fmaf(r124, r109, r29 * r128);
    r129 = r5 * r49;
    r129 = r129 * r132;
    r128 = fmaf(r29, r129, r128);
    r128 = fmaf(r124, r100, r128);
    r92 = fmaf(r128, r34, r59 * r92);
    r129 = r35 * r71;
    r129 = r129 * r124;
    r129 = fmaf(r106, r129, r116 * r55);
    r129 = fmaf(r128, r99, r129 * r26);
    r116 = r54 * r129;
    r116 = r116 * r53;
    r92 = fmaf(r65, r116, r92);
    r131 = r60 * r129;
    r123 = r0 * r0;
    r120 = r0 * r0;
    r80 = r64 * r129;
    r80 = fmaf(r114, r80, r129 * r113);
    r86 = r61 * r129;
    r86 = fmaf(r114, r86, r80 * r120);
    r123 = fmaf(r86, r123, r114 * r131);
    r131 = r0 * r123;
    r92 = fmaf(r65, r131, r92);
    r86 = r124 * r62;
    r92 = fmaf(r36, r86, r92);
    r86 = r124 * r66;
    r86 = fmaf(r129, r117, r36 * r86);
    r131 = r57 * r132;
    r131 = r131 * r11;
    r86 = fmaf(r59, r131, r86);
    r116 = r128 * r66;
    r86 = fmaf(r98, r116, r86);
    r120 = r0 * r123;
    r120 = r120 * r59;
    r86 = fmaf(r66, r120, r86);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r110, r111,
        r92, r86);
    r120 = r0 * r0;
    r116 = r0 * r0;
    r131 = r5 * r35;
    r80 = r31 * r95;
    r16 = r16 * r18;
    r16 = r16 * r67;
    r81 = r13 * r19;
    r81 = r81 * r67;
    r133 = r16 + r81;
    r134 = r14 * r20;
    r135 = r15 * r17;
    r135 = r135 * r71;
    r134 = fmaf(r67, r134, r135);
    r133 = r133 + r134;
    r80 = r80 * r133;
    r79 = r95 * r79;
    r136 = r80 + r79;
    r137 = r23 * r5;
    r137 = r137 * r133;
    r126 = r126 + r137;
    r138 = r12 * r28;
    r126 = fmaf(r25, r138, r126);
    r126 = fmaf(r75, r33, r126);
    r126 = fmaf(r8, r126, r10 * r136);
    r136 = r5 * r32;
    r136 = fmaf(r5, r130, r133 * r136);
    r136 = r136 + r93;
    r126 = fmaf(r9, r136, r126);
    r136 = r5 * r49;
    r138 = r5 * r28;
    r138 = r138 * r133;
    r104 = r104 + r138;
    r104 = r104 + r107;
    r133 = fmaf(r133, r33, r12 * r130);
    r133 = r133 + r93;
    r133 = fmaf(r10, r133, r8 * r104);
    r89 = r89 * r96;
    r80 = r80 + r89;
    r133 = fmaf(r9, r80, r133);
    r136 = fmaf(r133, r136, r126 * r131);
    r131 = r5 * r27;
    r138 = r102 + r138;
    r102 = r12 * r23;
    r138 = fmaf(r25, r102, r138);
    r138 = r138 + r103;
    r89 = r79 + r89;
    r89 = fmaf(r8, r89, r9 * r138);
    r138 = r5 * r32;
    r138 = fmaf(r75, r138, r137);
    r138 = r138 + r127;
    r89 = fmaf(r10, r138, r89);
    r136 = fmaf(r89, r131, r136);
    r131 = fmaf(r136, r100, r136 * r109);
    r138 = r5 * r49;
    r138 = r138 * r133;
    r131 = fmaf(r29, r138, r131);
    r127 = r5 * r27;
    r127 = r127 * r89;
    r131 = fmaf(r29, r127, r131);
    r127 = r35 * r71;
    r127 = r127 * r136;
    r126 = fmaf(r126, r55, r106 * r127);
    r126 = fmaf(r126, r26, r131 * r99);
    r127 = r64 * r126;
    r127 = fmaf(r126, r113, r114 * r127);
    r138 = r61 * r126;
    r138 = fmaf(r114, r138, r127 * r116);
    r116 = r60 * r126;
    r116 = fmaf(r114, r116, r138 * r120);
    r120 = r0 * r116;
    r138 = r56 * r89;
    r138 = r138 * r11;
    r138 = fmaf(r59, r138, r65 * r120);
    r120 = r54 * r126;
    r120 = r120 * r53;
    r138 = fmaf(r65, r120, r138);
    r127 = r136 * r62;
    r138 = fmaf(r36, r127, r138);
    r138 = fmaf(r131, r34, r138);
    r127 = r57 * r133;
    r127 = r127 * r11;
    r120 = r136 * r66;
    r120 = fmaf(r36, r120, r59 * r127);
    r127 = r131 * r66;
    r120 = fmaf(r98, r127, r120);
    r137 = r0 * r116;
    r137 = r137 * r59;
    r120 = fmaf(r66, r137, r120);
    r120 = fmaf(r126, r117, r120);
    r137 = r35 * r71;
    r127 = r5 * r48;
    r75 = r5 * r44;
    r75 = fmaf(r49, r75, r27 * r127);
    r127 = r5 * r40;
    r75 = fmaf(r35, r127, r75);
    r137 = r137 * r75;
    r137 = fmaf(r40, r55, r106 * r137);
    r127 = r5 * r48;
    r127 = r127 * r27;
    r127 = fmaf(r29, r127, r75 * r109);
    r79 = r5 * r44;
    r79 = r79 * r49;
    r127 = fmaf(r29, r79, r127);
    r127 = fmaf(r75, r100, r127);
    r137 = fmaf(r127, r99, r137 * r26);
    r79 = r54 * r137;
    r79 = r79 * r53;
    r79 = fmaf(r127, r34, r65 * r79);
    r103 = r0 * r0;
    r102 = r61 * r137;
    r25 = r0 * r0;
    r80 = r64 * r137;
    r80 = fmaf(r114, r80, r137 * r113);
    r25 = fmaf(r80, r25, r114 * r102);
    r102 = r60 * r137;
    r102 = fmaf(r114, r102, r25 * r103);
    r103 = r0 * r102;
    r79 = fmaf(r65, r103, r79);
    r25 = r75 * r62;
    r79 = fmaf(r36, r25, r79);
    r80 = r56 * r48;
    r80 = r80 * r11;
    r79 = fmaf(r59, r80, r79);
    r80 = r127 * r66;
    r80 = fmaf(r98, r80, r137 * r117);
    r25 = r75 * r66;
    r80 = fmaf(r36, r25, r80);
    r103 = r0 * r102;
    r103 = r103 * r59;
    r80 = fmaf(r66, r103, r80);
    r104 = r57 * r44;
    r104 = r104 * r11;
    r80 = fmaf(r59, r104, r80);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r138, r120,
        r79, r80);
    r104 = r5 * r45;
    r103 = r5 * r46;
    r103 = fmaf(r49, r103, r27 * r104);
    r104 = r5 * r50;
    r103 = fmaf(r35, r104, r103);
    r104 = r5 * r45;
    r104 = r104 * r27;
    r104 = fmaf(r29, r104, r103 * r109);
    r25 = r5 * r46;
    r25 = r25 * r49;
    r104 = fmaf(r29, r25, r104);
    r104 = fmaf(r103, r100, r104);
    r25 = r35 * r71;
    r25 = r25 * r103;
    r25 = fmaf(r50, r55, r106 * r25);
    r25 = fmaf(r25, r26, r104 * r99);
    r93 = r54 * r25;
    r93 = r93 * r53;
    r93 = fmaf(r65, r93, r104 * r34);
    r130 = r103 * r62;
    r93 = fmaf(r36, r130, r93);
    r107 = r56 * r45;
    r107 = r107 * r11;
    r93 = fmaf(r59, r107, r93);
    r139 = r60 * r25;
    r140 = r0 * r0;
    r141 = r61 * r25;
    r142 = r0 * r0;
    r143 = r64 * r25;
    r143 = fmaf(r25, r113, r114 * r143);
    r142 = fmaf(r143, r142, r114 * r141);
    r140 = fmaf(r142, r140, r114 * r139);
    r139 = r0 * r140;
    r93 = fmaf(r65, r139, r93);
    r139 = r57 * r46;
    r139 = r139 * r11;
    r107 = r103 * r66;
    r107 = fmaf(r36, r107, r59 * r139);
    r139 = r104 * r66;
    r107 = fmaf(r98, r139, r107);
    r130 = r0 * r140;
    r130 = r130 * r59;
    r107 = fmaf(r66, r130, r107);
    r107 = fmaf(r25, r117, r107);
    r130 = r56 * r42;
    r130 = r130 * r11;
    r139 = r5 * r42;
    r142 = r5 * r52;
    r142 = fmaf(r49, r142, r27 * r139);
    r139 = r5 * r47;
    r142 = fmaf(r35, r139, r142);
    r139 = fmaf(r142, r109, r142 * r100);
    r141 = r5 * r42;
    r141 = r141 * r27;
    r139 = fmaf(r29, r141, r139);
    r143 = r5 * r52;
    r143 = r143 * r49;
    r139 = fmaf(r29, r143, r139);
    r130 = fmaf(r139, r34, r59 * r130);
    r143 = r35 * r71;
    r143 = r143 * r142;
    r143 = fmaf(r47, r55, r106 * r143);
    r143 = fmaf(r143, r26, r139 * r99);
    r141 = r54 * r143;
    r141 = r141 * r53;
    r130 = fmaf(r65, r141, r130);
    r144 = r60 * r143;
    r145 = r0 * r0;
    r146 = r61 * r143;
    r147 = r0 * r0;
    r148 = r64 * r143;
    r148 = fmaf(r114, r148, r143 * r113);
    r147 = fmaf(r148, r147, r114 * r146);
    r145 = fmaf(r147, r145, r114 * r144);
    r144 = r0 * r145;
    r130 = fmaf(r65, r144, r130);
    r147 = r142 * r62;
    r130 = fmaf(r36, r147, r130);
    r147 = r57 * r52;
    r147 = r147 * r11;
    r144 = r139 * r66;
    r144 = fmaf(r98, r144, r59 * r147);
    r147 = r142 * r66;
    r144 = fmaf(r36, r147, r144);
    r141 = r0 * r145;
    r141 = r141 * r59;
    r144 = fmaf(r66, r141, r144);
    r144 = fmaf(r143, r117, r144);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r93, r107,
        r130, r144);
    r141 = r4 * r3;
    r147 = r4 * r2;
    r147 = fmaf(r110, r147, r111 * r141);
    r141 = r4 * r3;
    r146 = r4 * r2;
    r146 = fmaf(r92, r146, r86 * r141);
    r141 = r4 * r2;
    r148 = r4 * r3;
    r148 = fmaf(r120, r148, r138 * r141);
    r141 = r4 * r3;
    r149 = r4 * r2;
    r149 = fmaf(r79, r149, r80 * r141);
    WriteSum4<float, float>((float *)inout_shared, r147, r146, r148, r149);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r149 = r4 * r2;
    r148 = r4 * r3;
    r148 = fmaf(r107, r148, r93 * r149);
    r149 = r4 * r3;
    r146 = r4 * r2;
    r146 = fmaf(r130, r146, r144 * r149);
    WriteSum2<float, float>((float *)inout_shared, r148, r146);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r146 = fmaf(r110, r110, r111 * r111);
    r148 = fmaf(r92, r92, r86 * r86);
    r149 = fmaf(r138, r138, r120 * r120);
    r147 = fmaf(r79, r79, r80 * r80);
    WriteSum4<float, float>((float *)inout_shared, r146, r148, r149, r147);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r147 = fmaf(r93, r93, r107 * r107);
    r149 = fmaf(r144, r144, r130 * r130);
    WriteSum2<float, float>((float *)inout_shared, r147, r149);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r149 = fmaf(r110, r92, r111 * r86);
    r147 = fmaf(r111, r120, r110 * r138);
    r148 = fmaf(r110, r79, r111 * r80);
    r146 = fmaf(r111, r107, r110 * r93);
    WriteSum4<float, float>((float *)inout_shared, r149, r147, r148, r146);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r111 = fmaf(r111, r144, r110 * r130);
    r110 = fmaf(r92, r138, r86 * r120);
    r146 = fmaf(r92, r79, r86 * r80);
    r148 = fmaf(r86, r107, r92 * r93);
    WriteSum4<float, float>((float *)inout_shared, r111, r110, r146, r148);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r86 = fmaf(r86, r144, r92 * r130);
    r92 = fmaf(r138, r79, r120 * r80);
    r148 = fmaf(r138, r93, r120 * r107);
    r138 = fmaf(r138, r130, r120 * r144);
    WriteSum4<float, float>((float *)inout_shared, r86, r92, r148, r138);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r138 = fmaf(r80, r107, r79 * r93);
    r79 = fmaf(r79, r130, r80 * r144);
    r130 = fmaf(r93, r130, r107 * r144);
    WriteSum3<float, float>((float *)inout_shared, r138, r79, r130);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r130 = r0 * r0;
    r79 = r0 * r0;
    r138 = r5 * r27;
    r93 = r5 * r28;
    r119 = r119 + r122;
    r119 = r119 + r78;
    r78 = r5 * r32;
    r69 = r72 + r69;
    r69 = r69 + r115;
    r78 = fmaf(r69, r78, r119 * r93);
    r93 = r23 * r5;
    r115 = r14 * r18;
    r115 = r115 * r67;
    r144 = r15 * r19;
    r144 = r144 * r67;
    r107 = r115 + r144;
    r107 = r107 + r91;
    r91 = r5 * r31;
    r84 = r84 + r82;
    r84 = r84 + r134;
    r91 = fmaf(r84, r91, r107 * r93);
    r78 = r78 + r91;
    r78 = fmaf(r38, r42, r10 * r78);
    r93 = r17 * r18;
    r93 = r93 * r12;
    r6 = r6 + r93;
    r134 = r28 * r95;
    r134 = r134 * r69;
    r80 = r84 * r96;
    r148 = r134 + r80;
    r92 = r12 * r23;
    r92 = fmaf(r84, r33, r119 * r92);
    r86 = r5 * r28;
    r120 = r5 * r31;
    r120 = fmaf(r69, r120, r107 * r86);
    r92 = r92 + r120;
    r78 = fmaf(r39, r6, r78);
    r78 = fmaf(r8, r148, r78);
    r78 = fmaf(r9, r92, r78);
    r138 = r138 * r78;
    r92 = r5 * r27;
    r148 = r5 * r49;
    r6 = r31 * r95;
    r6 = r6 * r107;
    r80 = r6 + r80;
    r86 = r12 * r31;
    r86 = fmaf(r107, r33, r119 * r86);
    r146 = r5 * r28;
    r110 = r23 * r5;
    r110 = fmaf(r69, r110, r84 * r146);
    r86 = r86 + r110;
    r86 = fmaf(r10, r86, r9 * r80);
    r80 = r19 * r19;
    r146 = r20 * r20;
    r146 = r146 * r4;
    r111 = r80 + r146;
    r147 = r17 * r17;
    r149 = r18 * r18;
    r149 = r149 * r4;
    r141 = r147 + r149;
    r150 = r111 + r141;
    r151 = r23 * r5;
    r152 = r5 * r32;
    r152 = fmaf(r84, r152, r119 * r151);
    r152 = r152 + r120;
    r86 = fmaf(r39, r150, r86);
    r86 = fmaf(r38, r52, r86);
    r86 = fmaf(r8, r152, r86);
    r148 = fmaf(r86, r148, r78 * r92);
    r92 = r5 * r35;
    r152 = r5 * r31;
    r150 = r5 * r32;
    r150 = fmaf(r107, r150, r119 * r152);
    r150 = r150 + r110;
    r110 = r12 * r28;
    r69 = fmaf(r69, r33, r119 * r110);
    r69 = r69 + r91;
    r69 = fmaf(r8, r69, r9 * r150);
    r149 = r80 + r149;
    r80 = r20 * r20;
    r150 = r17 * r17;
    r150 = r150 * r4;
    r91 = r80 + r150;
    r149 = r149 + r91;
    r110 = r18 * r19;
    r110 = r110 * r12;
    r51 = r51 + r110;
    r6 = r134 + r6;
    r69 = fmaf(r38, r149, r69);
    r69 = fmaf(r39, r51, r69);
    r69 = fmaf(r10, r6, r69);
    r148 = fmaf(r69, r92, r148);
    r138 = fmaf(r148, r100, r29 * r138);
    r92 = r5 * r49;
    r92 = r92 * r86;
    r138 = fmaf(r29, r92, r138);
    r138 = fmaf(r148, r109, r138);
    r92 = r35 * r71;
    r92 = r92 * r148;
    r69 = fmaf(r69, r55, r106 * r92);
    r69 = fmaf(r69, r26, r138 * r99);
    r92 = r64 * r69;
    r92 = fmaf(r69, r113, r114 * r92);
    r6 = r61 * r69;
    r6 = fmaf(r114, r6, r92 * r79);
    r79 = r60 * r69;
    r79 = fmaf(r114, r79, r6 * r130);
    r130 = r0 * r79;
    r130 = fmaf(r138, r34, r65 * r130);
    r6 = r148 * r62;
    r130 = fmaf(r36, r6, r130);
    r92 = r54 * r69;
    r92 = r92 * r53;
    r130 = fmaf(r65, r92, r130);
    r51 = r56 * r78;
    r51 = r51 * r11;
    r130 = fmaf(r59, r51, r130);
    r51 = r0 * r79;
    r51 = r51 * r59;
    r51 = fmaf(r66, r51, r69 * r117);
    r92 = r148 * r66;
    r51 = fmaf(r36, r92, r51);
    r6 = r138 * r66;
    r51 = fmaf(r98, r6, r51);
    r149 = r57 * r86;
    r149 = r149 * r11;
    r51 = fmaf(r59, r149, r51);
    r149 = r0 * r0;
    r6 = r0 * r0;
    r92 = r5 * r31;
    r81 = r135 + r81;
    r81 = r81 + r85;
    r85 = r5 * r32;
    r22 = r22 + r24;
    r22 = r22 + r73;
    r85 = fmaf(r22, r85, r81 * r92);
    r92 = r23 * r5;
    r87 = r90 + r87;
    r73 = r13 * r17;
    r73 = r73 * r67;
    r87 = r87 + r144;
    r87 = r87 + r73;
    r144 = r5 * r28;
    r76 = r76 + r74;
    r76 = r76 + r118;
    r76 = r76 + r122;
    r144 = fmaf(r76, r144, r87 * r92);
    r85 = r85 + r144;
    r92 = r12 * r28;
    r92 = fmaf(r87, r33, r81 * r92);
    r122 = r23 * r5;
    r118 = r5 * r31;
    r118 = fmaf(r76, r118, r22 * r122);
    r92 = r92 + r118;
    r92 = fmaf(r8, r92, r9 * r85);
    r146 = r147 + r146;
    r147 = r18 * r18;
    r85 = r19 * r19;
    r85 = r85 * r4;
    r122 = r147 + r85;
    r146 = r146 + r122;
    r67 = r28 * r95;
    r67 = r67 * r87;
    r134 = r31 * r95;
    r134 = r134 * r22;
    r119 = r67 + r134;
    r92 = fmaf(r39, r40, r92);
    r92 = fmaf(r37, r146, r92);
    r92 = fmaf(r10, r119, r92);
    r119 = r35 * r71;
    r146 = r5 * r35;
    r152 = r5 * r27;
    r107 = r5 * r28;
    r120 = r5 * r32;
    r120 = fmaf(r87, r120, r81 * r107);
    r120 = r120 + r118;
    r118 = r17 * r19;
    r118 = r118 * r12;
    r7 = r7 + r118;
    r7 = fmaf(r37, r7, r10 * r120);
    r85 = r80 + r85;
    r85 = r85 + r141;
    r141 = r76 * r96;
    r67 = r67 + r141;
    r80 = r12 * r23;
    r80 = fmaf(r76, r33, r81 * r80);
    r120 = r5 * r31;
    r107 = r5 * r28;
    r107 = fmaf(r22, r107, r87 * r120);
    r80 = r80 + r107;
    r7 = fmaf(r39, r85, r7);
    r7 = fmaf(r8, r67, r7);
    r7 = fmaf(r9, r80, r7);
    r152 = fmaf(r7, r152, r92 * r146);
    r146 = r5 * r49;
    r80 = r12 * r31;
    r22 = fmaf(r22, r33, r81 * r80);
    r22 = r22 + r144;
    r39 = fmaf(r39, r44, r10 * r22);
    r110 = r30 + r110;
    r30 = r23 * r5;
    r22 = r5 * r32;
    r22 = fmaf(r76, r22, r81 * r30);
    r22 = r22 + r107;
    r141 = r134 + r141;
    r39 = fmaf(r37, r110, r39);
    r39 = fmaf(r8, r22, r39);
    r39 = fmaf(r9, r141, r39);
    r152 = fmaf(r39, r146, r152);
    r119 = r119 * r152;
    r119 = fmaf(r106, r119, r92 * r55);
    r92 = r5 * r27;
    r92 = r92 * r7;
    r92 = fmaf(r152, r109, r29 * r92);
    r146 = r5 * r49;
    r146 = r146 * r39;
    r92 = fmaf(r29, r146, r92);
    r92 = fmaf(r152, r100, r92);
    r119 = fmaf(r92, r99, r119 * r26);
    r146 = r64 * r119;
    r146 = fmaf(r119, r113, r114 * r146);
    r141 = r61 * r119;
    r141 = fmaf(r114, r141, r146 * r6);
    r6 = r60 * r119;
    r6 = fmaf(r114, r6, r141 * r149);
    r149 = r0 * r6;
    r141 = r56 * r7;
    r141 = r141 * r11;
    r141 = fmaf(r59, r141, r65 * r149);
    r152 = r152 * r36;
    r149 = r54 * r119;
    r149 = r149 * r53;
    r141 = fmaf(r65, r149, r141);
    r141 = fmaf(r62, r152, r141);
    r141 = fmaf(r92, r34, r141);
    r149 = r0 * r6;
    r149 = r149 * r59;
    r146 = r57 * r39;
    r146 = r146 * r11;
    r146 = fmaf(r59, r146, r66 * r149);
    r149 = r92 * r66;
    r146 = fmaf(r98, r149, r146);
    r146 = fmaf(r119, r117, r146);
    r146 = fmaf(r66, r152, r146);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r130, r51, r141, r146);
    r149 = r5 * r35;
    r152 = r31 * r95;
    r82 = r83 + r82;
    r82 = r82 + r135;
    r82 = r82 + r16;
    r152 = r152 * r82;
    r95 = r28 * r95;
    r74 = r77 + r74;
    r74 = r74 + r121;
    r95 = r95 * r74;
    r121 = r152 + r95;
    r77 = r5 * r31;
    r72 = r68 + r72;
    r72 = r72 + r21;
    r72 = r72 + r24;
    r24 = r5 * r32;
    r24 = fmaf(r82, r24, r72 * r77);
    r77 = r5 * r28;
    r88 = r90 + r88;
    r88 = r88 + r115;
    r88 = r88 + r73;
    r73 = r23 * r5;
    r73 = fmaf(r74, r73, r88 * r77);
    r24 = r24 + r73;
    r24 = fmaf(r9, r24, r10 * r121);
    r118 = r41 + r118;
    r41 = r12 * r28;
    r41 = fmaf(r74, r33, r72 * r41);
    r121 = r5 * r31;
    r77 = r23 * r5;
    r77 = fmaf(r82, r77, r88 * r121);
    r41 = r41 + r77;
    r24 = fmaf(r38, r118, r24);
    r24 = fmaf(r37, r50, r24);
    r24 = fmaf(r8, r41, r24);
    r41 = r5 * r27;
    r118 = r12 * r23;
    r118 = fmaf(r88, r33, r72 * r118);
    r121 = r5 * r28;
    r115 = r5 * r31;
    r115 = fmaf(r74, r115, r82 * r121);
    r118 = r118 + r115;
    r96 = r88 * r96;
    r95 = r95 + r96;
    r95 = fmaf(r8, r95, r9 * r118);
    r150 = r147 + r150;
    r150 = r150 + r111;
    r111 = r5 * r28;
    r147 = r5 * r32;
    r147 = fmaf(r74, r147, r72 * r111);
    r147 = r147 + r77;
    r95 = fmaf(r37, r45, r95);
    r95 = fmaf(r38, r150, r95);
    r95 = fmaf(r10, r147, r95);
    r41 = fmaf(r95, r41, r24 * r149);
    r149 = r5 * r49;
    r96 = r152 + r96;
    r152 = r23 * r5;
    r147 = r5 * r32;
    r147 = fmaf(r88, r147, r72 * r152);
    r147 = r147 + r115;
    r147 = fmaf(r8, r147, r9 * r96);
    r8 = r12 * r31;
    r33 = fmaf(r82, r33, r72 * r8);
    r33 = r33 + r73;
    r93 = r43 + r93;
    r122 = r91 + r122;
    r147 = fmaf(r10, r33, r147);
    r147 = fmaf(r38, r93, r147);
    r147 = fmaf(r37, r122, r147);
    r41 = fmaf(r147, r149, r41);
    r149 = r5 * r27;
    r149 = r149 * r95;
    r149 = fmaf(r29, r149, r41 * r100);
    r100 = r5 * r49;
    r100 = r100 * r147;
    r149 = fmaf(r29, r100, r149);
    r149 = fmaf(r41, r109, r149);
    r100 = r35 * r71;
    r100 = r100 * r41;
    r100 = fmaf(r106, r100, r24 * r55);
    r100 = fmaf(r100, r26, r149 * r99);
    r24 = r60 * r100;
    r109 = r0 * r0;
    r122 = r61 * r100;
    r37 = r0 * r0;
    r93 = r64 * r100;
    r93 = fmaf(r114, r93, r100 * r113);
    r37 = fmaf(r93, r37, r114 * r122);
    r109 = fmaf(r37, r109, r114 * r24);
    r24 = r0 * r109;
    r37 = r56 * r95;
    r37 = r37 * r11;
    r37 = fmaf(r59, r37, r65 * r24);
    r24 = r41 * r62;
    r37 = fmaf(r36, r24, r37);
    r122 = r54 * r100;
    r122 = r122 * r53;
    r37 = fmaf(r65, r122, r37);
    r37 = fmaf(r149, r34, r37);
    r122 = r149 * r66;
    r122 = fmaf(r100, r117, r98 * r122);
    r24 = r57 * r147;
    r24 = r24 * r11;
    r122 = fmaf(r59, r24, r122);
    r93 = r41 * r66;
    r122 = fmaf(r36, r93, r122);
    r36 = r0 * r109;
    r36 = r36 * r59;
    r122 = fmaf(r66, r36, r122);
    r36 = r56 * r11;
    r93 = r4 * r27;
    r93 = r93 * r11;
    r93 = r93 * r62;
    r93 = fmaf(r58, r93, r59 * r36);
    r36 = r12 * r27;
    r36 = r36 * r49;
    r36 = r36 * r49;
    r24 = r5 * r27;
    r24 = fmaf(r29, r24, r1 * r36);
    r36 = r12 * r27;
    r36 = r36 * r27;
    r36 = r36 * r27;
    r24 = fmaf(r1, r36, r24);
    r36 = r27 * r35;
    r36 = r36 * r106;
    r36 = fmaf(r24, r99, r105 * r36);
    r38 = r54 * r36;
    r38 = r38 * r53;
    r93 = fmaf(r65, r38, r93);
    r33 = r60 * r36;
    r10 = r0 * r0;
    r91 = r61 * r36;
    r43 = r0 * r0;
    r73 = r64 * r36;
    r73 = fmaf(r36, r113, r114 * r73);
    r43 = fmaf(r73, r43, r114 * r91);
    r10 = fmaf(r43, r10, r114 * r33);
    r33 = r0 * r10;
    r93 = fmaf(r65, r33, r93);
    r93 = fmaf(r24, r34, r93);
    r33 = r4 * r27;
    r33 = r33 * r11;
    r33 = r33 * r66;
    r38 = r24 * r66;
    r38 = fmaf(r98, r38, r58 * r33);
    r33 = r0 * r10;
    r33 = r33 * r59;
    r38 = fmaf(r66, r33, r38);
    r38 = fmaf(r36, r117, r38);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r37, r122, r93, r38);
    r33 = r4 * r49;
    r33 = r33 * r11;
    r33 = r33 * r62;
    r43 = r12 * r27;
    r43 = r43 * r27;
    r43 = r43 * r49;
    r91 = r12 * r49;
    r91 = r91 * r49;
    r91 = r91 * r49;
    r91 = fmaf(r1, r91, r1 * r43);
    r43 = r5 * r49;
    r91 = fmaf(r29, r43, r91);
    r33 = fmaf(r91, r34, r58 * r33);
    r43 = r0 * r0;
    r29 = r0 * r0;
    r73 = r49 * r35;
    r73 = r73 * r106;
    r73 = fmaf(r91, r99, r105 * r73);
    r105 = r64 * r73;
    r105 = fmaf(r114, r105, r73 * r113);
    r82 = r61 * r73;
    r82 = fmaf(r114, r82, r105 * r29);
    r29 = r60 * r73;
    r29 = fmaf(r114, r29, r82 * r43);
    r43 = r0 * r29;
    r33 = fmaf(r65, r43, r33);
    r82 = r54 * r73;
    r82 = r82 * r53;
    r33 = fmaf(r65, r82, r33);
    r82 = r57 * r11;
    r43 = r4 * r49;
    r43 = r43 * r11;
    r43 = r43 * r66;
    r43 = fmaf(r58, r43, r59 * r82);
    r82 = r91 * r66;
    r43 = fmaf(r98, r82, r43);
    r105 = r0 * r29;
    r105 = r105 * r59;
    r43 = fmaf(r66, r105, r43);
    r43 = fmaf(r73, r117, r43);
    r105 = r12 * r49;
    r105 = r105 * r49;
    r105 = r105 * r35;
    r82 = r12 * r27;
    r82 = r82 * r27;
    r82 = r82 * r35;
    r82 = fmaf(r1, r82, r1 * r105);
    r105 = r4 * r35;
    r105 = r105 * r35;
    r105 = fmaf(r106, r105, r55);
    r26 = fmaf(r105, r26, r82 * r99);
    r105 = r54 * r26;
    r105 = r105 * r53;
    r105 = fmaf(r65, r105, r82 * r34);
    r34 = r4 * r35;
    r34 = r34 * r11;
    r34 = r34 * r58;
    r58 = r60 * r26;
    r53 = r0 * r0;
    r99 = r61 * r26;
    r55 = r0 * r0;
    r106 = r64 * r26;
    r106 = fmaf(r114, r106, r26 * r113);
    r55 = fmaf(r106, r55, r114 * r99);
    r53 = fmaf(r55, r53, r114 * r58);
    r58 = r0 * r53;
    r105 = fmaf(r65, r58, r105);
    r105 = fmaf(r62, r34, r105);
    r117 = fmaf(r26, r117, r66 * r34);
    r34 = r0 * r53;
    r34 = r34 * r59;
    r117 = fmaf(r66, r34, r117);
    r58 = r82 * r66;
    r117 = fmaf(r98, r58, r117);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r33, r43, r105, r117);
    r58 = r4 * r3;
    r34 = r4 * r2;
    r34 = fmaf(r130, r34, r51 * r58);
    r58 = r4 * r2;
    r98 = r4 * r3;
    r98 = fmaf(r146, r98, r141 * r58);
    r58 = r4 * r2;
    r65 = r4 * r3;
    r65 = fmaf(r122, r65, r37 * r58);
    r58 = r4 * r2;
    r55 = r4 * r3;
    r55 = fmaf(r38, r55, r93 * r58);
    WriteSum4<float, float>((float *)inout_shared, r34, r98, r65, r55);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r55 = r4 * r3;
    r65 = r4 * r2;
    r65 = fmaf(r33, r65, r43 * r55);
    r55 = r4 * r3;
    r98 = r4 * r2;
    r98 = fmaf(r105, r98, r117 * r55);
    WriteSum2<float, float>((float *)inout_shared, r65, r98);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r98 = fmaf(r51, r51, r130 * r130);
    r65 = fmaf(r146, r146, r141 * r141);
    r55 = fmaf(r122, r122, r37 * r37);
    r34 = fmaf(r38, r38, r93 * r93);
    WriteSum4<float, float>((float *)inout_shared, r98, r65, r55, r34);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r34 = fmaf(r43, r43, r33 * r33);
    r55 = fmaf(r105, r105, r117 * r117);
    WriteSum2<float, float>((float *)inout_shared, r34, r55);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r55 = fmaf(r51, r146, r130 * r141);
    r34 = fmaf(r130, r37, r51 * r122);
    r65 = fmaf(r51, r38, r130 * r93);
    r98 = fmaf(r51, r43, r130 * r33);
    WriteSum4<float, float>((float *)inout_shared, r55, r34, r65, r98);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r130 = fmaf(r130, r105, r51 * r117);
    r51 = fmaf(r146, r122, r141 * r37);
    r98 = fmaf(r141, r93, r146 * r38);
    r65 = fmaf(r141, r33, r146 * r43);
    WriteSum4<float, float>((float *)inout_shared, r130, r51, r98, r65);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r146 = fmaf(r146, r117, r141 * r105);
    r141 = fmaf(r37, r93, r122 * r38);
    r65 = fmaf(r122, r43, r37 * r33);
    r122 = fmaf(r122, r117, r37 * r105);
    WriteSum4<float, float>((float *)inout_shared, r146, r141, r65, r122);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r122 = fmaf(r93, r33, r38 * r43);
    r38 = fmaf(r38, r117, r93 * r105);
    r117 = fmaf(r43, r117, r33 * r105);
    WriteSum3<float, float>((float *)inout_shared, r122, r38, r117);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *pixel,
    unsigned int pixel_num_alloc, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc, float *principal_point,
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
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirstKernel<<<
      n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, sensor_from_rig_indices, pixel,
      pixel_num_alloc, focal_and_extra, focal_and_extra_num_alloc,
      principal_point, principal_point_num_alloc, point, point_num_alloc,
      out_res, out_res_num_alloc, out_rTr, out_pose_jac, out_pose_jac_num_alloc,
      out_pose_njtr, out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, out_sensor_from_rig_jac,
      out_sensor_from_rig_jac_num_alloc, out_sensor_from_rig_njtr,
      out_sensor_from_rig_njtr_num_alloc, out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, problem_size);
}

} // namespace caspar