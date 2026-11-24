#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel(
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
      r153, r154, r155, r156, r157, r158, r159, r160, r161, r162, r163, r164,
      r165;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(principal_point,
                                         0 * principal_point_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx4<1024, float, float, float4>(focal_and_extra,
                                         0 * focal_and_extra_num_alloc,
                                         global_thread_idx, r2, r3, r4, r5);
    ReadIdx4<1024, float, float, float4>(focal_and_extra,
                                         4 * focal_and_extra_num_alloc,
                                         global_thread_idx, r6, r7, r8, r9);
  };
  LoadShared<3, float, float>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r10,
                       r11, r12);
  };
  __syncthreads();
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r13, r14, r15);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r16 = 2.00000000000000000e+00;
  };
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r17, r18, r19,
                       r20);
  };
  __syncthreads();
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r21,
                       r22, r23, r24);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r25 = fmaf(r20, r21, r17 * r24);
    r26 = r18 * r23;
    r27 = -1.00000000000000000e+00;
    r25 = fmaf(r27, r26, r25);
    r25 = fmaf(r19, r22, r25);
    r26 = r16 * r25;
    r28 = r19 * r21;
    r28 = fmaf(r27, r28, r18 * r24);
    r29 = r20 * r22;
    r30 = r17 * r23;
    r28 = r28 + r29;
    r28 = r28 + r30;
    r26 = r26 * r28;
    r31 = fmaf(r18, r21, r19 * r24);
    r32 = r17 * r22;
    r31 = fmaf(r27, r32, r31);
    r31 = fmaf(r20, r23, r31);
    r32 = r16 * r31;
    r33 = fmaf(r18, r22, r17 * r21);
    r33 = fmaf(r19, r23, r33);
    r33 = fmaf(r27, r33, r20 * r24);
    r32 = fmaf(r33, r32, r26);
    r11 = fmaf(r13, r32, r11);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r34, r35, r36);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r37 = r21 * r22;
    r37 = r37 * r16;
    r38 = r23 * r24;
    r38 = r38 * r16;
    r39 = r37 + r38;
    r40 = -2.00000000000000000e+00;
    r41 = r21 * r21;
    r42 = r40 * r41;
    r43 = 1.00000000000000000e+00;
    r44 = r23 * r23;
    r44 = fmaf(r40, r44, r43);
    r45 = r42 + r44;
    r46 = r22 * r23;
    r46 = r46 * r16;
    r47 = r21 * r24;
    r47 = r47 * r40;
    r48 = r46 + r47;
    r49 = r16 * r31;
    r49 = r49 * r28;
    r50 = r40 * r33;
    r51 = fmaf(r25, r50, r49);
    r52 = r31 * r31;
    r52 = r52 * r40;
    r53 = r43 + r52;
    r54 = r25 * r25;
    r54 = r54 * r40;
    r53 = r53 + r54;
    r11 = fmaf(r34, r39, r11);
    r11 = fmaf(r35, r45, r11);
    r11 = fmaf(r36, r48, r11);
    r11 = fmaf(r15, r51, r11);
    r11 = fmaf(r14, r53, r11);
    r55 = r11 * r11;
    r56 = 9.99999999999999955e-07;
    r57 = r16 * r31;
    r57 = r57 * r25;
    r58 = fmaf(r28, r50, r57);
    r12 = fmaf(r13, r58, r12);
    r59 = r21 * r23;
    r59 = r59 * r16;
    r60 = r22 * r24;
    r60 = r60 * r40;
    r61 = r59 + r60;
    r62 = r22 * r22;
    r62 = r62 * r40;
    r63 = r43 + r62;
    r63 = r63 + r42;
    r42 = r21 * r24;
    r42 = r42 * r16;
    r46 = r46 + r42;
    r64 = r16 * r25;
    r64 = fmaf(r33, r64, r49);
    r49 = r40 * r28;
    r49 = r49 * r28;
    r65 = r43 + r49;
    r65 = r65 + r54;
    r12 = fmaf(r34, r61, r12);
    r12 = fmaf(r36, r63, r12);
    r12 = fmaf(r35, r46, r12);
    r12 = fmaf(r14, r64, r12);
    r12 = fmaf(r15, r65, r12);
    r54 = copysign(1.0, r12);
    r54 = fmaf(r56, r54, r12);
    r56 = r54 * r54;
    r12 = 1.0 / r56;
    r55 = r55 * r12;
    r49 = r43 + r49;
    r49 = r49 + r52;
    r10 = fmaf(r13, r49, r10);
    r26 = fmaf(r31, r50, r26);
    r52 = r16 * r28;
    r52 = fmaf(r33, r52, r57);
    r57 = r22 * r24;
    r57 = r57 * r16;
    r59 = r59 + r57;
    r66 = r23 * r24;
    r66 = r66 * r40;
    r37 = r66 + r37;
    r44 = r62 + r44;
    r10 = fmaf(r14, r26, r10);
    r10 = fmaf(r15, r52, r10);
    r10 = fmaf(r36, r59, r10);
    r10 = fmaf(r35, r37, r10);
    r10 = fmaf(r34, r44, r10);
    r62 = r10 * r10;
    r67 = 3.00000000000000000e+00;
    r62 = r62 * r67;
    r62 = fmaf(r12, r62, r55);
    r68 = r10 * r10;
    r68 = r68 * r12;
    r55 = r68 + r55;
    r69 = fmaf(r9, r55, r43);
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         8 * focal_and_extra_num_alloc,
                                         global_thread_idx, r70, r71);
    r72 = r55 * r55;
    r73 = r71 * r55;
    r69 = fmaf(r72, r73, r69);
    r69 = fmaf(r70, r72, r69);
    r73 = 1.0 / r69;
    r74 = r10 * r73;
    r43 = fmaf(r4, r55, r43);
    r75 = r8 * r55;
    r43 = fmaf(r72, r75, r43);
    r43 = fmaf(r5, r72, r43);
    r75 = 1.0 / r54;
    r76 = r43 * r75;
    r74 = fmaf(r76, r74, r7 * r62);
    r62 = r6 * r16;
    r62 = r62 * r12;
    r62 = r62 * r10;
    r74 = fmaf(r11, r62, r74);
    r74 = fmaf(r2, r74, r0);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r0, r77);
    r74 = fmaf(r0, r27, r74);
    r0 = r11 * r11;
    r0 = r0 * r67;
    r0 = fmaf(r12, r0, r68);
    r68 = r7 * r11;
    r78 = r16 * r12;
    r79 = r10 * r78;
    r68 = fmaf(r79, r68, r6 * r0);
    r0 = r11 * r73;
    r68 = fmaf(r76, r0, r68);
    r68 = fmaf(r3, r68, r1);
    r68 = fmaf(r77, r27, r68);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r74, r68);
    r77 = fmaf(r74, r74, r68 * r68);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r77 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r77 = 6.00000000000000000e+00;
    r1 = r10 * r77;
    r0 = r16 * r33;
    r80 = r20 * r23;
    r81 = 5.00000000000000000e-01;
    r80 = r80 * r81;
    r82 = r19 * r81;
    r83 = r24 * r82;
    r84 = r80 + r83;
    r85 = r18 * r21;
    r86 = r17 * r22;
    r87 = -5.00000000000000000e-01;
    r86 = r86 * r87;
    r85 = fmaf(r81, r85, r86);
    r84 = r84 + r85;
    r88 = r19 * r22;
    r88 = r88 * r87;
    r89 = r18 * r23;
    r89 = fmaf(r81, r89, r88);
    r90 = r17 * r24;
    r90 = r90 * r87;
    r91 = r20 * r21;
    r91 = r91 * r87;
    r92 = r90 + r91;
    r89 = r89 + r92;
    r93 = r28 * r89;
    r0 = fmaf(r16, r93, r84 * r0);
    r94 = r16 * r25;
    r95 = r87 * r30;
    r96 = fmaf(r21, r82, r95);
    r97 = r18 * r87;
    r98 = r24 * r97;
    r99 = r87 * r29;
    r100 = r98 + r99;
    r96 = r96 + r100;
    r101 = r16 * r31;
    r102 = r19 * r23;
    r102 = r102 * r87;
    r103 = r22 * r97;
    r104 = r102 + r103;
    r105 = r20 * r24;
    r105 = r105 * r81;
    r106 = r17 * r21;
    r106 = fmaf(r87, r106, r105);
    r104 = r104 + r106;
    r101 = r101 * r104;
    r94 = fmaf(r96, r94, r101);
    r0 = r0 + r94;
    r107 = r16 * r28;
    r107 = r107 * r104;
    r108 = r16 * r25;
    r108 = r108 * r84;
    r109 = r107 + r108;
    r110 = r31 * r40;
    r109 = fmaf(r89, r110, r109);
    r109 = fmaf(r96, r50, r109);
    r109 = fmaf(r14, r109, r15 * r0);
    r0 = r28 * r84;
    r110 = -4.00000000000000000e+00;
    r0 = r0 * r110;
    r111 = r31 * r96;
    r112 = r110 * r111;
    r113 = r0 + r112;
    r109 = fmaf(r13, r113, r109);
    r1 = r1 * r109;
    r113 = r10 * r10;
    r114 = r16 * r28;
    r114 = r114 * r96;
    r115 = r16 * r31;
    r115 = fmaf(r84, r115, r114);
    r116 = r16 * r25;
    r116 = r116 * r89;
    r117 = r16 * r33;
    r117 = r117 * r104;
    r118 = r116 + r117;
    r119 = r115 + r118;
    r84 = fmaf(r84, r50, r40 * r93);
    r84 = r84 + r94;
    r84 = fmaf(r13, r84, r14 * r119);
    r119 = r25 * r104;
    r119 = r119 * r110;
    r0 = r119 + r0;
    r84 = fmaf(r15, r0, r84);
    r0 = -6.00000000000000000e+00;
    r56 = r54 * r56;
    r56 = 1.0 / r56;
    r113 = r113 * r84;
    r113 = r113 * r0;
    r113 = fmaf(r56, r113, r12 * r1);
    r1 = r25 * r40;
    r54 = r104 * r50;
    r1 = fmaf(r89, r1, r54);
    r1 = r1 + r115;
    r112 = r119 + r112;
    r112 = fmaf(r14, r112, r15 * r1);
    r1 = r16 * r33;
    r1 = fmaf(r96, r1, r108);
    r108 = r16 * r31;
    r108 = fmaf(r89, r108, r107);
    r1 = r1 + r108;
    r112 = fmaf(r13, r1, r112);
    r1 = r11 * r112;
    r107 = r40 * r11;
    r119 = r11 * r56;
    r107 = r107 * r84;
    r107 = fmaf(r119, r107, r78 * r1);
    r113 = r113 + r107;
    r1 = r109 * r73;
    r1 = fmaf(r76, r1, r7 * r113);
    r113 = r40 * r10;
    r113 = r113 * r10;
    r113 = r113 * r84;
    r113 = fmaf(r56, r113, r109 * r79);
    r107 = r107 + r113;
    r115 = r5 * r16;
    r115 = r115 * r55;
    r115 = fmaf(r107, r115, r4 * r107);
    r67 = r67 * r72;
    r120 = r8 * r67;
    r115 = fmaf(r107, r120, r115);
    r121 = r10 * r115;
    r121 = r121 * r75;
    r1 = fmaf(r73, r121, r1);
    r122 = r70 * r16;
    r122 = r122 * r55;
    r122 = fmaf(r107, r122, r9 * r107);
    r123 = r71 * r107;
    r122 = fmaf(r67, r123, r122);
    r123 = r10 * r122;
    r69 = r69 * r69;
    r69 = 1.0 / r69;
    r69 = r27 * r69;
    r69 = r69 * r76;
    r1 = fmaf(r69, r123, r1);
    r124 = r27 * r43;
    r124 = r124 * r84;
    r124 = r124 * r12;
    r124 = r124 * r73;
    r125 = r6 * r84;
    r126 = r10 * r110;
    r126 = r126 * r119;
    r1 = fmaf(r126, r125, r1);
    r127 = r6 * r11;
    r127 = r127 * r109;
    r1 = fmaf(r78, r127, r1);
    r1 = fmaf(r112, r62, r1);
    r1 = fmaf(r10, r124, r1);
    r127 = r2 * r1;
    r125 = r11 * r112;
    r125 = r125 * r77;
    r123 = r11 * r84;
    r123 = r123 * r0;
    r123 = fmaf(r119, r123, r12 * r125);
    r123 = r123 + r113;
    r113 = r11 * r69;
    r123 = fmaf(r122, r113, r6 * r123);
    r125 = r11 * r115;
    r125 = r125 * r75;
    r123 = fmaf(r73, r125, r123);
    r121 = r7 * r112;
    r123 = fmaf(r79, r121, r123);
    r128 = r112 * r73;
    r123 = fmaf(r76, r128, r123);
    r129 = r7 * r10;
    r129 = r129 * r11;
    r129 = r129 * r110;
    r129 = r129 * r56;
    r130 = r7 * r11;
    r130 = r130 * r109;
    r123 = fmaf(r78, r130, r123);
    r123 = fmaf(r11, r124, r123);
    r123 = fmaf(r84, r129, r123);
    r130 = r3 * r123;
    r128 = r10 * r77;
    r117 = r114 + r117;
    r114 = r16 * r31;
    r121 = r17 * r22;
    r124 = r21 * r97;
    r121 = fmaf(r81, r121, r124);
    r125 = r19 * r24;
    r125 = r125 * r87;
    r131 = r20 * r23;
    r131 = r131 * r87;
    r132 = r125 + r131;
    r121 = r121 + r132;
    r114 = r114 * r121;
    r133 = r16 * r25;
    r20 = r20 * r21;
    r20 = r20 * r81;
    r134 = r22 * r82;
    r135 = r20 + r134;
    r136 = r17 * r24;
    r97 = r23 * r97;
    r136 = fmaf(r81, r136, r97);
    r135 = r135 + r136;
    r133 = fmaf(r135, r133, r114);
    r117 = r117 + r133;
    r137 = r28 * r104;
    r137 = r137 * r110;
    r138 = r31 * r110;
    r138 = r138 * r135;
    r139 = r137 + r138;
    r139 = fmaf(r13, r139, r15 * r117);
    r117 = fmaf(r135, r50, r40 * r111);
    r140 = r16 * r25;
    r140 = r140 * r104;
    r141 = r16 * r28;
    r141 = fmaf(r121, r141, r140);
    r117 = r117 + r141;
    r139 = fmaf(r14, r117, r139);
    r128 = r128 * r139;
    r117 = r10 * r10;
    r142 = r40 * r28;
    r142 = fmaf(r96, r142, r54);
    r142 = r142 + r133;
    r133 = r16 * r28;
    r133 = r133 * r135;
    r143 = r16 * r33;
    r143 = fmaf(r121, r143, r133);
    r143 = r143 + r94;
    r143 = fmaf(r14, r143, r13 * r142);
    r142 = r25 * r121;
    r94 = r110 * r142;
    r137 = r137 + r94;
    r143 = fmaf(r15, r137, r143);
    r137 = r0 * r143;
    r117 = r117 * r56;
    r117 = fmaf(r137, r117, r12 * r128);
    r128 = r40 * r11;
    r128 = r128 * r143;
    r133 = r101 + r133;
    r101 = r25 * r40;
    r133 = fmaf(r96, r101, r133);
    r133 = fmaf(r121, r50, r133);
    r101 = r16 * r33;
    r111 = fmaf(r16, r111, r135 * r101);
    r111 = r111 + r141;
    r111 = fmaf(r13, r111, r15 * r133);
    r94 = r138 + r94;
    r111 = fmaf(r14, r94, r111);
    r94 = r11 * r111;
    r94 = fmaf(r78, r94, r119 * r128);
    r117 = r117 + r94;
    r128 = r5 * r16;
    r138 = r40 * r10;
    r138 = r138 * r10;
    r138 = r138 * r143;
    r138 = fmaf(r56, r138, r139 * r79);
    r94 = r94 + r138;
    r128 = r128 * r55;
    r128 = fmaf(r4, r94, r94 * r128);
    r128 = fmaf(r94, r120, r128);
    r133 = r10 * r128;
    r133 = r133 * r75;
    r133 = fmaf(r73, r133, r7 * r117);
    r117 = r6 * r143;
    r133 = fmaf(r126, r117, r133);
    r101 = r6 * r11;
    r101 = r101 * r139;
    r133 = fmaf(r78, r101, r133);
    r135 = r27 * r10;
    r135 = r135 * r43;
    r135 = r135 * r143;
    r135 = r135 * r12;
    r133 = fmaf(r73, r135, r133);
    r96 = r70 * r16;
    r96 = r96 * r55;
    r96 = fmaf(r9, r94, r94 * r96);
    r144 = r71 * r94;
    r96 = fmaf(r67, r144, r96);
    r144 = r10 * r96;
    r133 = fmaf(r69, r144, r133);
    r145 = r139 * r73;
    r133 = fmaf(r76, r145, r133);
    r133 = fmaf(r111, r62, r133);
    r145 = r2 * r133;
    r144 = r11 * r119;
    r135 = r11 * r77;
    r135 = r135 * r111;
    r135 = fmaf(r12, r135, r137 * r144);
    r135 = r135 + r138;
    r135 = fmaf(r96, r113, r6 * r135);
    r138 = r11 * r128;
    r138 = r138 * r75;
    r135 = fmaf(r73, r138, r135);
    r144 = r7 * r11;
    r144 = r144 * r139;
    r135 = fmaf(r78, r144, r135);
    r137 = r7 * r111;
    r135 = fmaf(r79, r137, r135);
    r101 = r111 * r73;
    r135 = fmaf(r76, r101, r135);
    r117 = r27 * r11;
    r117 = r117 * r43;
    r117 = r117 * r143;
    r117 = r117 * r12;
    r135 = fmaf(r73, r117, r135);
    r135 = fmaf(r143, r129, r135);
    r117 = r3 * r135;
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r127, r130,
        r145, r117);
    r117 = r10 * r10;
    r145 = r25 * r110;
    r29 = r81 * r29;
    r30 = r81 * r30;
    r130 = r29 + r30;
    r127 = r18 * r24;
    r101 = r19 * r21;
    r101 = r101 * r87;
    r127 = fmaf(r81, r127, r101);
    r130 = r130 + r127;
    r145 = r145 * r130;
    r93 = r110 * r93;
    r87 = r145 + r93;
    r137 = r16 * r31;
    r137 = r137 * r130;
    r140 = r140 + r137;
    r144 = r40 * r28;
    r140 = fmaf(r121, r144, r140);
    r140 = fmaf(r89, r50, r140);
    r140 = fmaf(r13, r140, r15 * r87);
    r87 = r16 * r33;
    r87 = fmaf(r16, r142, r130 * r87);
    r87 = r87 + r108;
    r140 = fmaf(r14, r87, r140);
    r117 = r117 * r0;
    r117 = r117 * r140;
    r87 = r10 * r77;
    r144 = r16 * r28;
    r144 = r144 * r130;
    r116 = r116 + r144;
    r138 = r31 * r40;
    r116 = fmaf(r121, r138, r116);
    r116 = r116 + r54;
    r104 = r31 * r104;
    r104 = r104 * r110;
    r93 = r104 + r93;
    r93 = fmaf(r13, r93, r14 * r116);
    r116 = r16 * r33;
    r116 = fmaf(r89, r116, r137);
    r116 = r116 + r141;
    r93 = fmaf(r15, r116, r93);
    r87 = r87 * r93;
    r87 = fmaf(r12, r87, r56 * r117);
    r117 = r40 * r11;
    r117 = r117 * r140;
    r144 = r114 + r144;
    r144 = r144 + r118;
    r130 = fmaf(r130, r50, r40 * r142);
    r130 = r130 + r108;
    r130 = fmaf(r15, r130, r13 * r144);
    r145 = r104 + r145;
    r130 = fmaf(r14, r145, r130);
    r145 = r11 * r130;
    r145 = fmaf(r78, r145, r119 * r117);
    r87 = r87 + r145;
    r117 = r6 * r11;
    r117 = r117 * r93;
    r117 = fmaf(r78, r117, r7 * r87);
    r87 = r6 * r140;
    r117 = fmaf(r126, r87, r117);
    r104 = r70 * r16;
    r144 = r40 * r10;
    r144 = r144 * r10;
    r144 = r144 * r140;
    r144 = fmaf(r93, r79, r56 * r144);
    r145 = r145 + r144;
    r104 = r104 * r55;
    r104 = fmaf(r9, r145, r145 * r104);
    r108 = r71 * r145;
    r104 = fmaf(r67, r108, r104);
    r108 = r10 * r104;
    r117 = fmaf(r69, r108, r117);
    r142 = r5 * r16;
    r142 = r142 * r55;
    r142 = fmaf(r4, r145, r145 * r142);
    r142 = fmaf(r145, r120, r142);
    r118 = r10 * r142;
    r118 = r118 * r75;
    r117 = fmaf(r73, r118, r117);
    r114 = r27 * r10;
    r114 = r114 * r43;
    r114 = r114 * r140;
    r114 = r114 * r12;
    r117 = fmaf(r73, r114, r117);
    r116 = r93 * r73;
    r117 = fmaf(r76, r116, r117);
    r117 = fmaf(r130, r62, r117);
    r116 = r2 * r117;
    r114 = r11 * r0;
    r114 = r114 * r140;
    r118 = r11 * r77;
    r118 = r118 * r130;
    r118 = fmaf(r12, r118, r119 * r114);
    r118 = r118 + r144;
    r144 = r7 * r11;
    r144 = r144 * r93;
    r144 = fmaf(r78, r144, r6 * r118);
    r118 = r27 * r11;
    r118 = r118 * r43;
    r118 = r118 * r140;
    r118 = r118 * r12;
    r144 = fmaf(r73, r118, r144);
    r114 = r7 * r130;
    r144 = fmaf(r79, r114, r144);
    r108 = r11 * r142;
    r108 = r108 * r75;
    r144 = fmaf(r73, r108, r144);
    r87 = r130 * r73;
    r144 = fmaf(r76, r87, r144);
    r144 = fmaf(r104, r113, r144);
    r144 = fmaf(r140, r129, r144);
    r87 = r3 * r144;
    r108 = r61 * r10;
    r108 = r108 * r10;
    r108 = r108 * r0;
    r114 = r44 * r10;
    r114 = r114 * r77;
    r114 = fmaf(r12, r114, r56 * r108);
    r108 = r40 * r61;
    r108 = r108 * r11;
    r118 = r39 * r11;
    r118 = fmaf(r78, r118, r119 * r108);
    r114 = r114 + r118;
    r108 = r27 * r61;
    r108 = r108 * r10;
    r108 = r108 * r43;
    r108 = r108 * r12;
    r108 = fmaf(r73, r108, r7 * r114);
    r114 = r6 * r44;
    r114 = r114 * r11;
    r108 = fmaf(r78, r114, r108);
    r141 = r6 * r61;
    r108 = fmaf(r126, r141, r108);
    r137 = r40 * r61;
    r137 = r137 * r10;
    r137 = r137 * r10;
    r137 = fmaf(r44, r79, r56 * r137);
    r118 = r118 + r137;
    r89 = r5 * r16;
    r89 = r89 * r55;
    r89 = fmaf(r118, r89, r4 * r118);
    r89 = fmaf(r118, r120, r89);
    r54 = r10 * r89;
    r54 = r54 * r75;
    r108 = fmaf(r73, r54, r108);
    r138 = r44 * r73;
    r108 = fmaf(r76, r138, r108);
    r121 = r70 * r16;
    r121 = r121 * r55;
    r121 = fmaf(r118, r121, r9 * r118);
    r146 = r71 * r118;
    r121 = fmaf(r67, r146, r121);
    r146 = r10 * r121;
    r108 = fmaf(r69, r146, r108);
    r108 = fmaf(r39, r62, r108);
    r146 = r2 * r108;
    r138 = r61 * r11;
    r138 = r138 * r0;
    r54 = r39 * r11;
    r54 = r54 * r77;
    r54 = fmaf(r12, r54, r119 * r138);
    r54 = r54 + r137;
    r137 = r11 * r89;
    r137 = r137 * r75;
    r137 = fmaf(r73, r137, r6 * r54);
    r54 = r7 * r44;
    r54 = r54 * r11;
    r137 = fmaf(r78, r54, r137);
    r138 = r27 * r61;
    r138 = r138 * r11;
    r138 = r138 * r43;
    r138 = r138 * r12;
    r137 = fmaf(r73, r138, r137);
    r141 = r7 * r39;
    r137 = fmaf(r79, r141, r137);
    r114 = r39 * r73;
    r137 = fmaf(r76, r114, r137);
    r137 = fmaf(r121, r113, r137);
    r137 = fmaf(r61, r129, r137);
    r114 = r3 * r137;
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r116, r87,
        r146, r114);
    r114 = r46 * r10;
    r114 = r114 * r10;
    r114 = r114 * r0;
    r146 = r37 * r10;
    r146 = r146 * r77;
    r146 = fmaf(r12, r146, r56 * r114);
    r114 = r40 * r46;
    r114 = r114 * r11;
    r87 = r45 * r11;
    r87 = fmaf(r78, r87, r119 * r114);
    r146 = r146 + r87;
    r114 = r6 * r37;
    r114 = r114 * r11;
    r114 = fmaf(r78, r114, r7 * r146);
    r146 = r6 * r46;
    r114 = fmaf(r126, r146, r114);
    r116 = r27 * r46;
    r116 = r116 * r10;
    r116 = r116 * r43;
    r116 = r116 * r12;
    r114 = fmaf(r73, r116, r114);
    r141 = r5 * r16;
    r138 = r40 * r46;
    r138 = r138 * r10;
    r138 = r138 * r10;
    r138 = fmaf(r37, r79, r56 * r138);
    r87 = r87 + r138;
    r141 = r141 * r55;
    r141 = fmaf(r4, r87, r87 * r141);
    r141 = fmaf(r87, r120, r141);
    r54 = r10 * r141;
    r54 = r54 * r75;
    r114 = fmaf(r73, r54, r114);
    r147 = r70 * r16;
    r147 = r147 * r55;
    r147 = fmaf(r9, r87, r87 * r147);
    r148 = r71 * r87;
    r147 = fmaf(r67, r148, r147);
    r148 = r10 * r147;
    r114 = fmaf(r69, r148, r114);
    r149 = r37 * r73;
    r114 = fmaf(r76, r149, r114);
    r114 = fmaf(r45, r62, r114);
    r149 = r2 * r114;
    r148 = r46 * r11;
    r148 = r148 * r0;
    r54 = r45 * r11;
    r54 = r54 * r77;
    r54 = fmaf(r12, r54, r119 * r148);
    r54 = r54 + r138;
    r138 = r7 * r37;
    r138 = r138 * r11;
    r138 = fmaf(r78, r138, r6 * r54);
    r54 = r7 * r45;
    r138 = fmaf(r79, r54, r138);
    r148 = r45 * r73;
    r138 = fmaf(r76, r148, r138);
    r116 = r11 * r141;
    r116 = r116 * r75;
    r138 = fmaf(r73, r116, r138);
    r146 = r27 * r46;
    r146 = r146 * r11;
    r146 = r146 * r43;
    r146 = r146 * r12;
    r138 = fmaf(r73, r146, r138);
    r138 = fmaf(r46, r129, r138);
    r138 = fmaf(r147, r113, r138);
    r146 = r3 * r138;
    r116 = r59 * r10;
    r116 = r116 * r77;
    r148 = r63 * r10;
    r148 = r148 * r10;
    r148 = r148 * r0;
    r148 = fmaf(r56, r148, r12 * r116);
    r116 = r48 * r11;
    r54 = r40 * r63;
    r54 = r54 * r11;
    r54 = fmaf(r119, r54, r78 * r116);
    r148 = r148 + r54;
    r116 = r6 * r63;
    r116 = fmaf(r126, r116, r7 * r148);
    r148 = r59 * r73;
    r116 = fmaf(r76, r148, r116);
    r150 = r40 * r63;
    r150 = r150 * r10;
    r150 = r150 * r10;
    r150 = fmaf(r56, r150, r59 * r79);
    r54 = r54 + r150;
    r151 = r70 * r16;
    r151 = r151 * r55;
    r151 = fmaf(r54, r151, r9 * r54);
    r152 = r71 * r54;
    r151 = fmaf(r67, r152, r151);
    r152 = r10 * r151;
    r116 = fmaf(r69, r152, r116);
    r153 = r27 * r63;
    r153 = r153 * r10;
    r153 = r153 * r43;
    r153 = r153 * r12;
    r116 = fmaf(r73, r153, r116);
    r154 = r5 * r16;
    r154 = r154 * r55;
    r154 = fmaf(r54, r154, r4 * r54);
    r154 = fmaf(r54, r120, r154);
    r155 = r10 * r154;
    r155 = r155 * r75;
    r116 = fmaf(r73, r155, r116);
    r156 = r6 * r59;
    r156 = r156 * r11;
    r116 = fmaf(r78, r156, r116);
    r116 = fmaf(r48, r62, r116);
    r156 = r2 * r116;
    r155 = r48 * r11;
    r155 = r155 * r77;
    r153 = r63 * r11;
    r153 = r153 * r0;
    r153 = fmaf(r119, r153, r12 * r155);
    r153 = r153 + r150;
    r153 = fmaf(r63, r129, r6 * r153);
    r150 = r7 * r48;
    r153 = fmaf(r79, r150, r153);
    r155 = r27 * r63;
    r155 = r155 * r11;
    r155 = r155 * r43;
    r155 = r155 * r12;
    r153 = fmaf(r73, r155, r153);
    r152 = r48 * r73;
    r153 = fmaf(r76, r152, r153);
    r148 = r11 * r154;
    r148 = r148 * r75;
    r153 = fmaf(r73, r148, r153);
    r157 = r7 * r59;
    r157 = r157 * r11;
    r153 = fmaf(r78, r157, r153);
    r153 = fmaf(r151, r113, r153);
    r157 = r3 * r153;
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r149, r146,
        r156, r157);
    r157 = r2 * r27;
    r157 = r157 * r74;
    r156 = r3 * r27;
    r156 = r156 * r68;
    r156 = fmaf(r123, r156, r1 * r157);
    r157 = r2 * r27;
    r157 = r157 * r74;
    r146 = r3 * r27;
    r146 = r146 * r68;
    r146 = fmaf(r135, r146, r133 * r157);
    r157 = r3 * r27;
    r157 = r157 * r68;
    r149 = r2 * r27;
    r149 = r149 * r74;
    r149 = fmaf(r117, r149, r144 * r157);
    r157 = r3 * r27;
    r157 = r157 * r68;
    r148 = r2 * r27;
    r148 = r148 * r74;
    r148 = fmaf(r108, r148, r137 * r157);
    WriteSum4<float, float>((float *)inout_shared, r156, r146, r149, r148);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r148 = r3 * r27;
    r148 = r148 * r68;
    r149 = r2 * r27;
    r149 = r149 * r74;
    r149 = fmaf(r114, r149, r138 * r148);
    r148 = r3 * r27;
    r148 = r148 * r68;
    r146 = r2 * r27;
    r146 = r146 * r74;
    r146 = fmaf(r116, r146, r153 * r148);
    WriteSum2<float, float>((float *)inout_shared, r149, r146);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r146 = r1 * r1;
    r149 = r2 * r2;
    r148 = r3 * r3;
    r156 = r123 * r123;
    r156 = fmaf(r148, r156, r149 * r146);
    r146 = r135 * r135;
    r157 = r133 * r133;
    r157 = fmaf(r149, r157, r148 * r146);
    r146 = r144 * r144;
    r152 = r117 * r117;
    r152 = fmaf(r149, r152, r148 * r146);
    r146 = r137 * r137;
    r155 = r108 * r108;
    r155 = fmaf(r149, r155, r148 * r146);
    WriteSum4<float, float>((float *)inout_shared, r156, r157, r152, r155);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r155 = r138 * r138;
    r152 = r114 * r114;
    r152 = fmaf(r149, r152, r148 * r155);
    r155 = r116 * r116;
    r157 = r153 * r153;
    r157 = fmaf(r148, r157, r149 * r155);
    WriteSum2<float, float>((float *)inout_shared, r152, r157);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r157 = r1 * r133;
    r152 = r123 * r135;
    r152 = fmaf(r148, r152, r149 * r157);
    r157 = r1 * r117;
    r155 = r123 * r144;
    r155 = fmaf(r148, r155, r149 * r157);
    r157 = r123 * r137;
    r156 = r1 * r108;
    r156 = fmaf(r149, r156, r148 * r157);
    r157 = r1 * r114;
    r146 = r123 * r138;
    r146 = fmaf(r148, r146, r149 * r157);
    WriteSum4<float, float>((float *)inout_shared, r152, r155, r156, r146);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r146 = r123 * r153;
    r156 = r1 * r116;
    r156 = fmaf(r149, r156, r148 * r146);
    r146 = r135 * r144;
    r155 = r133 * r117;
    r155 = fmaf(r149, r155, r148 * r146);
    r146 = r133 * r108;
    r152 = r135 * r137;
    r152 = fmaf(r148, r152, r149 * r146);
    r146 = r135 * r138;
    r157 = r133 * r114;
    r157 = fmaf(r149, r157, r148 * r146);
    WriteSum4<float, float>((float *)inout_shared, r156, r155, r152, r157);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r157 = r133 * r116;
    r152 = r135 * r153;
    r152 = fmaf(r148, r152, r149 * r157);
    r157 = r144 * r137;
    r155 = r117 * r108;
    r155 = fmaf(r149, r155, r148 * r157);
    r157 = r144 * r138;
    r156 = r117 * r114;
    r156 = fmaf(r149, r156, r148 * r157);
    r157 = r144 * r153;
    r146 = r117 * r116;
    r146 = fmaf(r149, r146, r148 * r157);
    WriteSum4<float, float>((float *)inout_shared, r152, r155, r156, r146);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r146 = r108 * r114;
    r156 = r137 * r138;
    r156 = fmaf(r148, r156, r149 * r146);
    r146 = r108 * r116;
    r155 = r137 * r153;
    r155 = fmaf(r148, r155, r149 * r146);
    r146 = r114 * r116;
    r152 = r138 * r153;
    r152 = fmaf(r148, r152, r149 * r146);
    WriteSum3<float, float>((float *)inout_shared, r156, r155, r152);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r152 = r10 * r77;
    r155 = r16 * r28;
    r134 = r134 + r97;
    r134 = r134 + r92;
    r92 = r16 * r33;
    r80 = r86 + r80;
    r80 = r80 + r125;
    r80 = r80 + r124;
    r92 = fmaf(r80, r92, r134 * r155);
    r155 = r16 * r31;
    r125 = r18 * r22;
    r125 = r125 * r81;
    r82 = r23 * r82;
    r156 = r125 + r82;
    r156 = r156 + r106;
    r106 = r16 * r25;
    r99 = r99 + r95;
    r99 = r99 + r127;
    r106 = fmaf(r99, r106, r156 * r155);
    r92 = r92 + r106;
    r92 = fmaf(r35, r59, r15 * r92);
    r155 = r21 * r22;
    r155 = r155 * r40;
    r38 = r38 + r155;
    r127 = r31 * r110;
    r127 = r127 * r99;
    r146 = r28 * r110;
    r146 = r146 * r80;
    r157 = r127 + r146;
    r150 = r31 * r40;
    r150 = fmaf(r99, r50, r134 * r150);
    r158 = r16 * r28;
    r159 = r16 * r25;
    r159 = fmaf(r80, r159, r156 * r158);
    r150 = r150 + r159;
    r92 = fmaf(r36, r38, r92);
    r92 = fmaf(r13, r157, r92);
    r92 = fmaf(r14, r150, r92);
    r152 = r152 * r92;
    r150 = r10 * r10;
    r157 = r16 * r25;
    r38 = r16 * r33;
    r38 = fmaf(r156, r38, r134 * r157);
    r157 = r16 * r28;
    r158 = r16 * r31;
    r158 = fmaf(r80, r158, r99 * r157);
    r38 = r38 + r158;
    r157 = r40 * r28;
    r80 = fmaf(r80, r50, r134 * r157);
    r80 = r80 + r106;
    r80 = fmaf(r13, r80, r14 * r38);
    r38 = r23 * r23;
    r106 = r27 * r41;
    r157 = r38 + r106;
    r160 = r24 * r24;
    r161 = r22 * r22;
    r161 = r161 * r27;
    r162 = r160 + r161;
    r163 = r157 + r162;
    r164 = r22 * r23;
    r164 = r164 * r40;
    r47 = r47 + r164;
    r165 = r25 * r110;
    r165 = r165 * r156;
    r146 = r146 + r165;
    r80 = fmaf(r35, r163, r80);
    r80 = fmaf(r36, r47, r80);
    r80 = fmaf(r15, r146, r80);
    r150 = r150 * r0;
    r150 = r150 * r80;
    r150 = fmaf(r56, r150, r12 * r152);
    r152 = r40 * r11;
    r152 = r152 * r80;
    r165 = r127 + r165;
    r127 = r25 * r40;
    r156 = fmaf(r156, r50, r134 * r127);
    r156 = r156 + r158;
    r156 = fmaf(r15, r156, r14 * r165);
    r161 = r38 + r161;
    r38 = r27 * r160;
    r165 = r41 + r38;
    r161 = r161 + r165;
    r158 = r16 * r31;
    r127 = r16 * r33;
    r127 = fmaf(r99, r127, r134 * r158);
    r127 = r127 + r159;
    r156 = fmaf(r36, r161, r156);
    r156 = fmaf(r35, r48, r156);
    r156 = fmaf(r13, r127, r156);
    r127 = r11 * r156;
    r127 = fmaf(r78, r127, r119 * r152);
    r150 = r150 + r127;
    r152 = r92 * r73;
    r152 = fmaf(r76, r152, r7 * r150);
    r150 = r6 * r80;
    r152 = fmaf(r126, r150, r152);
    r161 = r27 * r10;
    r161 = r161 * r43;
    r161 = r161 * r80;
    r161 = r161 * r12;
    r152 = fmaf(r73, r161, r152);
    r159 = r40 * r10;
    r159 = r159 * r10;
    r159 = r159 * r80;
    r159 = fmaf(r56, r159, r92 * r79);
    r127 = r127 + r159;
    r158 = r5 * r16;
    r158 = r158 * r55;
    r158 = fmaf(r127, r158, r4 * r127);
    r158 = fmaf(r127, r120, r158);
    r99 = r10 * r158;
    r99 = r99 * r75;
    r152 = fmaf(r73, r99, r152);
    r134 = r6 * r11;
    r134 = r134 * r92;
    r152 = fmaf(r78, r134, r152);
    r146 = r70 * r16;
    r146 = r146 * r55;
    r146 = fmaf(r127, r146, r9 * r127);
    r47 = r71 * r127;
    r146 = fmaf(r67, r47, r146);
    r47 = r10 * r146;
    r152 = fmaf(r69, r47, r152);
    r152 = fmaf(r156, r62, r152);
    r47 = r2 * r152;
    r134 = r11 * r0;
    r134 = r134 * r80;
    r99 = r11 * r77;
    r99 = r99 * r156;
    r99 = fmaf(r12, r99, r119 * r134);
    r99 = r99 + r159;
    r159 = r27 * r11;
    r159 = r159 * r43;
    r159 = r159 * r80;
    r159 = r159 * r12;
    r159 = fmaf(r73, r159, r6 * r99);
    r99 = r7 * r156;
    r159 = fmaf(r79, r99, r159);
    r134 = r156 * r73;
    r159 = fmaf(r76, r134, r159);
    r161 = r7 * r11;
    r161 = r161 * r92;
    r159 = fmaf(r78, r161, r159);
    r150 = r11 * r158;
    r150 = r150 * r75;
    r159 = fmaf(r73, r150, r159);
    r159 = fmaf(r80, r129, r159);
    r159 = fmaf(r146, r113, r159);
    r150 = r3 * r159;
    r161 = r10 * r77;
    r134 = r16 * r28;
    r30 = r101 + r30;
    r30 = r30 + r100;
    r100 = r16 * r33;
    r99 = r17 * r21;
    r99 = r99 * r81;
    r81 = r105 + r99;
    r81 = r81 + r103;
    r81 = r81 + r82;
    r100 = fmaf(r81, r100, r30 * r134);
    r134 = r16 * r31;
    r131 = r86 + r131;
    r131 = r131 + r83;
    r131 = r131 + r124;
    r124 = r16 * r25;
    r90 = r90 + r88;
    r90 = r90 + r20;
    r90 = r90 + r97;
    r124 = fmaf(r90, r124, r131 * r134);
    r100 = r100 + r124;
    r134 = r21 * r23;
    r134 = r134 * r40;
    r60 = r60 + r134;
    r60 = fmaf(r34, r60, r15 * r100);
    r100 = r23 * r23;
    r100 = r100 * r27;
    r41 = r41 + r100;
    r41 = r41 + r162;
    r162 = r31 * r110;
    r162 = r162 * r90;
    r97 = r28 * r110;
    r97 = r97 * r81;
    r20 = r162 + r97;
    r83 = r31 * r40;
    r83 = fmaf(r90, r50, r30 * r83);
    r86 = r16 * r25;
    r82 = r16 * r28;
    r82 = fmaf(r131, r82, r81 * r86);
    r83 = r83 + r82;
    r60 = fmaf(r36, r41, r60);
    r60 = fmaf(r13, r20, r60);
    r60 = fmaf(r14, r83, r60);
    r161 = r161 * r60;
    r83 = r10 * r10;
    r20 = r16 * r25;
    r41 = r16 * r33;
    r41 = fmaf(r131, r41, r30 * r20);
    r20 = r16 * r31;
    r86 = r16 * r28;
    r86 = fmaf(r90, r86, r81 * r20);
    r41 = r41 + r86;
    r20 = r40 * r28;
    r81 = fmaf(r81, r50, r30 * r20);
    r81 = r81 + r124;
    r81 = fmaf(r13, r81, r14 * r41);
    r41 = r22 * r22;
    r100 = r41 + r100;
    r165 = r165 + r100;
    r124 = r25 * r110;
    r124 = r124 * r131;
    r97 = r124 + r97;
    r81 = fmaf(r36, r61, r81);
    r81 = fmaf(r34, r165, r81);
    r81 = fmaf(r15, r97, r81);
    r83 = r83 * r0;
    r83 = r83 * r81;
    r83 = fmaf(r56, r83, r12 * r161);
    r161 = r40 * r11;
    r161 = r161 * r81;
    r97 = r25 * r40;
    r131 = fmaf(r131, r50, r30 * r97);
    r131 = r131 + r86;
    r36 = fmaf(r36, r39, r15 * r131);
    r164 = r42 + r164;
    r42 = r16 * r31;
    r131 = r16 * r33;
    r131 = fmaf(r90, r131, r30 * r42);
    r131 = r131 + r82;
    r162 = r124 + r162;
    r36 = fmaf(r34, r164, r36);
    r36 = fmaf(r13, r131, r36);
    r36 = fmaf(r14, r162, r36);
    r162 = r11 * r36;
    r162 = fmaf(r78, r162, r119 * r161);
    r83 = r83 + r162;
    r83 = fmaf(r36, r62, r7 * r83);
    r161 = r40 * r10;
    r161 = r161 * r10;
    r161 = r161 * r81;
    r161 = fmaf(r56, r161, r60 * r79);
    r162 = r162 + r161;
    r131 = r5 * r16;
    r131 = r131 * r55;
    r131 = fmaf(r162, r131, r4 * r162);
    r131 = fmaf(r162, r120, r131);
    r164 = r10 * r131;
    r164 = r164 * r75;
    r83 = fmaf(r73, r164, r83);
    r124 = r60 * r73;
    r83 = fmaf(r76, r124, r83);
    r82 = r6 * r11;
    r82 = r82 * r60;
    r83 = fmaf(r78, r82, r83);
    r42 = r6 * r81;
    r83 = fmaf(r126, r42, r83);
    r90 = r27 * r10;
    r90 = r90 * r43;
    r90 = r90 * r81;
    r90 = r90 * r12;
    r83 = fmaf(r73, r90, r83);
    r30 = r70 * r16;
    r30 = r30 * r55;
    r30 = fmaf(r162, r30, r9 * r162);
    r86 = r71 * r162;
    r30 = fmaf(r67, r86, r30);
    r86 = r10 * r30;
    r83 = fmaf(r69, r86, r83);
    r86 = r2 * r83;
    r90 = r11 * r0;
    r90 = r90 * r81;
    r42 = r11 * r77;
    r42 = r42 * r36;
    r42 = fmaf(r12, r42, r119 * r90);
    r42 = r42 + r161;
    r161 = r7 * r36;
    r161 = fmaf(r79, r161, r6 * r42);
    r42 = r36 * r73;
    r161 = fmaf(r76, r42, r161);
    r90 = r7 * r11;
    r90 = r90 * r60;
    r161 = fmaf(r78, r90, r161);
    r82 = r27 * r11;
    r82 = r82 * r43;
    r82 = r82 * r81;
    r82 = r82 * r12;
    r161 = fmaf(r73, r82, r161);
    r124 = r11 * r131;
    r124 = r124 * r75;
    r161 = fmaf(r73, r124, r161);
    r161 = fmaf(r81, r129, r161);
    r161 = fmaf(r30, r113, r161);
    r124 = r3 * r161;
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r47, r150, r86, r124);
    r124 = r10 * r10;
    r86 = r25 * r110;
    r98 = r101 + r98;
    r98 = r98 + r95;
    r98 = r98 + r29;
    r86 = r86 * r98;
    r29 = r28 * r110;
    r88 = r91 + r88;
    r88 = r88 + r136;
    r29 = r29 * r88;
    r136 = r86 + r29;
    r91 = r16 * r25;
    r132 = r85 + r132;
    r85 = r16 * r33;
    r85 = fmaf(r98, r85, r132 * r91);
    r91 = r16 * r28;
    r102 = r105 + r102;
    r102 = r102 + r125;
    r102 = r102 + r99;
    r99 = r16 * r31;
    r99 = fmaf(r88, r99, r102 * r91);
    r85 = r85 + r99;
    r85 = fmaf(r14, r85, r15 * r136);
    r134 = r57 + r134;
    r57 = r40 * r28;
    r57 = fmaf(r88, r50, r132 * r57);
    r136 = r16 * r25;
    r91 = r16 * r31;
    r91 = fmaf(r98, r91, r102 * r136);
    r57 = r57 + r91;
    r85 = fmaf(r35, r134, r85);
    r85 = fmaf(r34, r46, r85);
    r85 = fmaf(r13, r57, r85);
    r124 = r124 * r0;
    r124 = r124 * r85;
    r57 = r10 * r77;
    r134 = r31 * r40;
    r134 = fmaf(r102, r50, r132 * r134);
    r136 = r16 * r28;
    r125 = r16 * r25;
    r125 = fmaf(r88, r125, r98 * r136);
    r134 = r134 + r125;
    r110 = r31 * r110;
    r110 = r110 * r102;
    r29 = r29 + r110;
    r29 = fmaf(r13, r29, r14 * r134);
    r38 = r41 + r38;
    r38 = r38 + r157;
    r157 = r16 * r28;
    r41 = r16 * r33;
    r41 = fmaf(r88, r41, r132 * r157);
    r41 = r41 + r91;
    r29 = fmaf(r34, r37, r29);
    r29 = fmaf(r35, r38, r29);
    r29 = fmaf(r15, r41, r29);
    r57 = r57 * r29;
    r57 = fmaf(r12, r57, r56 * r124);
    r124 = r40 * r11;
    r124 = r124 * r85;
    r110 = r86 + r110;
    r86 = r16 * r31;
    r41 = r16 * r33;
    r41 = fmaf(r102, r41, r132 * r86);
    r41 = r41 + r125;
    r41 = fmaf(r13, r41, r14 * r110);
    r13 = r25 * r40;
    r50 = fmaf(r98, r50, r132 * r13);
    r50 = r50 + r99;
    r155 = r66 + r155;
    r106 = r160 + r106;
    r106 = r106 + r100;
    r41 = fmaf(r15, r50, r41);
    r41 = fmaf(r35, r155, r41);
    r41 = fmaf(r34, r106, r41);
    r106 = r11 * r41;
    r106 = fmaf(r78, r106, r119 * r124);
    r57 = r57 + r106;
    r124 = r27 * r10;
    r124 = r124 * r43;
    r124 = r124 * r85;
    r124 = r124 * r12;
    r124 = fmaf(r73, r124, r7 * r57);
    r57 = r29 * r73;
    r124 = fmaf(r76, r57, r124);
    r34 = r6 * r11;
    r34 = r34 * r29;
    r124 = fmaf(r78, r34, r124);
    r155 = r6 * r85;
    r124 = fmaf(r126, r155, r124);
    r35 = r70 * r16;
    r50 = r40 * r10;
    r50 = r50 * r10;
    r50 = r50 * r85;
    r50 = fmaf(r29, r79, r56 * r50);
    r106 = r106 + r50;
    r35 = r35 * r55;
    r35 = fmaf(r9, r106, r106 * r35);
    r15 = r71 * r106;
    r35 = fmaf(r67, r15, r35);
    r15 = r10 * r35;
    r124 = fmaf(r69, r15, r124);
    r100 = r5 * r16;
    r100 = r100 * r55;
    r100 = fmaf(r4, r106, r106 * r100);
    r100 = fmaf(r106, r120, r100);
    r160 = r10 * r100;
    r160 = r160 * r75;
    r124 = fmaf(r73, r160, r124);
    r124 = fmaf(r41, r62, r124);
    r160 = r2 * r124;
    r15 = r11 * r0;
    r15 = r15 * r85;
    r155 = r11 * r77;
    r155 = r155 * r41;
    r155 = fmaf(r12, r155, r119 * r15);
    r155 = r155 + r50;
    r50 = r41 * r73;
    r50 = fmaf(r76, r50, r6 * r155);
    r155 = r11 * r100;
    r155 = r155 * r75;
    r50 = fmaf(r73, r155, r50);
    r15 = r7 * r11;
    r15 = r15 * r29;
    r50 = fmaf(r78, r15, r50);
    r34 = r27 * r11;
    r34 = r34 * r43;
    r34 = r34 * r85;
    r34 = r34 * r12;
    r50 = fmaf(r73, r34, r50);
    r57 = r7 * r41;
    r50 = fmaf(r79, r57, r50);
    r50 = fmaf(r35, r113, r50);
    r50 = fmaf(r85, r129, r50);
    r57 = r3 * r50;
    r34 = r6 * r11;
    r15 = r71 * r10;
    r155 = r77 * r12;
    r155 = r155 * r72;
    r15 = fmaf(r155, r15, r9 * r79);
    r72 = r70 * r55;
    r66 = 4.00000000000000000e+00;
    r72 = r72 * r66;
    r72 = r72 * r12;
    r15 = fmaf(r10, r72, r15);
    r99 = r10 * r15;
    r99 = fmaf(r69, r99, r78 * r34);
    r34 = r7 * r10;
    r34 = r34 * r77;
    r99 = fmaf(r12, r34, r99);
    r98 = r5 * r10;
    r98 = r98 * r55;
    r98 = r98 * r66;
    r98 = fmaf(r12, r98, r4 * r79);
    r13 = r8 * r155;
    r98 = fmaf(r10, r13, r98);
    r132 = r10 * r98;
    r132 = r132 * r75;
    r99 = fmaf(r73, r132, r99);
    r110 = r73 * r76;
    r99 = r99 + r110;
    r132 = r2 * r99;
    r34 = r11 * r98;
    r34 = r34 * r75;
    r34 = fmaf(r73, r34, r15 * r113);
    r14 = r7 * r11;
    r14 = fmaf(r78, r14, r62);
    r34 = r34 + r14;
    r125 = r3 * r34;
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r160, r57, r132, r125);
    r125 = r9 * r11;
    r132 = r71 * r11;
    r132 = fmaf(r155, r132, r78 * r125);
    r132 = fmaf(r11, r72, r132);
    r72 = r10 * r132;
    r125 = r4 * r11;
    r13 = fmaf(r11, r13, r78 * r125);
    r125 = r5 * r11;
    r125 = r125 * r55;
    r125 = r125 * r66;
    r13 = fmaf(r12, r125, r13);
    r125 = r10 * r13;
    r125 = r125 * r75;
    r125 = fmaf(r73, r125, r69 * r72);
    r125 = r125 + r14;
    r14 = r2 * r125;
    r72 = r11 * r13;
    r72 = r72 * r75;
    r72 = fmaf(r73, r72, r110);
    r110 = r6 * r11;
    r110 = r110 * r77;
    r72 = fmaf(r12, r110, r72);
    r72 = fmaf(r132, r113, r72);
    r72 = fmaf(r7, r79, r72);
    r110 = r3 * r72;
    r66 = r40 * r11;
    r66 = r66 * r119;
    r155 = r10 * r10;
    r155 = r155 * r0;
    r155 = fmaf(r56, r155, r66);
    r57 = r27 * r10;
    r57 = r57 * r43;
    r57 = r57 * r12;
    r57 = fmaf(r73, r57, r7 * r155);
    r155 = r70 * r16;
    r160 = r40 * r10;
    r160 = r160 * r10;
    r160 = r160 * r56;
    r66 = r160 + r66;
    r155 = r155 * r55;
    r155 = fmaf(r9, r66, r66 * r155);
    r86 = r71 * r66;
    r155 = fmaf(r67, r86, r155);
    r86 = r10 * r155;
    r57 = fmaf(r69, r86, r57);
    r102 = r5 * r16;
    r102 = r102 * r55;
    r102 = fmaf(r4, r66, r66 * r102);
    r102 = fmaf(r66, r120, r102);
    r38 = r10 * r102;
    r38 = r38 * r75;
    r57 = fmaf(r73, r38, r57);
    r57 = fmaf(r6, r126, r57);
    r38 = r2 * r57;
    r86 = r11 * r0;
    r86 = fmaf(r119, r86, r160);
    r86 = fmaf(r6, r86, r129);
    r160 = r11 * r102;
    r160 = r160 * r75;
    r86 = fmaf(r73, r160, r86);
    r91 = r27 * r11;
    r91 = r91 * r43;
    r91 = r91 * r12;
    r86 = fmaf(r73, r91, r86);
    r86 = fmaf(r155, r113, r86);
    r91 = r3 * r86;
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r14, r110, r38, r91);
    r91 = r2 * r27;
    r91 = r91 * r74;
    r38 = r3 * r27;
    r38 = r38 * r68;
    r38 = fmaf(r159, r38, r152 * r91);
    r91 = r2 * r27;
    r91 = r91 * r74;
    r110 = r3 * r27;
    r110 = r110 * r68;
    r110 = fmaf(r161, r110, r83 * r91);
    r91 = r3 * r27;
    r91 = r91 * r68;
    r14 = r2 * r27;
    r14 = r14 * r74;
    r14 = fmaf(r124, r14, r50 * r91);
    r91 = r2 * r27;
    r91 = r91 * r74;
    r160 = r3 * r27;
    r160 = r160 * r68;
    r160 = fmaf(r34, r160, r99 * r91);
    WriteSum4<float, float>((float *)inout_shared, r38, r110, r14, r160);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r160 = r3 * r27;
    r160 = r160 * r68;
    r14 = r2 * r27;
    r14 = r14 * r74;
    r14 = fmaf(r125, r14, r72 * r160);
    r160 = r3 * r27;
    r160 = r160 * r68;
    r110 = r2 * r27;
    r110 = r110 * r74;
    r110 = fmaf(r57, r110, r86 * r160);
    WriteSum2<float, float>((float *)inout_shared, r14, r110);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r110 = r159 * r148;
    r14 = r152 * r149;
    r152 = fmaf(r152, r14, r159 * r110);
    r159 = r161 * r161;
    r160 = r83 * r83;
    r160 = fmaf(r149, r160, r148 * r159);
    r159 = r124 * r124;
    r38 = r50 * r50;
    r38 = fmaf(r148, r38, r149 * r159);
    r159 = r34 * r34;
    r91 = r99 * r99;
    r91 = fmaf(r149, r91, r148 * r159);
    WriteSum4<float, float>((float *)inout_shared, r152, r160, r38, r91);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r91 = r72 * r72;
    r38 = r125 * r125;
    r38 = fmaf(r149, r38, r148 * r91);
    r91 = r86 * r86;
    r160 = r57 * r57;
    r160 = fmaf(r149, r160, r148 * r91);
    WriteSum2<float, float>((float *)inout_shared, r38, r160);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r160 = fmaf(r161, r110, r83 * r14);
    r38 = fmaf(r124, r14, r50 * r110);
    r91 = fmaf(r99, r14, r34 * r110);
    r152 = fmaf(r72, r110, r125 * r14);
    WriteSum4<float, float>((float *)inout_shared, r160, r38, r91, r152);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r14 = fmaf(r57, r14, r86 * r110);
    r110 = r83 * r124;
    r152 = r161 * r50;
    r152 = fmaf(r148, r152, r149 * r110);
    r110 = r161 * r34;
    r91 = r83 * r99;
    r91 = fmaf(r149, r91, r148 * r110);
    r110 = r161 * r72;
    r38 = r83 * r125;
    r38 = fmaf(r149, r38, r148 * r110);
    WriteSum4<float, float>((float *)inout_shared, r14, r152, r91, r38);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r38 = r83 * r57;
    r91 = r161 * r86;
    r91 = fmaf(r148, r91, r149 * r38);
    r38 = r50 * r34;
    r152 = r124 * r99;
    r152 = fmaf(r149, r152, r148 * r38);
    r38 = r124 * r125;
    r14 = r50 * r72;
    r14 = fmaf(r148, r14, r149 * r38);
    r38 = r50 * r86;
    r110 = r124 * r57;
    r110 = fmaf(r149, r110, r148 * r38);
    WriteSum4<float, float>((float *)inout_shared, r91, r152, r14, r110);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r110 = r34 * r72;
    r14 = r99 * r125;
    r14 = fmaf(r149, r14, r148 * r110);
    r110 = r34 * r86;
    r152 = r99 * r57;
    r152 = fmaf(r149, r152, r148 * r110);
    r110 = r72 * r86;
    r91 = r125 * r57;
    r91 = fmaf(r149, r91, r148 * r110);
    WriteSum3<float, float>((float *)inout_shared, r14, r152, r91);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r91 = r49 * r10;
    r91 = r91 * r77;
    r152 = r58 * r10;
    r152 = r152 * r10;
    r152 = r152 * r0;
    r152 = fmaf(r56, r152, r12 * r91);
    r91 = r32 * r11;
    r14 = r40 * r58;
    r14 = r14 * r11;
    r14 = fmaf(r119, r14, r78 * r91);
    r152 = r152 + r14;
    r91 = r27 * r58;
    r91 = r91 * r10;
    r91 = r91 * r43;
    r91 = r91 * r12;
    r91 = fmaf(r73, r91, r7 * r152);
    r152 = r6 * r58;
    r91 = fmaf(r126, r152, r91);
    r110 = r40 * r58;
    r110 = r110 * r10;
    r110 = r110 * r10;
    r110 = fmaf(r56, r110, r49 * r79);
    r14 = r14 + r110;
    r38 = r70 * r16;
    r38 = r38 * r55;
    r38 = fmaf(r14, r38, r9 * r14);
    r160 = r71 * r14;
    r38 = fmaf(r67, r160, r38);
    r160 = r10 * r38;
    r91 = fmaf(r69, r160, r91);
    r159 = r6 * r49;
    r159 = r159 * r11;
    r91 = fmaf(r78, r159, r91);
    r157 = r5 * r16;
    r157 = r157 * r55;
    r157 = fmaf(r14, r157, r4 * r14);
    r157 = fmaf(r14, r120, r157);
    r88 = r10 * r157;
    r88 = r88 * r75;
    r91 = fmaf(r73, r88, r91);
    r134 = r49 * r73;
    r91 = fmaf(r76, r134, r91);
    r91 = fmaf(r32, r62, r91);
    r134 = r2 * r91;
    r88 = r32 * r11;
    r88 = r88 * r77;
    r159 = r58 * r11;
    r159 = r159 * r0;
    r159 = fmaf(r119, r159, r12 * r88);
    r159 = r159 + r110;
    r159 = fmaf(r58, r129, r6 * r159);
    r110 = r7 * r32;
    r159 = fmaf(r79, r110, r159);
    r88 = r7 * r49;
    r88 = r88 * r11;
    r159 = fmaf(r78, r88, r159);
    r160 = r11 * r157;
    r160 = r160 * r75;
    r159 = fmaf(r73, r160, r159);
    r152 = r32 * r73;
    r159 = fmaf(r76, r152, r159);
    r136 = r27 * r58;
    r136 = r136 * r11;
    r136 = r136 * r43;
    r136 = r136 * r12;
    r159 = fmaf(r73, r136, r159);
    r159 = fmaf(r38, r113, r159);
    r136 = r3 * r159;
    r152 = r26 * r10;
    r152 = r152 * r77;
    r160 = r64 * r10;
    r160 = r160 * r10;
    r160 = r160 * r0;
    r160 = fmaf(r56, r160, r12 * r152);
    r152 = r40 * r64;
    r152 = r152 * r11;
    r88 = r53 * r11;
    r88 = fmaf(r78, r88, r119 * r152);
    r160 = r160 + r88;
    r152 = r6 * r64;
    r152 = fmaf(r126, r152, r7 * r160);
    r160 = r40 * r64;
    r160 = r160 * r10;
    r160 = r160 * r10;
    r160 = fmaf(r56, r160, r26 * r79);
    r88 = r88 + r160;
    r110 = r5 * r16;
    r110 = r110 * r55;
    r110 = fmaf(r88, r110, r4 * r88);
    r110 = fmaf(r88, r120, r110);
    r105 = r10 * r110;
    r105 = r105 * r75;
    r152 = fmaf(r73, r105, r152);
    r95 = r27 * r64;
    r95 = r95 * r10;
    r95 = r95 * r43;
    r95 = r95 * r12;
    r152 = fmaf(r73, r95, r152);
    r101 = r70 * r16;
    r101 = r101 * r55;
    r101 = fmaf(r88, r101, r9 * r88);
    r150 = r71 * r88;
    r101 = fmaf(r67, r150, r101);
    r150 = r10 * r101;
    r152 = fmaf(r69, r150, r152);
    r47 = r26 * r73;
    r152 = fmaf(r76, r47, r152);
    r82 = r6 * r26;
    r82 = r82 * r11;
    r152 = fmaf(r78, r82, r152);
    r152 = fmaf(r53, r62, r152);
    r82 = r2 * r152;
    r47 = r64 * r11;
    r47 = r47 * r0;
    r150 = r53 * r11;
    r150 = r150 * r77;
    r150 = fmaf(r12, r150, r119 * r47);
    r150 = r150 + r160;
    r150 = fmaf(r64, r129, r6 * r150);
    r160 = r7 * r26;
    r160 = r160 * r11;
    r150 = fmaf(r78, r160, r150);
    r47 = r53 * r73;
    r150 = fmaf(r76, r47, r150);
    r95 = r27 * r64;
    r95 = r95 * r11;
    r95 = r95 * r43;
    r95 = r95 * r12;
    r150 = fmaf(r73, r95, r150);
    r105 = r7 * r53;
    r150 = fmaf(r79, r105, r150);
    r90 = r11 * r110;
    r90 = r90 * r75;
    r150 = fmaf(r73, r90, r150);
    r150 = fmaf(r101, r113, r150);
    r90 = r3 * r150;
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r134,
        r136, r82, r90);
    r90 = r65 * r10;
    r90 = r90 * r10;
    r90 = r90 * r0;
    r82 = r52 * r10;
    r82 = r82 * r77;
    r82 = fmaf(r12, r82, r56 * r90);
    r90 = r51 * r11;
    r136 = r40 * r65;
    r136 = r136 * r11;
    r136 = fmaf(r119, r136, r78 * r90);
    r82 = r82 + r136;
    r90 = r70 * r16;
    r134 = r40 * r65;
    r134 = r134 * r10;
    r134 = r134 * r10;
    r134 = fmaf(r52, r79, r56 * r134);
    r136 = r136 + r134;
    r90 = r90 * r55;
    r90 = fmaf(r9, r136, r136 * r90);
    r56 = r71 * r136;
    r90 = fmaf(r67, r56, r90);
    r56 = r10 * r90;
    r56 = fmaf(r69, r56, r7 * r82);
    r82 = r6 * r65;
    r56 = fmaf(r126, r82, r56);
    r126 = r27 * r65;
    r126 = r126 * r10;
    r126 = r126 * r43;
    r126 = r126 * r12;
    r56 = fmaf(r73, r126, r56);
    r69 = r52 * r73;
    r56 = fmaf(r76, r69, r56);
    r67 = r5 * r16;
    r67 = r67 * r55;
    r67 = fmaf(r4, r136, r136 * r67);
    r67 = fmaf(r136, r120, r67);
    r120 = r10 * r67;
    r120 = r120 * r75;
    r56 = fmaf(r73, r120, r56);
    r105 = r6 * r52;
    r105 = r105 * r11;
    r56 = fmaf(r78, r105, r56);
    r56 = fmaf(r51, r62, r56);
    r105 = r2 * r56;
    r120 = r51 * r11;
    r120 = r120 * r77;
    r69 = r65 * r11;
    r69 = r69 * r0;
    r69 = fmaf(r119, r69, r12 * r120);
    r69 = r69 + r134;
    r134 = r27 * r65;
    r134 = r134 * r11;
    r134 = r134 * r43;
    r134 = r134 * r12;
    r134 = fmaf(r73, r134, r6 * r69);
    r69 = r7 * r51;
    r134 = fmaf(r79, r69, r134);
    r79 = r51 * r73;
    r134 = fmaf(r76, r79, r134);
    r76 = r11 * r67;
    r76 = r76 * r75;
    r134 = fmaf(r73, r76, r134);
    r75 = r7 * r52;
    r75 = r75 * r11;
    r134 = fmaf(r78, r75, r134);
    r134 = fmaf(r90, r113, r134);
    r134 = fmaf(r65, r129, r134);
    r75 = r3 * r134;
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r105, r75);
    r75 = r3 * r27;
    r75 = r75 * r68;
    r105 = r2 * r27;
    r105 = r105 * r74;
    r105 = fmaf(r91, r105, r159 * r75);
    r75 = r2 * r27;
    r75 = r75 * r74;
    r76 = r3 * r27;
    r76 = r76 * r68;
    r76 = fmaf(r150, r76, r152 * r75);
    r75 = r2 * r27;
    r75 = r75 * r74;
    r74 = r3 * r27;
    r74 = r74 * r68;
    r74 = fmaf(r134, r74, r56 * r75);
    WriteSum3<float, float>((float *)inout_shared, r105, r76, r74);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r74 = r159 * r159;
    r76 = r91 * r91;
    r76 = fmaf(r149, r76, r148 * r74);
    r74 = r152 * r152;
    r105 = r150 * r150;
    r105 = fmaf(r148, r105, r149 * r74);
    r74 = r134 * r134;
    r75 = r56 * r56;
    r75 = fmaf(r149, r75, r148 * r74);
    WriteSum3<float, float>((float *)inout_shared, r76, r105, r75);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r75 = r91 * r152;
    r105 = r159 * r150;
    r105 = fmaf(r148, r105, r149 * r75);
    r75 = r91 * r56;
    r76 = r159 * r134;
    r76 = fmaf(r148, r76, r149 * r75);
    r75 = r150 * r134;
    r74 = r152 * r56;
    r74 = fmaf(r149, r74, r148 * r75);
    WriteSum3<float, float>((float *)inout_shared, r105, r76, r74);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointResJacFirst(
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
  FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel<<<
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