#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_split_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeRigSplitFixedPrincipalPointResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc,
        SharedIndex *focal_and_extra_indices, float *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *principal_point,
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
      r105, r106, r107, r108, r109, r110, r111, r112, r113, r114, r115, r116,
      r117, r118, r119, r120, r121, r122, r123, r124, r125, r126, r127, r128,
      r129, r130, r131, r132, r133, r134, r135, r136, r137, r138, r139, r140,
      r141, r142, r143, r144, r145, r146, r147, r148, r149, r150, r151, r152,
      r153, r154, r155, r156, r157, r158, r159, r160, r161, r162, r163, r164,
      r165, r166, r167;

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
    r51 = r5 * r5;
    r52 = r0 + r51;
    r53 = r23 * r30;
    r53 = fmaf(r33, r53, r31);
    r6 = fmaf(r8, r53, r6);
    r31 = r19 * r20;
    r31 = r31 * r30;
    r45 = r45 + r31;
    r47 = r11 + r47;
    r54 = r17 * r17;
    r54 = r54 * r12;
    r47 = r47 + r54;
    r55 = r18 * r19;
    r55 = r55 * r30;
    r56 = r17 * r20;
    r56 = r56 * r12;
    r57 = r55 + r56;
    r58 = r23 * r30;
    r58 = r58 * r28;
    r59 = fmaf(r32, r34, r58);
    r26 = r11 + r26;
    r60 = r12 * r32;
    r60 = r60 * r32;
    r26 = r26 + r60;
    r6 = fmaf(r38, r45, r6);
    r6 = fmaf(r39, r47, r6);
    r6 = fmaf(r40, r57, r6);
    r6 = fmaf(r10, r59, r6);
    r6 = fmaf(r9, r26, r6);
    r61 = r6 * r6;
    r36 = fmaf(r28, r34, r36);
    r7 = fmaf(r8, r36, r7);
    r62 = r18 * r20;
    r62 = r62 * r12;
    r41 = r41 + r62;
    r48 = r54 + r48;
    r54 = r17 * r20;
    r54 = r54 * r30;
    r55 = r55 + r54;
    r63 = r30 * r32;
    r63 = fmaf(r33, r63, r58);
    r29 = r11 + r29;
    r29 = r29 + r60;
    r7 = fmaf(r38, r41, r7);
    r7 = fmaf(r40, r48, r7);
    r7 = fmaf(r39, r55, r7);
    r7 = fmaf(r9, r63, r7);
    r7 = fmaf(r10, r29, r7);
    r52 = r52 + r61;
    r52 = fmaf(r7, r7, r52);
    r60 = 1.0 / r52;
    r50 = fmaf(r60, r50, r0);
    r58 = r6 * r6;
    r50 = fmaf(r60, r58, r50);
    r58 = sqrtf(r50);
    r64 = rsqrtf(r52);
    r65 = r7 * r64;
    r0 = copysignf(r0, r65);
    r65 = r0 + r65;
    r0 = atan2f(r58, r65);
    r66 = r0 * r64;
    r67 = r0 * r0;
  };
  LoadShared<4, float, float>(focal_and_extra, 0 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r68,
                       r69, r70, r71);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r72 = r0 * r0;
    r73 = r0 * r0;
  };
  LoadShared<2, float, float>(focal_and_extra, 4 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r74,
                       r75);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r76 = r75 * r0;
    r76 = fmaf(r0, r76, r74);
    r73 = fmaf(r76, r73, r71);
    r72 = fmaf(r73, r72, r70);
    r67 = fmaf(r72, r67, r11);
    r11 = rsqrtf(r50);
    r70 = r67 * r11;
    r71 = r68 * r5;
    r74 = r70 * r71;
    r2 = fmaf(r66, r74, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r66 * r70;
    r77 = r69 * r6;
    r3 = fmaf(r77, r1, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r1 = fmaf(r2, r2, r3 * r3);
  };
  {
    auto group = cg::tiled_partition<32>(cg::this_thread_block());
    __syncthreads();
    float tot = cg::reduce(
        group, global_thread_idx < problem_size ? r1 : static_cast<float>(0),
        cg::plus<float>());
    if (group.thread_rank() == 0) {
      ((float *)inout_shared)[group.meta_group_rank()] = tot;
    }
    __syncthreads();
    if (group.meta_group_rank() == 0) {
      tot = cg::reduce(group, ((float *)inout_shared)[group.thread_rank()],
                       cg::plus<float>());
      if (group.thread_rank() == 0) {
        atomicAdd(&out_rTr[0], tot);
      }
    }
  }
  if (global_thread_idx < problem_size) {
    r1 = r30 * r33;
    r78 = 5.00000000000000000e-01;
    r79 = r78 * r22;
    r80 = r78 * r24;
    r81 = r79 + r80;
    r82 = -5.00000000000000000e-01;
    r83 = r82 * r25;
    r84 = fmaf(r78, r21, r83);
    r81 = r81 + r84;
    r85 = r15 * r18;
    r85 = r85 * r82;
    r86 = r14 * r19;
    r86 = fmaf(r78, r86, r85);
    r87 = r13 * r20;
    r87 = r87 * r82;
    r88 = r16 * r17;
    r88 = r88 * r82;
    r89 = r87 + r88;
    r86 = r86 + r89;
    r90 = r28 * r86;
    r1 = fmaf(r30, r90, r81 * r1);
    r91 = r30 * r32;
    r92 = r15 * r17;
    r93 = r13 * r19;
    r93 = r93 * r82;
    r92 = fmaf(r78, r92, r93);
    r94 = r14 * r20;
    r94 = r94 * r82;
    r95 = r16 * r18;
    r95 = r95 * r82;
    r96 = r94 + r95;
    r92 = r92 + r96;
    r97 = r23 * r30;
    r98 = r14 * r18;
    r98 = r98 * r82;
    r99 = r15 * r19;
    r99 = r99 * r82;
    r100 = r98 + r99;
    r101 = r16 * r20;
    r101 = r101 * r78;
    r102 = r13 * r17;
    r102 = fmaf(r82, r102, r101);
    r100 = r100 + r102;
    r97 = r97 * r100;
    r91 = fmaf(r92, r91, r97);
    r1 = r1 + r91;
    r103 = r30 * r28;
    r103 = r103 * r100;
    r104 = r30 * r32;
    r104 = r104 * r81;
    r105 = r103 + r104;
    r106 = r12 * r23;
    r105 = fmaf(r86, r106, r105);
    r105 = fmaf(r92, r34, r105);
    r105 = fmaf(r9, r105, r10 * r1);
    r1 = r28 * r81;
    r106 = -4.00000000000000000e+00;
    r1 = r1 * r106;
    r107 = r23 * r106;
    r108 = r92 * r107;
    r109 = r1 + r108;
    r105 = fmaf(r8, r109, r105);
    r109 = r68 * r105;
    r109 = r109 * r66;
    r110 = r65 * r65;
    r111 = r110 + r50;
    r111 = 1.0 / r111;
    r111 = r111 * r110;
    r112 = r64 * r111;
    r112 = r112 * r74;
    r113 = r78 * r11;
    r65 = 1.0 / r65;
    r113 = r113 * r65;
    r65 = r30 * r5;
    r114 = r30 * r6;
    r115 = r12 * r32;
    r116 = r100 * r34;
    r115 = fmaf(r86, r115, r116);
    r117 = r30 * r28;
    r117 = r117 * r92;
    r118 = r23 * r30;
    r118 = fmaf(r81, r118, r117);
    r115 = r115 + r118;
    r119 = r32 * r100;
    r119 = r119 * r106;
    r108 = r119 + r108;
    r108 = fmaf(r9, r108, r10 * r115);
    r115 = r30 * r33;
    r115 = fmaf(r92, r115, r104);
    r104 = r23 * r30;
    r104 = fmaf(r86, r104, r103);
    r115 = r115 + r104;
    r108 = fmaf(r8, r115, r108);
    r114 = fmaf(r108, r114, r105 * r65);
    r65 = r30 * r7;
    r115 = r30 * r32;
    r115 = r115 * r86;
    r103 = r30 * r33;
    r103 = r103 * r100;
    r120 = r115 + r103;
    r118 = r118 + r120;
    r81 = fmaf(r81, r34, r12 * r90);
    r81 = r81 + r91;
    r81 = fmaf(r8, r81, r9 * r118);
    r119 = r1 + r119;
    r81 = fmaf(r10, r119, r81);
    r114 = fmaf(r81, r65, r114);
    r65 = r52 * r52;
    r119 = 1.0 / r65;
    r1 = r4 * r119;
    r118 = r1 * r51;
    r121 = r30 * r6;
    r121 = r121 * r108;
    r121 = fmaf(r60, r121, r114 * r118);
    r122 = r114 * r1;
    r121 = fmaf(r61, r122, r121);
    r123 = r30 * r5;
    r123 = r123 * r105;
    r121 = fmaf(r60, r123, r121);
    r110 = 1.0 / r110;
    r110 = r58 * r110;
    r58 = r4 * r110;
    r65 = r52 * r65;
    r65 = rsqrtf(r65);
    r52 = r82 * r65;
    r123 = r7 * r52;
    r81 = fmaf(r81, r64, r114 * r123);
    r81 = fmaf(r81, r58, r121 * r113);
    r109 = fmaf(r81, r112, r70 * r109);
    r122 = r82 * r67;
    r124 = r50 * r50;
    r124 = r50 * r124;
    r124 = rsqrtf(r124);
    r122 = r122 * r124;
    r122 = r122 * r66;
    r124 = r71 * r122;
    r125 = r0 * r0;
    r126 = r0 * r0;
    r127 = r30 * r0;
    r127 = r127 * r111;
    r128 = r75 * r127;
    r129 = r0 * r0;
    r128 = r128 * r129;
    r130 = r76 * r81;
    r130 = fmaf(r127, r130, r81 * r128);
    r131 = r73 * r81;
    r131 = fmaf(r127, r131, r130 * r126);
    r126 = r72 * r81;
    r126 = fmaf(r127, r126, r131 * r125);
    r125 = r126 * r71;
    r131 = r11 * r66;
    r109 = fmaf(r131, r125, r109);
    r130 = r0 * r114;
    r130 = r130 * r52;
    r109 = fmaf(r74, r130, r109);
    r109 = fmaf(r121, r124, r109);
    r130 = r0 * r114;
    r130 = r130 * r70;
    r130 = r130 * r77;
    r125 = r77 * r131;
    r130 = fmaf(r126, r125, r52 * r130);
    r132 = r121 * r77;
    r130 = fmaf(r122, r132, r130);
    r133 = r69 * r108;
    r133 = r133 * r66;
    r130 = fmaf(r70, r133, r130);
    r134 = r81 * r64;
    r134 = r134 * r70;
    r134 = r134 * r111;
    r130 = fmaf(r77, r134, r130);
    r103 = r117 + r103;
    r117 = r23 * r30;
    r24 = r82 * r24;
    r25 = fmaf(r78, r25, r24);
    r21 = r82 * r21;
    r22 = r82 * r22;
    r134 = r21 + r22;
    r25 = r25 + r134;
    r117 = r117 * r25;
    r133 = r30 * r32;
    r132 = r16 * r17;
    r132 = r132 * r78;
    r135 = r15 * r18;
    r135 = r135 * r78;
    r136 = r132 + r135;
    r137 = r13 * r20;
    r138 = r14 * r19;
    r138 = r138 * r82;
    r137 = fmaf(r78, r137, r138);
    r136 = r136 + r137;
    r133 = fmaf(r136, r133, r117);
    r103 = r103 + r133;
    r139 = r28 * r100;
    r139 = r139 * r106;
    r140 = r136 * r107;
    r141 = r139 + r140;
    r141 = fmaf(r8, r141, r10 * r103);
    r103 = r12 * r23;
    r103 = fmaf(r136, r34, r92 * r103);
    r142 = r30 * r32;
    r142 = r142 * r100;
    r143 = r30 * r28;
    r143 = fmaf(r25, r143, r142);
    r103 = r103 + r143;
    r141 = fmaf(r9, r103, r141);
    r103 = r68 * r141;
    r103 = r103 * r66;
    r144 = r30 * r5;
    r144 = r144 * r141;
    r145 = r30 * r6;
    r146 = r12 * r32;
    r146 = fmaf(r92, r146, r97);
    r97 = r30 * r28;
    r97 = r97 * r136;
    r146 = r146 + r97;
    r146 = fmaf(r25, r34, r146);
    r147 = r23 * r30;
    r148 = r30 * r33;
    r148 = fmaf(r136, r148, r92 * r147);
    r148 = r148 + r143;
    r148 = fmaf(r8, r148, r10 * r146);
    r146 = r32 * r25;
    r147 = r106 * r146;
    r140 = r140 + r147;
    r148 = fmaf(r9, r140, r148);
    r140 = r30 * r5;
    r140 = fmaf(r141, r140, r148 * r145);
    r145 = r30 * r7;
    r136 = r12 * r28;
    r136 = fmaf(r92, r136, r116);
    r136 = r136 + r133;
    r133 = r30 * r33;
    r133 = fmaf(r25, r133, r97);
    r133 = r133 + r91;
    r133 = fmaf(r9, r133, r8 * r136);
    r147 = r139 + r147;
    r133 = fmaf(r10, r147, r133);
    r140 = fmaf(r133, r145, r140);
    r145 = r140 * r1;
    r145 = fmaf(r61, r145, r60 * r144);
    r144 = r30 * r6;
    r144 = r144 * r148;
    r145 = fmaf(r60, r144, r145);
    r145 = fmaf(r140, r118, r145);
    r103 = fmaf(r145, r124, r70 * r103);
    r133 = fmaf(r140, r123, r133 * r64);
    r133 = fmaf(r145, r113, r133 * r58);
    r144 = r72 * r133;
    r147 = r0 * r0;
    r139 = r0 * r0;
    r136 = r76 * r133;
    r136 = fmaf(r127, r136, r133 * r128);
    r91 = r73 * r133;
    r91 = fmaf(r127, r91, r136 * r139);
    r147 = fmaf(r91, r147, r127 * r144);
    r144 = r147 * r71;
    r103 = fmaf(r131, r144, r103);
    r91 = r0 * r140;
    r91 = r91 * r52;
    r103 = fmaf(r74, r91, r103);
    r103 = fmaf(r133, r112, r103);
    r91 = r0 * r140;
    r91 = r91 * r70;
    r91 = r91 * r77;
    r144 = r133 * r64;
    r144 = r144 * r70;
    r144 = r144 * r111;
    r144 = fmaf(r77, r144, r52 * r91);
    r91 = r69 * r148;
    r91 = r91 * r66;
    r144 = fmaf(r70, r91, r144);
    r139 = r145 * r77;
    r144 = fmaf(r122, r139, r144);
    r144 = fmaf(r147, r125, r144);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r109, r130,
        r103, r144);
    r139 = r0 * r0;
    r91 = r0 * r0;
    r136 = r30 * r7;
    r97 = r32 * r106;
    r16 = r16 * r18;
    r16 = r16 * r78;
    r92 = r13 * r19;
    r92 = r92 * r78;
    r149 = r16 + r92;
    r150 = r14 * r20;
    r151 = r15 * r17;
    r151 = r151 * r82;
    r150 = fmaf(r78, r150, r151);
    r149 = r149 + r150;
    r97 = r97 * r149;
    r90 = r106 * r90;
    r82 = r97 + r90;
    r152 = r23 * r30;
    r152 = r152 * r149;
    r142 = r142 + r152;
    r153 = r12 * r28;
    r142 = fmaf(r25, r153, r142);
    r142 = fmaf(r86, r34, r142);
    r142 = fmaf(r8, r142, r10 * r82);
    r82 = r30 * r33;
    r82 = fmaf(r30, r146, r149 * r82);
    r82 = r82 + r104;
    r142 = fmaf(r9, r82, r142);
    r82 = r30 * r6;
    r153 = r30 * r28;
    r153 = r153 * r149;
    r117 = r117 + r153;
    r117 = r117 + r120;
    r149 = fmaf(r149, r34, r12 * r146);
    r149 = r149 + r104;
    r149 = fmaf(r10, r149, r8 * r117);
    r100 = r100 * r107;
    r97 = r97 + r100;
    r149 = fmaf(r9, r97, r149);
    r82 = fmaf(r149, r82, r142 * r136);
    r136 = r30 * r5;
    r153 = r115 + r153;
    r115 = r12 * r23;
    r153 = fmaf(r25, r115, r153);
    r153 = r153 + r116;
    r100 = r90 + r100;
    r100 = fmaf(r8, r100, r9 * r153);
    r153 = r30 * r33;
    r153 = fmaf(r86, r153, r152);
    r153 = r153 + r143;
    r100 = fmaf(r10, r153, r100);
    r82 = fmaf(r100, r136, r82);
    r136 = r82 * r1;
    r136 = fmaf(r82, r118, r61 * r136);
    r153 = r30 * r6;
    r153 = r153 * r149;
    r136 = fmaf(r60, r153, r136);
    r143 = r30 * r5;
    r143 = r143 * r100;
    r136 = fmaf(r60, r143, r136);
    r142 = fmaf(r142, r64, r82 * r123);
    r142 = fmaf(r142, r58, r136 * r113);
    r143 = r76 * r142;
    r143 = fmaf(r142, r128, r127 * r143);
    r153 = r73 * r142;
    r153 = fmaf(r127, r153, r143 * r91);
    r91 = r72 * r142;
    r91 = fmaf(r127, r91, r153 * r139);
    r139 = r91 * r71;
    r153 = r68 * r100;
    r153 = r153 * r66;
    r153 = fmaf(r70, r153, r131 * r139);
    r139 = r0 * r82;
    r139 = r139 * r52;
    r153 = fmaf(r74, r139, r153);
    r153 = fmaf(r142, r112, r153);
    r153 = fmaf(r136, r124, r153);
    r139 = r69 * r149;
    r139 = r139 * r66;
    r143 = r0 * r82;
    r143 = r143 * r70;
    r143 = r143 * r77;
    r143 = fmaf(r52, r143, r70 * r139);
    r139 = r142 * r64;
    r139 = r139 * r70;
    r139 = r139 * r111;
    r143 = fmaf(r77, r139, r143);
    r152 = r136 * r77;
    r143 = fmaf(r122, r152, r143);
    r143 = fmaf(r91, r125, r143);
    r152 = r30 * r49;
    r139 = r30 * r45;
    r139 = fmaf(r6, r139, r5 * r152);
    r152 = r30 * r41;
    r139 = fmaf(r7, r152, r139);
    r152 = fmaf(r41, r64, r139 * r123);
    r86 = r139 * r1;
    r90 = r30 * r49;
    r90 = r90 * r5;
    r90 = fmaf(r60, r90, r61 * r86);
    r86 = r30 * r45;
    r86 = r86 * r6;
    r90 = fmaf(r60, r86, r90);
    r90 = fmaf(r139, r118, r90);
    r152 = fmaf(r90, r113, r152 * r58);
    r86 = fmaf(r90, r124, r152 * r112);
    r116 = r0 * r0;
    r115 = r73 * r152;
    r25 = r0 * r0;
    r97 = r76 * r152;
    r97 = fmaf(r127, r97, r152 * r128);
    r25 = fmaf(r97, r25, r127 * r115);
    r115 = r72 * r152;
    r115 = fmaf(r127, r115, r25 * r116);
    r116 = r115 * r71;
    r86 = fmaf(r131, r116, r86);
    r25 = r0 * r139;
    r25 = r25 * r52;
    r86 = fmaf(r74, r25, r86);
    r97 = r68 * r49;
    r97 = r97 * r66;
    r86 = fmaf(r70, r97, r86);
    r97 = r152 * r64;
    r97 = r97 * r70;
    r97 = r97 * r111;
    r25 = r90 * r77;
    r25 = fmaf(r122, r25, r77 * r97);
    r97 = r0 * r139;
    r97 = r97 * r70;
    r97 = r97 * r77;
    r25 = fmaf(r52, r97, r25);
    r116 = r69 * r45;
    r116 = r116 * r66;
    r25 = fmaf(r70, r116, r25);
    r25 = fmaf(r115, r125, r25);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r153, r143,
        r86, r25);
    r116 = r30 * r46;
    r97 = r30 * r47;
    r97 = fmaf(r6, r97, r5 * r116);
    r116 = r30 * r55;
    r97 = fmaf(r7, r116, r97);
    r116 = r97 * r1;
    r117 = r30 * r46;
    r117 = r117 * r5;
    r117 = fmaf(r60, r117, r61 * r116);
    r116 = r30 * r47;
    r116 = r116 * r6;
    r117 = fmaf(r60, r116, r117);
    r117 = fmaf(r97, r118, r117);
    r116 = fmaf(r55, r64, r97 * r123);
    r116 = fmaf(r116, r58, r117 * r113);
    r104 = fmaf(r116, r112, r117 * r124);
    r146 = r0 * r97;
    r146 = r146 * r52;
    r104 = fmaf(r74, r146, r104);
    r120 = r68 * r46;
    r120 = r120 * r66;
    r104 = fmaf(r70, r120, r104);
    r154 = r72 * r116;
    r155 = r0 * r0;
    r156 = r73 * r116;
    r157 = r0 * r0;
    r158 = r76 * r116;
    r158 = fmaf(r116, r128, r127 * r158);
    r157 = fmaf(r158, r157, r127 * r156);
    r155 = fmaf(r157, r155, r127 * r154);
    r154 = r155 * r71;
    r104 = fmaf(r131, r154, r104);
    r154 = r69 * r47;
    r154 = r154 * r66;
    r120 = r0 * r97;
    r120 = r120 * r70;
    r120 = r120 * r77;
    r120 = fmaf(r52, r120, r70 * r154);
    r154 = r116 * r64;
    r154 = r154 * r70;
    r154 = r154 * r111;
    r120 = fmaf(r77, r154, r120);
    r146 = r117 * r77;
    r120 = fmaf(r122, r146, r120);
    r120 = fmaf(r155, r125, r120);
    r146 = r68 * r43;
    r146 = r146 * r66;
    r154 = r30 * r43;
    r157 = r30 * r57;
    r157 = fmaf(r6, r157, r5 * r154);
    r154 = r30 * r48;
    r157 = fmaf(r7, r154, r157);
    r154 = r157 * r1;
    r154 = fmaf(r61, r154, r157 * r118);
    r156 = r30 * r43;
    r156 = r156 * r5;
    r154 = fmaf(r60, r156, r154);
    r158 = r30 * r57;
    r158 = r158 * r6;
    r154 = fmaf(r60, r158, r154);
    r146 = fmaf(r154, r124, r70 * r146);
    r158 = fmaf(r48, r64, r157 * r123);
    r158 = fmaf(r158, r58, r154 * r113);
    r156 = r72 * r158;
    r159 = r0 * r0;
    r160 = r73 * r158;
    r161 = r0 * r0;
    r162 = r76 * r158;
    r162 = fmaf(r127, r162, r158 * r128);
    r161 = fmaf(r162, r161, r127 * r160);
    r159 = fmaf(r161, r159, r127 * r156);
    r156 = r159 * r71;
    r146 = fmaf(r131, r156, r146);
    r161 = r0 * r157;
    r161 = r161 * r52;
    r146 = fmaf(r74, r161, r146);
    r146 = fmaf(r158, r112, r146);
    r161 = r69 * r57;
    r161 = r161 * r66;
    r156 = r154 * r77;
    r156 = fmaf(r122, r156, r70 * r161);
    r161 = r0 * r157;
    r161 = r161 * r70;
    r161 = r161 * r77;
    r156 = fmaf(r52, r161, r156);
    r160 = r158 * r64;
    r160 = r160 * r70;
    r160 = r160 * r111;
    r156 = fmaf(r77, r160, r156);
    r156 = fmaf(r159, r125, r156);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r104, r120,
        r146, r156);
    r160 = r4 * r3;
    r161 = r4 * r2;
    r161 = fmaf(r109, r161, r130 * r160);
    r160 = r4 * r3;
    r162 = r4 * r2;
    r162 = fmaf(r103, r162, r144 * r160);
    r160 = r4 * r2;
    r163 = r4 * r3;
    r163 = fmaf(r143, r163, r153 * r160);
    r160 = r4 * r3;
    r164 = r4 * r2;
    r164 = fmaf(r86, r164, r25 * r160);
    WriteSum4<float, float>((float *)inout_shared, r161, r162, r163, r164);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r164 = r4 * r2;
    r163 = r4 * r3;
    r163 = fmaf(r120, r163, r104 * r164);
    r164 = r4 * r3;
    r162 = r4 * r2;
    r162 = fmaf(r146, r162, r156 * r164);
    WriteSum2<float, float>((float *)inout_shared, r163, r162);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r162 = fmaf(r109, r109, r130 * r130);
    r163 = fmaf(r103, r103, r144 * r144);
    r164 = fmaf(r153, r153, r143 * r143);
    r161 = fmaf(r86, r86, r25 * r25);
    WriteSum4<float, float>((float *)inout_shared, r162, r163, r164, r161);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r161 = fmaf(r104, r104, r120 * r120);
    r164 = fmaf(r156, r156, r146 * r146);
    WriteSum2<float, float>((float *)inout_shared, r161, r164);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r164 = fmaf(r109, r103, r130 * r144);
    r161 = fmaf(r130, r143, r109 * r153);
    r163 = fmaf(r109, r86, r130 * r25);
    r162 = fmaf(r130, r120, r109 * r104);
    WriteSum4<float, float>((float *)inout_shared, r164, r161, r163, r162);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r130 = fmaf(r130, r156, r109 * r146);
    r109 = fmaf(r103, r153, r144 * r143);
    r162 = fmaf(r103, r86, r144 * r25);
    r163 = fmaf(r144, r120, r103 * r104);
    WriteSum4<float, float>((float *)inout_shared, r130, r109, r162, r163);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r144 = fmaf(r144, r156, r103 * r146);
    r103 = fmaf(r153, r86, r143 * r25);
    r163 = fmaf(r153, r104, r143 * r120);
    r153 = fmaf(r153, r146, r143 * r156);
    WriteSum4<float, float>((float *)inout_shared, r144, r103, r163, r153);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r153 = fmaf(r25, r120, r86 * r104);
    r86 = fmaf(r86, r146, r25 * r156);
    r146 = fmaf(r104, r146, r120 * r156);
    WriteSum3<float, float>((float *)inout_shared, r153, r86, r146);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r146 = r0 * r0;
    r86 = r0 * r0;
    r153 = r30 * r5;
    r104 = r30 * r28;
    r135 = r135 + r138;
    r135 = r135 + r89;
    r89 = r30 * r33;
    r80 = r83 + r80;
    r80 = r80 + r134;
    r89 = fmaf(r80, r89, r135 * r104);
    r104 = r23 * r30;
    r134 = r14 * r18;
    r134 = r134 * r78;
    r156 = r15 * r19;
    r156 = r156 * r78;
    r120 = r134 + r156;
    r120 = r120 + r102;
    r102 = r30 * r32;
    r95 = r95 + r93;
    r95 = r95 + r150;
    r102 = fmaf(r95, r102, r120 * r104);
    r89 = r89 + r102;
    r89 = fmaf(r39, r43, r10 * r89);
    r104 = r17 * r18;
    r104 = r104 * r12;
    r31 = r31 + r104;
    r150 = r28 * r106;
    r150 = r150 * r80;
    r25 = r95 * r107;
    r163 = r150 + r25;
    r103 = r12 * r23;
    r103 = fmaf(r95, r34, r135 * r103);
    r144 = r30 * r28;
    r143 = r30 * r32;
    r143 = fmaf(r80, r143, r120 * r144);
    r103 = r103 + r143;
    r89 = fmaf(r40, r31, r89);
    r89 = fmaf(r8, r163, r89);
    r89 = fmaf(r9, r103, r89);
    r153 = r153 * r89;
    r103 = r30 * r5;
    r163 = r30 * r6;
    r31 = r32 * r106;
    r31 = r31 * r120;
    r25 = r31 + r25;
    r144 = r12 * r32;
    r144 = fmaf(r120, r34, r135 * r144);
    r162 = r30 * r28;
    r109 = r23 * r30;
    r109 = fmaf(r80, r109, r95 * r162);
    r144 = r144 + r109;
    r144 = fmaf(r10, r144, r9 * r25);
    r25 = r19 * r19;
    r162 = r20 * r20;
    r162 = r162 * r4;
    r130 = r25 + r162;
    r161 = r17 * r17;
    r164 = r18 * r18;
    r164 = r164 * r4;
    r160 = r161 + r164;
    r165 = r130 + r160;
    r166 = r23 * r30;
    r167 = r30 * r33;
    r167 = fmaf(r95, r167, r135 * r166);
    r167 = r167 + r143;
    r144 = fmaf(r40, r165, r144);
    r144 = fmaf(r39, r57, r144);
    r144 = fmaf(r8, r167, r144);
    r163 = fmaf(r144, r163, r89 * r103);
    r103 = r30 * r7;
    r167 = r30 * r32;
    r165 = r30 * r33;
    r165 = fmaf(r120, r165, r135 * r167);
    r165 = r165 + r109;
    r109 = r12 * r28;
    r80 = fmaf(r80, r34, r135 * r109);
    r80 = r80 + r102;
    r80 = fmaf(r8, r80, r9 * r165);
    r164 = r25 + r164;
    r25 = r20 * r20;
    r165 = r17 * r17;
    r165 = r165 * r4;
    r102 = r25 + r165;
    r164 = r164 + r102;
    r109 = r18 * r19;
    r109 = r109 * r12;
    r56 = r56 + r109;
    r31 = r150 + r31;
    r80 = fmaf(r39, r164, r80);
    r80 = fmaf(r40, r56, r80);
    r80 = fmaf(r10, r31, r80);
    r163 = fmaf(r80, r103, r163);
    r153 = fmaf(r163, r118, r60 * r153);
    r103 = r163 * r1;
    r153 = fmaf(r61, r103, r153);
    r31 = r30 * r6;
    r31 = r31 * r144;
    r153 = fmaf(r60, r31, r153);
    r80 = fmaf(r80, r64, r163 * r123);
    r80 = fmaf(r80, r58, r153 * r113);
    r31 = r76 * r80;
    r31 = fmaf(r80, r128, r127 * r31);
    r103 = r73 * r80;
    r103 = fmaf(r127, r103, r31 * r86);
    r86 = r72 * r80;
    r86 = fmaf(r127, r86, r103 * r146);
    r146 = r86 * r71;
    r146 = fmaf(r153, r124, r131 * r146);
    r103 = r0 * r163;
    r103 = r103 * r52;
    r146 = fmaf(r74, r103, r146);
    r31 = r68 * r89;
    r31 = r31 * r66;
    r146 = fmaf(r70, r31, r146);
    r146 = fmaf(r80, r112, r146);
    r31 = r80 * r64;
    r31 = r31 * r70;
    r31 = r31 * r111;
    r31 = fmaf(r86, r125, r77 * r31);
    r103 = r0 * r163;
    r103 = r103 * r70;
    r103 = r103 * r77;
    r31 = fmaf(r52, r103, r31);
    r56 = r153 * r77;
    r31 = fmaf(r122, r56, r31);
    r164 = r69 * r144;
    r164 = r164 * r66;
    r31 = fmaf(r70, r164, r31);
    r164 = r0 * r0;
    r56 = r0 * r0;
    r103 = r30 * r32;
    r92 = r151 + r92;
    r92 = r92 + r96;
    r96 = r30 * r33;
    r22 = r22 + r24;
    r22 = r22 + r84;
    r96 = fmaf(r22, r96, r92 * r103);
    r103 = r23 * r30;
    r98 = r101 + r98;
    r84 = r13 * r17;
    r84 = r84 * r78;
    r98 = r98 + r156;
    r98 = r98 + r84;
    r156 = r30 * r28;
    r87 = r87 + r85;
    r87 = r87 + r132;
    r87 = r87 + r138;
    r156 = fmaf(r87, r156, r98 * r103);
    r96 = r96 + r156;
    r103 = r12 * r28;
    r103 = fmaf(r98, r34, r92 * r103);
    r138 = r23 * r30;
    r132 = r30 * r32;
    r132 = fmaf(r87, r132, r22 * r138);
    r103 = r103 + r132;
    r103 = fmaf(r8, r103, r9 * r96);
    r162 = r161 + r162;
    r161 = r18 * r18;
    r96 = r19 * r19;
    r96 = r96 * r4;
    r138 = r161 + r96;
    r162 = r162 + r138;
    r78 = r28 * r106;
    r78 = r78 * r98;
    r150 = r32 * r106;
    r150 = r150 * r22;
    r135 = r78 + r150;
    r103 = fmaf(r40, r41, r103);
    r103 = fmaf(r38, r162, r103);
    r103 = fmaf(r10, r135, r103);
    r135 = r30 * r7;
    r162 = r30 * r5;
    r167 = r30 * r28;
    r120 = r30 * r33;
    r120 = fmaf(r98, r120, r92 * r167);
    r120 = r120 + r132;
    r132 = r17 * r19;
    r132 = r132 * r12;
    r62 = r62 + r132;
    r62 = fmaf(r38, r62, r10 * r120);
    r96 = r25 + r96;
    r96 = r96 + r160;
    r160 = r87 * r107;
    r78 = r78 + r160;
    r25 = r12 * r23;
    r25 = fmaf(r87, r34, r92 * r25);
    r120 = r30 * r32;
    r167 = r30 * r28;
    r167 = fmaf(r22, r167, r98 * r120);
    r25 = r25 + r167;
    r62 = fmaf(r40, r96, r62);
    r62 = fmaf(r8, r78, r62);
    r62 = fmaf(r9, r25, r62);
    r162 = fmaf(r62, r162, r103 * r135);
    r135 = r30 * r6;
    r25 = r12 * r32;
    r22 = fmaf(r22, r34, r92 * r25);
    r22 = r22 + r156;
    r40 = fmaf(r40, r45, r10 * r22);
    r109 = r54 + r109;
    r54 = r23 * r30;
    r22 = r30 * r33;
    r22 = fmaf(r87, r22, r92 * r54);
    r22 = r22 + r167;
    r160 = r150 + r160;
    r40 = fmaf(r38, r109, r40);
    r40 = fmaf(r8, r22, r40);
    r40 = fmaf(r9, r160, r40);
    r162 = fmaf(r40, r135, r162);
    r103 = fmaf(r162, r123, r103 * r64);
    r135 = r30 * r5;
    r135 = r135 * r62;
    r160 = r162 * r1;
    r160 = fmaf(r61, r160, r60 * r135);
    r135 = r30 * r6;
    r135 = r135 * r40;
    r160 = fmaf(r60, r135, r160);
    r160 = fmaf(r162, r118, r160);
    r103 = fmaf(r160, r113, r103 * r58);
    r135 = r76 * r103;
    r135 = fmaf(r103, r128, r127 * r135);
    r22 = r73 * r103;
    r22 = fmaf(r127, r22, r135 * r56);
    r56 = r72 * r103;
    r56 = fmaf(r127, r56, r22 * r164);
    r164 = r56 * r71;
    r22 = r68 * r62;
    r22 = r22 * r66;
    r22 = fmaf(r70, r22, r131 * r164);
    r164 = r0 * r162;
    r164 = r164 * r52;
    r22 = fmaf(r74, r164, r22);
    r22 = fmaf(r160, r124, r22);
    r22 = fmaf(r103, r112, r22);
    r164 = r69 * r40;
    r164 = r164 * r66;
    r164 = fmaf(r70, r164, r56 * r125);
    r135 = r103 * r64;
    r135 = r135 * r70;
    r135 = r135 * r111;
    r164 = fmaf(r77, r135, r164);
    r109 = r0 * r162;
    r109 = r109 * r70;
    r109 = r109 * r77;
    r164 = fmaf(r52, r109, r164);
    r150 = r160 * r77;
    r164 = fmaf(r122, r150, r164);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r146, r31, r22, r164);
    r150 = r30 * r7;
    r109 = r32 * r106;
    r93 = r94 + r93;
    r93 = r93 + r151;
    r93 = r93 + r16;
    r109 = r109 * r93;
    r106 = r28 * r106;
    r85 = r88 + r85;
    r85 = r85 + r137;
    r106 = r106 * r85;
    r137 = r109 + r106;
    r88 = r30 * r32;
    r83 = r79 + r83;
    r83 = r83 + r21;
    r83 = r83 + r24;
    r24 = r30 * r33;
    r24 = fmaf(r93, r24, r83 * r88);
    r88 = r30 * r28;
    r99 = r101 + r99;
    r99 = r99 + r134;
    r99 = r99 + r84;
    r84 = r23 * r30;
    r84 = fmaf(r85, r84, r99 * r88);
    r24 = r24 + r84;
    r24 = fmaf(r9, r24, r10 * r137);
    r132 = r42 + r132;
    r42 = r12 * r28;
    r42 = fmaf(r85, r34, r83 * r42);
    r137 = r30 * r32;
    r88 = r23 * r30;
    r88 = fmaf(r93, r88, r99 * r137);
    r42 = r42 + r88;
    r24 = fmaf(r39, r132, r24);
    r24 = fmaf(r38, r55, r24);
    r24 = fmaf(r8, r42, r24);
    r42 = r30 * r5;
    r132 = r12 * r23;
    r132 = fmaf(r99, r34, r83 * r132);
    r137 = r30 * r28;
    r134 = r30 * r32;
    r134 = fmaf(r85, r134, r93 * r137);
    r132 = r132 + r134;
    r107 = r99 * r107;
    r106 = r106 + r107;
    r106 = fmaf(r8, r106, r9 * r132);
    r165 = r161 + r165;
    r165 = r165 + r130;
    r130 = r30 * r28;
    r161 = r30 * r33;
    r161 = fmaf(r85, r161, r83 * r130);
    r161 = r161 + r88;
    r106 = fmaf(r38, r46, r106);
    r106 = fmaf(r39, r165, r106);
    r106 = fmaf(r10, r161, r106);
    r42 = fmaf(r106, r42, r24 * r150);
    r150 = r30 * r6;
    r107 = r109 + r107;
    r109 = r23 * r30;
    r161 = r30 * r33;
    r161 = fmaf(r99, r161, r83 * r109);
    r161 = r161 + r134;
    r161 = fmaf(r8, r161, r9 * r107);
    r8 = r12 * r32;
    r34 = fmaf(r93, r34, r83 * r8);
    r34 = r34 + r84;
    r104 = r44 + r104;
    r138 = r102 + r138;
    r161 = fmaf(r10, r34, r161);
    r161 = fmaf(r39, r104, r161);
    r161 = fmaf(r38, r138, r161);
    r42 = fmaf(r161, r150, r42);
    r150 = r30 * r5;
    r150 = r150 * r106;
    r150 = fmaf(r60, r150, r42 * r118);
    r138 = r42 * r1;
    r150 = fmaf(r61, r138, r150);
    r38 = r30 * r6;
    r38 = r38 * r161;
    r150 = fmaf(r60, r38, r150);
    r24 = fmaf(r42, r123, r24 * r64);
    r24 = fmaf(r24, r58, r150 * r113);
    r38 = r72 * r24;
    r138 = r0 * r0;
    r104 = r73 * r24;
    r39 = r0 * r0;
    r34 = r76 * r24;
    r34 = fmaf(r127, r34, r24 * r128);
    r39 = fmaf(r34, r39, r127 * r104);
    r138 = fmaf(r39, r138, r127 * r38);
    r38 = r138 * r71;
    r39 = r68 * r106;
    r39 = r39 * r66;
    r39 = fmaf(r70, r39, r131 * r38);
    r38 = r0 * r42;
    r38 = r38 * r52;
    r39 = fmaf(r74, r38, r39);
    r39 = fmaf(r24, r112, r39);
    r39 = fmaf(r150, r124, r39);
    r38 = r150 * r77;
    r104 = r24 * r64;
    r104 = r104 * r70;
    r104 = r104 * r111;
    r104 = fmaf(r77, r104, r122 * r38);
    r38 = r69 * r161;
    r38 = r38 * r66;
    r104 = fmaf(r70, r38, r104);
    r34 = r0 * r42;
    r34 = r34 * r70;
    r34 = r34 * r77;
    r104 = fmaf(r52, r34, r104);
    r104 = fmaf(r138, r125, r104);
    r34 = r68 * r66;
    r38 = r4 * r5;
    r38 = r38 * r0;
    r38 = r38 * r65;
    r38 = fmaf(r74, r38, r70 * r34);
    r34 = r12 * r5;
    r34 = r34 * r6;
    r34 = r34 * r6;
    r10 = r30 * r5;
    r10 = fmaf(r60, r10, r119 * r34);
    r34 = r12 * r5;
    r34 = r34 * r5;
    r34 = r34 * r5;
    r10 = fmaf(r119, r34, r10);
    r34 = r5 * r7;
    r34 = r34 * r65;
    r34 = fmaf(r10, r113, r110 * r34);
    r102 = r72 * r34;
    r44 = r0 * r0;
    r84 = r73 * r34;
    r93 = r0 * r0;
    r8 = r76 * r34;
    r8 = fmaf(r34, r128, r127 * r8);
    r93 = fmaf(r8, r93, r127 * r84);
    r44 = fmaf(r93, r44, r127 * r102);
    r102 = r44 * r71;
    r38 = fmaf(r131, r102, r38);
    r38 = fmaf(r10, r124, r38);
    r38 = fmaf(r34, r112, r38);
    r102 = r4 * r5;
    r102 = r102 * r0;
    r102 = r102 * r65;
    r102 = r102 * r70;
    r93 = r10 * r77;
    r93 = fmaf(r122, r93, r77 * r102);
    r102 = r34 * r64;
    r102 = r102 * r70;
    r102 = r102 * r111;
    r93 = fmaf(r77, r102, r93);
    r93 = fmaf(r44, r125, r93);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r39, r104, r38, r93);
    r102 = r4 * r6;
    r102 = r102 * r0;
    r102 = r102 * r65;
    r84 = r12 * r5;
    r84 = r84 * r5;
    r84 = r84 * r6;
    r8 = r12 * r6;
    r8 = r8 * r6;
    r8 = r8 * r6;
    r8 = fmaf(r119, r8, r119 * r84);
    r84 = r30 * r6;
    r8 = fmaf(r60, r84, r8);
    r102 = fmaf(r8, r124, r74 * r102);
    r84 = r0 * r0;
    r83 = r0 * r0;
    r107 = r6 * r7;
    r107 = r107 * r65;
    r107 = fmaf(r8, r113, r110 * r107);
    r110 = r76 * r107;
    r110 = fmaf(r127, r110, r107 * r128);
    r9 = r73 * r107;
    r9 = fmaf(r127, r9, r110 * r83);
    r83 = r72 * r107;
    r83 = fmaf(r127, r83, r9 * r84);
    r84 = r83 * r71;
    r102 = fmaf(r131, r84, r102);
    r102 = fmaf(r107, r112, r102);
    r84 = r69 * r66;
    r9 = r4 * r6;
    r9 = r9 * r0;
    r9 = r9 * r65;
    r9 = r9 * r70;
    r9 = fmaf(r77, r9, r70 * r84);
    r84 = r8 * r77;
    r9 = fmaf(r122, r84, r9);
    r110 = r107 * r64;
    r110 = r110 * r70;
    r110 = r110 * r111;
    r9 = fmaf(r77, r110, r9);
    r9 = fmaf(r83, r125, r9);
    r110 = r12 * r6;
    r110 = r110 * r6;
    r110 = r110 * r7;
    r84 = r12 * r5;
    r84 = r84 * r5;
    r84 = r84 * r7;
    r84 = fmaf(r119, r84, r119 * r110);
    r110 = r4 * r7;
    r110 = r110 * r7;
    r110 = fmaf(r65, r110, r64);
    r110 = fmaf(r110, r58, r84 * r113);
    r119 = fmaf(r110, r112, r84 * r124);
    r134 = r4 * r7;
    r134 = r134 * r0;
    r134 = r134 * r65;
    r119 = fmaf(r74, r134, r119);
    r109 = r72 * r110;
    r99 = r0 * r0;
    r165 = r73 * r110;
    r88 = r0 * r0;
    r130 = r76 * r110;
    r130 = fmaf(r127, r130, r110 * r128);
    r88 = fmaf(r130, r88, r127 * r165);
    r99 = fmaf(r88, r99, r127 * r109);
    r109 = r99 * r71;
    r119 = fmaf(r131, r109, r119);
    r109 = r4 * r7;
    r109 = r109 * r0;
    r109 = r109 * r65;
    r109 = r109 * r70;
    r65 = r110 * r64;
    r65 = r65 * r70;
    r65 = r65 * r111;
    r65 = fmaf(r77, r65, r77 * r109);
    r109 = r84 * r77;
    r65 = fmaf(r122, r109, r65);
    r65 = fmaf(r99, r125, r65);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r102, r9, r119, r65);
    r109 = r4 * r3;
    r134 = r4 * r2;
    r134 = fmaf(r146, r134, r31 * r109);
    r109 = r4 * r2;
    r88 = r4 * r3;
    r88 = fmaf(r164, r88, r22 * r109);
    r109 = r4 * r2;
    r165 = r4 * r3;
    r165 = fmaf(r104, r165, r39 * r109);
    r109 = r4 * r2;
    r130 = r4 * r3;
    r130 = fmaf(r93, r130, r38 * r109);
    WriteSum4<float, float>((float *)inout_shared, r134, r88, r165, r130);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r130 = r4 * r3;
    r165 = r4 * r2;
    r165 = fmaf(r102, r165, r9 * r130);
    r130 = r4 * r3;
    r88 = r4 * r2;
    r88 = fmaf(r119, r88, r65 * r130);
    WriteSum2<float, float>((float *)inout_shared, r165, r88);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r88 = fmaf(r31, r31, r146 * r146);
    r165 = fmaf(r164, r164, r22 * r22);
    r130 = fmaf(r104, r104, r39 * r39);
    r134 = fmaf(r93, r93, r38 * r38);
    WriteSum4<float, float>((float *)inout_shared, r88, r165, r130, r134);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r134 = fmaf(r9, r9, r102 * r102);
    r130 = fmaf(r119, r119, r65 * r65);
    WriteSum2<float, float>((float *)inout_shared, r134, r130);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r130 = fmaf(r31, r164, r146 * r22);
    r134 = fmaf(r146, r39, r31 * r104);
    r165 = fmaf(r31, r93, r146 * r38);
    r88 = fmaf(r31, r9, r146 * r102);
    WriteSum4<float, float>((float *)inout_shared, r130, r134, r165, r88);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r146 = fmaf(r146, r119, r31 * r65);
    r31 = fmaf(r164, r104, r22 * r39);
    r88 = fmaf(r22, r38, r164 * r93);
    r165 = fmaf(r22, r102, r164 * r9);
    WriteSum4<float, float>((float *)inout_shared, r146, r31, r88, r165);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r164 = fmaf(r164, r65, r22 * r119);
    r22 = fmaf(r39, r38, r104 * r93);
    r165 = fmaf(r104, r9, r39 * r102);
    r104 = fmaf(r104, r65, r39 * r119);
    WriteSum4<float, float>((float *)inout_shared, r164, r22, r165, r104);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r104 = fmaf(r38, r102, r93 * r9);
    r93 = fmaf(r93, r65, r38 * r119);
    r65 = fmaf(r9, r65, r102 * r119);
    WriteSum3<float, float>((float *)inout_shared, r104, r93, r65);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r65 = r5 * r66;
    r65 = r65 * r70;
    r93 = r6 * r66;
    r93 = r93 * r70;
    r104 = r71 * r131;
    r104 = r104 * r129;
    r9 = r129 * r125;
    WriteIdx4<1024, float, float, float4>(
        out_focal_and_extra_jac, 0 * out_focal_and_extra_jac_num_alloc,
        global_thread_idx, r65, r93, r104, r9);
    r9 = r0 * r0;
    r9 = r9 * r71;
    r9 = r9 * r131;
    r9 = r9 * r129;
    r104 = r129 * r125;
    r104 = r104 * r129;
    r93 = r0 * r0;
    r93 = r93 * r0;
    r93 = r93 * r0;
    r93 = r93 * r71;
    r93 = r93 * r131;
    r93 = r93 * r129;
    r65 = r129 * r125;
    r119 = r0 * r0;
    r119 = r119 * r129;
    r65 = r65 * r119;
    WriteIdx4<1024, float, float, float4>(
        out_focal_and_extra_jac, 4 * out_focal_and_extra_jac_num_alloc,
        global_thread_idx, r9, r104, r93, r65);
    r65 = r0 * r0;
    r65 = r65 * r0;
    r65 = r65 * r0;
    r65 = r65 * r0;
    r65 = r65 * r0;
    r65 = r65 * r71;
    r65 = r65 * r131;
    r65 = r65 * r129;
    r93 = r129 * r125;
    r93 = r93 * r119;
    r93 = r93 * r129;
    WriteIdx2<1024, float, float, float2>(out_focal_and_extra_jac,
                                          8 * out_focal_and_extra_jac_num_alloc,
                                          global_thread_idx, r65, r93);
    r93 = r4 * r5;
    r93 = r93 * r2;
    r93 = r93 * r66;
    r93 = r93 * r70;
    r65 = r4 * r6;
    r65 = r65 * r3;
    r65 = r65 * r66;
    r65 = r65 * r70;
    r104 = r69 * r4;
    r9 = r0 * r0;
    r9 = r9 * r0;
    r104 = r104 * r6;
    r104 = r104 * r64;
    r104 = r104 * r11;
    r104 = r104 * r3;
    r104 = r104 * r9;
    r9 = r4 * r2;
    r9 = r9 * r71;
    r9 = r9 * r131;
    r9 = fmaf(r129, r9, r104);
    r102 = r4 * r0;
    r102 = r102 * r0;
    r102 = r102 * r2;
    r102 = r102 * r71;
    r102 = r102 * r131;
    r102 = fmaf(r129, r102, r129 * r104);
    WriteSum4<float, float>((float *)inout_shared, r93, r65, r9, r102);
  };
  FlushSumShared<4, float>(out_focal_and_extra_njtr,
                           0 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r102 = r69 * r4;
    r9 = r0 * r0;
    r9 = r9 * r0;
    r9 = r9 * r0;
    r9 = r9 * r0;
    r9 = r9 * r0;
    r9 = r9 * r0;
    r102 = r102 * r6;
    r102 = r102 * r64;
    r102 = r102 * r11;
    r102 = r102 * r3;
    r102 = r102 * r9;
    r9 = r4 * r0;
    r9 = r9 * r0;
    r9 = r9 * r0;
    r9 = r9 * r0;
    r9 = r9 * r2;
    r9 = r9 * r71;
    r9 = r9 * r131;
    r9 = fmaf(r129, r9, r102);
    r11 = r4 * r0;
    r11 = r11 * r0;
    r11 = r11 * r0;
    r11 = r11 * r0;
    r11 = r11 * r0;
    r11 = r11 * r0;
    r11 = r11 * r2;
    r11 = r11 * r71;
    r11 = r11 * r131;
    r11 = fmaf(r129, r11, r129 * r102);
    WriteSum2<float, float>((float *)inout_shared, r9, r11);
  };
  FlushSumShared<2, float>(out_focal_and_extra_njtr,
                           4 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r11 = r67 * r67;
    r9 = r0 * r0;
    r50 = 1.0 / r50;
    r9 = r9 * r60;
    r9 = r9 * r50;
    r11 = r11 * r9;
    r51 = r51 * r11;
    r11 = r61 * r11;
    r119 = r9 * r119;
    r50 = r69 * r6;
    r50 = r50 * r77;
    r102 = r68 * r5;
    r102 = r102 * r71;
    r102 = fmaf(r119, r102, r119 * r50);
    r65 = r0 * r0;
    r93 = r119 * r129;
    r65 = r65 * r93;
    r104 = r5 * r71;
    r38 = r68 * r104;
    r165 = fmaf(r65, r38, r65 * r50);
    WriteSum4<float, float>((float *)inout_shared, r51, r11, r102, r165);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_diag,
                           0 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r102 = r0 * r0;
    r11 = r0 * r0;
    r11 = r11 * r65;
    r102 = r102 * r11;
    r51 = fmaf(r102, r38, r50 * r102);
    r22 = r0 * r0;
    r164 = r0 * r0;
    r164 = r164 * r102;
    r22 = r22 * r164;
    r22 = fmaf(r38, r22, r50 * r22);
    WriteSum2<float, float>((float *)inout_shared, r51, r22);
  };
  FlushSumShared<2, float>(out_focal_and_extra_precond_diag,
                           4 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r22 = 0.00000000000000000e+00;
    r102 = r5 * r67;
    r102 = r102 * r71;
    r102 = r102 * r9;
    r102 = r102 * r129;
    r39 = r5 * r67;
    r39 = r39 * r71;
    r39 = r39 * r119;
    r88 = r5 * r67;
    r88 = r88 * r71;
    r88 = r88 * r93;
    WriteSum4<float, float>((float *)inout_shared, r22, r102, r39, r88);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           0 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r88 = r67 * r65;
    r88 = r88 * r104;
    r104 = r6 * r67;
    r104 = r104 * r77;
    r104 = r104 * r9;
    r104 = r104 * r129;
    r129 = r6 * r67;
    r129 = r129 * r77;
    r129 = r129 * r119;
    r119 = r6 * r67;
    r119 = r119 * r77;
    r119 = r119 * r93;
    WriteSum4<float, float>((float *)inout_shared, r88, r104, r129, r119);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           4 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r67 = r6 * r67;
    r67 = r67 * r77;
    r67 = r67 * r65;
    r65 = r68 * r5;
    r65 = r65 * r71;
    r65 = fmaf(r93, r65, r93 * r50);
    r11 = fmaf(r11, r38, r11 * r50);
    WriteSum4<float, float>((float *)inout_shared, r67, r65, r165, r11);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           8 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r164 = fmaf(r38, r164, r50 * r164);
    WriteSum3<float, float>((float *)inout_shared, r11, r51, r164);
  };
  FlushSumShared<3, float>(out_focal_and_extra_precond_tril,
                           12 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r164 = r30 * r53;
    r164 = r164 * r6;
    r51 = r30 * r27;
    r11 = r30 * r53;
    r11 = fmaf(r6, r11, r5 * r51);
    r51 = r30 * r36;
    r11 = fmaf(r7, r51, r11);
    r51 = r11 * r1;
    r51 = fmaf(r61, r51, r60 * r164);
    r164 = r30 * r27;
    r164 = r164 * r5;
    r51 = fmaf(r60, r164, r51);
    r51 = fmaf(r11, r118, r51);
    r164 = fmaf(r36, r64, r11 * r123);
    r164 = fmaf(r51, r113, r164 * r58);
    r38 = fmaf(r164, r112, r51 * r124);
    r50 = r0 * r11;
    r50 = r50 * r52;
    r38 = fmaf(r74, r50, r38);
    r165 = r72 * r164;
    r65 = r0 * r0;
    r67 = r0 * r0;
    r93 = r76 * r164;
    r93 = fmaf(r127, r93, r164 * r128);
    r119 = r73 * r164;
    r119 = fmaf(r127, r119, r93 * r67);
    r65 = fmaf(r119, r65, r127 * r165);
    r165 = r65 * r71;
    r38 = fmaf(r131, r165, r38);
    r119 = r68 * r27;
    r119 = r119 * r66;
    r38 = fmaf(r70, r119, r38);
    r119 = r51 * r77;
    r165 = r164 * r64;
    r165 = r165 * r70;
    r165 = r165 * r111;
    r165 = fmaf(r77, r165, r122 * r119);
    r119 = r69 * r53;
    r119 = r119 * r66;
    r165 = fmaf(r70, r119, r165);
    r50 = r0 * r11;
    r50 = r50 * r70;
    r50 = r50 * r77;
    r165 = fmaf(r52, r50, r165);
    r165 = fmaf(r65, r125, r165);
    r50 = r30 * r26;
    r119 = r30 * r63;
    r119 = fmaf(r7, r119, r6 * r50);
    r50 = r30 * r35;
    r119 = fmaf(r5, r50, r119);
    r50 = r0 * r119;
    r50 = r50 * r52;
    r67 = r30 * r26;
    r67 = r67 * r6;
    r93 = r119 * r1;
    r93 = fmaf(r61, r93, r60 * r67);
    r67 = r30 * r35;
    r67 = r67 * r5;
    r93 = fmaf(r60, r67, r93);
    r93 = fmaf(r119, r118, r93);
    r50 = fmaf(r93, r124, r74 * r50);
    r67 = r0 * r0;
    r129 = r0 * r0;
    r104 = fmaf(r119, r123, r63 * r64);
    r104 = fmaf(r93, r113, r104 * r58);
    r88 = r76 * r104;
    r88 = fmaf(r127, r88, r104 * r128);
    r9 = r73 * r104;
    r9 = fmaf(r127, r9, r88 * r129);
    r129 = r72 * r104;
    r129 = fmaf(r127, r129, r9 * r67);
    r67 = r129 * r71;
    r50 = fmaf(r131, r67, r50);
    r9 = r68 * r35;
    r9 = r9 * r66;
    r50 = fmaf(r70, r9, r50);
    r50 = fmaf(r104, r112, r50);
    r9 = r69 * r26;
    r9 = r9 * r66;
    r9 = fmaf(r70, r9, r129 * r125);
    r67 = r93 * r77;
    r9 = fmaf(r122, r67, r9);
    r88 = r104 * r64;
    r88 = r88 * r70;
    r88 = r88 * r111;
    r9 = fmaf(r77, r88, r9);
    r39 = r0 * r119;
    r39 = r39 * r70;
    r39 = r39 * r77;
    r9 = fmaf(r52, r39, r9);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r38,
        r165, r50, r9);
    r39 = r0 * r0;
    r88 = r30 * r37;
    r67 = r30 * r29;
    r67 = fmaf(r7, r67, r5 * r88);
    r88 = r30 * r59;
    r67 = fmaf(r6, r88, r67);
    r123 = fmaf(r29, r64, r67 * r123);
    r88 = r67 * r1;
    r102 = r30 * r37;
    r102 = r102 * r5;
    r102 = fmaf(r60, r102, r61 * r88);
    r88 = r30 * r59;
    r88 = r88 * r6;
    r102 = fmaf(r60, r88, r102);
    r102 = fmaf(r67, r118, r102);
    r113 = fmaf(r102, r113, r123 * r58);
    r58 = r73 * r113;
    r123 = r0 * r0;
    r118 = r76 * r113;
    r128 = fmaf(r113, r128, r127 * r118);
    r123 = fmaf(r128, r123, r127 * r58);
    r58 = r72 * r113;
    r58 = fmaf(r127, r58, r123 * r39);
    r39 = r58 * r71;
    r127 = r0 * r67;
    r127 = r127 * r52;
    r127 = fmaf(r74, r127, r131 * r39);
    r39 = r68 * r37;
    r39 = r39 * r66;
    r127 = fmaf(r70, r39, r127);
    r127 = fmaf(r102, r124, r127);
    r127 = fmaf(r113, r112, r127);
    r112 = r102 * r77;
    r39 = r113 * r64;
    r39 = r39 * r70;
    r39 = r39 * r111;
    r39 = fmaf(r77, r39, r122 * r112);
    r112 = r0 * r67;
    r112 = r112 * r70;
    r112 = r112 * r77;
    r39 = fmaf(r52, r112, r39);
    r52 = r69 * r59;
    r52 = r52 * r66;
    r39 = fmaf(r70, r52, r39);
    r39 = fmaf(r58, r125, r39);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r127, r39);
    r125 = r4 * r3;
    r52 = r4 * r2;
    r52 = fmaf(r38, r52, r165 * r125);
    r125 = r4 * r3;
    r112 = r4 * r2;
    r112 = fmaf(r50, r112, r9 * r125);
    r125 = r4 * r3;
    r122 = r4 * r2;
    r122 = fmaf(r127, r122, r39 * r125);
    WriteSum3<float, float>((float *)inout_shared, r52, r112, r122);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r122 = fmaf(r38, r38, r165 * r165);
    r112 = fmaf(r50, r50, r9 * r9);
    r52 = fmaf(r127, r127, r39 * r39);
    WriteSum3<float, float>((float *)inout_shared, r122, r112, r52);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r52 = fmaf(r38, r50, r165 * r9);
    r165 = fmaf(r165, r39, r38 * r127);
    r39 = fmaf(r9, r39, r50 * r127);
    WriteSum3<float, float>((float *)inout_shared, r52, r165, r39);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
}

void OpencvFisheyeRigSplitFixedPrincipalPointResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc,
    SharedIndex *focal_and_extra_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *principal_point,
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
  OpencvFisheyeRigSplitFixedPrincipalPointResJacFirstKernel<<<n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, sensor_from_rig_indices, focal_and_extra,
      focal_and_extra_num_alloc, focal_and_extra_indices, point,
      point_num_alloc, point_indices, pixel, pixel_num_alloc, principal_point,
      principal_point_num_alloc, out_res, out_res_num_alloc, out_rTr,
      out_pose_jac, out_pose_jac_num_alloc, out_pose_njtr,
      out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, out_sensor_from_rig_jac,
      out_sensor_from_rig_jac_num_alloc, out_sensor_from_rig_njtr,
      out_sensor_from_rig_njtr_num_alloc, out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, out_focal_and_extra_jac,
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