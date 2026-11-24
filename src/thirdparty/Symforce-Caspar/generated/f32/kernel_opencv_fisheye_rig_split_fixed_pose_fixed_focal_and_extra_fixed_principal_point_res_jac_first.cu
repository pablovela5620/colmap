#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
        float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
        float *principal_point, unsigned int principal_point_num_alloc,
        float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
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
      r117, r118, r119, r120, r121;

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
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r13,
                       r14, r15, r16);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(pose, 0 * pose_num_alloc,
                                         global_thread_idx, r17, r18, r19, r20);
    r21 = r16 * r19;
    r22 = r13 * r18;
    r23 = r21 + r22;
    r24 = r14 * r17;
    r23 = fmaf(r4, r24, r23);
    r25 = r15 * r20;
    r23 = r23 + r25;
    r24 = r12 * r23;
    r24 = r24 * r23;
    r26 = r11 + r24;
    r27 = r13 * r19;
    r27 = fmaf(r4, r27, r16 * r18);
    r27 = fmaf(r14, r20, r27);
    r27 = fmaf(r15, r17, r27);
    r28 = r27 * r27;
    r28 = r12 * r28;
    r26 = r26 + r28;
    r5 = fmaf(r8, r26, r5);
    r29 = 2.00000000000000000e+00;
    r30 = r29 * r27;
    r31 = fmaf(r13, r20, r16 * r17);
    r32 = r15 * r18;
    r31 = fmaf(r4, r32, r31);
    r31 = fmaf(r14, r19, r31);
    r30 = r30 * r31;
    r32 = fmaf(r14, r18, r13 * r17);
    r32 = fmaf(r15, r19, r32);
    r32 = fmaf(r4, r32, r16 * r20);
    r33 = r12 * r32;
    r34 = fmaf(r23, r33, r30);
    r35 = r23 * r29;
    r35 = r35 * r31;
    r36 = r29 * r27;
    r36 = fmaf(r32, r36, r35);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r37, r38, r39);
    r40 = r13 * r15;
    r40 = r40 * r29;
    r41 = r14 * r16;
    r41 = r41 * r29;
    r42 = r40 + r41;
    r43 = r15 * r16;
    r43 = r43 * r12;
    r44 = r13 * r14;
    r44 = r44 * r29;
    r45 = r43 + r44;
    r46 = r15 * r15;
    r46 = r46 * r12;
    r47 = r14 * r14;
    r48 = fmaf(r12, r47, r11);
    r49 = r46 + r48;
    r5 = fmaf(r9, r34, r5);
    r5 = fmaf(r10, r36, r5);
    r5 = fmaf(r39, r42, r5);
    r5 = fmaf(r38, r45, r5);
    r5 = fmaf(r37, r49, r5);
    r49 = r5 * r5;
    r50 = fmaf(r5, r5, r0);
    r51 = r23 * r29;
    r51 = fmaf(r32, r51, r30);
    r6 = fmaf(r8, r51, r6);
    r30 = r15 * r16;
    r30 = r30 * r29;
    r44 = r44 + r30;
    r46 = r11 + r46;
    r52 = r13 * r13;
    r52 = r52 * r12;
    r46 = r46 + r52;
    r53 = r14 * r15;
    r53 = r53 * r29;
    r54 = r13 * r16;
    r54 = r54 * r12;
    r55 = r53 + r54;
    r56 = r23 * r29;
    r56 = r56 * r27;
    r57 = fmaf(r31, r33, r56);
    r24 = r11 + r24;
    r58 = r31 * r31;
    r58 = r12 * r58;
    r24 = r24 + r58;
    r6 = fmaf(r37, r44, r6);
    r6 = fmaf(r38, r46, r6);
    r6 = fmaf(r39, r55, r6);
    r6 = fmaf(r10, r57, r6);
    r6 = fmaf(r9, r24, r6);
    r35 = fmaf(r27, r33, r35);
    r7 = fmaf(r8, r35, r7);
    r46 = r14 * r16;
    r46 = r46 * r12;
    r40 = r40 + r46;
    r48 = r52 + r48;
    r52 = r13 * r16;
    r52 = r52 * r29;
    r53 = r53 + r52;
    r59 = r29 * r31;
    r59 = fmaf(r32, r59, r56);
    r28 = r11 + r28;
    r28 = r28 + r58;
    r7 = fmaf(r37, r40, r7);
    r7 = fmaf(r39, r48, r7);
    r7 = fmaf(r38, r53, r7);
    r7 = fmaf(r9, r59, r7);
    r7 = fmaf(r10, r28, r7);
    r50 = fmaf(r6, r6, r50);
    r50 = fmaf(r7, r7, r50);
    r48 = 1.0 / r50;
    r49 = fmaf(r48, r49, r0);
    r58 = r6 * r6;
    r49 = fmaf(r48, r58, r49);
    r58 = sqrtf(r49);
    r56 = rsqrtf(r50);
    r60 = r7 * r56;
    r0 = copysignf(r0, r60);
    r60 = r0 + r60;
    r0 = atan2f(r58, r60);
    r61 = r0 * r0;
    ReadIdx4<1024, float, float, float4>(focal_and_extra,
                                         0 * focal_and_extra_num_alloc,
                                         global_thread_idx, r62, r63, r64, r65);
    r66 = r0 * r0;
    r67 = r0 * r0;
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         4 * focal_and_extra_num_alloc,
                                         global_thread_idx, r68, r69);
    r70 = r69 * r0;
    r70 = fmaf(r0, r70, r68);
    r67 = fmaf(r70, r67, r65);
    r66 = fmaf(r67, r66, r64);
    r61 = fmaf(r66, r61, r11);
    r11 = r0 * r61;
    r64 = rsqrtf(r49);
    r65 = r56 * r64;
    r68 = r62 * r5;
    r71 = r65 * r68;
    r2 = fmaf(r11, r71, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r11 * r65;
    r72 = r63 * r6;
    r3 = fmaf(r72, r1, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r1 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r1 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r1 = r0 * r0;
    r73 = r0 * r0;
    r74 = 5.00000000000000000e-01;
    r75 = r74 * r64;
    r76 = 1.0 / r60;
    r75 = r75 * r76;
    r76 = r29 * r5;
    r77 = r29 * r27;
    r78 = r13 * r20;
    r79 = -5.00000000000000000e-01;
    r78 = r78 * r79;
    r80 = r14 * r19;
    r80 = fmaf(r74, r80, r78);
    r81 = r16 * r17;
    r82 = r15 * r18;
    r82 = r82 * r79;
    r81 = fmaf(r79, r81, r82);
    r80 = r80 + r81;
    r83 = r29 * r32;
    r84 = r79 * r22;
    r85 = fmaf(r74, r25, r84);
    r86 = r14 * r17;
    r86 = r86 * r79;
    r87 = fmaf(r79, r21, r86);
    r85 = r85 + r87;
    r83 = fmaf(r85, r83, r80 * r77);
    r77 = r23 * r29;
    r88 = r13 * r17;
    r89 = r15 * r19;
    r89 = r89 * r74;
    r88 = fmaf(r79, r88, r89);
    r90 = r16 * r20;
    r90 = r90 * r74;
    r91 = r14 * r18;
    r91 = fmaf(r74, r91, r90);
    r88 = r88 + r91;
    r92 = r29 * r31;
    r93 = r16 * r18;
    r94 = r15 * r17;
    r94 = r94 * r79;
    r93 = fmaf(r74, r93, r94);
    r95 = r13 * r19;
    r95 = r95 * r79;
    r96 = r14 * r20;
    r96 = fmaf(r79, r96, r95);
    r93 = r93 + r96;
    r92 = fmaf(r93, r92, r88 * r77);
    r83 = r83 + r92;
    r42 = fmaf(r38, r42, r10 * r83);
    r83 = r13 * r14;
    r83 = r83 * r12;
    r30 = r30 + r83;
    r77 = r27 * r85;
    r97 = -4.00000000000000000e+00;
    r77 = r77 * r97;
    r98 = r23 * r97;
    r99 = r93 * r98;
    r100 = r77 + r99;
    r101 = r12 * r23;
    r101 = fmaf(r93, r33, r80 * r101);
    r102 = r29 * r27;
    r103 = r29 * r31;
    r103 = fmaf(r85, r103, r88 * r102);
    r101 = r101 + r103;
    r42 = fmaf(r39, r30, r42);
    r42 = fmaf(r8, r100, r42);
    r42 = fmaf(r9, r101, r42);
    r76 = r76 * r42;
    r101 = r29 * r5;
    r100 = r29 * r6;
    r30 = r31 * r88;
    r30 = r30 * r97;
    r99 = r30 + r99;
    r102 = r12 * r31;
    r102 = fmaf(r88, r33, r80 * r102);
    r104 = r29 * r27;
    r105 = r23 * r29;
    r105 = fmaf(r85, r105, r93 * r104);
    r102 = r102 + r105;
    r102 = fmaf(r10, r102, r9 * r99);
    r99 = r15 * r15;
    r104 = r16 * r16;
    r104 = r104 * r4;
    r106 = r99 + r104;
    r107 = r13 * r13;
    r108 = r4 * r47;
    r109 = r107 + r108;
    r110 = r106 + r109;
    r111 = r23 * r29;
    r112 = r29 * r32;
    r112 = fmaf(r93, r112, r80 * r111);
    r112 = r112 + r103;
    r102 = fmaf(r39, r110, r102);
    r102 = fmaf(r38, r55, r102);
    r102 = fmaf(r8, r112, r102);
    r100 = fmaf(r102, r100, r42 * r101);
    r101 = r29 * r7;
    r112 = r29 * r31;
    r55 = r29 * r32;
    r55 = fmaf(r88, r55, r80 * r112);
    r55 = r55 + r105;
    r105 = r12 * r27;
    r85 = fmaf(r85, r33, r80 * r105);
    r85 = r85 + r92;
    r85 = fmaf(r8, r85, r9 * r55);
    r108 = r99 + r108;
    r99 = r16 * r16;
    r55 = r13 * r13;
    r55 = r55 * r4;
    r92 = r99 + r55;
    r108 = r108 + r92;
    r105 = r14 * r15;
    r105 = r105 * r12;
    r54 = r54 + r105;
    r30 = r77 + r30;
    r85 = fmaf(r38, r108, r85);
    r85 = fmaf(r39, r54, r85);
    r85 = fmaf(r10, r30, r85);
    r100 = fmaf(r85, r101, r100);
    r101 = r5 * r5;
    r30 = r50 * r50;
    r54 = 1.0 / r30;
    r108 = r4 * r54;
    r101 = r101 * r108;
    r76 = fmaf(r100, r101, r48 * r76);
    r77 = r6 * r6;
    r77 = r77 * r108;
    r108 = r29 * r6;
    r108 = r108 * r102;
    r76 = fmaf(r48, r108, r76);
    r76 = fmaf(r100, r77, r76);
    r60 = r60 * r60;
    r108 = 1.0 / r60;
    r108 = r58 * r108;
    r58 = r4 * r108;
    r80 = r7 * r79;
    r30 = r50 * r30;
    r30 = rsqrtf(r30);
    r80 = r80 * r100;
    r85 = fmaf(r85, r56, r30 * r80);
    r85 = fmaf(r85, r58, r76 * r75);
    r80 = r70 * r85;
    r50 = r29 * r0;
    r112 = r60 + r49;
    r112 = 1.0 / r112;
    r60 = r112 * r60;
    r50 = r50 * r60;
    r112 = r69 * r0;
    r112 = r112 * r0;
    r112 = r112 * r50;
    r80 = fmaf(r85, r112, r50 * r80);
    r88 = r67 * r85;
    r88 = fmaf(r50, r88, r80 * r73);
    r73 = r66 * r85;
    r73 = fmaf(r50, r73, r88 * r1);
    r1 = r0 * r73;
    r88 = r49 * r49;
    r88 = r49 * r88;
    r88 = rsqrtf(r88);
    r88 = r56 * r88;
    r49 = r79 * r11;
    r88 = r88 * r49;
    r80 = r68 * r88;
    r1 = fmaf(r76, r80, r71 * r1);
    r110 = r100 * r68;
    r64 = r64 * r30;
    r49 = r49 * r64;
    r1 = fmaf(r49, r110, r1);
    r103 = r61 * r85;
    r103 = r103 * r60;
    r1 = fmaf(r71, r103, r1);
    r111 = r62 * r42;
    r111 = r111 * r11;
    r1 = fmaf(r65, r111, r1);
    r111 = r61 * r60;
    r111 = r111 * r65;
    r111 = r111 * r72;
    r103 = r0 * r73;
    r103 = r103 * r65;
    r103 = fmaf(r72, r103, r85 * r111);
    r110 = r100 * r72;
    r103 = fmaf(r49, r110, r103);
    r93 = r76 * r72;
    r103 = fmaf(r88, r93, r103);
    r113 = r63 * r102;
    r113 = r113 * r11;
    r103 = fmaf(r65, r113, r103);
    r113 = r0 * r0;
    r93 = r0 * r0;
    r110 = r29 * r31;
    r114 = r16 * r18;
    r114 = r114 * r79;
    r115 = r15 * r17;
    r115 = fmaf(r74, r115, r114);
    r115 = r115 + r96;
    r96 = r29 * r32;
    r84 = r86 + r84;
    r25 = r79 * r25;
    r84 = fmaf(r74, r21, r84);
    r84 = r84 + r25;
    r96 = fmaf(r84, r96, r115 * r110);
    r110 = r23 * r29;
    r89 = r90 + r89;
    r90 = r13 * r17;
    r90 = r90 * r74;
    r21 = r14 * r18;
    r89 = fmaf(r79, r21, r89);
    r89 = r89 + r90;
    r21 = r29 * r27;
    r86 = r13 * r20;
    r116 = r14 * r19;
    r116 = r116 * r79;
    r86 = fmaf(r74, r86, r116);
    r86 = r86 + r81;
    r21 = fmaf(r86, r21, r89 * r110);
    r96 = r96 + r21;
    r110 = r12 * r27;
    r110 = fmaf(r89, r33, r115 * r110);
    r81 = r23 * r29;
    r117 = r29 * r31;
    r117 = fmaf(r86, r117, r84 * r81);
    r110 = r110 + r117;
    r110 = fmaf(r8, r110, r9 * r96);
    r104 = r107 + r104;
    r107 = r15 * r15;
    r107 = r107 * r4;
    r96 = r47 + r107;
    r104 = r104 + r96;
    r81 = r27 * r97;
    r81 = r81 * r89;
    r118 = r31 * r97;
    r118 = r118 * r84;
    r119 = r81 + r118;
    r110 = fmaf(r39, r40, r110);
    r110 = fmaf(r37, r104, r110);
    r110 = fmaf(r10, r119, r110);
    r119 = r7 * r79;
    r104 = r29 * r7;
    r40 = r29 * r5;
    r120 = r29 * r27;
    r121 = r29 * r32;
    r121 = fmaf(r89, r121, r115 * r120);
    r121 = r121 + r117;
    r117 = r13 * r15;
    r117 = r117 * r12;
    r46 = r46 + r117;
    r46 = fmaf(r37, r46, r10 * r121);
    r107 = r99 + r107;
    r107 = r107 + r109;
    r109 = r86 * r98;
    r81 = r81 + r109;
    r99 = r12 * r23;
    r99 = fmaf(r86, r33, r115 * r99);
    r121 = r29 * r31;
    r120 = r29 * r27;
    r120 = fmaf(r84, r120, r89 * r121);
    r99 = r99 + r120;
    r46 = fmaf(r39, r107, r46);
    r46 = fmaf(r8, r81, r46);
    r46 = fmaf(r9, r99, r46);
    r40 = fmaf(r46, r40, r110 * r104);
    r104 = r29 * r6;
    r99 = r12 * r31;
    r84 = fmaf(r84, r33, r115 * r99);
    r84 = r84 + r21;
    r44 = fmaf(r39, r44, r10 * r84);
    r105 = r52 + r105;
    r52 = r23 * r29;
    r39 = r29 * r32;
    r39 = fmaf(r86, r39, r115 * r52);
    r39 = r39 + r120;
    r109 = r118 + r109;
    r44 = fmaf(r37, r105, r44);
    r44 = fmaf(r8, r39, r44);
    r44 = fmaf(r9, r109, r44);
    r40 = fmaf(r44, r104, r40);
    r119 = r119 * r40;
    r119 = fmaf(r30, r119, r110 * r56);
    r110 = r29 * r5;
    r110 = r110 * r46;
    r110 = fmaf(r40, r77, r48 * r110);
    r104 = r29 * r6;
    r104 = r104 * r44;
    r110 = fmaf(r48, r104, r110);
    r110 = fmaf(r40, r101, r110);
    r119 = fmaf(r110, r75, r119 * r58);
    r104 = r70 * r119;
    r104 = fmaf(r119, r112, r50 * r104);
    r109 = r67 * r119;
    r109 = fmaf(r50, r109, r104 * r93);
    r93 = r66 * r119;
    r93 = fmaf(r50, r93, r109 * r113);
    r113 = r0 * r93;
    r109 = r62 * r46;
    r109 = r109 * r11;
    r109 = fmaf(r65, r109, r71 * r113);
    r113 = r40 * r68;
    r109 = fmaf(r49, r113, r109);
    r104 = r61 * r119;
    r104 = r104 * r60;
    r109 = fmaf(r71, r104, r109);
    r109 = fmaf(r110, r80, r109);
    r104 = r0 * r93;
    r104 = r104 * r65;
    r113 = r63 * r44;
    r113 = r113 * r11;
    r113 = fmaf(r65, r113, r72 * r104);
    r104 = r40 * r72;
    r113 = fmaf(r49, r104, r113);
    r39 = r110 * r72;
    r113 = fmaf(r88, r39, r113);
    r113 = fmaf(r119, r111, r113);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r1, r103, r109, r113);
    r39 = r29 * r7;
    r104 = r31 * r97;
    r94 = r95 + r94;
    r95 = r14 * r20;
    r94 = fmaf(r74, r95, r94);
    r94 = r94 + r114;
    r104 = r104 * r94;
    r97 = r27 * r97;
    r82 = r78 + r82;
    r78 = r16 * r17;
    r82 = fmaf(r74, r78, r82);
    r82 = r82 + r116;
    r97 = r97 * r82;
    r78 = r104 + r97;
    r116 = r29 * r31;
    r22 = fmaf(r74, r22, r25);
    r22 = r22 + r87;
    r87 = r29 * r32;
    r87 = fmaf(r94, r87, r22 * r116);
    r116 = r29 * r27;
    r74 = r15 * r19;
    r74 = fmaf(r79, r74, r90);
    r74 = r74 + r91;
    r91 = r23 * r29;
    r91 = fmaf(r82, r91, r74 * r116);
    r87 = r87 + r91;
    r87 = fmaf(r9, r87, r10 * r78);
    r117 = r41 + r117;
    r41 = r12 * r27;
    r41 = fmaf(r82, r33, r22 * r41);
    r78 = r29 * r31;
    r116 = r23 * r29;
    r116 = fmaf(r94, r116, r74 * r78);
    r41 = r41 + r116;
    r87 = fmaf(r38, r117, r87);
    r87 = fmaf(r37, r53, r87);
    r87 = fmaf(r8, r41, r87);
    r41 = r29 * r5;
    r53 = r12 * r23;
    r53 = fmaf(r74, r33, r22 * r53);
    r117 = r29 * r27;
    r78 = r29 * r31;
    r78 = fmaf(r82, r78, r94 * r117);
    r53 = r53 + r78;
    r98 = r74 * r98;
    r97 = r97 + r98;
    r97 = fmaf(r8, r97, r9 * r53);
    r55 = r47 + r55;
    r55 = r55 + r106;
    r106 = r29 * r27;
    r47 = r29 * r32;
    r47 = fmaf(r82, r47, r22 * r106);
    r47 = r47 + r116;
    r97 = fmaf(r37, r45, r97);
    r97 = fmaf(r38, r55, r97);
    r97 = fmaf(r10, r47, r97);
    r41 = fmaf(r97, r41, r87 * r39);
    r39 = r29 * r6;
    r98 = r104 + r98;
    r104 = r23 * r29;
    r47 = r29 * r32;
    r47 = fmaf(r74, r47, r22 * r104);
    r47 = r47 + r78;
    r47 = fmaf(r8, r47, r9 * r98);
    r8 = r12 * r31;
    r33 = fmaf(r94, r33, r22 * r8);
    r33 = r33 + r91;
    r83 = r43 + r83;
    r96 = r92 + r96;
    r47 = fmaf(r10, r33, r47);
    r47 = fmaf(r38, r83, r47);
    r47 = fmaf(r37, r96, r47);
    r41 = fmaf(r47, r39, r41);
    r39 = r29 * r5;
    r39 = r39 * r97;
    r39 = fmaf(r48, r39, r41 * r101);
    r96 = r29 * r6;
    r96 = r96 * r47;
    r39 = fmaf(r48, r96, r39);
    r39 = fmaf(r41, r77, r39);
    r96 = r7 * r79;
    r96 = r96 * r41;
    r96 = fmaf(r30, r96, r87 * r56);
    r96 = fmaf(r96, r58, r39 * r75);
    r87 = r66 * r96;
    r37 = r0 * r0;
    r83 = r67 * r96;
    r38 = r0 * r0;
    r33 = r70 * r96;
    r33 = fmaf(r50, r33, r96 * r112);
    r38 = fmaf(r33, r38, r50 * r83);
    r37 = fmaf(r38, r37, r50 * r87);
    r87 = r0 * r37;
    r38 = r62 * r97;
    r38 = r38 * r11;
    r38 = fmaf(r65, r38, r71 * r87);
    r87 = r41 * r68;
    r38 = fmaf(r49, r87, r38);
    r83 = r61 * r96;
    r83 = r83 * r60;
    r38 = fmaf(r71, r83, r38);
    r38 = fmaf(r39, r80, r38);
    r83 = r39 * r72;
    r83 = fmaf(r96, r111, r88 * r83);
    r87 = r63 * r47;
    r87 = r87 * r11;
    r83 = fmaf(r65, r87, r83);
    r33 = r41 * r72;
    r83 = fmaf(r49, r33, r83);
    r10 = r0 * r37;
    r10 = r10 * r65;
    r83 = fmaf(r72, r10, r83);
    r10 = r62 * r11;
    r33 = r4 * r5;
    r33 = r33 * r11;
    r33 = r33 * r68;
    r33 = fmaf(r64, r33, r65 * r10);
    r10 = r12 * r5;
    r10 = r10 * r6;
    r10 = r10 * r6;
    r87 = r29 * r5;
    r87 = fmaf(r48, r87, r54 * r10);
    r10 = r12 * r5;
    r10 = r10 * r5;
    r10 = r10 * r5;
    r87 = fmaf(r54, r10, r87);
    r10 = r5 * r7;
    r10 = r10 * r30;
    r10 = fmaf(r87, r75, r108 * r10);
    r92 = r61 * r10;
    r92 = r92 * r60;
    r33 = fmaf(r71, r92, r33);
    r43 = r66 * r10;
    r91 = r0 * r0;
    r94 = r67 * r10;
    r8 = r0 * r0;
    r22 = r70 * r10;
    r22 = fmaf(r10, r112, r50 * r22);
    r8 = fmaf(r22, r8, r50 * r94);
    r91 = fmaf(r8, r91, r50 * r43);
    r43 = r0 * r91;
    r33 = fmaf(r71, r43, r33);
    r33 = fmaf(r87, r80, r33);
    r43 = r4 * r5;
    r43 = r43 * r11;
    r43 = r43 * r72;
    r92 = r87 * r72;
    r92 = fmaf(r88, r92, r64 * r43);
    r43 = r0 * r91;
    r43 = r43 * r65;
    r92 = fmaf(r72, r43, r92);
    r92 = fmaf(r10, r111, r92);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r38, r83, r33, r92);
    r43 = r4 * r6;
    r43 = r43 * r11;
    r43 = r43 * r68;
    r8 = r12 * r5;
    r8 = r8 * r5;
    r8 = r8 * r6;
    r94 = r12 * r6;
    r94 = r94 * r6;
    r94 = r94 * r6;
    r94 = fmaf(r54, r94, r54 * r8);
    r8 = r29 * r6;
    r94 = fmaf(r48, r8, r94);
    r43 = fmaf(r94, r80, r64 * r43);
    r8 = r0 * r0;
    r22 = r0 * r0;
    r98 = r6 * r7;
    r98 = r98 * r30;
    r98 = fmaf(r94, r75, r108 * r98);
    r108 = r70 * r98;
    r108 = fmaf(r50, r108, r98 * r112);
    r9 = r67 * r98;
    r9 = fmaf(r50, r9, r108 * r22);
    r22 = r66 * r98;
    r22 = fmaf(r50, r22, r9 * r8);
    r8 = r0 * r22;
    r43 = fmaf(r71, r8, r43);
    r9 = r61 * r98;
    r9 = r9 * r60;
    r43 = fmaf(r71, r9, r43);
    r9 = r63 * r11;
    r8 = r4 * r6;
    r8 = r8 * r11;
    r8 = r8 * r72;
    r8 = fmaf(r64, r8, r65 * r9);
    r9 = r94 * r72;
    r8 = fmaf(r88, r9, r8);
    r108 = r0 * r22;
    r108 = r108 * r65;
    r8 = fmaf(r72, r108, r8);
    r8 = fmaf(r98, r111, r8);
    r108 = r12 * r6;
    r108 = r108 * r6;
    r108 = r108 * r7;
    r9 = r12 * r5;
    r9 = r9 * r5;
    r9 = r9 * r7;
    r9 = fmaf(r54, r9, r54 * r108);
    r108 = r4 * r7;
    r108 = r108 * r7;
    r108 = fmaf(r30, r108, r56);
    r108 = fmaf(r108, r58, r9 * r75);
    r54 = r61 * r108;
    r54 = r54 * r60;
    r54 = fmaf(r71, r54, r9 * r80);
    r78 = r4 * r7;
    r78 = r78 * r11;
    r78 = r78 * r64;
    r64 = r66 * r108;
    r104 = r0 * r0;
    r74 = r67 * r108;
    r55 = r0 * r0;
    r45 = r70 * r108;
    r45 = fmaf(r50, r45, r108 * r112);
    r55 = fmaf(r45, r55, r50 * r74);
    r104 = fmaf(r55, r104, r50 * r64);
    r64 = r0 * r104;
    r54 = fmaf(r71, r64, r54);
    r54 = fmaf(r68, r78, r54);
    r78 = fmaf(r108, r111, r72 * r78);
    r64 = r0 * r104;
    r64 = r64 * r65;
    r78 = fmaf(r72, r64, r78);
    r55 = r9 * r72;
    r78 = fmaf(r88, r55, r78);
    WriteIdx4<1024, float, float, float4>(out_sensor_from_rig_jac,
                                          8 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r43, r8, r54, r78);
    r55 = r4 * r3;
    r64 = r4 * r2;
    r64 = fmaf(r1, r64, r103 * r55);
    r55 = r4 * r2;
    r74 = r4 * r3;
    r74 = fmaf(r113, r74, r109 * r55);
    r55 = r4 * r2;
    r45 = r4 * r3;
    r45 = fmaf(r83, r45, r38 * r55);
    r55 = r4 * r2;
    r116 = r4 * r3;
    r116 = fmaf(r92, r116, r33 * r55);
    WriteSum4<float, float>((float *)inout_shared, r64, r74, r45, r116);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r116 = r4 * r3;
    r45 = r4 * r2;
    r45 = fmaf(r43, r45, r8 * r116);
    r116 = r4 * r3;
    r74 = r4 * r2;
    r74 = fmaf(r54, r74, r78 * r116);
    WriteSum2<float, float>((float *)inout_shared, r45, r74);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r74 = fmaf(r103, r103, r1 * r1);
    r45 = fmaf(r113, r113, r109 * r109);
    r116 = fmaf(r83, r83, r38 * r38);
    r64 = fmaf(r92, r92, r33 * r33);
    WriteSum4<float, float>((float *)inout_shared, r74, r45, r116, r64);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r64 = fmaf(r8, r8, r43 * r43);
    r116 = fmaf(r54, r54, r78 * r78);
    WriteSum2<float, float>((float *)inout_shared, r64, r116);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r116 = fmaf(r103, r113, r1 * r109);
    r64 = fmaf(r1, r38, r103 * r83);
    r45 = fmaf(r103, r92, r1 * r33);
    r74 = fmaf(r103, r8, r1 * r43);
    WriteSum4<float, float>((float *)inout_shared, r116, r64, r45, r74);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r1 = fmaf(r1, r54, r103 * r78);
    r103 = fmaf(r113, r83, r109 * r38);
    r74 = fmaf(r109, r33, r113 * r92);
    r45 = fmaf(r109, r43, r113 * r8);
    WriteSum4<float, float>((float *)inout_shared, r1, r103, r74, r45);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r113 = fmaf(r113, r78, r109 * r54);
    r109 = fmaf(r38, r33, r83 * r92);
    r45 = fmaf(r83, r8, r38 * r43);
    r83 = fmaf(r83, r78, r38 * r54);
    WriteSum4<float, float>((float *)inout_shared, r113, r109, r45, r83);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r83 = fmaf(r33, r43, r92 * r8);
    r92 = fmaf(r92, r78, r33 * r54);
    r78 = fmaf(r8, r78, r43 * r54);
    WriteSum3<float, float>((float *)inout_shared, r83, r92, r78);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r78 = r29 * r51;
    r78 = r78 * r6;
    r92 = r29 * r26;
    r83 = r29 * r51;
    r83 = fmaf(r6, r83, r5 * r92);
    r92 = r29 * r35;
    r83 = fmaf(r7, r92, r83);
    r78 = fmaf(r83, r77, r48 * r78);
    r92 = r29 * r26;
    r92 = r92 * r5;
    r78 = fmaf(r48, r92, r78);
    r78 = fmaf(r83, r101, r78);
    r92 = r7 * r79;
    r92 = r92 * r83;
    r92 = fmaf(r35, r56, r30 * r92);
    r92 = fmaf(r78, r75, r92 * r58);
    r8 = r61 * r92;
    r8 = r8 * r60;
    r8 = fmaf(r71, r8, r78 * r80);
    r54 = r83 * r68;
    r8 = fmaf(r49, r54, r8);
    r43 = r66 * r92;
    r33 = r0 * r0;
    r45 = r0 * r0;
    r109 = r70 * r92;
    r109 = fmaf(r50, r109, r92 * r112);
    r113 = r67 * r92;
    r113 = fmaf(r50, r113, r109 * r45);
    r33 = fmaf(r113, r33, r50 * r43);
    r43 = r0 * r33;
    r8 = fmaf(r71, r43, r8);
    r113 = r62 * r26;
    r113 = r113 * r11;
    r8 = fmaf(r65, r113, r8);
    r113 = r78 * r72;
    r113 = fmaf(r92, r111, r88 * r113);
    r43 = r63 * r51;
    r43 = r43 * r11;
    r113 = fmaf(r65, r43, r113);
    r54 = r0 * r33;
    r54 = r54 * r65;
    r113 = fmaf(r72, r54, r113);
    r45 = r83 * r72;
    r113 = fmaf(r49, r45, r113);
    r45 = r29 * r24;
    r54 = r29 * r59;
    r54 = fmaf(r7, r54, r6 * r45);
    r45 = r29 * r34;
    r54 = fmaf(r5, r45, r54);
    r45 = r54 * r49;
    r43 = r29 * r24;
    r43 = r43 * r6;
    r43 = fmaf(r54, r77, r48 * r43);
    r109 = r29 * r34;
    r109 = r109 * r5;
    r43 = fmaf(r48, r109, r43);
    r43 = fmaf(r54, r101, r43);
    r109 = fmaf(r43, r80, r68 * r45);
    r38 = r0 * r0;
    r74 = r0 * r0;
    r103 = r7 * r79;
    r103 = r103 * r54;
    r103 = fmaf(r30, r103, r59 * r56);
    r103 = fmaf(r43, r75, r103 * r58);
    r54 = r70 * r103;
    r54 = fmaf(r50, r54, r103 * r112);
    r1 = r67 * r103;
    r1 = fmaf(r50, r1, r54 * r74);
    r74 = r66 * r103;
    r74 = fmaf(r50, r74, r1 * r38);
    r38 = r0 * r74;
    r109 = fmaf(r71, r38, r109);
    r1 = r62 * r34;
    r1 = r1 * r11;
    r109 = fmaf(r65, r1, r109);
    r54 = r61 * r103;
    r54 = r54 * r60;
    r109 = fmaf(r71, r54, r109);
    r54 = r0 * r74;
    r54 = r54 * r65;
    r1 = r63 * r24;
    r1 = r1 * r11;
    r1 = fmaf(r65, r1, r72 * r54);
    r54 = r43 * r72;
    r1 = fmaf(r88, r54, r1);
    r1 = fmaf(r103, r111, r1);
    r1 = fmaf(r72, r45, r1);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r8, r113,
        r109, r1);
    r45 = r0 * r0;
    r54 = r7 * r79;
    r38 = r29 * r36;
    r64 = r29 * r28;
    r64 = fmaf(r7, r64, r5 * r38);
    r38 = r29 * r57;
    r64 = fmaf(r6, r38, r64);
    r54 = r54 * r64;
    r56 = fmaf(r28, r56, r30 * r54);
    r54 = r29 * r36;
    r54 = r54 * r5;
    r54 = fmaf(r48, r54, r64 * r77);
    r77 = r29 * r57;
    r77 = r77 * r6;
    r54 = fmaf(r48, r77, r54);
    r54 = fmaf(r64, r101, r54);
    r75 = fmaf(r54, r75, r56 * r58);
    r58 = r67 * r75;
    r56 = r0 * r0;
    r101 = r70 * r75;
    r112 = fmaf(r75, r112, r50 * r101);
    r56 = fmaf(r112, r56, r50 * r58);
    r58 = r66 * r75;
    r58 = fmaf(r50, r58, r56 * r45);
    r45 = r0 * r58;
    r50 = r64 * r68;
    r50 = fmaf(r49, r50, r71 * r45);
    r45 = r62 * r36;
    r45 = r45 * r11;
    r50 = fmaf(r65, r45, r50);
    r56 = r61 * r75;
    r56 = r56 * r60;
    r50 = fmaf(r71, r56, r50);
    r50 = fmaf(r54, r80, r50);
    r56 = r54 * r72;
    r111 = fmaf(r75, r111, r88 * r56);
    r56 = r64 * r72;
    r111 = fmaf(r49, r56, r111);
    r49 = r63 * r57;
    r49 = r49 * r11;
    r111 = fmaf(r65, r49, r111);
    r88 = r0 * r58;
    r88 = r88 * r65;
    r111 = fmaf(r72, r88, r111);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r50, r111);
    r88 = r4 * r3;
    r49 = r4 * r2;
    r49 = fmaf(r8, r49, r113 * r88);
    r88 = r4 * r3;
    r56 = r4 * r2;
    r56 = fmaf(r109, r56, r1 * r88);
    r88 = r4 * r3;
    r45 = r4 * r2;
    r45 = fmaf(r50, r45, r111 * r88);
    WriteSum3<float, float>((float *)inout_shared, r49, r56, r45);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r45 = fmaf(r8, r8, r113 * r113);
    r56 = fmaf(r109, r109, r1 * r1);
    r49 = fmaf(r50, r50, r111 * r111);
    WriteSum3<float, float>((float *)inout_shared, r45, r56, r49);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r49 = fmaf(r8, r109, r113 * r1);
    r113 = fmaf(r113, r111, r8 * r50);
    r111 = fmaf(r1, r111, r109 * r50);
    WriteSum3<float, float>((float *)inout_shared, r49, r113, r111);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
    float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
    float *principal_point, unsigned int principal_point_num_alloc,
    float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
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
  OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel<<<
      n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, sensor_from_rig_indices,
      point, point_num_alloc, point_indices, pixel, pixel_num_alloc, pose,
      pose_num_alloc, focal_and_extra, focal_and_extra_num_alloc,
      principal_point, principal_point_num_alloc, out_res, out_res_num_alloc,
      out_rTr, out_sensor_from_rig_jac, out_sensor_from_rig_jac_num_alloc,
      out_sensor_from_rig_njtr, out_sensor_from_rig_njtr_num_alloc,
      out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, out_point_jac,
      out_point_jac_num_alloc, out_point_njtr, out_point_njtr_num_alloc,
      out_point_precond_diag, out_point_precond_diag_num_alloc,
      out_point_precond_tril, out_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar