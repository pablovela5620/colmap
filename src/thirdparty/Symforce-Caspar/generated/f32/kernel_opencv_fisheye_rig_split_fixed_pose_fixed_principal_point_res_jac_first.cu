#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc,
        SharedIndex *focal_and_extra_indices, float *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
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

  __shared__ float out_rTr_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75,
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90,
      r91, r92, r93, r94, r95, r96, r97, r98, r99, r100, r101, r102, r103, r104,
      r105, r106, r107, r108, r109, r110, r111, r112, r113, r114, r115, r116,
      r117, r118;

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
    r46 = r6 * r6;
    r35 = fmaf(r27, r33, r35);
    r7 = fmaf(r8, r35, r7);
    r59 = r14 * r16;
    r59 = r59 * r12;
    r40 = r40 + r59;
    r48 = r52 + r48;
    r52 = r13 * r16;
    r52 = r52 * r29;
    r53 = r53 + r52;
    r60 = r29 * r31;
    r60 = fmaf(r32, r60, r56);
    r28 = r11 + r28;
    r28 = r28 + r58;
    r7 = fmaf(r37, r40, r7);
    r7 = fmaf(r39, r48, r7);
    r7 = fmaf(r38, r53, r7);
    r7 = fmaf(r9, r60, r7);
    r7 = fmaf(r10, r28, r7);
    r50 = r50 + r46;
    r50 = fmaf(r7, r7, r50);
    r48 = 1.0 / r50;
    r49 = fmaf(r48, r49, r0);
    r58 = r6 * r6;
    r49 = fmaf(r48, r58, r49);
    r58 = sqrtf(r49);
    r56 = rsqrtf(r50);
    r61 = r7 * r56;
    r0 = copysignf(r0, r61);
    r61 = r0 + r61;
    r0 = atan2f(r58, r61);
  };
  LoadShared<4, float, float>(focal_and_extra, 0 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r62,
                       r63, r64, r65);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r66 = r62 * r5;
    r67 = r0 * r66;
    r68 = r0 * r0;
  };
  LoadShared<2, float, float>(focal_and_extra, 4 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r69,
                       r70);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r69 = fmaf(r70, r68, r69);
    r65 = fmaf(r69, r68, r65);
    r64 = fmaf(r65, r68, r64);
    r11 = fmaf(r64, r68, r11);
    r71 = rsqrtf(r49);
    r72 = r56 * r71;
    r73 = r11 * r72;
    r2 = fmaf(r73, r67, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r63 * r6;
    r67 = r0 * r1;
    r3 = fmaf(r73, r67, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r67 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r67 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r67 = r0 * r69;
    r74 = 5.00000000000000000e-01;
    r75 = r74 * r71;
    r76 = 1.0 / r61;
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
    r101 = r5 * r5;
    r100 = r29 * r5;
    r30 = r29 * r6;
    r102 = r31 * r88;
    r102 = r102 * r97;
    r99 = r102 + r99;
    r104 = r12 * r31;
    r104 = fmaf(r88, r33, r80 * r104);
    r105 = r29 * r27;
    r106 = r23 * r29;
    r106 = fmaf(r85, r106, r93 * r105);
    r104 = r104 + r106;
    r104 = fmaf(r10, r104, r9 * r99);
    r99 = r15 * r15;
    r105 = r16 * r16;
    r105 = r105 * r4;
    r107 = r99 + r105;
    r108 = r13 * r13;
    r109 = r4 * r47;
    r110 = r108 + r109;
    r111 = r107 + r110;
    r112 = r23 * r29;
    r113 = r29 * r32;
    r113 = fmaf(r93, r113, r80 * r112);
    r113 = r113 + r103;
    r104 = fmaf(r39, r111, r104);
    r104 = fmaf(r38, r55, r104);
    r104 = fmaf(r8, r113, r104);
    r30 = fmaf(r104, r30, r42 * r100);
    r100 = r29 * r7;
    r113 = r29 * r31;
    r55 = r29 * r32;
    r55 = fmaf(r88, r55, r80 * r113);
    r55 = r55 + r106;
    r106 = r12 * r27;
    r85 = fmaf(r85, r33, r80 * r106);
    r85 = r85 + r92;
    r85 = fmaf(r8, r85, r9 * r55);
    r109 = r99 + r109;
    r99 = r16 * r16;
    r55 = r13 * r13;
    r55 = r55 * r4;
    r92 = r99 + r55;
    r109 = r109 + r92;
    r106 = r14 * r15;
    r106 = r106 * r12;
    r54 = r54 + r106;
    r102 = r77 + r102;
    r85 = fmaf(r38, r109, r85);
    r85 = fmaf(r39, r54, r85);
    r85 = fmaf(r10, r102, r85);
    r30 = fmaf(r85, r100, r30);
    r100 = r4 * r30;
    r102 = r50 * r50;
    r54 = 1.0 / r102;
    r100 = r100 * r54;
    r101 = fmaf(r100, r101, r48 * r76);
    r76 = r6 * r6;
    r101 = fmaf(r100, r76, r101);
    r100 = r29 * r6;
    r100 = r100 * r104;
    r101 = fmaf(r48, r100, r101);
    r61 = r61 * r61;
    r100 = 1.0 / r61;
    r100 = r58 * r100;
    r58 = r4 * r100;
    r76 = r7 * r79;
    r102 = r50 * r102;
    r102 = rsqrtf(r102);
    r76 = r76 * r30;
    r85 = fmaf(r85, r56, r102 * r76);
    r85 = fmaf(r85, r58, r101 * r75);
    r76 = r61 + r49;
    r76 = 1.0 / r76;
    r61 = r76 * r61;
    r76 = r29 * r61;
    r67 = r67 * r85;
    r50 = r0 * r68;
    r70 = r70 * r50;
    r70 = r70 * r76;
    r67 = fmaf(r85, r70, r76 * r67);
    r109 = r0 * r65;
    r109 = r109 * r85;
    r109 = fmaf(r76, r109, r67 * r68);
    r67 = r0 * r64;
    r67 = r67 * r85;
    r67 = fmaf(r76, r67, r109 * r68);
    r109 = r0 * r67;
    r109 = r109 * r72;
    r77 = r101 * r66;
    r80 = r79 * r0;
    r113 = r49 * r49;
    r113 = r49 * r113;
    r113 = rsqrtf(r113);
    r80 = r80 * r11;
    r80 = r80 * r56;
    r80 = r80 * r113;
    r77 = fmaf(r80, r77, r66 * r109);
    r109 = r30 * r66;
    r113 = r0 * r11;
    r113 = r113 * r71;
    r113 = r113 * r102;
    r88 = r79 * r113;
    r77 = fmaf(r88, r109, r77);
    r111 = r85 * r66;
    r111 = r111 * r61;
    r77 = fmaf(r73, r111, r77);
    r103 = r62 * r0;
    r103 = r103 * r42;
    r77 = fmaf(r73, r103, r77);
    r103 = r85 * r1;
    r103 = r103 * r61;
    r111 = r0 * r67;
    r111 = r111 * r72;
    r111 = fmaf(r1, r111, r73 * r103);
    r103 = r1 * r88;
    r109 = r101 * r1;
    r111 = fmaf(r80, r109, r111);
    r42 = r63 * r56;
    r42 = r42 * r0;
    r42 = r42 * r11;
    r42 = r42 * r71;
    r111 = fmaf(r30, r103, r111);
    r111 = fmaf(r104, r42, r111);
    r104 = r0 * r69;
    r109 = r29 * r31;
    r71 = r16 * r18;
    r71 = r71 * r79;
    r112 = r15 * r17;
    r112 = fmaf(r74, r112, r71);
    r112 = r112 + r96;
    r96 = r29 * r32;
    r84 = r86 + r84;
    r25 = r79 * r25;
    r84 = fmaf(r74, r21, r84);
    r84 = r84 + r25;
    r96 = fmaf(r84, r96, r112 * r109);
    r109 = r23 * r29;
    r89 = r90 + r89;
    r90 = r13 * r17;
    r90 = r90 * r74;
    r21 = r14 * r18;
    r89 = fmaf(r79, r21, r89);
    r89 = r89 + r90;
    r21 = r29 * r27;
    r86 = r13 * r20;
    r93 = r14 * r19;
    r93 = r93 * r79;
    r86 = fmaf(r74, r86, r93);
    r86 = r86 + r81;
    r21 = fmaf(r86, r21, r89 * r109);
    r96 = r96 + r21;
    r109 = r12 * r27;
    r109 = fmaf(r89, r33, r112 * r109);
    r81 = r23 * r29;
    r114 = r29 * r31;
    r114 = fmaf(r86, r114, r84 * r81);
    r109 = r109 + r114;
    r109 = fmaf(r8, r109, r9 * r96);
    r105 = r108 + r105;
    r108 = r15 * r15;
    r108 = r108 * r4;
    r96 = r47 + r108;
    r105 = r105 + r96;
    r81 = r27 * r97;
    r81 = r81 * r89;
    r115 = r31 * r97;
    r115 = r115 * r84;
    r116 = r81 + r115;
    r109 = fmaf(r39, r40, r109);
    r109 = fmaf(r37, r105, r109);
    r109 = fmaf(r10, r116, r109);
    r116 = r7 * r79;
    r105 = r29 * r7;
    r40 = r29 * r5;
    r117 = r29 * r27;
    r118 = r29 * r32;
    r118 = fmaf(r89, r118, r112 * r117);
    r118 = r118 + r114;
    r114 = r13 * r15;
    r114 = r114 * r12;
    r59 = r59 + r114;
    r59 = fmaf(r37, r59, r10 * r118);
    r108 = r99 + r108;
    r108 = r108 + r110;
    r110 = r86 * r98;
    r81 = r81 + r110;
    r99 = r12 * r23;
    r99 = fmaf(r86, r33, r112 * r99);
    r118 = r29 * r31;
    r117 = r29 * r27;
    r117 = fmaf(r84, r117, r89 * r118);
    r99 = r99 + r117;
    r59 = fmaf(r39, r108, r59);
    r59 = fmaf(r8, r81, r59);
    r59 = fmaf(r9, r99, r59);
    r40 = fmaf(r59, r40, r109 * r105);
    r105 = r29 * r6;
    r99 = r12 * r31;
    r84 = fmaf(r84, r33, r112 * r99);
    r84 = r84 + r21;
    r44 = fmaf(r39, r44, r10 * r84);
    r106 = r52 + r106;
    r52 = r23 * r29;
    r39 = r29 * r32;
    r39 = fmaf(r86, r39, r112 * r52);
    r39 = r39 + r117;
    r110 = r115 + r110;
    r44 = fmaf(r37, r106, r44);
    r44 = fmaf(r8, r39, r44);
    r44 = fmaf(r9, r110, r44);
    r40 = fmaf(r44, r105, r40);
    r116 = r116 * r40;
    r116 = fmaf(r102, r116, r109 * r56);
    r109 = r29 * r5;
    r109 = r109 * r59;
    r105 = r4 * r6;
    r105 = r105 * r6;
    r105 = r105 * r40;
    r105 = fmaf(r54, r105, r48 * r109);
    r109 = r29 * r6;
    r109 = r109 * r44;
    r105 = fmaf(r48, r109, r105);
    r110 = r4 * r5;
    r110 = r110 * r5;
    r110 = r110 * r40;
    r105 = fmaf(r54, r110, r105);
    r116 = fmaf(r105, r75, r116 * r58);
    r104 = r104 * r116;
    r104 = fmaf(r116, r70, r76 * r104);
    r110 = r0 * r65;
    r110 = r110 * r116;
    r110 = fmaf(r76, r110, r104 * r68);
    r104 = r0 * r64;
    r104 = r104 * r116;
    r104 = fmaf(r76, r104, r110 * r68);
    r110 = r0 * r104;
    r110 = r110 * r72;
    r109 = r62 * r0;
    r109 = r109 * r59;
    r109 = fmaf(r73, r109, r66 * r110);
    r110 = r40 * r66;
    r109 = fmaf(r88, r110, r109);
    r59 = r105 * r66;
    r109 = fmaf(r80, r59, r109);
    r39 = r116 * r66;
    r39 = r39 * r61;
    r109 = fmaf(r73, r39, r109);
    r39 = r0 * r104;
    r39 = r39 * r72;
    r44 = fmaf(r44, r42, r1 * r39);
    r39 = r116 * r1;
    r39 = r39 * r61;
    r44 = fmaf(r73, r39, r44);
    r59 = r105 * r1;
    r44 = fmaf(r80, r59, r44);
    r44 = fmaf(r40, r103, r44);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r77, r111, r109, r44);
    r59 = r0 * r64;
    r39 = r4 * r5;
    r110 = r29 * r7;
    r106 = r31 * r97;
    r94 = r95 + r94;
    r95 = r14 * r20;
    r94 = fmaf(r74, r95, r94);
    r94 = r94 + r71;
    r106 = r106 * r94;
    r97 = r27 * r97;
    r82 = r78 + r82;
    r78 = r16 * r17;
    r82 = fmaf(r74, r78, r82);
    r82 = r82 + r93;
    r97 = r97 * r82;
    r78 = r106 + r97;
    r93 = r29 * r31;
    r22 = fmaf(r74, r22, r25);
    r22 = r22 + r87;
    r87 = r29 * r32;
    r87 = fmaf(r94, r87, r22 * r93);
    r93 = r29 * r27;
    r74 = r15 * r19;
    r74 = fmaf(r79, r74, r90);
    r74 = r74 + r91;
    r91 = r23 * r29;
    r91 = fmaf(r82, r91, r74 * r93);
    r87 = r87 + r91;
    r87 = fmaf(r9, r87, r10 * r78);
    r114 = r41 + r114;
    r41 = r12 * r27;
    r41 = fmaf(r82, r33, r22 * r41);
    r78 = r29 * r31;
    r93 = r23 * r29;
    r93 = fmaf(r94, r93, r74 * r78);
    r41 = r41 + r93;
    r87 = fmaf(r38, r114, r87);
    r87 = fmaf(r37, r53, r87);
    r87 = fmaf(r8, r41, r87);
    r41 = r29 * r5;
    r53 = r12 * r23;
    r53 = fmaf(r74, r33, r22 * r53);
    r114 = r29 * r27;
    r78 = r29 * r31;
    r78 = fmaf(r82, r78, r94 * r114);
    r53 = r53 + r78;
    r98 = r74 * r98;
    r97 = r97 + r98;
    r97 = fmaf(r8, r97, r9 * r53);
    r55 = r47 + r55;
    r55 = r55 + r107;
    r107 = r29 * r27;
    r47 = r29 * r32;
    r47 = fmaf(r82, r47, r22 * r107);
    r47 = r47 + r93;
    r97 = fmaf(r37, r45, r97);
    r97 = fmaf(r38, r55, r97);
    r97 = fmaf(r10, r47, r97);
    r41 = fmaf(r97, r41, r87 * r110);
    r110 = r29 * r6;
    r98 = r106 + r98;
    r106 = r23 * r29;
    r47 = r29 * r32;
    r47 = fmaf(r74, r47, r22 * r106);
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
    r41 = fmaf(r47, r110, r41);
    r39 = r39 * r5;
    r39 = r39 * r41;
    r110 = r29 * r5;
    r110 = r110 * r97;
    r110 = fmaf(r48, r110, r54 * r39);
    r39 = r4 * r6;
    r39 = r39 * r6;
    r39 = r39 * r41;
    r110 = fmaf(r54, r39, r110);
    r96 = r29 * r6;
    r96 = r96 * r47;
    r110 = fmaf(r48, r96, r110);
    r96 = r7 * r79;
    r96 = r96 * r41;
    r96 = fmaf(r102, r96, r87 * r56);
    r96 = fmaf(r96, r58, r110 * r75);
    r59 = r59 * r96;
    r87 = r0 * r65;
    r87 = r87 * r96;
    r39 = r0 * r69;
    r39 = r39 * r96;
    r39 = fmaf(r76, r39, r96 * r70);
    r39 = fmaf(r39, r68, r76 * r87);
    r39 = fmaf(r39, r68, r76 * r59);
    r59 = r0 * r39;
    r59 = r59 * r72;
    r87 = r62 * r0;
    r87 = r87 * r97;
    r87 = fmaf(r73, r87, r66 * r59);
    r59 = r41 * r66;
    r87 = fmaf(r88, r59, r87);
    r97 = r96 * r66;
    r97 = r97 * r61;
    r87 = fmaf(r73, r97, r87);
    r37 = r110 * r66;
    r87 = fmaf(r80, r37, r87);
    r37 = r110 * r1;
    r97 = r96 * r1;
    r97 = r97 * r61;
    r97 = fmaf(r73, r97, r80 * r37);
    r37 = r0 * r39;
    r37 = r37 * r72;
    r97 = fmaf(r1, r37, r97);
    r97 = fmaf(r47, r42, r97);
    r97 = fmaf(r41, r103, r97);
    r37 = r62 * r0;
    r47 = r4 * r113;
    r59 = r5 * r66;
    r47 = fmaf(r59, r47, r73 * r37);
    r37 = r12 * r5;
    r37 = r37 * r6;
    r37 = r37 * r6;
    r83 = r29 * r5;
    r83 = fmaf(r48, r83, r54 * r37);
    r37 = r12 * r5;
    r37 = r37 * r5;
    r37 = r37 * r5;
    r83 = fmaf(r54, r37, r83);
    r37 = r83 * r66;
    r47 = fmaf(r80, r37, r47);
    r38 = r7 * r102;
    r38 = r38 * r100;
    r100 = fmaf(r83, r75, r5 * r38);
    r33 = r100 * r66;
    r33 = r33 * r61;
    r47 = fmaf(r73, r33, r47);
    r10 = r0 * r64;
    r10 = r10 * r100;
    r92 = r0 * r65;
    r92 = r92 * r100;
    r43 = r0 * r69;
    r43 = r43 * r100;
    r43 = fmaf(r100, r70, r76 * r43);
    r43 = fmaf(r43, r68, r76 * r92);
    r43 = fmaf(r43, r68, r76 * r10);
    r10 = r0 * r43;
    r10 = r10 * r72;
    r47 = fmaf(r66, r10, r47);
    r10 = r4 * r5;
    r10 = r10 * r1;
    r33 = r83 * r1;
    r33 = fmaf(r80, r33, r113 * r10);
    r10 = r0 * r43;
    r10 = r10 * r72;
    r33 = fmaf(r1, r10, r33);
    r37 = r100 * r1;
    r37 = r37 * r61;
    r33 = fmaf(r73, r37, r33);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r87, r97, r47, r33);
    r37 = r4 * r6;
    r37 = r37 * r66;
    r10 = r12 * r5;
    r10 = r10 * r5;
    r10 = r10 * r6;
    r92 = r12 * r6;
    r92 = r92 * r6;
    r92 = r92 * r6;
    r92 = fmaf(r54, r92, r54 * r10);
    r10 = r29 * r6;
    r92 = fmaf(r48, r10, r92);
    r10 = r92 * r80;
    r37 = fmaf(r66, r10, r113 * r37);
    r92 = fmaf(r92, r75, r6 * r38);
    r38 = r0 * r69;
    r38 = r38 * r92;
    r38 = fmaf(r76, r38, r92 * r70);
    r91 = r0 * r65;
    r91 = r91 * r92;
    r91 = fmaf(r76, r91, r38 * r68);
    r38 = r0 * r64;
    r38 = r38 * r92;
    r38 = fmaf(r76, r38, r91 * r68);
    r91 = r0 * r38;
    r91 = r91 * r72;
    r37 = fmaf(r66, r91, r37);
    r94 = r92 * r66;
    r94 = r94 * r61;
    r37 = fmaf(r73, r94, r37);
    r94 = r4 * r113;
    r91 = r6 * r1;
    r94 = fmaf(r91, r94, r42);
    r8 = r92 * r1;
    r8 = r8 * r61;
    r94 = fmaf(r73, r8, r94);
    r22 = r0 * r38;
    r22 = r22 * r72;
    r94 = fmaf(r1, r22, r94);
    r94 = fmaf(r1, r10, r94);
    r22 = r12 * r6;
    r22 = r22 * r6;
    r22 = r22 * r7;
    r8 = r12 * r5;
    r8 = r8 * r5;
    r8 = r8 * r7;
    r8 = fmaf(r54, r8, r54 * r22);
    r22 = r8 * r66;
    r10 = r4 * r7;
    r10 = r10 * r7;
    r10 = fmaf(r102, r10, r56);
    r10 = fmaf(r10, r58, r8 * r75);
    r98 = r10 * r66;
    r98 = r98 * r61;
    r98 = fmaf(r73, r98, r80 * r22);
    r22 = r4 * r7;
    r22 = r22 * r66;
    r98 = fmaf(r113, r22, r98);
    r9 = r0 * r64;
    r9 = r9 * r10;
    r78 = r0 * r65;
    r78 = r78 * r10;
    r106 = r0 * r69;
    r106 = r106 * r10;
    r106 = fmaf(r76, r106, r10 * r70);
    r106 = fmaf(r106, r68, r76 * r78);
    r106 = fmaf(r106, r68, r76 * r9);
    r9 = r0 * r106;
    r9 = r9 * r72;
    r98 = fmaf(r66, r9, r98);
    r9 = r4 * r7;
    r9 = r9 * r1;
    r22 = r10 * r1;
    r22 = r22 * r61;
    r22 = fmaf(r73, r22, r113 * r9);
    r9 = r0 * r106;
    r9 = r9 * r72;
    r22 = fmaf(r1, r9, r22);
    r78 = r8 * r1;
    r22 = fmaf(r80, r78, r22);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r37, r94, r98, r22);
    r78 = r4 * r2;
    r3 = r4 * r3;
    r78 = fmaf(r111, r3, r77 * r78);
    r9 = r4 * r2;
    r9 = fmaf(r44, r3, r109 * r9);
    r74 = r4 * r2;
    r74 = fmaf(r97, r3, r87 * r74);
    r55 = r4 * r2;
    r55 = fmaf(r33, r3, r47 * r55);
    WriteSum4<float, float>((float *)inout_shared, r78, r9, r74, r55);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r55 = r4 * r2;
    r55 = fmaf(r94, r3, r37 * r55);
    r74 = r4 * r2;
    r74 = fmaf(r22, r3, r98 * r74);
    WriteSum2<float, float>((float *)inout_shared, r55, r74);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r74 = fmaf(r111, r111, r77 * r77);
    r55 = fmaf(r44, r44, r109 * r109);
    r9 = fmaf(r97, r97, r87 * r87);
    r78 = fmaf(r33, r33, r47 * r47);
    WriteSum4<float, float>((float *)inout_shared, r74, r55, r9, r78);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r78 = fmaf(r94, r94, r37 * r37);
    r9 = fmaf(r98, r98, r22 * r22);
    WriteSum2<float, float>((float *)inout_shared, r78, r9);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r9 = fmaf(r111, r44, r77 * r109);
    r78 = fmaf(r77, r87, r111 * r97);
    r55 = fmaf(r111, r33, r77 * r47);
    r74 = fmaf(r111, r94, r77 * r37);
    WriteSum4<float, float>((float *)inout_shared, r9, r78, r55, r74);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r77 = fmaf(r77, r98, r111 * r22);
    r111 = fmaf(r44, r97, r109 * r87);
    r74 = fmaf(r109, r47, r44 * r33);
    r55 = fmaf(r109, r37, r44 * r94);
    WriteSum4<float, float>((float *)inout_shared, r77, r111, r74, r55);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r44 = fmaf(r44, r22, r109 * r98);
    r109 = fmaf(r87, r47, r97 * r33);
    r55 = fmaf(r97, r94, r87 * r37);
    r97 = fmaf(r97, r22, r87 * r98);
    WriteSum4<float, float>((float *)inout_shared, r44, r109, r55, r97);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r97 = fmaf(r47, r37, r33 * r94);
    r33 = fmaf(r33, r22, r47 * r98);
    r22 = fmaf(r94, r22, r37 * r98);
    WriteSum3<float, float>((float *)inout_shared, r97, r33, r22);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r22 = r5 * r0;
    r22 = r22 * r73;
    r33 = r6 * r0;
    r33 = r33 * r73;
    r97 = r72 * r50;
    r97 = r97 * r66;
    r94 = r72 * r50;
    r94 = r94 * r1;
    WriteIdx4<1024, float, float, float4>(
        out_focal_and_extra_jac, 0 * out_focal_and_extra_jac_num_alloc,
        global_thread_idx, r22, r33, r97, r94);
    r94 = r72 * r66;
    r97 = r68 * r68;
    r33 = r0 * r97;
    r94 = r94 * r33;
    r22 = r72 * r1;
    r22 = r22 * r33;
    r98 = r72 * r66;
    r37 = r50 * r50;
    r47 = r0 * r37;
    r98 = r98 * r47;
    r55 = r72 * r1;
    r55 = r55 * r47;
    WriteIdx4<1024, float, float, float4>(
        out_focal_and_extra_jac, 4 * out_focal_and_extra_jac_num_alloc,
        global_thread_idx, r94, r22, r98, r55);
    r55 = r72 * r66;
    r98 = r97 * r97;
    r22 = r0 * r98;
    r55 = r55 * r22;
    r94 = r72 * r1;
    r94 = r94 * r22;
    WriteIdx2<1024, float, float, float2>(out_focal_and_extra_jac,
                                          8 * out_focal_and_extra_jac_num_alloc,
                                          global_thread_idx, r55, r94);
    r94 = r4 * r5;
    r94 = r94 * r0;
    r94 = r94 * r2;
    r94 = r94 * r73;
    r55 = r6 * r0;
    r55 = r55 * r73;
    r55 = r55 * r3;
    r109 = r72 * r1;
    r109 = r109 * r3;
    r44 = r4 * r2;
    r44 = r44 * r72;
    r44 = r44 * r50;
    r44 = fmaf(r66, r44, r50 * r109);
    r50 = r4 * r2;
    r50 = r50 * r72;
    r50 = r50 * r66;
    r50 = fmaf(r33, r50, r33 * r109);
    WriteSum4<float, float>((float *)inout_shared, r94, r55, r44, r50);
  };
  FlushSumShared<4, float>(out_focal_and_extra_njtr,
                           0 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r50 = r4 * r2;
    r50 = r50 * r72;
    r50 = r50 * r66;
    r50 = fmaf(r47, r50, r47 * r109);
    r47 = r4 * r2;
    r47 = r47 * r72;
    r47 = r47 * r66;
    r47 = fmaf(r22, r47, r22 * r109);
    WriteSum2<float, float>((float *)inout_shared, r50, r47);
  };
  FlushSumShared<2, float>(out_focal_and_extra_njtr,
                           4 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r47 = r5 * r5;
    r49 = 1.0 / r49;
    r50 = r48 * r49;
    r47 = r47 * r11;
    r47 = r47 * r11;
    r47 = r47 * r68;
    r47 = r47 * r50;
    r109 = r6 * r6;
    r109 = r109 * r11;
    r109 = r109 * r11;
    r109 = r109 * r68;
    r109 = r109 * r50;
    r44 = r63 * r37;
    r44 = r44 * r50;
    r55 = r37 * r50;
    r94 = r62 * r59;
    r55 = fmaf(r94, r55, r91 * r44);
    r44 = r0 * r50;
    r44 = r44 * r22;
    r33 = r63 * r44;
    r33 = fmaf(r44, r94, r91 * r33);
    WriteSum4<float, float>((float *)inout_shared, r47, r109, r55, r33);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_diag,
                           0 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r46 = r46 * r48;
    r55 = r63 * r63;
    r109 = r0 * r0;
    r109 = r109 * r0;
    r109 = r109 * r22;
    r46 = r46 * r49;
    r46 = r46 * r55;
    r46 = r46 * r109;
    r109 = r0 * r0;
    r109 = r109 * r44;
    r109 = r109 * r94;
    r55 = fmaf(r68, r109, r46 * r68);
    r49 = r0 * r0;
    r22 = r0 * r0;
    r22 = r22 * r68;
    r49 = r49 * r22;
    r49 = fmaf(r109, r49, r46 * r49);
    WriteSum2<float, float>((float *)inout_shared, r55, r49);
  };
  FlushSumShared<2, float>(out_focal_and_extra_precond_diag,
                           4 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r49 = 0.00000000000000000e+00;
    r47 = r11 * r50;
    r87 = r59 * r47;
    r74 = r97 * r87;
    r111 = r37 * r87;
    r87 = r98 * r87;
    WriteSum4<float, float>((float *)inout_shared, r49, r74, r111, r87);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           0 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r87 = r11 * r44;
    r87 = r87 * r59;
    r97 = r97 * r91;
    r97 = r97 * r47;
    r59 = r37 * r91;
    r59 = r59 * r47;
    r111 = r98 * r91;
    r111 = r111 * r47;
    WriteSum4<float, float>((float *)inout_shared, r87, r97, r59, r111);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           4 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r11 = r11 * r44;
    r11 = r11 * r91;
    r111 = r63 * r98;
    r111 = r111 * r50;
    r59 = r98 * r50;
    r59 = fmaf(r94, r59, r91 * r111);
    r111 = r46 + r109;
    WriteSum4<float, float>((float *)inout_shared, r11, r59, r33, r111);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           8 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r109 = fmaf(r22, r109, r46 * r22);
    WriteSum3<float, float>((float *)inout_shared, r111, r55, r109);
  };
  FlushSumShared<3, float>(out_focal_and_extra_precond_tril,
                           12 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r109 = r29 * r51;
    r109 = r109 * r6;
    r55 = r4 * r6;
    r111 = r29 * r26;
    r22 = r29 * r51;
    r22 = fmaf(r6, r22, r5 * r111);
    r111 = r29 * r35;
    r22 = fmaf(r7, r111, r22);
    r55 = r55 * r6;
    r55 = r55 * r22;
    r55 = fmaf(r54, r55, r48 * r109);
    r109 = r29 * r26;
    r109 = r109 * r5;
    r55 = fmaf(r48, r109, r55);
    r111 = r4 * r5;
    r111 = r111 * r5;
    r111 = r111 * r22;
    r55 = fmaf(r54, r111, r55);
    r111 = r55 * r66;
    r109 = r7 * r79;
    r109 = r109 * r22;
    r109 = fmaf(r35, r56, r102 * r109);
    r109 = fmaf(r55, r75, r109 * r58);
    r46 = r109 * r66;
    r46 = r46 * r61;
    r46 = fmaf(r73, r46, r80 * r111);
    r111 = r22 * r66;
    r46 = fmaf(r88, r111, r46);
    r33 = r0 * r64;
    r33 = r33 * r109;
    r59 = r0 * r69;
    r59 = r59 * r109;
    r59 = fmaf(r76, r59, r109 * r70);
    r11 = r0 * r65;
    r11 = r11 * r109;
    r11 = fmaf(r76, r11, r59 * r68);
    r11 = fmaf(r11, r68, r76 * r33);
    r33 = r0 * r11;
    r33 = r33 * r72;
    r46 = fmaf(r66, r33, r46);
    r59 = r62 * r26;
    r59 = r59 * r0;
    r46 = fmaf(r73, r59, r46);
    r59 = r55 * r1;
    r33 = r109 * r1;
    r33 = r33 * r61;
    r33 = fmaf(r73, r33, r80 * r59);
    r59 = r0 * r11;
    r59 = r59 * r72;
    r33 = fmaf(r1, r59, r33);
    r33 = fmaf(r51, r42, r33);
    r33 = fmaf(r22, r103, r33);
    r59 = r29 * r24;
    r111 = r29 * r60;
    r111 = fmaf(r7, r111, r6 * r59);
    r59 = r29 * r34;
    r111 = fmaf(r5, r59, r111);
    r59 = r111 * r66;
    r94 = r29 * r24;
    r94 = r94 * r6;
    r91 = r4 * r6;
    r91 = r91 * r6;
    r91 = r91 * r111;
    r91 = fmaf(r54, r91, r48 * r94);
    r94 = r29 * r34;
    r94 = r94 * r5;
    r91 = fmaf(r48, r94, r91);
    r97 = r4 * r5;
    r97 = r97 * r5;
    r97 = r97 * r111;
    r91 = fmaf(r54, r97, r91);
    r97 = r91 * r66;
    r97 = fmaf(r80, r97, r88 * r59);
    r59 = r7 * r79;
    r59 = r59 * r111;
    r59 = fmaf(r102, r59, r60 * r56);
    r59 = fmaf(r91, r75, r59 * r58);
    r94 = r0 * r69;
    r94 = r94 * r59;
    r94 = fmaf(r76, r94, r59 * r70);
    r87 = r0 * r65;
    r87 = r87 * r59;
    r87 = fmaf(r76, r87, r94 * r68);
    r94 = r0 * r64;
    r94 = r94 * r59;
    r94 = fmaf(r76, r94, r87 * r68);
    r87 = r0 * r94;
    r87 = r87 * r72;
    r97 = fmaf(r66, r87, r97);
    r47 = r62 * r34;
    r47 = r47 * r0;
    r97 = fmaf(r73, r47, r97);
    r74 = r59 * r66;
    r74 = r74 * r61;
    r97 = fmaf(r73, r74, r97);
    r74 = r0 * r94;
    r74 = r74 * r72;
    r74 = fmaf(r24, r42, r1 * r74);
    r47 = r91 * r1;
    r74 = fmaf(r80, r47, r74);
    r87 = r59 * r1;
    r87 = r87 * r61;
    r74 = fmaf(r73, r87, r74);
    r74 = fmaf(r111, r103, r74);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r46, r33,
        r97, r74);
    r87 = r0 * r65;
    r47 = r7 * r79;
    r49 = r29 * r36;
    r77 = r29 * r28;
    r77 = fmaf(r7, r77, r5 * r49);
    r49 = r29 * r57;
    r77 = fmaf(r6, r49, r77);
    r47 = r47 * r77;
    r56 = fmaf(r28, r56, r102 * r47);
    r47 = r4 * r6;
    r47 = r47 * r6;
    r47 = r47 * r77;
    r102 = r29 * r36;
    r102 = r102 * r5;
    r102 = fmaf(r48, r102, r54 * r47);
    r47 = r29 * r57;
    r47 = r47 * r6;
    r102 = fmaf(r48, r47, r102);
    r48 = r4 * r5;
    r48 = r48 * r5;
    r48 = r48 * r77;
    r102 = fmaf(r54, r48, r102);
    r75 = fmaf(r102, r75, r56 * r58);
    r87 = r87 * r75;
    r58 = r0 * r69;
    r58 = r58 * r75;
    r70 = fmaf(r75, r70, r76 * r58);
    r70 = fmaf(r70, r68, r76 * r87);
    r87 = r0 * r64;
    r87 = r87 * r75;
    r87 = fmaf(r76, r87, r70 * r68);
    r68 = r0 * r87;
    r68 = r68 * r72;
    r70 = r77 * r66;
    r70 = fmaf(r88, r70, r66 * r68);
    r68 = r102 * r66;
    r70 = fmaf(r80, r68, r70);
    r88 = r62 * r36;
    r88 = r88 * r0;
    r70 = fmaf(r73, r88, r70);
    r76 = r75 * r66;
    r76 = r76 * r61;
    r70 = fmaf(r73, r76, r70);
    r76 = r102 * r1;
    r88 = r75 * r1;
    r88 = r88 * r61;
    r88 = fmaf(r73, r88, r80 * r76);
    r76 = r0 * r87;
    r76 = r76 * r72;
    r88 = fmaf(r1, r76, r88);
    r88 = fmaf(r77, r103, r88);
    r88 = fmaf(r57, r42, r88);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r70, r88);
    r76 = r4 * r2;
    r76 = fmaf(r33, r3, r46 * r76);
    r42 = r4 * r2;
    r42 = fmaf(r74, r3, r97 * r42);
    r103 = r4 * r2;
    r3 = fmaf(r88, r3, r70 * r103);
    WriteSum3<float, float>((float *)inout_shared, r76, r42, r3);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r3 = fmaf(r46, r46, r33 * r33);
    r42 = fmaf(r97, r97, r74 * r74);
    r76 = fmaf(r70, r70, r88 * r88);
    WriteSum3<float, float>((float *)inout_shared, r3, r42, r76);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r76 = fmaf(r46, r97, r33 * r74);
    r33 = fmaf(r33, r88, r46 * r70);
    r88 = fmaf(r74, r88, r97 * r70);
    WriteSum3<float, float>((float *)inout_shared, r76, r33, r88);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc,
    SharedIndex *focal_and_extra_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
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
  OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointResJacFirstKernel<<<n_blocks,
                                                                       1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, sensor_from_rig_indices,
      focal_and_extra, focal_and_extra_num_alloc, focal_and_extra_indices,
      point, point_num_alloc, point_indices, pixel, pixel_num_alloc, pose,
      pose_num_alloc, principal_point, principal_point_num_alloc, out_res,
      out_res_num_alloc, out_rTr, out_sensor_from_rig_jac,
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