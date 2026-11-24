#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_rig_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialRigFixedPointResJacFirstKernel(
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
      r117, r118, r119, r120, r121;
  LoadShared<4, float, float>(calib, 0 * calib_num_alloc, calib_indices_loc,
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
  };
  LoadShared<3, float, float>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r2, r7,
                       r8);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r9, r10, r11);
  };
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r12, r13, r14,
                       r15);
  };
  __syncthreads();
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r16,
                       r17, r18, r19);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r20 = fmaf(r13, r16, r14 * r19);
    r21 = r12 * r17;
    r20 = fmaf(r6, r21, r20);
    r20 = fmaf(r15, r18, r20);
    r21 = r20 * r20;
    r22 = -2.00000000000000000e+00;
    r21 = r21 * r22;
    r23 = 1.00000000000000000e+00;
    r24 = r14 * r16;
    r24 = fmaf(r6, r24, r13 * r19);
    r25 = r15 * r17;
    r26 = r12 * r18;
    r24 = r24 + r25;
    r24 = r24 + r26;
    r27 = r22 * r24;
    r27 = fmaf(r24, r27, r23);
    r28 = r21 + r27;
    r28 = fmaf(r9, r28, r2);
    r2 = 2.00000000000000000e+00;
    r29 = fmaf(r15, r16, r12 * r19);
    r30 = r13 * r18;
    r29 = fmaf(r6, r30, r29);
    r29 = fmaf(r14, r17, r29);
    r30 = r2 * r29;
    r31 = r24 * r30;
    r32 = fmaf(r13, r17, r12 * r16);
    r32 = fmaf(r14, r18, r32);
    r32 = fmaf(r6, r32, r15 * r19);
    r33 = r22 * r32;
    r34 = fmaf(r20, r33, r31);
    r35 = r2 * r24;
    r36 = r20 * r30;
    r35 = fmaf(r32, r35, r36);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r37, r38, r39);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r40 = r16 * r18;
    r40 = r40 * r2;
    r41 = r17 * r19;
    r41 = r41 * r2;
    r42 = r40 + r41;
    r43 = r18 * r19;
    r43 = r43 * r22;
    r44 = r16 * r17;
    r44 = r44 * r2;
    r45 = r43 + r44;
    r46 = r17 * r17;
    r46 = r46 * r22;
    r47 = r23 + r46;
    r48 = r18 * r18;
    r48 = r48 * r22;
    r47 = r47 + r48;
    r28 = fmaf(r10, r34, r28);
    r28 = fmaf(r11, r35, r28);
    r28 = fmaf(r39, r42, r28);
    r28 = fmaf(r38, r45, r28);
    r28 = fmaf(r37, r47, r28);
    r35 = r28 * r28;
    r34 = 9.99999999999999955e-07;
    r36 = fmaf(r24, r33, r36);
    r36 = fmaf(r9, r36, r8);
    r8 = r17 * r19;
    r8 = r8 * r22;
    r40 = r40 + r8;
    r46 = r23 + r46;
    r49 = r16 * r16;
    r50 = r22 * r49;
    r46 = r46 + r50;
    r51 = r17 * r18;
    r51 = r51 * r2;
    r52 = r16 * r19;
    r52 = r52 * r2;
    r53 = r51 + r52;
    r54 = r2 * r20;
    r54 = r54 * r24;
    r55 = fmaf(r32, r30, r54);
    r56 = r29 * r29;
    r56 = r56 * r22;
    r27 = r56 + r27;
    r36 = fmaf(r37, r40, r36);
    r36 = fmaf(r39, r46, r36);
    r36 = fmaf(r38, r53, r36);
    r36 = fmaf(r10, r55, r36);
    r36 = fmaf(r11, r27, r36);
    r27 = copysign(1.0, r36);
    r27 = fmaf(r34, r27, r36);
    r34 = r27 * r27;
    r36 = 1.0 / r34;
    r55 = r2 * r20;
    r55 = fmaf(r32, r55, r31);
    r55 = fmaf(r9, r55, r7);
    r7 = r18 * r19;
    r7 = r7 * r2;
    r44 = r44 + r7;
    r48 = r23 + r48;
    r48 = r48 + r50;
    r50 = r16 * r19;
    r50 = r50 * r22;
    r51 = r51 + r50;
    r54 = fmaf(r29, r33, r54);
    r21 = r23 + r21;
    r21 = r21 + r56;
    r55 = fmaf(r37, r44, r55);
    r55 = fmaf(r38, r48, r55);
    r55 = fmaf(r39, r51, r55);
    r55 = fmaf(r11, r54, r55);
    r55 = fmaf(r10, r21, r55);
    r21 = r55 * r55;
    r21 = fmaf(r36, r21, r36 * r35);
    r35 = fmaf(r1, r21, r23);
    r54 = r28 * r35;
    r56 = 1.0 / r27;
    r31 = r0 * r56;
    r4 = fmaf(r31, r54, r4);
    r5 = fmaf(r5, r6, r3);
    r3 = r55 * r35;
    r5 = fmaf(r31, r3, r5);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r4, r5);
    r3 = fmaf(r5, r5, r4 * r4);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r3 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r3 = r2 * r55;
    r54 = r29 * r22;
    r57 = r14 * r17;
    r58 = -5.00000000000000000e-01;
    r57 = r57 * r58;
    r59 = r13 * r18;
    r60 = 5.00000000000000000e-01;
    r59 = fmaf(r60, r59, r57);
    r61 = r12 * r19;
    r61 = r61 * r58;
    r62 = r15 * r16;
    r62 = r62 * r58;
    r63 = r61 + r62;
    r59 = r59 + r63;
    r64 = r14 * r18;
    r64 = r64 * r58;
    r65 = r13 * r58;
    r66 = r17 * r65;
    r67 = r64 + r66;
    r68 = r15 * r19;
    r68 = r68 * r60;
    r69 = r12 * r16;
    r69 = fmaf(r58, r69, r68);
    r67 = r67 + r69;
    r70 = r67 * r33;
    r54 = fmaf(r59, r54, r70);
    r71 = r2 * r24;
    r72 = r14 * r60;
    r73 = r58 * r26;
    r74 = fmaf(r16, r72, r73);
    r75 = r19 * r65;
    r76 = r58 * r25;
    r77 = r75 + r76;
    r74 = r74 + r77;
    r71 = r71 * r74;
    r78 = r2 * r20;
    r79 = r15 * r18;
    r79 = r79 * r60;
    r80 = r19 * r72;
    r81 = r79 + r80;
    r82 = r13 * r16;
    r83 = r12 * r17;
    r83 = r83 * r58;
    r82 = fmaf(r60, r82, r83);
    r81 = r81 + r82;
    r78 = fmaf(r81, r78, r71);
    r54 = r54 + r78;
    r84 = r29 * r67;
    r85 = -4.00000000000000000e+00;
    r84 = r84 * r85;
    r86 = r20 * r85;
    r87 = r74 * r86;
    r88 = r84 + r87;
    r88 = fmaf(r10, r88, r11 * r54);
    r54 = r2 * r32;
    r89 = r81 * r30;
    r54 = fmaf(r74, r54, r89);
    r90 = r2 * r24;
    r90 = r90 * r67;
    r91 = r2 * r20;
    r91 = fmaf(r59, r91, r90);
    r54 = r54 + r91;
    r88 = fmaf(r9, r54, r88);
    r3 = r3 * r88;
    r54 = r2 * r28;
    r92 = r2 * r32;
    r93 = r24 * r59;
    r92 = fmaf(r2, r93, r81 * r92);
    r94 = r2 * r20;
    r94 = r94 * r67;
    r95 = fmaf(r74, r30, r94);
    r92 = r92 + r95;
    r96 = r20 * r22;
    r96 = fmaf(r59, r96, r90);
    r96 = r96 + r89;
    r96 = fmaf(r74, r33, r96);
    r96 = fmaf(r10, r96, r11 * r92);
    r92 = r24 * r81;
    r92 = r92 * r85;
    r87 = r92 + r87;
    r96 = fmaf(r9, r87, r96);
    r54 = r54 * r96;
    r54 = fmaf(r36, r54, r36 * r3);
    r3 = r22 * r55;
    r87 = r2 * r32;
    r87 = r87 * r67;
    r89 = r59 * r30;
    r90 = r87 + r89;
    r78 = r78 + r90;
    r81 = fmaf(r81, r33, r22 * r93);
    r81 = r81 + r95;
    r81 = fmaf(r9, r81, r10 * r78);
    r92 = r84 + r92;
    r81 = fmaf(r11, r92, r81);
    r34 = r27 * r34;
    r27 = 1.0 / r34;
    r92 = r55 * r27;
    r3 = r3 * r81;
    r54 = fmaf(r92, r3, r54);
    r84 = r22 * r28;
    r84 = r84 * r28;
    r84 = r84 * r81;
    r54 = fmaf(r27, r84, r54);
    r84 = r54 * r31;
    r3 = r1 * r28;
    r78 = r0 * r6;
    r78 = r78 * r28;
    r78 = r78 * r36;
    r78 = r78 * r35;
    r84 = fmaf(r81, r78, r3 * r84);
    r97 = r35 * r96;
    r84 = fmaf(r31, r97, r84);
    r97 = r35 * r88;
    r98 = r55 * r81;
    r99 = r35 * r36;
    r100 = r0 * r99;
    r101 = r6 * r100;
    r98 = fmaf(r101, r98, r31 * r97);
    r97 = r1 * r55;
    r97 = r97 * r54;
    r98 = fmaf(r31, r97, r98);
    r97 = r2 * r28;
    r87 = r71 + r87;
    r71 = r2 * r20;
    r102 = r12 * r17;
    r103 = r16 * r65;
    r102 = fmaf(r60, r102, r103);
    r104 = r14 * r19;
    r104 = r104 * r58;
    r105 = r15 * r18;
    r105 = r105 * r58;
    r106 = r104 + r105;
    r102 = r102 + r106;
    r71 = r71 * r102;
    r15 = r15 * r16;
    r15 = r15 * r60;
    r107 = r17 * r72;
    r108 = r15 + r107;
    r109 = r12 * r19;
    r65 = r18 * r65;
    r109 = fmaf(r60, r109, r65);
    r108 = r108 + r109;
    r110 = fmaf(r108, r30, r71);
    r87 = r87 + r110;
    r111 = r24 * r67;
    r111 = r111 * r85;
    r112 = r108 * r86;
    r113 = r111 + r112;
    r113 = fmaf(r9, r113, r11 * r87);
    r87 = r20 * r22;
    r87 = fmaf(r108, r33, r74 * r87);
    r114 = r2 * r24;
    r115 = r67 * r30;
    r114 = fmaf(r102, r114, r115);
    r87 = r87 + r114;
    r113 = fmaf(r10, r87, r113);
    r97 = r97 * r113;
    r87 = r22 * r28;
    r116 = r22 * r24;
    r116 = fmaf(r74, r116, r70);
    r116 = r116 + r110;
    r110 = r2 * r24;
    r110 = r110 * r108;
    r117 = r2 * r32;
    r117 = fmaf(r102, r117, r110);
    r117 = r117 + r95;
    r117 = fmaf(r10, r117, r9 * r116);
    r116 = r29 * r85;
    r116 = r116 * r102;
    r111 = r111 + r116;
    r117 = fmaf(r11, r111, r117);
    r87 = r87 * r28;
    r87 = r87 * r117;
    r87 = fmaf(r27, r87, r36 * r97);
    r97 = r22 * r55;
    r97 = r97 * r117;
    r87 = fmaf(r92, r97, r87);
    r111 = r2 * r55;
    r110 = r94 + r110;
    r94 = r29 * r22;
    r110 = fmaf(r74, r94, r110);
    r110 = fmaf(r102, r33, r110);
    r94 = r2 * r20;
    r95 = r2 * r32;
    r95 = fmaf(r108, r95, r74 * r94);
    r95 = r95 + r114;
    r95 = fmaf(r9, r95, r11 * r110);
    r112 = r116 + r112;
    r95 = fmaf(r10, r112, r95);
    r111 = r111 * r95;
    r87 = fmaf(r36, r111, r87);
    r111 = r87 * r31;
    r111 = fmaf(r117, r78, r3 * r111);
    r97 = r35 * r113;
    r111 = fmaf(r31, r97, r111);
    r97 = r35 * r95;
    r112 = r1 * r55;
    r112 = r112 * r87;
    r112 = fmaf(r31, r112, r31 * r97);
    r97 = r55 * r117;
    r112 = fmaf(r101, r97, r112);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r84, r98,
        r111, r112);
    r97 = r29 * r85;
    r25 = r60 * r25;
    r26 = r60 * r26;
    r116 = r25 + r26;
    r110 = r13 * r19;
    r94 = r14 * r16;
    r94 = r94 * r58;
    r110 = fmaf(r60, r110, r94);
    r116 = r116 + r110;
    r97 = r97 * r116;
    r93 = r85 * r93;
    r58 = r97 + r93;
    r108 = r2 * r20;
    r108 = r108 * r116;
    r74 = r22 * r24;
    r74 = fmaf(r102, r74, r108);
    r74 = r74 + r115;
    r74 = fmaf(r59, r33, r74);
    r74 = fmaf(r9, r74, r11 * r58);
    r58 = r2 * r32;
    r58 = fmaf(r102, r30, r116 * r58);
    r58 = r58 + r91;
    r74 = fmaf(r10, r58, r74);
    r58 = r22 * r28;
    r58 = r58 * r28;
    r58 = r58 * r74;
    r115 = r2 * r28;
    r118 = r2 * r24;
    r118 = r118 * r116;
    r119 = r20 * r22;
    r119 = fmaf(r102, r119, r118);
    r119 = r119 + r70;
    r119 = r119 + r89;
    r67 = r67 * r86;
    r93 = r93 + r67;
    r93 = fmaf(r9, r93, r10 * r119);
    r119 = r2 * r32;
    r119 = fmaf(r59, r119, r108);
    r119 = r119 + r114;
    r93 = fmaf(r11, r119, r93);
    r115 = r115 * r93;
    r115 = fmaf(r36, r115, r27 * r58);
    r58 = r22 * r55;
    r58 = r58 * r74;
    r115 = fmaf(r92, r58, r115);
    r119 = r2 * r55;
    r118 = r71 + r118;
    r118 = r118 + r90;
    r90 = r29 * r22;
    r116 = fmaf(r116, r33, r102 * r90);
    r116 = r116 + r91;
    r116 = fmaf(r11, r116, r9 * r118);
    r67 = r97 + r67;
    r116 = fmaf(r10, r67, r116);
    r119 = r119 * r116;
    r115 = fmaf(r36, r119, r115);
    r119 = r115 * r31;
    r119 = fmaf(r3, r119, r74 * r78);
    r58 = r35 * r93;
    r119 = fmaf(r31, r58, r119);
    r58 = r55 * r74;
    r67 = r35 * r116;
    r67 = fmaf(r31, r67, r101 * r58);
    r58 = r1 * r55;
    r58 = r58 * r115;
    r67 = fmaf(r31, r58, r67);
    r58 = r22 * r40;
    r58 = r58 * r55;
    r97 = r2 * r44;
    r97 = r97 * r55;
    r97 = fmaf(r36, r97, r92 * r58);
    r58 = r22 * r40;
    r58 = r58 * r28;
    r58 = r58 * r28;
    r97 = fmaf(r27, r58, r97);
    r118 = r2 * r47;
    r118 = r118 * r28;
    r97 = fmaf(r36, r118, r97);
    r118 = r97 * r31;
    r118 = fmaf(r40, r78, r3 * r118);
    r58 = r47 * r35;
    r118 = fmaf(r31, r58, r118);
    r58 = r1 * r55;
    r58 = r58 * r97;
    r91 = r44 * r35;
    r91 = fmaf(r31, r91, r31 * r58);
    r58 = r40 * r55;
    r91 = fmaf(r101, r58, r91);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r119, r67,
        r118, r91);
    r58 = r45 * r35;
    r90 = r22 * r53;
    r90 = r90 * r55;
    r102 = r2 * r48;
    r102 = r102 * r55;
    r102 = fmaf(r36, r102, r92 * r90);
    r90 = r22 * r53;
    r90 = r90 * r28;
    r90 = r90 * r28;
    r102 = fmaf(r27, r90, r102);
    r71 = r2 * r45;
    r71 = r71 * r28;
    r102 = fmaf(r36, r71, r102);
    r71 = r102 * r31;
    r71 = fmaf(r3, r71, r31 * r58);
    r71 = fmaf(r53, r78, r71);
    r58 = r53 * r55;
    r90 = r48 * r35;
    r90 = fmaf(r31, r90, r101 * r58);
    r58 = r1 * r55;
    r58 = r58 * r102;
    r90 = fmaf(r31, r58, r90);
    r58 = r42 * r35;
    r58 = fmaf(r46, r78, r31 * r58);
    r114 = r2 * r51;
    r114 = r114 * r55;
    r108 = r22 * r46;
    r108 = r108 * r55;
    r108 = fmaf(r92, r108, r36 * r114);
    r114 = r2 * r42;
    r114 = r114 * r28;
    r108 = fmaf(r36, r114, r108);
    r59 = r22 * r46;
    r59 = r59 * r28;
    r59 = r59 * r28;
    r108 = fmaf(r27, r59, r108);
    r59 = r108 * r31;
    r58 = fmaf(r3, r59, r58);
    r59 = r51 * r35;
    r114 = r46 * r55;
    r114 = fmaf(r101, r114, r31 * r59);
    r59 = r1 * r55;
    r59 = r59 * r108;
    r114 = fmaf(r31, r59, r114);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r71, r90,
        r58, r114);
    r59 = r6 * r4;
    r89 = r6 * r5;
    r89 = fmaf(r98, r89, r84 * r59);
    r59 = r6 * r5;
    r70 = r6 * r4;
    r70 = fmaf(r111, r70, r112 * r59);
    r59 = r6 * r5;
    r120 = r6 * r4;
    r120 = fmaf(r119, r120, r67 * r59);
    r59 = r6 * r4;
    r121 = r6 * r5;
    r121 = fmaf(r91, r121, r118 * r59);
    WriteSum4<float, float>((float *)inout_shared, r89, r70, r120, r121);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r121 = r6 * r4;
    r120 = r6 * r5;
    r120 = fmaf(r90, r120, r71 * r121);
    r121 = r6 * r5;
    r70 = r6 * r4;
    r70 = fmaf(r58, r70, r114 * r121);
    WriteSum2<float, float>((float *)inout_shared, r120, r70);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r70 = fmaf(r84, r84, r98 * r98);
    r120 = fmaf(r111, r111, r112 * r112);
    r121 = fmaf(r67, r67, r119 * r119);
    r89 = fmaf(r91, r91, r118 * r118);
    WriteSum4<float, float>((float *)inout_shared, r70, r120, r121, r89);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r89 = fmaf(r71, r71, r90 * r90);
    r121 = fmaf(r114, r114, r58 * r58);
    WriteSum2<float, float>((float *)inout_shared, r89, r121);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r121 = fmaf(r84, r111, r98 * r112);
    r89 = fmaf(r84, r119, r98 * r67);
    r120 = fmaf(r84, r118, r98 * r91);
    r70 = fmaf(r84, r71, r98 * r90);
    WriteSum4<float, float>((float *)inout_shared, r121, r89, r120, r70);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r84 = fmaf(r84, r58, r98 * r114);
    r98 = fmaf(r111, r119, r112 * r67);
    r70 = fmaf(r111, r118, r112 * r91);
    r120 = fmaf(r111, r71, r112 * r90);
    WriteSum4<float, float>((float *)inout_shared, r84, r98, r70, r120);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r111 = fmaf(r111, r58, r112 * r114);
    r112 = fmaf(r67, r91, r119 * r118);
    r120 = fmaf(r67, r90, r119 * r71);
    r119 = fmaf(r119, r58, r67 * r114);
    WriteSum4<float, float>((float *)inout_shared, r111, r112, r120, r119);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r119 = fmaf(r118, r71, r91 * r90);
    r91 = fmaf(r91, r114, r118 * r58);
    r58 = fmaf(r71, r58, r90 * r114);
    WriteSum3<float, float>((float *)inout_shared, r119, r91, r58);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r58 = r2 * r24;
    r107 = r107 + r65;
    r107 = r107 + r63;
    r63 = r2 * r32;
    r79 = r83 + r79;
    r79 = r79 + r104;
    r79 = r79 + r103;
    r63 = fmaf(r79, r63, r107 * r58);
    r58 = r2 * r20;
    r104 = r13 * r17;
    r104 = r104 * r60;
    r72 = r18 * r72;
    r91 = r104 + r72;
    r91 = r91 + r69;
    r76 = r76 + r73;
    r76 = r76 + r110;
    r58 = fmaf(r76, r30, r91 * r58);
    r63 = r63 + r58;
    r63 = fmaf(r38, r42, r11 * r63);
    r110 = r16 * r17;
    r110 = r110 * r22;
    r7 = r7 + r110;
    r69 = r24 * r85;
    r69 = r69 * r79;
    r119 = r76 * r86;
    r71 = r69 + r119;
    r114 = r20 * r22;
    r114 = fmaf(r76, r33, r107 * r114);
    r90 = r2 * r24;
    r90 = fmaf(r79, r30, r91 * r90);
    r114 = r114 + r90;
    r63 = fmaf(r39, r7, r63);
    r63 = fmaf(r9, r71, r63);
    r63 = fmaf(r10, r114, r63);
    r114 = r35 * r63;
    r71 = r22 * r55;
    r7 = r2 * r32;
    r7 = fmaf(r107, r30, r91 * r7);
    r118 = r2 * r24;
    r120 = r2 * r20;
    r120 = fmaf(r79, r120, r76 * r118);
    r7 = r7 + r120;
    r118 = r22 * r24;
    r79 = fmaf(r79, r33, r107 * r118);
    r79 = r79 + r58;
    r79 = fmaf(r9, r79, r10 * r7);
    r7 = r18 * r18;
    r58 = r6 * r49;
    r118 = r7 + r58;
    r112 = r19 * r19;
    r111 = r17 * r17;
    r111 = r111 * r6;
    r67 = r112 + r111;
    r70 = r118 + r67;
    r98 = r17 * r18;
    r98 = r98 * r22;
    r50 = r50 + r98;
    r84 = r29 * r85;
    r84 = r84 * r91;
    r69 = r69 + r84;
    r79 = fmaf(r38, r70, r79);
    r79 = fmaf(r39, r50, r79);
    r79 = fmaf(r11, r69, r79);
    r71 = r71 * r79;
    r69 = r2 * r28;
    r69 = r69 * r63;
    r69 = fmaf(r36, r69, r92 * r71);
    r71 = r2 * r55;
    r119 = r84 + r119;
    r84 = r29 * r22;
    r91 = fmaf(r91, r33, r107 * r84);
    r91 = r91 + r120;
    r91 = fmaf(r11, r91, r10 * r119);
    r111 = r7 + r111;
    r7 = r6 * r112;
    r119 = r49 + r7;
    r111 = r111 + r119;
    r120 = r2 * r20;
    r84 = r2 * r32;
    r84 = fmaf(r76, r84, r107 * r120);
    r84 = r84 + r90;
    r91 = fmaf(r39, r111, r91);
    r91 = fmaf(r38, r51, r91);
    r91 = fmaf(r9, r84, r91);
    r71 = r71 * r91;
    r69 = fmaf(r36, r71, r69);
    r84 = r22 * r28;
    r84 = r84 * r28;
    r84 = r84 * r79;
    r69 = fmaf(r27, r84, r69);
    r84 = r69 * r31;
    r84 = fmaf(r3, r84, r31 * r114);
    r84 = fmaf(r79, r78, r84);
    r114 = r35 * r91;
    r71 = r1 * r55;
    r71 = r71 * r69;
    r71 = fmaf(r31, r71, r31 * r114);
    r114 = r55 * r79;
    r71 = fmaf(r101, r114, r71);
    r114 = r2 * r24;
    r26 = r94 + r26;
    r26 = r26 + r77;
    r77 = r2 * r32;
    r111 = r12 * r16;
    r111 = r111 * r60;
    r60 = r68 + r111;
    r60 = r60 + r66;
    r60 = r60 + r72;
    r77 = fmaf(r60, r77, r26 * r114);
    r114 = r2 * r20;
    r105 = r83 + r105;
    r105 = r105 + r80;
    r105 = r105 + r103;
    r61 = r61 + r57;
    r61 = r61 + r15;
    r61 = r61 + r65;
    r114 = fmaf(r61, r30, r105 * r114);
    r77 = r77 + r114;
    r65 = r16 * r18;
    r65 = r65 * r22;
    r8 = r8 + r65;
    r8 = fmaf(r37, r8, r11 * r77);
    r77 = r18 * r18;
    r77 = r77 * r6;
    r49 = r49 + r77;
    r49 = r49 + r67;
    r67 = r24 * r85;
    r67 = r67 * r60;
    r15 = r61 * r86;
    r103 = r67 + r15;
    r80 = r20 * r22;
    r80 = fmaf(r61, r33, r26 * r80);
    r83 = r2 * r24;
    r83 = fmaf(r60, r30, r105 * r83);
    r80 = r80 + r83;
    r8 = fmaf(r39, r49, r8);
    r8 = fmaf(r9, r103, r8);
    r8 = fmaf(r10, r80, r8);
    r80 = r35 * r8;
    r103 = r2 * r32;
    r103 = fmaf(r26, r30, r105 * r103);
    r49 = r2 * r20;
    r72 = r2 * r24;
    r72 = fmaf(r61, r72, r60 * r49);
    r103 = r103 + r72;
    r49 = r22 * r24;
    r60 = fmaf(r60, r33, r26 * r49);
    r60 = r60 + r114;
    r60 = fmaf(r9, r60, r10 * r103);
    r103 = r17 * r17;
    r77 = r103 + r77;
    r119 = r119 + r77;
    r114 = r29 * r85;
    r114 = r114 * r105;
    r67 = r67 + r114;
    r60 = fmaf(r39, r40, r60);
    r60 = fmaf(r37, r119, r60);
    r60 = fmaf(r11, r67, r60);
    r80 = fmaf(r60, r78, r31 * r80);
    r67 = r22 * r92;
    r119 = r55 * r60;
    r49 = r2 * r55;
    r66 = r29 * r22;
    r105 = fmaf(r105, r33, r26 * r66);
    r105 = r105 + r72;
    r39 = fmaf(r39, r44, r11 * r105);
    r98 = r52 + r98;
    r52 = r2 * r20;
    r105 = r2 * r32;
    r105 = fmaf(r61, r105, r26 * r52);
    r105 = r105 + r83;
    r15 = r114 + r15;
    r39 = fmaf(r37, r98, r39);
    r39 = fmaf(r9, r105, r39);
    r39 = fmaf(r10, r15, r39);
    r49 = r49 * r39;
    r49 = fmaf(r36, r49, r119 * r67);
    r67 = r2 * r28;
    r67 = r67 * r8;
    r49 = fmaf(r36, r67, r49);
    r15 = r22 * r28;
    r15 = r15 * r28;
    r15 = r15 * r60;
    r49 = fmaf(r27, r15, r49);
    r15 = r49 * r31;
    r80 = fmaf(r3, r15, r80);
    r15 = r1 * r55;
    r15 = r15 * r49;
    r119 = fmaf(r101, r119, r31 * r15);
    r15 = r35 * r39;
    r119 = fmaf(r31, r15, r119);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r84, r71, r80, r119);
    r15 = r0 * r1;
    r15 = r15 * r2;
    r15 = r15 * r28;
    r15 = r15 * r55;
    r15 = r15 * r27;
    r67 = r29 * r85;
    r75 = r94 + r75;
    r75 = r75 + r73;
    r75 = r75 + r25;
    r67 = r67 * r75;
    r85 = r24 * r85;
    r57 = r62 + r57;
    r57 = r57 + r109;
    r85 = r85 * r57;
    r109 = r67 + r85;
    r62 = r2 * r32;
    r106 = r82 + r106;
    r62 = fmaf(r106, r30, r75 * r62);
    r82 = r2 * r24;
    r64 = r68 + r64;
    r64 = r64 + r104;
    r64 = r64 + r111;
    r111 = r2 * r20;
    r111 = fmaf(r57, r111, r64 * r82);
    r62 = r62 + r111;
    r62 = fmaf(r10, r62, r11 * r109);
    r65 = r41 + r65;
    r41 = r22 * r24;
    r41 = fmaf(r57, r33, r106 * r41);
    r109 = r2 * r20;
    r109 = fmaf(r64, r30, r75 * r109);
    r41 = r41 + r109;
    r62 = fmaf(r38, r65, r62);
    r62 = fmaf(r37, r53, r62);
    r62 = fmaf(r9, r41, r62);
    r41 = r22 * r55;
    r41 = r41 * r62;
    r65 = r22 * r28;
    r65 = r65 * r28;
    r65 = r65 * r62;
    r65 = fmaf(r27, r65, r92 * r41);
    r41 = r2 * r55;
    r86 = r64 * r86;
    r67 = r67 + r86;
    r82 = r2 * r20;
    r104 = r2 * r32;
    r104 = fmaf(r64, r104, r106 * r82);
    r82 = r2 * r24;
    r30 = fmaf(r57, r30, r75 * r82);
    r104 = r104 + r30;
    r104 = fmaf(r9, r104, r10 * r67);
    r67 = r29 * r22;
    r75 = fmaf(r75, r33, r106 * r67);
    r75 = r75 + r111;
    r110 = r43 + r110;
    r58 = r112 + r58;
    r58 = r58 + r77;
    r104 = fmaf(r11, r75, r104);
    r104 = fmaf(r38, r110, r104);
    r104 = fmaf(r37, r58, r104);
    r41 = r41 * r104;
    r65 = fmaf(r36, r41, r65);
    r58 = r2 * r28;
    r110 = r20 * r22;
    r33 = fmaf(r64, r33, r106 * r110);
    r33 = r33 + r30;
    r86 = r85 + r86;
    r86 = fmaf(r9, r86, r10 * r33);
    r7 = r103 + r7;
    r7 = r7 + r118;
    r118 = r2 * r24;
    r103 = r2 * r32;
    r103 = fmaf(r57, r103, r106 * r118);
    r103 = r103 + r109;
    r86 = fmaf(r37, r45, r86);
    r86 = fmaf(r38, r7, r86);
    r86 = fmaf(r11, r103, r86);
    r58 = r58 * r86;
    r65 = fmaf(r36, r58, r65);
    r58 = r65 * r31;
    r58 = fmaf(r3, r58, r62 * r78);
    r41 = r35 * r86;
    r58 = fmaf(r31, r41, r58);
    r41 = r35 * r104;
    r103 = r55 * r62;
    r103 = fmaf(r101, r103, r31 * r41);
    r41 = r1 * r55;
    r41 = r41 * r65;
    r103 = fmaf(r31, r41, r103);
    r41 = r35 * r31;
    r11 = r0 * r2;
    r11 = r11 * r28;
    r11 = r11 * r27;
    r11 = fmaf(r3, r11, r41);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r58, r103, r11, r15);
    r7 = r0 * r1;
    r7 = r7 * r2;
    r7 = r7 * r55;
    r7 = fmaf(r92, r7, r41);
    r41 = r22 * r28;
    r41 = r41 * r28;
    r38 = r22 * r55;
    r38 = fmaf(r92, r38, r27 * r41);
    r41 = r38 * r31;
    r41 = fmaf(r3, r41, r78);
    r78 = r1 * r55;
    r78 = r78 * r38;
    r101 = fmaf(r55, r101, r31 * r78);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r15, r7, r41, r101);
    r78 = r6 * r5;
    r27 = r6 * r4;
    r27 = fmaf(r84, r27, r71 * r78);
    r78 = r6 * r4;
    r37 = r6 * r5;
    r37 = fmaf(r119, r37, r80 * r78);
    r78 = r6 * r5;
    r109 = r6 * r4;
    r109 = fmaf(r58, r109, r103 * r78);
    r78 = r6 * r4;
    r118 = r22 * r5;
    r57 = r0 * r3;
    r57 = r57 * r92;
    r118 = fmaf(r57, r118, r11 * r78);
    WriteSum4<float, float>((float *)inout_shared, r27, r37, r109, r118);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r118 = r6 * r4;
    r109 = r6 * r5;
    r109 = fmaf(r101, r109, r41 * r118);
    r118 = r6 * r5;
    r37 = r22 * r4;
    r37 = fmaf(r57, r37, r7 * r118);
    WriteSum2<float, float>((float *)inout_shared, r37, r109);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r109 = fmaf(r84, r84, r71 * r71);
    r37 = fmaf(r80, r80, r119 * r119);
    r118 = fmaf(r103, r103, r58 * r58);
    r57 = r0 * r0;
    r27 = 4.00000000000000000e+00;
    r34 = r34 * r34;
    r34 = 1.0 / r34;
    r57 = r57 * r1;
    r57 = r57 * r28;
    r57 = r57 * r55;
    r57 = r57 * r55;
    r57 = r57 * r27;
    r57 = r57 * r34;
    r57 = r57 * r3;
    r3 = fmaf(r11, r11, r57);
    WriteSum4<float, float>((float *)inout_shared, r109, r37, r118, r3);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r57 = fmaf(r7, r7, r57);
    r3 = fmaf(r41, r41, r101 * r101);
    WriteSum2<float, float>((float *)inout_shared, r57, r3);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r3 = fmaf(r71, r119, r84 * r80);
    r57 = fmaf(r84, r58, r71 * r103);
    r118 = fmaf(r71, r15, r84 * r11);
    r37 = fmaf(r84, r15, r71 * r7);
    WriteSum4<float, float>((float *)inout_shared, r3, r57, r118, r37);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r71 = fmaf(r71, r101, r84 * r41);
    r84 = fmaf(r119, r103, r80 * r58);
    r37 = fmaf(r119, r15, r80 * r11);
    r118 = fmaf(r80, r15, r119 * r7);
    WriteSum4<float, float>((float *)inout_shared, r71, r84, r37, r118);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r119 = fmaf(r119, r101, r80 * r41);
    r80 = fmaf(r58, r41, r103 * r101);
    r118 = fmaf(r103, r15, r58 * r11);
    r58 = fmaf(r58, r15, r103 * r7);
    WriteSum4<float, float>((float *)inout_shared, r119, r118, r58, r80);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r80 = fmaf(r11, r15, r7 * r15);
    r11 = fmaf(r101, r15, r11 * r41);
    r15 = fmaf(r41, r15, r7 * r101);
    WriteSum3<float, float>((float *)inout_shared, r80, r11, r15);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r15 = r0 * r56;
    r15 = r15 * r28;
    r15 = r15 * r21;
    r11 = r28 * r35;
    r11 = r11 * r56;
    r80 = r55 * r35;
    r80 = r80 * r56;
    r41 = r21 * r31;
    r101 = r55 * r41;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 0 * out_calib_jac_num_alloc, global_thread_idx, r11, r80,
        r15, r101);
    r7 = r6 * r4;
    r58 = r6 * r5;
    r118 = r6 * r28;
    r118 = r118 * r35;
    r118 = r118 * r4;
    r119 = r6 * r55;
    r119 = r119 * r35;
    r119 = r119 * r5;
    r119 = fmaf(r56, r119, r56 * r118);
    r118 = r6 * r4;
    r56 = r6 * r55;
    r56 = r56 * r5;
    r56 = fmaf(r41, r56, r15 * r118);
    WriteSum4<float, float>((float *)inout_shared, r119, r56, r7, r58);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r58 = r28 * r28;
    r58 = r58 * r35;
    r7 = r55 * r55;
    r7 = r7 * r35;
    r7 = fmaf(r99, r7, r99 * r58);
    r58 = r0 * r0;
    r58 = r58 * r55;
    r58 = r58 * r55;
    r58 = r58 * r21;
    r58 = r58 * r21;
    r99 = r0 * r0;
    r99 = r99 * r28;
    r99 = r99 * r28;
    r99 = r99 * r21;
    r99 = r99 * r21;
    r99 = fmaf(r36, r99, r36 * r58);
    WriteSum4<float, float>((float *)inout_shared, r7, r99, r23, r23);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r23 = r28 * r28;
    r23 = r23 * r21;
    r99 = r55 * r55;
    r99 = r99 * r21;
    r99 = fmaf(r100, r99, r100 * r23);
    WriteSum4<float, float>((float *)inout_shared, r99, r11, r80, r15);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r15 = 0.00000000000000000e+00;
    WriteSum2<float, float>((float *)inout_shared, r101, r15);
  };
  FlushSumShared<2, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialRigFixedPointResJacFirst(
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
  SimpleRadialRigFixedPointResJacFirstKernel<<<n_blocks, 1024>>>(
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