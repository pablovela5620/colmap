#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_res_jac.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) OpencvFisheyeResJacKernel(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *calib, unsigned int calib_num_alloc, SharedIndex *calib_indices,
    float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
    float *pixel, unsigned int pixel_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *out_pose_jac,
    unsigned int out_pose_jac_num_alloc, float *const out_pose_njtr,
    unsigned int out_pose_njtr_num_alloc, float *const out_pose_precond_diag,
    unsigned int out_pose_precond_diag_num_alloc,
    float *const out_pose_precond_tril,
    unsigned int out_pose_precond_tril_num_alloc, float *out_calib_jac,
    unsigned int out_calib_jac_num_alloc, float *const out_calib_njtr,
    unsigned int out_calib_njtr_num_alloc, float *const out_calib_precond_diag,
    unsigned int out_calib_precond_diag_num_alloc,
    float *const out_calib_precond_tril,
    unsigned int out_calib_precond_tril_num_alloc, float *out_point_jac,
    unsigned int out_point_jac_num_alloc, float *const out_point_njtr,
    unsigned int out_point_njtr_num_alloc, float *const out_point_precond_diag,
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

  __shared__ SharedIndex calib_indices_loc[1024];
  calib_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? calib_indices[global_thread_idx]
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
      r105, r106, r107, r108, r109, r110, r111, r112, r113;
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
    ReadIdx3<1024, float, float, float4>(sensor_from_rig,
                                         4 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r7, r8, r9);
  };
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r10, r11, r12);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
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
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig,
                                         0 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r19, r20, r21, r22);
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
    r7 = fmaf(r10, r29, r7);
    r32 = 2.00000000000000000e+00;
    r33 = r32 * r30;
    r34 = fmaf(r18, r19, r15 * r22);
    r35 = r16 * r21;
    r34 = fmaf(r6, r35, r34);
    r34 = fmaf(r17, r20, r34);
    r33 = r33 * r34;
    r35 = fmaf(r16, r20, r15 * r19);
    r35 = fmaf(r17, r21, r35);
    r35 = fmaf(r6, r35, r18 * r22);
    r36 = r14 * r35;
    r37 = fmaf(r25, r36, r33);
    r38 = r25 * r32;
    r38 = r38 * r34;
    r39 = r32 * r30;
    r39 = fmaf(r35, r39, r38);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r40, r41, r42);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r43 = r19 * r21;
    r43 = r43 * r32;
    r44 = r20 * r22;
    r44 = fmaf(r32, r44, r43);
    r45 = r21 * r22;
    r46 = r19 * r20;
    r46 = r46 * r32;
    r45 = fmaf(r14, r45, r46);
    r47 = r21 * r21;
    r47 = r47 * r14;
    r48 = r20 * r20;
    r48 = fmaf(r14, r48, r13);
    r49 = r47 + r48;
    r7 = fmaf(r11, r37, r7);
    r7 = fmaf(r12, r39, r7);
    r7 = fmaf(r42, r44, r7);
    r7 = fmaf(r41, r45, r7);
    r7 = fmaf(r40, r49, r7);
    r50 = r7 * r7;
    r51 = r7 * r7;
    r52 = r2 + r51;
    r53 = r25 * r32;
    r53 = fmaf(r35, r53, r33);
    r8 = fmaf(r10, r53, r8);
    r33 = r21 * r22;
    r33 = fmaf(r32, r33, r46);
    r47 = r13 + r47;
    r46 = r19 * r19;
    r46 = r46 * r14;
    r47 = r47 + r46;
    r54 = r20 * r21;
    r54 = r54 * r32;
    r55 = r19 * r22;
    r55 = fmaf(r14, r55, r54);
    r56 = r25 * r32;
    r56 = r56 * r30;
    r57 = fmaf(r34, r36, r56);
    r28 = r13 + r28;
    r58 = r14 * r34;
    r58 = r58 * r34;
    r28 = r28 + r58;
    r8 = fmaf(r40, r33, r8);
    r8 = fmaf(r41, r47, r8);
    r8 = fmaf(r42, r55, r8);
    r8 = fmaf(r12, r57, r8);
    r8 = fmaf(r11, r28, r8);
    r38 = fmaf(r30, r36, r38);
    r9 = fmaf(r10, r38, r9);
    r59 = r20 * r22;
    r59 = fmaf(r14, r59, r43);
    r48 = r46 + r48;
    r46 = r19 * r22;
    r46 = fmaf(r32, r46, r54);
    r54 = r32 * r34;
    r54 = fmaf(r35, r54, r56);
    r31 = r13 + r31;
    r31 = r31 + r58;
    r9 = fmaf(r40, r59, r9);
    r9 = fmaf(r42, r48, r9);
    r9 = fmaf(r41, r46, r9);
    r9 = fmaf(r11, r54, r9);
    r9 = fmaf(r12, r31, r9);
    r52 = fmaf(r8, r8, r52);
    r52 = fmaf(r9, r9, r52);
    r41 = 1.0 / r52;
    r50 = fmaf(r41, r50, r2);
    r42 = r8 * r8;
    r50 = fmaf(r41, r42, r50);
    r42 = sqrtf(r50);
    r40 = rsqrtf(r52);
    r58 = r9 * r40;
    r2 = copysignf(r2, r58);
    r58 = r2 + r58;
    r2 = atan2f(r42, r58);
  };
  LoadShared<4, float, float>(calib, 0 * calib_num_alloc, calib_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       calib_indices_loc[threadIdx.x].target, r56, r43, r60,
                       r61);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r62 = r56 * r7;
    r63 = r2 * r62;
    r64 = r2 * r2;
    r0 = fmaf(r1, r64, r0);
    r61 = fmaf(r0, r64, r61);
    r60 = fmaf(r61, r64, r60);
    r65 = fmaf(r60, r64, r13);
    r66 = rsqrtf(r50);
    r67 = r66 * r40;
    r68 = r65 * r67;
    r4 = fmaf(r68, r63, r4);
    r5 = fmaf(r5, r6, r3);
    r3 = r43 * r8;
    r63 = r2 * r3;
    r5 = fmaf(r68, r63, r5);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r4, r5);
    r63 = r32 * r7;
    r69 = r32 * r35;
    r70 = 5.00000000000000000e-01;
    r71 = fmaf(r70, r24, r70 * r23);
    r72 = -5.00000000000000000e-01;
    r71 = fmaf(r72, r27, r71);
    r71 = fmaf(r70, r26, r71);
    r73 = r15 * r22;
    r74 = r18 * r19;
    r74 = fmaf(r72, r74, r72 * r73);
    r73 = r17 * r20;
    r74 = fmaf(r72, r73, r74);
    r75 = r16 * r21;
    r74 = fmaf(r70, r75, r74);
    r75 = r30 * r74;
    r69 = fmaf(r32, r75, r71 * r69);
    r73 = r32 * r34;
    r76 = r16 * r22;
    r77 = r17 * r19;
    r77 = fmaf(r70, r77, r72 * r76);
    r76 = r18 * r20;
    r77 = fmaf(r72, r76, r77);
    r78 = r15 * r21;
    r77 = fmaf(r72, r78, r77);
    r78 = r25 * r32;
    r76 = r18 * r22;
    r79 = r15 * r19;
    r79 = fmaf(r72, r79, r70 * r76);
    r76 = r16 * r20;
    r79 = fmaf(r72, r76, r79);
    r80 = r17 * r21;
    r79 = fmaf(r72, r80, r79);
    r78 = r78 * r79;
    r73 = fmaf(r77, r73, r78);
    r69 = r69 + r73;
    r80 = r32 * r30;
    r80 = r80 * r79;
    r76 = r32 * r34;
    r76 = r76 * r71;
    r81 = r80 + r76;
    r82 = r14 * r25;
    r81 = fmaf(r74, r82, r81);
    r81 = fmaf(r77, r36, r81);
    r81 = fmaf(r11, r81, r12 * r69);
    r69 = r30 * r71;
    r82 = -4.00000000000000000e+00;
    r69 = r69 * r82;
    r83 = r25 * r77;
    r84 = r82 * r83;
    r85 = r69 + r84;
    r81 = fmaf(r10, r85, r81);
    r85 = r32 * r8;
    r86 = r14 * r34;
    r87 = r79 * r36;
    r86 = fmaf(r74, r86, r87);
    r88 = r32 * r30;
    r88 = r88 * r77;
    r89 = r25 * r32;
    r89 = fmaf(r71, r89, r88);
    r86 = r86 + r89;
    r90 = r34 * r82;
    r91 = r79 * r90;
    r84 = r84 + r91;
    r84 = fmaf(r11, r84, r12 * r86);
    r86 = r32 * r35;
    r86 = fmaf(r77, r86, r76);
    r76 = r25 * r32;
    r76 = fmaf(r74, r76, r80);
    r86 = r86 + r76;
    r84 = fmaf(r10, r86, r84);
    r85 = fmaf(r84, r85, r81 * r63);
    r63 = r32 * r9;
    r86 = r32 * r34;
    r86 = r86 * r74;
    r80 = r32 * r35;
    r80 = r80 * r79;
    r92 = r86 + r80;
    r89 = r89 + r92;
    r71 = fmaf(r71, r36, r14 * r75);
    r71 = r71 + r73;
    r71 = fmaf(r10, r71, r11 * r89);
    r91 = r69 + r91;
    r71 = fmaf(r12, r91, r71);
    r85 = fmaf(r71, r63, r85);
    r63 = r85 * r62;
    r91 = r2 * r65;
    r69 = r52 * r52;
    r52 = r52 * r69;
    r52 = rsqrtf(r52);
    r52 = r72 * r52;
    r91 = r91 * r66;
    r91 = r91 * r52;
    r61 = r2 * r61;
    r89 = r58 * r58;
    r93 = r89 + r50;
    r93 = 1.0 / r93;
    r93 = r93 * r89;
    r94 = r32 * r93;
    r61 = r61 * r94;
    r66 = r70 * r66;
    r58 = 1.0 / r58;
    r66 = r66 * r58;
    r58 = r7 * r7;
    r69 = 1.0 / r69;
    r69 = r6 * r69;
    r58 = r58 * r85;
    r95 = r32 * r8;
    r95 = r95 * r84;
    r95 = fmaf(r41, r95, r69 * r58);
    r58 = r8 * r8;
    r58 = r58 * r85;
    r95 = fmaf(r69, r58, r95);
    r96 = r32 * r7;
    r96 = r96 * r81;
    r95 = fmaf(r41, r96, r95);
    r42 = r6 * r42;
    r89 = 1.0 / r89;
    r42 = r42 * r89;
    r89 = r9 * r85;
    r71 = fmaf(r71, r40, r52 * r89);
    r71 = fmaf(r71, r42, r95 * r66);
    r89 = r2 * r0;
    r89 = r89 * r71;
    r96 = r2 * r64;
    r1 = r1 * r96;
    r1 = r1 * r94;
    r89 = fmaf(r71, r1, r94 * r89);
    r89 = fmaf(r89, r64, r71 * r61);
    r58 = r2 * r60;
    r58 = r58 * r71;
    r58 = fmaf(r94, r58, r89 * r64);
    r89 = r2 * r58;
    r89 = r89 * r67;
    r89 = fmaf(r62, r89, r91 * r63);
    r63 = r71 * r62;
    r63 = r63 * r93;
    r89 = fmaf(r68, r63, r89);
    r97 = r95 * r62;
    r98 = r72 * r2;
    r99 = r50 * r50;
    r99 = r50 * r99;
    r99 = rsqrtf(r99);
    r98 = r98 * r65;
    r98 = r98 * r40;
    r98 = r98 * r99;
    r89 = fmaf(r98, r97, r89);
    r99 = r56 * r2;
    r99 = r99 * r68;
    r89 = fmaf(r81, r99, r89);
    r81 = r43 * r2;
    r81 = r81 * r84;
    r84 = r95 * r3;
    r84 = fmaf(r98, r84, r68 * r81);
    r81 = r71 * r3;
    r81 = r81 * r93;
    r84 = fmaf(r68, r81, r84);
    r97 = r2 * r58;
    r97 = r97 * r67;
    r84 = fmaf(r3, r97, r84);
    r63 = r85 * r3;
    r84 = fmaf(r91, r63, r84);
    r80 = r88 + r80;
    r88 = r25 * r32;
    r24 = fmaf(r72, r24, r72 * r23);
    r24 = fmaf(r70, r27, r24);
    r24 = fmaf(r72, r26, r24);
    r88 = r88 * r24;
    r26 = r32 * r34;
    r27 = r15 * r22;
    r23 = r18 * r19;
    r23 = fmaf(r70, r23, r70 * r27);
    r27 = r17 * r20;
    r23 = fmaf(r70, r27, r23);
    r63 = r16 * r21;
    r23 = fmaf(r72, r63, r23);
    r26 = fmaf(r23, r26, r88);
    r80 = r80 + r26;
    r63 = r30 * r79;
    r63 = r63 * r82;
    r27 = r25 * r82;
    r27 = r27 * r23;
    r97 = r63 + r27;
    r97 = fmaf(r10, r97, r12 * r80);
    r80 = fmaf(r23, r36, r14 * r83);
    r81 = r32 * r34;
    r81 = r81 * r79;
    r100 = r32 * r30;
    r100 = fmaf(r24, r100, r81);
    r80 = r80 + r100;
    r97 = fmaf(r11, r80, r97);
    r80 = r32 * r8;
    r101 = r14 * r34;
    r101 = fmaf(r77, r101, r78);
    r78 = r32 * r30;
    r78 = r78 * r23;
    r101 = r101 + r78;
    r101 = fmaf(r24, r36, r101);
    r102 = r32 * r35;
    r83 = fmaf(r32, r83, r23 * r102);
    r83 = r83 + r100;
    r83 = fmaf(r10, r83, r12 * r101);
    r101 = r24 * r90;
    r27 = r27 + r101;
    r83 = fmaf(r11, r27, r83);
    r27 = r32 * r7;
    r27 = fmaf(r97, r27, r83 * r80);
    r80 = r32 * r9;
    r102 = r14 * r30;
    r102 = fmaf(r77, r102, r87);
    r102 = r102 + r26;
    r26 = r32 * r35;
    r26 = fmaf(r24, r26, r78);
    r26 = r26 + r73;
    r26 = fmaf(r11, r26, r10 * r102);
    r101 = r63 + r101;
    r26 = fmaf(r12, r101, r26);
    r27 = fmaf(r26, r80, r27);
    r80 = r27 * r62;
    r80 = fmaf(r91, r80, r97 * r99);
    r101 = r9 * r27;
    r101 = fmaf(r52, r101, r26 * r40);
    r26 = r32 * r7;
    r26 = r26 * r97;
    r97 = r8 * r8;
    r97 = r97 * r27;
    r97 = fmaf(r69, r97, r41 * r26);
    r26 = r32 * r8;
    r26 = r26 * r83;
    r97 = fmaf(r41, r26, r97);
    r63 = r7 * r7;
    r63 = r63 * r27;
    r97 = fmaf(r69, r63, r97);
    r101 = fmaf(r97, r66, r101 * r42);
    r63 = r101 * r62;
    r63 = r63 * r93;
    r80 = fmaf(r68, r63, r80);
    r26 = r97 * r62;
    r80 = fmaf(r98, r26, r80);
    r102 = r2 * r60;
    r102 = r102 * r101;
    r73 = r2 * r0;
    r73 = r73 * r101;
    r73 = fmaf(r101, r1, r94 * r73);
    r73 = fmaf(r73, r64, r101 * r61);
    r73 = fmaf(r73, r64, r94 * r102);
    r102 = r2 * r73;
    r102 = r102 * r67;
    r80 = fmaf(r62, r102, r80);
    r102 = r2 * r73;
    r102 = r102 * r67;
    r26 = r97 * r3;
    r26 = fmaf(r98, r26, r3 * r102);
    r102 = r101 * r3;
    r102 = r102 * r93;
    r26 = fmaf(r68, r102, r26);
    r63 = r27 * r3;
    r26 = fmaf(r91, r63, r26);
    r78 = r43 * r2;
    r78 = r78 * r83;
    r26 = fmaf(r68, r78, r26);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r89, r84,
        r80, r26);
    r78 = r8 * r8;
    r63 = r32 * r9;
    r102 = r16 * r22;
    r83 = r17 * r19;
    r83 = fmaf(r72, r83, r70 * r102);
    r102 = r18 * r20;
    r83 = fmaf(r70, r102, r83);
    r72 = r15 * r21;
    r83 = fmaf(r70, r72, r83);
    r90 = r83 * r90;
    r75 = r82 * r75;
    r72 = r90 + r75;
    r102 = r25 * r32;
    r102 = r102 * r83;
    r81 = r81 + r102;
    r70 = r14 * r30;
    r81 = fmaf(r24, r70, r81);
    r81 = fmaf(r74, r36, r81);
    r81 = fmaf(r10, r81, r12 * r72);
    r72 = r32 * r34;
    r70 = r32 * r35;
    r70 = fmaf(r83, r70, r24 * r72);
    r70 = r70 + r76;
    r81 = fmaf(r11, r70, r81);
    r70 = r32 * r8;
    r72 = r32 * r30;
    r72 = r72 * r83;
    r88 = r88 + r72;
    r88 = r88 + r92;
    r92 = r14 * r34;
    r36 = fmaf(r83, r36, r24 * r92);
    r36 = r36 + r76;
    r36 = fmaf(r12, r36, r10 * r88);
    r79 = r25 * r79;
    r79 = r79 * r82;
    r90 = r79 + r90;
    r36 = fmaf(r11, r90, r36);
    r70 = fmaf(r36, r70, r81 * r63);
    r63 = r32 * r7;
    r72 = r86 + r72;
    r86 = r14 * r25;
    r72 = fmaf(r24, r86, r72);
    r72 = r72 + r87;
    r75 = r79 + r75;
    r75 = fmaf(r10, r75, r11 * r72);
    r10 = r32 * r35;
    r10 = fmaf(r74, r10, r102);
    r10 = r10 + r100;
    r75 = fmaf(r12, r10, r75);
    r70 = fmaf(r75, r63, r70);
    r78 = r78 * r70;
    r63 = r7 * r7;
    r63 = r63 * r70;
    r63 = fmaf(r69, r63, r69 * r78);
    r78 = r32 * r8;
    r78 = r78 * r36;
    r63 = fmaf(r41, r78, r63);
    r10 = r32 * r7;
    r10 = r10 * r75;
    r63 = fmaf(r41, r10, r63);
    r10 = r9 * r70;
    r81 = fmaf(r81, r40, r52 * r10);
    r81 = fmaf(r81, r42, r63 * r66);
    r10 = r2 * r0;
    r10 = r10 * r81;
    r10 = fmaf(r94, r10, r81 * r1);
    r10 = fmaf(r10, r64, r81 * r61);
    r78 = r2 * r60;
    r78 = r78 * r81;
    r78 = fmaf(r94, r78, r10 * r64);
    r10 = r2 * r78;
    r10 = r10 * r67;
    r75 = fmaf(r75, r99, r62 * r10);
    r10 = r70 * r62;
    r75 = fmaf(r91, r10, r75);
    r12 = r63 * r62;
    r75 = fmaf(r98, r12, r75);
    r100 = r81 * r62;
    r100 = r100 * r93;
    r75 = fmaf(r68, r100, r75);
    r100 = r63 * r3;
    r12 = r81 * r3;
    r12 = r12 * r93;
    r12 = fmaf(r68, r12, r98 * r100);
    r100 = r43 * r2;
    r100 = r100 * r36;
    r12 = fmaf(r68, r100, r12);
    r36 = r70 * r3;
    r12 = fmaf(r91, r36, r12);
    r10 = r2 * r78;
    r10 = r10 * r67;
    r12 = fmaf(r3, r10, r12);
    r10 = r32 * r49;
    r36 = r32 * r33;
    r36 = fmaf(r8, r36, r7 * r10);
    r10 = r32 * r59;
    r36 = fmaf(r9, r10, r36);
    r10 = r9 * r36;
    r10 = fmaf(r59, r40, r52 * r10);
    r100 = r8 * r8;
    r102 = r36 * r69;
    r74 = r32 * r49;
    r74 = r74 * r7;
    r74 = fmaf(r41, r74, r102 * r100);
    r100 = r7 * r7;
    r74 = fmaf(r102, r100, r74);
    r102 = r32 * r33;
    r102 = r102 * r8;
    r74 = fmaf(r41, r102, r74);
    r10 = fmaf(r74, r66, r10 * r42);
    r102 = r10 * r62;
    r102 = r102 * r93;
    r102 = fmaf(r49, r99, r68 * r102);
    r100 = r36 * r62;
    r102 = fmaf(r91, r100, r102);
    r72 = r74 * r62;
    r102 = fmaf(r98, r72, r102);
    r11 = r2 * r60;
    r11 = r11 * r10;
    r79 = r2 * r0;
    r79 = r79 * r10;
    r79 = fmaf(r94, r79, r10 * r1);
    r79 = fmaf(r10, r61, r79 * r64);
    r79 = fmaf(r79, r64, r94 * r11);
    r11 = r2 * r79;
    r11 = r11 * r67;
    r102 = fmaf(r62, r11, r102);
    r11 = r43 * r33;
    r11 = r11 * r2;
    r72 = r10 * r3;
    r72 = r72 * r93;
    r72 = fmaf(r68, r72, r68 * r11);
    r11 = r36 * r3;
    r72 = fmaf(r91, r11, r72);
    r100 = r74 * r3;
    r72 = fmaf(r98, r100, r72);
    r87 = r2 * r79;
    r87 = r87 * r67;
    r72 = fmaf(r3, r87, r72);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r75, r12,
        r102, r72);
    r87 = r8 * r8;
    r100 = r32 * r45;
    r11 = r32 * r47;
    r11 = fmaf(r8, r11, r7 * r100);
    r100 = r32 * r46;
    r11 = fmaf(r9, r100, r11);
    r87 = r87 * r11;
    r100 = r32 * r45;
    r100 = r100 * r7;
    r100 = fmaf(r41, r100, r69 * r87);
    r87 = r32 * r47;
    r87 = r87 * r8;
    r100 = fmaf(r41, r87, r100);
    r86 = r7 * r7;
    r86 = r86 * r11;
    r100 = fmaf(r69, r86, r100);
    r86 = r100 * r62;
    r87 = r11 * r91;
    r86 = fmaf(r62, r87, r98 * r86);
    r24 = r2 * r60;
    r90 = r9 * r11;
    r90 = fmaf(r46, r40, r52 * r90);
    r90 = fmaf(r90, r42, r100 * r66);
    r24 = r24 * r90;
    r82 = r2 * r0;
    r82 = r82 * r90;
    r82 = fmaf(r94, r82, r90 * r1);
    r82 = fmaf(r90, r61, r82 * r64);
    r82 = fmaf(r82, r64, r94 * r24);
    r24 = r2 * r82;
    r24 = r24 * r67;
    r86 = fmaf(r62, r24, r86);
    r88 = r90 * r62;
    r88 = r88 * r93;
    r86 = fmaf(r68, r88, r86);
    r86 = fmaf(r45, r99, r86);
    r88 = r2 * r82;
    r88 = r88 * r67;
    r88 = fmaf(r3, r88, r3 * r87);
    r87 = r43 * r47;
    r87 = r87 * r2;
    r88 = fmaf(r68, r87, r88);
    r24 = r90 * r3;
    r24 = r24 * r93;
    r88 = fmaf(r68, r24, r88);
    r76 = r100 * r3;
    r88 = fmaf(r98, r76, r88);
    r76 = r7 * r7;
    r24 = r32 * r44;
    r87 = r32 * r55;
    r87 = fmaf(r8, r87, r7 * r24);
    r24 = r32 * r48;
    r87 = fmaf(r9, r24, r87);
    r76 = r76 * r87;
    r24 = r8 * r8;
    r24 = r24 * r87;
    r24 = fmaf(r69, r24, r69 * r76);
    r76 = r32 * r44;
    r76 = r76 * r7;
    r24 = fmaf(r41, r76, r24);
    r83 = r32 * r55;
    r83 = r83 * r8;
    r24 = fmaf(r41, r83, r24);
    r83 = r9 * r87;
    r83 = fmaf(r48, r40, r52 * r83);
    r83 = fmaf(r83, r42, r24 * r66);
    r76 = r83 * r62;
    r76 = r76 * r93;
    r92 = r2 * r60;
    r92 = r92 * r83;
    r77 = r2 * r0;
    r77 = r77 * r83;
    r77 = fmaf(r94, r77, r83 * r1);
    r77 = fmaf(r83, r61, r77 * r64);
    r77 = fmaf(r77, r64, r94 * r92);
    r92 = r2 * r77;
    r92 = r92 * r67;
    r92 = fmaf(r62, r92, r68 * r76);
    r76 = r87 * r62;
    r92 = fmaf(r91, r76, r92);
    r23 = r24 * r62;
    r92 = fmaf(r98, r23, r92);
    r92 = fmaf(r44, r99, r92);
    r23 = r87 * r3;
    r76 = r83 * r3;
    r76 = r76 * r93;
    r76 = fmaf(r68, r76, r91 * r23);
    r23 = r2 * r77;
    r23 = r23 * r67;
    r76 = fmaf(r3, r23, r76);
    r103 = r24 * r3;
    r76 = fmaf(r98, r103, r76);
    r104 = r43 * r55;
    r104 = r104 * r2;
    r76 = fmaf(r68, r104, r76);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r86, r88,
        r92, r76);
    r104 = r6 * r4;
    r103 = r6 * r5;
    r103 = fmaf(r84, r103, r89 * r104);
    r104 = r6 * r5;
    r23 = r6 * r4;
    r23 = fmaf(r80, r23, r26 * r104);
    r104 = r6 * r5;
    r105 = r6 * r4;
    r105 = fmaf(r75, r105, r12 * r104);
    r104 = r6 * r4;
    r106 = r6 * r5;
    r106 = fmaf(r72, r106, r102 * r104);
    WriteSum4<float, float>((float *)inout_shared, r103, r23, r105, r106);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r106 = r6 * r4;
    r105 = r6 * r5;
    r105 = fmaf(r88, r105, r86 * r106);
    r106 = r6 * r5;
    r23 = r6 * r4;
    r23 = fmaf(r92, r23, r76 * r106);
    WriteSum2<float, float>((float *)inout_shared, r105, r23);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r23 = fmaf(r84, r84, r89 * r89);
    r105 = fmaf(r26, r26, r80 * r80);
    r106 = fmaf(r12, r12, r75 * r75);
    r103 = fmaf(r102, r102, r72 * r72);
    WriteSum4<float, float>((float *)inout_shared, r23, r105, r106, r103);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r103 = fmaf(r86, r86, r88 * r88);
    r106 = fmaf(r92, r92, r76 * r76);
    WriteSum2<float, float>((float *)inout_shared, r103, r106);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r106 = fmaf(r89, r80, r84 * r26);
    r103 = fmaf(r89, r75, r84 * r12);
    r105 = fmaf(r89, r102, r84 * r72);
    r23 = fmaf(r89, r86, r84 * r88);
    WriteSum4<float, float>((float *)inout_shared, r106, r103, r105, r23);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r89 = fmaf(r89, r92, r84 * r76);
    r84 = fmaf(r80, r75, r26 * r12);
    r23 = fmaf(r26, r72, r80 * r102);
    r105 = fmaf(r80, r86, r26 * r88);
    WriteSum4<float, float>((float *)inout_shared, r89, r84, r23, r105);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r80 = fmaf(r80, r92, r26 * r76);
    r26 = fmaf(r12, r72, r75 * r102);
    r105 = fmaf(r75, r86, r12 * r88);
    r12 = fmaf(r12, r76, r75 * r92);
    WriteSum4<float, float>((float *)inout_shared, r80, r26, r105, r12);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r12 = fmaf(r102, r86, r72 * r88);
    r72 = fmaf(r72, r76, r102 * r92);
    r76 = fmaf(r88, r76, r86 * r92);
    WriteSum3<float, float>((float *)inout_shared, r12, r72, r76);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r76 = r7 * r2;
    r76 = r76 * r68;
    r72 = r8 * r2;
    r72 = r72 * r68;
    r12 = r67 * r96;
    r12 = r12 * r62;
    r88 = r67 * r96;
    r88 = r88 * r3;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 0 * out_calib_jac_num_alloc, global_thread_idx, r76, r72,
        r12, r88);
    r92 = r67 * r62;
    r86 = r64 * r64;
    r102 = r2 * r86;
    r92 = r92 * r102;
    r105 = r67 * r3;
    r105 = r105 * r102;
    r26 = r67 * r62;
    r80 = r96 * r96;
    r75 = r2 * r80;
    r26 = r26 * r75;
    r23 = r67 * r3;
    r23 = r23 * r75;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 4 * out_calib_jac_num_alloc, global_thread_idx, r92,
        r105, r26, r23);
    r84 = r67 * r62;
    r89 = r86 * r86;
    r103 = r2 * r89;
    r84 = r84 * r103;
    r106 = r67 * r3;
    r106 = r106 * r103;
    WriteIdx2<1024, float, float, float2>(out_calib_jac,
                                          8 * out_calib_jac_num_alloc,
                                          global_thread_idx, r84, r106);
    r104 = r6 * r7;
    r104 = r104 * r2;
    r104 = r104 * r4;
    r104 = r104 * r68;
    r107 = r6 * r8;
    r107 = r107 * r2;
    r107 = r107 * r5;
    r107 = r107 * r68;
    r108 = r6 * r5;
    r108 = r108 * r67;
    r108 = r108 * r96;
    r109 = r6 * r4;
    r109 = r109 * r67;
    r109 = r109 * r96;
    r109 = fmaf(r62, r109, r3 * r108);
    r108 = r6 * r5;
    r108 = r108 * r67;
    r108 = r108 * r3;
    r96 = r6 * r4;
    r96 = r96 * r67;
    r96 = r96 * r62;
    r96 = fmaf(r102, r96, r102 * r108);
    WriteSum4<float, float>((float *)inout_shared, r104, r107, r109, r96);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r96 = r6 * r4;
    r109 = r6 * r5;
    r107 = r6 * r5;
    r107 = r107 * r67;
    r107 = r107 * r3;
    r104 = r6 * r4;
    r104 = r104 * r67;
    r104 = r104 * r62;
    r104 = fmaf(r75, r104, r75 * r107);
    r75 = r6 * r4;
    r75 = r75 * r67;
    r75 = r75 * r62;
    r75 = fmaf(r103, r75, r103 * r107);
    WriteSum4<float, float>((float *)inout_shared, r104, r75, r96, r109);
  };
  FlushSumShared<4, float>(out_calib_njtr, 4 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r109 = r7 * r7;
    r50 = 1.0 / r50;
    r96 = r41 * r50;
    r109 = r109 * r65;
    r109 = r109 * r65;
    r109 = r109 * r64;
    r109 = r109 * r96;
    r75 = r8 * r8;
    r75 = r75 * r65;
    r75 = r75 * r65;
    r75 = r75 * r64;
    r75 = r75 * r96;
    r104 = r56 * r80;
    r107 = r7 * r62;
    r104 = r104 * r96;
    r108 = r80 * r96;
    r102 = r8 * r3;
    r110 = r43 * r102;
    r108 = fmaf(r110, r108, r107 * r104);
    r51 = r51 * r41;
    r104 = r56 * r56;
    r111 = r2 * r103;
    r51 = r51 * r50;
    r51 = r51 * r104;
    r51 = r51 * r111;
    r111 = r2 * r96;
    r111 = r111 * r103;
    r103 = r111 * r110;
    r104 = r51 + r103;
    WriteSum4<float, float>((float *)inout_shared, r109, r75, r108, r104);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r108 = r2 * r2;
    r108 = r108 * r64;
    r75 = fmaf(r108, r103, r108 * r51);
    r109 = r2 * r2;
    r50 = r2 * r2;
    r50 = r50 * r108;
    r109 = r109 * r50;
    r109 = fmaf(r103, r109, r51 * r109);
    WriteSum4<float, float>((float *)inout_shared, r75, r109, r13, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           4 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = 0.00000000000000000e+00;
    r109 = r65 * r96;
    r108 = r107 * r109;
    r112 = r86 * r108;
    r113 = r80 * r108;
    r108 = r89 * r108;
    WriteSum4<float, float>((float *)inout_shared, r13, r112, r113, r108);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r108 = r111 * r107;
    r108 = r65 * r108;
    r86 = r86 * r102;
    r86 = r86 * r109;
    WriteSum4<float, float>((float *)inout_shared, r108, r76, r13, r86);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r86 = r80 * r102;
    r86 = r86 * r109;
    r76 = r89 * r102;
    r76 = r76 * r109;
    r111 = r65 * r111;
    r111 = r111 * r102;
    WriteSum4<float, float>((float *)inout_shared, r86, r76, r111, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           8 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r111 = r56 * r89;
    r111 = r111 * r96;
    r76 = r89 * r96;
    r76 = fmaf(r110, r76, r107 * r111);
    r111 = fmaf(r64, r103, r64 * r51);
    WriteSum4<float, float>((float *)inout_shared, r72, r76, r104, r111);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           12 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r12, r88, r111, r75);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           16 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r103 = fmaf(r50, r103, r51 * r50);
    WriteSum4<float, float>((float *)inout_shared, r92, r105, r103, r26);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           20 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r23, r84, r106, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           24 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = r32 * r29;
    r106 = r32 * r53;
    r106 = fmaf(r8, r106, r7 * r13);
    r13 = r32 * r38;
    r106 = fmaf(r9, r13, r106);
    r13 = r9 * r106;
    r13 = fmaf(r38, r40, r52 * r13);
    r84 = r32 * r53;
    r84 = r84 * r8;
    r23 = r8 * r8;
    r23 = r23 * r106;
    r23 = fmaf(r69, r23, r41 * r84);
    r84 = r32 * r29;
    r84 = r84 * r7;
    r23 = fmaf(r41, r84, r23);
    r26 = r7 * r7;
    r26 = r26 * r106;
    r23 = fmaf(r69, r26, r23);
    r13 = fmaf(r23, r66, r13 * r42);
    r26 = r2 * r0;
    r26 = r26 * r13;
    r26 = fmaf(r94, r26, r13 * r1);
    r26 = fmaf(r13, r61, r26 * r64);
    r84 = r2 * r60;
    r84 = r84 * r13;
    r84 = fmaf(r94, r84, r26 * r64);
    r26 = r2 * r84;
    r26 = r26 * r67;
    r26 = fmaf(r29, r99, r62 * r26);
    r103 = r23 * r62;
    r26 = fmaf(r98, r103, r26);
    r105 = r106 * r62;
    r26 = fmaf(r91, r105, r26);
    r92 = r13 * r62;
    r92 = r92 * r93;
    r26 = fmaf(r68, r92, r26);
    r92 = r13 * r3;
    r92 = r92 * r93;
    r105 = r43 * r53;
    r105 = r105 * r2;
    r105 = fmaf(r68, r105, r68 * r92);
    r92 = r2 * r84;
    r92 = r92 * r67;
    r105 = fmaf(r3, r92, r105);
    r103 = r106 * r3;
    r105 = fmaf(r91, r103, r105);
    r50 = r23 * r3;
    r105 = fmaf(r98, r50, r105);
    r50 = r32 * r28;
    r103 = r32 * r54;
    r103 = fmaf(r9, r103, r8 * r50);
    r50 = r32 * r37;
    r103 = fmaf(r7, r50, r103);
    r50 = r103 * r62;
    r50 = fmaf(r37, r99, r91 * r50);
    r92 = r32 * r28;
    r92 = r92 * r8;
    r51 = r8 * r8;
    r51 = r51 * r103;
    r51 = fmaf(r69, r51, r41 * r92);
    r92 = r32 * r37;
    r92 = r92 * r7;
    r51 = fmaf(r41, r92, r51);
    r75 = r7 * r7;
    r75 = r75 * r103;
    r51 = fmaf(r69, r75, r51);
    r75 = r51 * r62;
    r50 = fmaf(r98, r75, r50);
    r92 = r2 * r60;
    r111 = r9 * r103;
    r111 = fmaf(r52, r111, r54 * r40);
    r111 = fmaf(r51, r66, r111 * r42);
    r92 = r92 * r111;
    r88 = r2 * r0;
    r88 = r88 * r111;
    r88 = fmaf(r111, r1, r94 * r88);
    r88 = fmaf(r111, r61, r88 * r64);
    r88 = fmaf(r88, r64, r94 * r92);
    r92 = r2 * r88;
    r92 = r92 * r67;
    r50 = fmaf(r62, r92, r50);
    r12 = r111 * r62;
    r12 = r12 * r93;
    r50 = fmaf(r68, r12, r50);
    r12 = r111 * r3;
    r12 = r12 * r93;
    r92 = r2 * r88;
    r92 = r92 * r67;
    r92 = fmaf(r3, r92, r68 * r12);
    r12 = r51 * r3;
    r92 = fmaf(r98, r12, r92);
    r75 = r43 * r28;
    r75 = r75 * r2;
    r92 = fmaf(r68, r75, r92);
    r104 = r103 * r3;
    r92 = fmaf(r91, r104, r92);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r26,
        r105, r50, r92);
    r104 = r32 * r39;
    r75 = r32 * r31;
    r75 = fmaf(r9, r75, r7 * r104);
    r104 = r32 * r57;
    r75 = fmaf(r8, r104, r75);
    r104 = r9 * r75;
    r40 = fmaf(r31, r40, r52 * r104);
    r104 = r8 * r8;
    r104 = r104 * r75;
    r52 = r32 * r39;
    r52 = r52 * r7;
    r52 = fmaf(r41, r52, r69 * r104);
    r104 = r32 * r57;
    r104 = r104 * r8;
    r52 = fmaf(r41, r104, r52);
    r41 = r7 * r7;
    r41 = r41 * r75;
    r52 = fmaf(r69, r41, r52);
    r66 = fmaf(r52, r66, r40 * r42);
    r42 = r2 * r0;
    r42 = r42 * r66;
    r42 = fmaf(r94, r42, r66 * r1);
    r61 = fmaf(r66, r61, r42 * r64);
    r42 = r2 * r60;
    r42 = r42 * r66;
    r42 = fmaf(r94, r42, r61 * r64);
    r64 = r2 * r42;
    r64 = r64 * r67;
    r61 = r75 * r62;
    r61 = fmaf(r91, r61, r62 * r64);
    r64 = r66 * r62;
    r64 = r64 * r93;
    r61 = fmaf(r68, r64, r61);
    r98 = r52 * r98;
    r61 = fmaf(r39, r99, r61);
    r61 = fmaf(r62, r98, r61);
    r99 = r66 * r3;
    r99 = r99 * r93;
    r98 = fmaf(r3, r98, r68 * r99);
    r99 = r75 * r3;
    r98 = fmaf(r91, r99, r98);
    r91 = r2 * r42;
    r91 = r91 * r67;
    r98 = fmaf(r3, r91, r98);
    r67 = r43 * r57;
    r67 = r67 * r2;
    r98 = fmaf(r68, r67, r98);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r61, r98);
    r67 = r6 * r5;
    r91 = r6 * r4;
    r91 = fmaf(r26, r91, r105 * r67);
    r67 = r6 * r4;
    r99 = r6 * r5;
    r99 = fmaf(r92, r99, r50 * r67);
    r67 = r6 * r5;
    r68 = r6 * r4;
    r68 = fmaf(r61, r68, r98 * r67);
    WriteSum3<float, float>((float *)inout_shared, r91, r99, r68);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r68 = fmaf(r105, r105, r26 * r26);
    r99 = fmaf(r92, r92, r50 * r50);
    r91 = fmaf(r61, r61, r98 * r98);
    WriteSum3<float, float>((float *)inout_shared, r68, r99, r91);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r91 = fmaf(r26, r50, r105 * r92);
    r26 = fmaf(r26, r61, r105 * r98);
    r98 = fmaf(r92, r98, r50 * r61);
    WriteSum3<float, float>((float *)inout_shared, r91, r26, r98);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
}

void OpencvFisheyeResJac(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *calib, unsigned int calib_num_alloc, SharedIndex *calib_indices,
    float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
    float *pixel, unsigned int pixel_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *out_pose_jac,
    unsigned int out_pose_jac_num_alloc, float *const out_pose_njtr,
    unsigned int out_pose_njtr_num_alloc, float *const out_pose_precond_diag,
    unsigned int out_pose_precond_diag_num_alloc,
    float *const out_pose_precond_tril,
    unsigned int out_pose_precond_tril_num_alloc, float *out_calib_jac,
    unsigned int out_calib_jac_num_alloc, float *const out_calib_njtr,
    unsigned int out_calib_njtr_num_alloc, float *const out_calib_precond_diag,
    unsigned int out_calib_precond_diag_num_alloc,
    float *const out_calib_precond_tril,
    unsigned int out_calib_precond_tril_num_alloc, float *out_point_jac,
    unsigned int out_point_jac_num_alloc, float *const out_point_njtr,
    unsigned int out_point_njtr_num_alloc, float *const out_point_precond_diag,
    unsigned int out_point_precond_diag_num_alloc,
    float *const out_point_precond_tril,
    unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeResJacKernel<<<n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, calib, calib_num_alloc, calib_indices, point,
      point_num_alloc, point_indices, pixel, pixel_num_alloc, out_res,
      out_res_num_alloc, out_pose_jac, out_pose_jac_num_alloc, out_pose_njtr,
      out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, out_calib_jac, out_calib_jac_num_alloc,
      out_calib_njtr, out_calib_njtr_num_alloc, out_calib_precond_diag,
      out_calib_precond_diag_num_alloc, out_calib_precond_tril,
      out_calib_precond_tril_num_alloc, out_point_jac, out_point_jac_num_alloc,
      out_point_njtr, out_point_njtr_num_alloc, out_point_precond_diag,
      out_point_precond_diag_num_alloc, out_point_precond_tril,
      out_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar