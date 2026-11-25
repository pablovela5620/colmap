#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) OpencvFisheyeResJacFirstKernel(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *calib, unsigned int calib_num_alloc, SharedIndex *calib_indices,
    float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
    float *pixel, unsigned int pixel_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr, float *out_pose_jac,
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

  __shared__ float out_rTr_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75,
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90,
      r91, r92, r93, r94, r95, r96, r97, r98, r99, r100, r101, r102, r103, r104,
      r105, r106, r107, r108, r109, r110, r111, r112;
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
    r63 = fmaf(r5, r5, r4 * r4);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r63 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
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
    r63 = r2 * r65;
    r91 = r52 * r52;
    r52 = r52 * r91;
    r52 = rsqrtf(r52);
    r52 = r72 * r52;
    r63 = r63 * r66;
    r63 = r63 * r52;
    r69 = r85 * r63;
    r89 = r2 * r61;
    r66 = r70 * r66;
    r93 = 1.0 / r58;
    r66 = r66 * r93;
    r93 = r7 * r7;
    r91 = 1.0 / r91;
    r91 = r6 * r91;
    r93 = r93 * r85;
    r94 = r32 * r8;
    r94 = r94 * r84;
    r94 = fmaf(r41, r94, r91 * r93);
    r93 = r8 * r8;
    r93 = r93 * r85;
    r94 = fmaf(r91, r93, r94);
    r95 = r32 * r7;
    r95 = r95 * r81;
    r94 = fmaf(r41, r95, r94);
    r42 = r6 * r42;
    r58 = r58 * r58;
    r95 = 1.0 / r58;
    r42 = r42 * r95;
    r95 = r9 * r85;
    r71 = fmaf(r71, r40, r52 * r95);
    r71 = fmaf(r71, r42, r94 * r66);
    r95 = r58 + r50;
    r95 = 1.0 / r95;
    r58 = r95 * r58;
    r95 = r32 * r58;
    r89 = r89 * r71;
    r93 = r2 * r0;
    r93 = r93 * r71;
    r96 = r2 * r64;
    r1 = r1 * r96;
    r1 = r1 * r95;
    r93 = fmaf(r71, r1, r95 * r93);
    r93 = fmaf(r93, r64, r95 * r89);
    r60 = r2 * r60;
    r60 = r60 * r95;
    r93 = fmaf(r71, r60, r93 * r64);
    r89 = r2 * r93;
    r89 = r89 * r67;
    r89 = fmaf(r62, r89, r62 * r69);
    r97 = r71 * r62;
    r97 = r97 * r58;
    r89 = fmaf(r68, r97, r89);
    r98 = r94 * r62;
    r99 = r72 * r2;
    r100 = r50 * r50;
    r100 = r50 * r100;
    r100 = rsqrtf(r100);
    r99 = r99 * r65;
    r99 = r99 * r40;
    r99 = r99 * r100;
    r89 = fmaf(r99, r98, r89);
    r100 = r56 * r2;
    r100 = r100 * r68;
    r89 = fmaf(r81, r100, r89);
    r81 = r43 * r2;
    r81 = r81 * r84;
    r84 = r94 * r3;
    r84 = fmaf(r99, r84, r68 * r81);
    r81 = r71 * r3;
    r81 = r81 * r58;
    r84 = fmaf(r68, r81, r84);
    r98 = r2 * r93;
    r98 = r98 * r67;
    r84 = fmaf(r3, r98, r84);
    r84 = fmaf(r3, r69, r84);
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
    r69 = r16 * r21;
    r23 = fmaf(r72, r69, r23);
    r26 = fmaf(r23, r26, r88);
    r80 = r80 + r26;
    r69 = r30 * r79;
    r69 = r69 * r82;
    r27 = r25 * r82;
    r27 = r27 * r23;
    r98 = r69 + r27;
    r98 = fmaf(r10, r98, r12 * r80);
    r80 = fmaf(r23, r36, r14 * r83);
    r81 = r32 * r34;
    r81 = r81 * r79;
    r97 = r32 * r30;
    r97 = fmaf(r24, r97, r81);
    r80 = r80 + r97;
    r98 = fmaf(r11, r80, r98);
    r80 = r32 * r8;
    r101 = r14 * r34;
    r101 = fmaf(r77, r101, r78);
    r78 = r32 * r30;
    r78 = r78 * r23;
    r101 = r101 + r78;
    r101 = fmaf(r24, r36, r101);
    r102 = r32 * r35;
    r83 = fmaf(r32, r83, r23 * r102);
    r83 = r83 + r97;
    r83 = fmaf(r10, r83, r12 * r101);
    r101 = r24 * r90;
    r27 = r27 + r101;
    r83 = fmaf(r11, r27, r83);
    r27 = r32 * r7;
    r27 = fmaf(r98, r27, r83 * r80);
    r80 = r32 * r9;
    r102 = r14 * r30;
    r102 = fmaf(r77, r102, r87);
    r102 = r102 + r26;
    r26 = r32 * r35;
    r26 = fmaf(r24, r26, r78);
    r26 = r26 + r73;
    r26 = fmaf(r11, r26, r10 * r102);
    r101 = r69 + r101;
    r26 = fmaf(r12, r101, r26);
    r27 = fmaf(r26, r80, r27);
    r80 = r27 * r62;
    r80 = fmaf(r63, r80, r98 * r100);
    r101 = r9 * r27;
    r101 = fmaf(r52, r101, r26 * r40);
    r26 = r32 * r7;
    r26 = r26 * r98;
    r98 = r8 * r8;
    r98 = r98 * r27;
    r98 = fmaf(r91, r98, r41 * r26);
    r26 = r32 * r8;
    r26 = r26 * r83;
    r98 = fmaf(r41, r26, r98);
    r69 = r7 * r7;
    r69 = r69 * r27;
    r98 = fmaf(r91, r69, r98);
    r101 = fmaf(r98, r66, r101 * r42);
    r69 = r101 * r62;
    r69 = r69 * r58;
    r80 = fmaf(r68, r69, r80);
    r26 = r98 * r62;
    r80 = fmaf(r99, r26, r80);
    r102 = r2 * r61;
    r102 = r102 * r101;
    r73 = r2 * r0;
    r73 = r73 * r101;
    r73 = fmaf(r101, r1, r95 * r73);
    r73 = fmaf(r73, r64, r95 * r102);
    r73 = fmaf(r73, r64, r101 * r60);
    r102 = r2 * r73;
    r102 = r102 * r67;
    r80 = fmaf(r62, r102, r80);
    r102 = r2 * r73;
    r102 = r102 * r67;
    r26 = r98 * r3;
    r26 = fmaf(r99, r26, r3 * r102);
    r102 = r101 * r3;
    r102 = r102 * r58;
    r26 = fmaf(r68, r102, r26);
    r69 = r27 * r3;
    r26 = fmaf(r63, r69, r26);
    r78 = r43 * r2;
    r78 = r78 * r83;
    r26 = fmaf(r68, r78, r26);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r89, r84,
        r80, r26);
    r78 = r2 * r61;
    r69 = r8 * r8;
    r102 = r32 * r9;
    r83 = r16 * r22;
    r77 = r17 * r19;
    r77 = fmaf(r72, r77, r70 * r83);
    r83 = r18 * r20;
    r77 = fmaf(r70, r83, r77);
    r72 = r15 * r21;
    r77 = fmaf(r70, r72, r77);
    r90 = r77 * r90;
    r75 = r82 * r75;
    r72 = r90 + r75;
    r83 = r25 * r32;
    r83 = r83 * r77;
    r81 = r81 + r83;
    r70 = r14 * r30;
    r81 = fmaf(r24, r70, r81);
    r81 = fmaf(r74, r36, r81);
    r81 = fmaf(r10, r81, r12 * r72);
    r72 = r32 * r34;
    r70 = r32 * r35;
    r70 = fmaf(r77, r70, r24 * r72);
    r70 = r70 + r76;
    r81 = fmaf(r11, r70, r81);
    r70 = r32 * r8;
    r72 = r32 * r30;
    r72 = r72 * r77;
    r88 = r88 + r72;
    r88 = r88 + r92;
    r92 = r14 * r34;
    r36 = fmaf(r77, r36, r24 * r92);
    r36 = r36 + r76;
    r36 = fmaf(r12, r36, r10 * r88);
    r79 = r25 * r79;
    r79 = r79 * r82;
    r90 = r79 + r90;
    r36 = fmaf(r11, r90, r36);
    r70 = fmaf(r36, r70, r81 * r102);
    r102 = r32 * r7;
    r72 = r86 + r72;
    r86 = r14 * r25;
    r72 = fmaf(r24, r86, r72);
    r72 = r72 + r87;
    r75 = r79 + r75;
    r75 = fmaf(r10, r75, r11 * r72);
    r10 = r32 * r35;
    r10 = fmaf(r74, r10, r83);
    r10 = r10 + r97;
    r75 = fmaf(r12, r10, r75);
    r70 = fmaf(r75, r102, r70);
    r69 = r69 * r70;
    r102 = r7 * r7;
    r102 = r102 * r70;
    r102 = fmaf(r91, r102, r91 * r69);
    r69 = r32 * r8;
    r69 = r69 * r36;
    r102 = fmaf(r41, r69, r102);
    r10 = r32 * r7;
    r10 = r10 * r75;
    r102 = fmaf(r41, r10, r102);
    r10 = r9 * r70;
    r81 = fmaf(r81, r40, r52 * r10);
    r81 = fmaf(r81, r42, r102 * r66);
    r78 = r78 * r81;
    r10 = r2 * r0;
    r10 = r10 * r81;
    r10 = fmaf(r95, r10, r81 * r1);
    r10 = fmaf(r10, r64, r95 * r78);
    r10 = fmaf(r81, r60, r10 * r64);
    r78 = r2 * r10;
    r78 = r78 * r67;
    r75 = fmaf(r75, r100, r62 * r78);
    r78 = r70 * r62;
    r75 = fmaf(r63, r78, r75);
    r69 = r102 * r62;
    r75 = fmaf(r99, r69, r75);
    r12 = r81 * r62;
    r12 = r12 * r58;
    r75 = fmaf(r68, r12, r75);
    r12 = r102 * r3;
    r69 = r81 * r3;
    r69 = r69 * r58;
    r69 = fmaf(r68, r69, r99 * r12);
    r12 = r43 * r2;
    r12 = r12 * r36;
    r69 = fmaf(r68, r12, r69);
    r36 = r70 * r3;
    r69 = fmaf(r63, r36, r69);
    r78 = r2 * r10;
    r78 = r78 * r67;
    r69 = fmaf(r3, r78, r69);
    r78 = r32 * r49;
    r36 = r32 * r33;
    r36 = fmaf(r8, r36, r7 * r78);
    r78 = r32 * r59;
    r36 = fmaf(r9, r78, r36);
    r78 = r9 * r36;
    r78 = fmaf(r59, r40, r52 * r78);
    r12 = r8 * r8;
    r12 = r12 * r36;
    r97 = r32 * r49;
    r97 = r97 * r7;
    r97 = fmaf(r41, r97, r91 * r12);
    r12 = r7 * r7;
    r12 = r12 * r36;
    r97 = fmaf(r91, r12, r97);
    r83 = r32 * r33;
    r83 = r83 * r8;
    r97 = fmaf(r41, r83, r97);
    r78 = fmaf(r97, r66, r78 * r42);
    r83 = r78 * r62;
    r83 = r83 * r58;
    r83 = fmaf(r49, r100, r68 * r83);
    r12 = r36 * r62;
    r83 = fmaf(r63, r12, r83);
    r97 = r97 * r99;
    r74 = r2 * r0;
    r74 = r74 * r78;
    r74 = fmaf(r95, r74, r78 * r1);
    r72 = r2 * r61;
    r72 = r72 * r78;
    r72 = fmaf(r95, r72, r74 * r64);
    r72 = fmaf(r72, r64, r78 * r60);
    r74 = r2 * r72;
    r74 = r74 * r67;
    r83 = fmaf(r62, r74, r83);
    r83 = fmaf(r62, r97, r83);
    r74 = r43 * r33;
    r74 = r74 * r2;
    r12 = r78 * r3;
    r12 = r12 * r58;
    r12 = fmaf(r68, r12, r68 * r74);
    r74 = r36 * r3;
    r12 = fmaf(r63, r74, r12);
    r11 = r2 * r72;
    r11 = r11 * r67;
    r12 = fmaf(r3, r11, r12);
    r12 = fmaf(r3, r97, r12);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r75, r69,
        r83, r12);
    r11 = r8 * r8;
    r97 = r32 * r45;
    r74 = r32 * r47;
    r74 = fmaf(r8, r74, r7 * r97);
    r97 = r32 * r46;
    r74 = fmaf(r9, r97, r74);
    r11 = r11 * r74;
    r97 = r32 * r45;
    r97 = r97 * r7;
    r97 = fmaf(r41, r97, r91 * r11);
    r11 = r32 * r47;
    r11 = r11 * r8;
    r97 = fmaf(r41, r11, r97);
    r79 = r7 * r7;
    r79 = r79 * r74;
    r97 = fmaf(r91, r79, r97);
    r79 = r97 * r62;
    r11 = r74 * r62;
    r11 = fmaf(r63, r11, r99 * r79);
    r79 = r9 * r74;
    r79 = fmaf(r46, r40, r52 * r79);
    r79 = fmaf(r79, r42, r97 * r66);
    r87 = r2 * r0;
    r87 = r87 * r79;
    r87 = fmaf(r95, r87, r79 * r1);
    r86 = r2 * r61;
    r86 = r86 * r79;
    r86 = fmaf(r95, r86, r87 * r64);
    r86 = fmaf(r86, r64, r79 * r60);
    r87 = r2 * r86;
    r87 = r87 * r67;
    r11 = fmaf(r62, r87, r11);
    r24 = r79 * r62;
    r24 = r24 * r58;
    r11 = fmaf(r68, r24, r11);
    r11 = fmaf(r45, r100, r11);
    r24 = r74 * r3;
    r87 = r2 * r86;
    r87 = r87 * r67;
    r87 = fmaf(r3, r87, r63 * r24);
    r24 = r43 * r47;
    r24 = r24 * r2;
    r87 = fmaf(r68, r24, r87);
    r90 = r79 * r3;
    r90 = r90 * r58;
    r87 = fmaf(r68, r90, r87);
    r82 = r97 * r3;
    r87 = fmaf(r99, r82, r87);
    r82 = r7 * r7;
    r90 = r32 * r44;
    r24 = r32 * r55;
    r24 = fmaf(r8, r24, r7 * r90);
    r90 = r32 * r48;
    r24 = fmaf(r9, r90, r24);
    r82 = r82 * r24;
    r90 = r8 * r8;
    r90 = r90 * r24;
    r90 = fmaf(r91, r90, r91 * r82);
    r82 = r32 * r44;
    r82 = r82 * r7;
    r90 = fmaf(r41, r82, r90);
    r88 = r32 * r55;
    r88 = r88 * r8;
    r90 = fmaf(r41, r88, r90);
    r88 = r9 * r24;
    r88 = fmaf(r48, r40, r52 * r88);
    r88 = fmaf(r88, r42, r90 * r66);
    r82 = r88 * r62;
    r82 = r82 * r58;
    r76 = r2 * r0;
    r76 = r76 * r88;
    r76 = fmaf(r95, r76, r88 * r1);
    r77 = r2 * r61;
    r77 = r77 * r88;
    r77 = fmaf(r95, r77, r76 * r64);
    r77 = fmaf(r77, r64, r88 * r60);
    r76 = r2 * r77;
    r76 = r76 * r67;
    r76 = fmaf(r62, r76, r68 * r82);
    r82 = r24 * r62;
    r76 = fmaf(r63, r82, r76);
    r92 = r90 * r62;
    r76 = fmaf(r99, r92, r76);
    r76 = fmaf(r44, r100, r76);
    r92 = r24 * r3;
    r82 = r88 * r3;
    r82 = r82 * r58;
    r82 = fmaf(r68, r82, r63 * r92);
    r92 = r2 * r77;
    r92 = r92 * r67;
    r82 = fmaf(r3, r92, r82);
    r23 = r90 * r3;
    r82 = fmaf(r99, r23, r82);
    r103 = r43 * r55;
    r103 = r103 * r2;
    r82 = fmaf(r68, r103, r82);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r11, r87,
        r76, r82);
    r103 = r6 * r4;
    r23 = r6 * r5;
    r23 = fmaf(r84, r23, r89 * r103);
    r103 = r6 * r5;
    r92 = r6 * r4;
    r92 = fmaf(r80, r92, r26 * r103);
    r103 = r6 * r5;
    r104 = r6 * r4;
    r104 = fmaf(r75, r104, r69 * r103);
    r103 = r6 * r4;
    r105 = r6 * r5;
    r105 = fmaf(r12, r105, r83 * r103);
    WriteSum4<float, float>((float *)inout_shared, r23, r92, r104, r105);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r105 = r6 * r4;
    r104 = r6 * r5;
    r104 = fmaf(r87, r104, r11 * r105);
    r105 = r6 * r5;
    r92 = r6 * r4;
    r92 = fmaf(r76, r92, r82 * r105);
    WriteSum2<float, float>((float *)inout_shared, r104, r92);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r92 = fmaf(r84, r84, r89 * r89);
    r104 = fmaf(r26, r26, r80 * r80);
    r105 = fmaf(r69, r69, r75 * r75);
    r23 = fmaf(r83, r83, r12 * r12);
    WriteSum4<float, float>((float *)inout_shared, r92, r104, r105, r23);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r23 = fmaf(r11, r11, r87 * r87);
    r105 = fmaf(r76, r76, r82 * r82);
    WriteSum2<float, float>((float *)inout_shared, r23, r105);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r105 = fmaf(r89, r80, r84 * r26);
    r23 = fmaf(r89, r75, r84 * r69);
    r104 = fmaf(r89, r83, r84 * r12);
    r92 = fmaf(r89, r11, r84 * r87);
    WriteSum4<float, float>((float *)inout_shared, r105, r23, r104, r92);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r89 = fmaf(r89, r76, r84 * r82);
    r84 = fmaf(r80, r75, r26 * r69);
    r92 = fmaf(r26, r12, r80 * r83);
    r104 = fmaf(r80, r11, r26 * r87);
    WriteSum4<float, float>((float *)inout_shared, r89, r84, r92, r104);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r80 = fmaf(r80, r76, r26 * r82);
    r26 = fmaf(r69, r12, r75 * r83);
    r104 = fmaf(r75, r11, r69 * r87);
    r69 = fmaf(r69, r82, r75 * r76);
    WriteSum4<float, float>((float *)inout_shared, r80, r26, r104, r69);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r69 = fmaf(r83, r11, r12 * r87);
    r12 = fmaf(r12, r82, r83 * r76);
    r82 = fmaf(r87, r82, r11 * r76);
    WriteSum3<float, float>((float *)inout_shared, r69, r12, r82);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r82 = r7 * r2;
    r82 = r82 * r68;
    r12 = r8 * r2;
    r12 = r12 * r68;
    r69 = r67 * r96;
    r69 = r69 * r62;
    r87 = r67 * r96;
    r87 = r87 * r3;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 0 * out_calib_jac_num_alloc, global_thread_idx, r82, r12,
        r69, r87);
    r76 = r67 * r62;
    r11 = r64 * r64;
    r83 = r2 * r11;
    r76 = r76 * r83;
    r104 = r67 * r3;
    r104 = r104 * r83;
    r26 = r67 * r62;
    r80 = r96 * r96;
    r75 = r2 * r80;
    r26 = r26 * r75;
    r92 = r67 * r3;
    r92 = r92 * r75;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 4 * out_calib_jac_num_alloc, global_thread_idx, r76,
        r104, r26, r92);
    r84 = r67 * r62;
    r89 = r11 * r11;
    r23 = r2 * r89;
    r84 = r84 * r23;
    r105 = r67 * r3;
    r105 = r105 * r23;
    WriteIdx2<1024, float, float, float2>(out_calib_jac,
                                          8 * out_calib_jac_num_alloc,
                                          global_thread_idx, r84, r105);
    r103 = r6 * r7;
    r103 = r103 * r2;
    r103 = r103 * r4;
    r103 = r103 * r68;
    r106 = r6 * r8;
    r106 = r106 * r2;
    r106 = r106 * r5;
    r106 = r106 * r68;
    r107 = r6 * r5;
    r107 = r107 * r67;
    r107 = r107 * r96;
    r108 = r6 * r4;
    r108 = r108 * r67;
    r108 = r108 * r96;
    r108 = fmaf(r62, r108, r3 * r107);
    r107 = r6 * r5;
    r107 = r107 * r67;
    r107 = r107 * r3;
    r96 = r6 * r4;
    r96 = r96 * r67;
    r96 = r96 * r62;
    r96 = fmaf(r83, r96, r83 * r107);
    WriteSum4<float, float>((float *)inout_shared, r103, r106, r108, r96);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r96 = r6 * r4;
    r108 = r6 * r5;
    r106 = r6 * r5;
    r106 = r106 * r67;
    r106 = r106 * r3;
    r103 = r6 * r4;
    r103 = r103 * r67;
    r103 = r103 * r62;
    r103 = fmaf(r75, r103, r75 * r106);
    r75 = r6 * r4;
    r75 = r75 * r67;
    r75 = r75 * r62;
    r75 = fmaf(r23, r75, r23 * r106);
    WriteSum4<float, float>((float *)inout_shared, r103, r75, r96, r108);
  };
  FlushSumShared<4, float>(out_calib_njtr, 4 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r108 = r7 * r7;
    r50 = 1.0 / r50;
    r96 = r41 * r50;
    r108 = r108 * r65;
    r108 = r108 * r65;
    r108 = r108 * r64;
    r108 = r108 * r96;
    r75 = r8 * r8;
    r75 = r75 * r65;
    r75 = r75 * r65;
    r75 = r75 * r64;
    r75 = r75 * r96;
    r103 = r56 * r80;
    r106 = r7 * r62;
    r103 = r103 * r96;
    r107 = r80 * r96;
    r83 = r8 * r3;
    r109 = r43 * r83;
    r107 = fmaf(r109, r107, r106 * r103);
    r51 = r51 * r41;
    r103 = r56 * r56;
    r110 = r2 * r23;
    r51 = r51 * r50;
    r51 = r51 * r103;
    r51 = r51 * r110;
    r110 = r2 * r96;
    r110 = r110 * r23;
    r23 = r110 * r109;
    r103 = r51 + r23;
    WriteSum4<float, float>((float *)inout_shared, r108, r75, r107, r103);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r107 = r2 * r2;
    r107 = r107 * r64;
    r75 = fmaf(r107, r23, r107 * r51);
    r108 = r2 * r2;
    r50 = r2 * r2;
    r50 = r50 * r107;
    r108 = r108 * r50;
    r108 = fmaf(r23, r108, r51 * r108);
    WriteSum4<float, float>((float *)inout_shared, r75, r108, r13, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           4 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = 0.00000000000000000e+00;
    r108 = r65 * r96;
    r107 = r106 * r108;
    r111 = r11 * r107;
    r112 = r80 * r107;
    r107 = r89 * r107;
    WriteSum4<float, float>((float *)inout_shared, r13, r111, r112, r107);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r107 = r110 * r106;
    r107 = r65 * r107;
    r11 = r11 * r83;
    r11 = r11 * r108;
    WriteSum4<float, float>((float *)inout_shared, r107, r82, r13, r11);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r11 = r80 * r83;
    r11 = r11 * r108;
    r82 = r89 * r83;
    r82 = r82 * r108;
    r110 = r65 * r110;
    r110 = r110 * r83;
    WriteSum4<float, float>((float *)inout_shared, r11, r82, r110, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           8 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r110 = r56 * r89;
    r110 = r110 * r96;
    r82 = r89 * r96;
    r82 = fmaf(r109, r82, r106 * r110);
    r110 = fmaf(r64, r23, r64 * r51);
    WriteSum4<float, float>((float *)inout_shared, r12, r82, r103, r110);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           12 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r69, r87, r110, r75);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           16 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r23 = fmaf(r50, r23, r51 * r50);
    WriteSum4<float, float>((float *)inout_shared, r76, r104, r23, r26);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           20 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r92, r84, r105, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           24 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = r32 * r29;
    r105 = r32 * r53;
    r105 = fmaf(r8, r105, r7 * r13);
    r13 = r32 * r38;
    r105 = fmaf(r9, r13, r105);
    r13 = r9 * r105;
    r13 = fmaf(r38, r40, r52 * r13);
    r84 = r32 * r53;
    r84 = r84 * r8;
    r92 = r8 * r8;
    r26 = r105 * r91;
    r92 = fmaf(r26, r92, r41 * r84);
    r84 = r32 * r29;
    r84 = r84 * r7;
    r92 = fmaf(r41, r84, r92);
    r23 = r7 * r7;
    r92 = fmaf(r26, r23, r92);
    r13 = fmaf(r92, r66, r13 * r42);
    r23 = r2 * r0;
    r23 = r23 * r13;
    r23 = fmaf(r95, r23, r13 * r1);
    r84 = r2 * r61;
    r84 = r84 * r13;
    r84 = fmaf(r95, r84, r23 * r64);
    r84 = fmaf(r13, r60, r84 * r64);
    r23 = r2 * r84;
    r23 = r23 * r67;
    r23 = fmaf(r29, r100, r62 * r23);
    r26 = r92 * r62;
    r23 = fmaf(r99, r26, r23);
    r104 = r105 * r62;
    r23 = fmaf(r63, r104, r23);
    r76 = r13 * r62;
    r76 = r76 * r58;
    r23 = fmaf(r68, r76, r23);
    r76 = r13 * r3;
    r76 = r76 * r58;
    r104 = r43 * r53;
    r104 = r104 * r2;
    r104 = fmaf(r68, r104, r68 * r76);
    r76 = r2 * r84;
    r76 = r76 * r67;
    r104 = fmaf(r3, r76, r104);
    r26 = r105 * r3;
    r104 = fmaf(r63, r26, r104);
    r50 = r92 * r3;
    r104 = fmaf(r99, r50, r104);
    r50 = r32 * r28;
    r26 = r32 * r54;
    r26 = fmaf(r9, r26, r8 * r50);
    r50 = r32 * r37;
    r26 = fmaf(r7, r50, r26);
    r50 = r26 * r62;
    r50 = fmaf(r37, r100, r63 * r50);
    r76 = r32 * r28;
    r76 = r76 * r8;
    r51 = r8 * r8;
    r51 = r51 * r26;
    r51 = fmaf(r91, r51, r41 * r76);
    r76 = r32 * r37;
    r76 = r76 * r7;
    r51 = fmaf(r41, r76, r51);
    r75 = r7 * r7;
    r75 = r75 * r26;
    r51 = fmaf(r91, r75, r51);
    r75 = r51 * r62;
    r50 = fmaf(r99, r75, r50);
    r76 = r9 * r26;
    r76 = fmaf(r52, r76, r54 * r40);
    r76 = fmaf(r51, r66, r76 * r42);
    r110 = r2 * r0;
    r110 = r110 * r76;
    r110 = fmaf(r76, r1, r95 * r110);
    r87 = r2 * r61;
    r87 = r87 * r76;
    r87 = fmaf(r95, r87, r110 * r64);
    r87 = fmaf(r87, r64, r76 * r60);
    r110 = r2 * r87;
    r110 = r110 * r67;
    r50 = fmaf(r62, r110, r50);
    r69 = r76 * r62;
    r69 = r69 * r58;
    r50 = fmaf(r68, r69, r50);
    r69 = r76 * r3;
    r69 = r69 * r58;
    r110 = r2 * r87;
    r110 = r110 * r67;
    r110 = fmaf(r3, r110, r68 * r69);
    r69 = r51 * r3;
    r110 = fmaf(r99, r69, r110);
    r75 = r43 * r28;
    r75 = r75 * r2;
    r110 = fmaf(r68, r75, r110);
    r103 = r26 * r3;
    r110 = fmaf(r63, r103, r110);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r23,
        r104, r50, r110);
    r103 = r32 * r39;
    r75 = r32 * r31;
    r75 = fmaf(r9, r75, r7 * r103);
    r103 = r32 * r57;
    r75 = fmaf(r8, r103, r75);
    r103 = r9 * r75;
    r40 = fmaf(r31, r40, r52 * r103);
    r103 = r8 * r8;
    r103 = r103 * r75;
    r52 = r32 * r39;
    r52 = r52 * r7;
    r52 = fmaf(r41, r52, r91 * r103);
    r103 = r32 * r57;
    r103 = r103 * r8;
    r52 = fmaf(r41, r103, r52);
    r41 = r7 * r7;
    r41 = r41 * r75;
    r52 = fmaf(r91, r41, r52);
    r66 = fmaf(r52, r66, r40 * r42);
    r42 = r2 * r0;
    r42 = r42 * r66;
    r42 = fmaf(r95, r42, r66 * r1);
    r1 = r2 * r61;
    r1 = r1 * r66;
    r1 = fmaf(r95, r1, r42 * r64);
    r60 = fmaf(r66, r60, r1 * r64);
    r64 = r2 * r60;
    r64 = r64 * r67;
    r1 = r75 * r62;
    r1 = fmaf(r63, r1, r62 * r64);
    r64 = r66 * r62;
    r64 = r64 * r58;
    r1 = fmaf(r68, r64, r1);
    r42 = r52 * r62;
    r1 = fmaf(r99, r42, r1);
    r1 = fmaf(r39, r100, r1);
    r42 = r66 * r3;
    r42 = r42 * r58;
    r58 = r52 * r3;
    r58 = fmaf(r99, r58, r68 * r42);
    r42 = r75 * r3;
    r58 = fmaf(r63, r42, r58);
    r63 = r2 * r60;
    r63 = r63 * r67;
    r58 = fmaf(r3, r63, r58);
    r67 = r43 * r57;
    r67 = r67 * r2;
    r58 = fmaf(r68, r67, r58);
    WriteIdx2<1024, float, float, float2>(
        out_point_jac, 4 * out_point_jac_num_alloc, global_thread_idx, r1, r58);
    r67 = r6 * r5;
    r63 = r6 * r4;
    r63 = fmaf(r23, r63, r104 * r67);
    r67 = r6 * r4;
    r42 = r6 * r5;
    r42 = fmaf(r110, r42, r50 * r67);
    r67 = r6 * r5;
    r68 = r6 * r4;
    r68 = fmaf(r1, r68, r58 * r67);
    WriteSum3<float, float>((float *)inout_shared, r63, r42, r68);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r68 = fmaf(r104, r104, r23 * r23);
    r42 = fmaf(r110, r110, r50 * r50);
    r63 = fmaf(r1, r1, r58 * r58);
    WriteSum3<float, float>((float *)inout_shared, r68, r42, r63);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r63 = fmaf(r23, r50, r104 * r110);
    r23 = fmaf(r23, r1, r104 * r58);
    r58 = fmaf(r110, r58, r50 * r1);
    WriteSum3<float, float>((float *)inout_shared, r63, r23, r58);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *calib, unsigned int calib_num_alloc, SharedIndex *calib_indices,
    float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
    float *pixel, unsigned int pixel_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr, float *out_pose_jac,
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
  OpencvFisheyeResJacFirstKernel<<<n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, calib, calib_num_alloc, calib_indices, point,
      point_num_alloc, point_indices, pixel, pixel_num_alloc, out_res,
      out_res_num_alloc, out_rTr, out_pose_jac, out_pose_jac_num_alloc,
      out_pose_njtr, out_pose_njtr_num_alloc, out_pose_precond_diag,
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