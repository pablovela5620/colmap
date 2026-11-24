#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_rig_fixed_pose_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialRigFixedPoseResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *calib,
        unsigned int calib_num_alloc, SharedIndex *calib_indices, float *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
        float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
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
        unsigned int out_calib_precond_tril_num_alloc, float *out_point_jac,
        unsigned int out_point_jac_num_alloc, float *const out_point_njtr,
        unsigned int out_point_njtr_num_alloc,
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
      r91, r92, r93, r94, r95, r96, r97, r98, r99;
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
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r9, r10, r11);
  };
  __syncthreads();
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r12,
                       r13, r14, r15);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(pose, 0 * pose_num_alloc,
                                         global_thread_idx, r16, r17, r18, r19);
    r20 = fmaf(r12, r17, r15 * r18);
    r21 = r13 * r16;
    r20 = fmaf(r6, r21, r20);
    r20 = fmaf(r14, r19, r20);
    r21 = r20 * r20;
    r22 = -2.00000000000000000e+00;
    r21 = r21 * r22;
    r23 = 1.00000000000000000e+00;
    r24 = r12 * r18;
    r24 = fmaf(r6, r24, r15 * r17);
    r25 = r13 * r19;
    r26 = r14 * r16;
    r24 = r24 + r25;
    r24 = r24 + r26;
    r27 = r24 * r24;
    r27 = fmaf(r22, r27, r23);
    r28 = r21 + r27;
    r2 = fmaf(r9, r28, r2);
    r29 = r20 * r22;
    r30 = fmaf(r13, r17, r12 * r16);
    r30 = fmaf(r14, r18, r30);
    r30 = fmaf(r6, r30, r15 * r19);
    r31 = 2.00000000000000000e+00;
    r32 = fmaf(r12, r19, r15 * r16);
    r33 = r14 * r17;
    r32 = fmaf(r6, r33, r32);
    r32 = fmaf(r13, r18, r32);
    r33 = r31 * r32;
    r34 = r24 * r33;
    r29 = fmaf(r30, r29, r34);
    r35 = r31 * r24;
    r36 = r20 * r33;
    r35 = fmaf(r30, r35, r36);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r37, r38, r39);
    r40 = r12 * r14;
    r40 = r40 * r31;
    r41 = r13 * r15;
    r41 = r41 * r31;
    r42 = r40 + r41;
    r43 = r14 * r15;
    r43 = r43 * r22;
    r44 = r12 * r13;
    r44 = r44 * r31;
    r45 = r43 + r44;
    r46 = r13 * r13;
    r46 = r46 * r22;
    r47 = r23 + r46;
    r48 = r14 * r14;
    r48 = r48 * r22;
    r47 = r47 + r48;
    r2 = fmaf(r10, r29, r2);
    r2 = fmaf(r11, r35, r2);
    r2 = fmaf(r39, r42, r2);
    r2 = fmaf(r38, r45, r2);
    r2 = fmaf(r37, r47, r2);
    r47 = r0 * r2;
    r49 = r2 * r2;
    r50 = 9.99999999999999955e-07;
    r51 = r22 * r24;
    r51 = fmaf(r30, r51, r36);
    r8 = fmaf(r9, r51, r8);
    r36 = r13 * r15;
    r36 = r36 * r22;
    r40 = r40 + r36;
    r46 = r23 + r46;
    r52 = r12 * r12;
    r52 = r52 * r22;
    r46 = r46 + r52;
    r53 = r13 * r14;
    r53 = r53 * r31;
    r54 = r12 * r15;
    r54 = r54 * r31;
    r55 = r53 + r54;
    r56 = r31 * r20;
    r56 = r56 * r24;
    r57 = fmaf(r30, r33, r56);
    r58 = r32 * r32;
    r58 = r58 * r22;
    r27 = r58 + r27;
    r8 = fmaf(r37, r40, r8);
    r8 = fmaf(r39, r46, r8);
    r8 = fmaf(r38, r55, r8);
    r8 = fmaf(r10, r57, r8);
    r8 = fmaf(r11, r27, r8);
    r46 = copysign(1.0, r8);
    r46 = fmaf(r50, r46, r8);
    r50 = r46 * r46;
    r8 = 1.0 / r50;
    r59 = r31 * r20;
    r59 = fmaf(r30, r59, r34);
    r7 = fmaf(r9, r59, r7);
    r34 = r14 * r15;
    r34 = r34 * r31;
    r44 = r44 + r34;
    r48 = r23 + r48;
    r48 = r48 + r52;
    r52 = r12 * r15;
    r52 = r52 * r22;
    r53 = r53 + r52;
    r60 = r32 * r22;
    r60 = fmaf(r30, r60, r56);
    r21 = r23 + r21;
    r21 = r21 + r58;
    r7 = fmaf(r37, r44, r7);
    r7 = fmaf(r38, r48, r7);
    r7 = fmaf(r39, r53, r7);
    r7 = fmaf(r11, r60, r7);
    r7 = fmaf(r10, r21, r7);
    r48 = r7 * r7;
    r48 = fmaf(r8, r48, r8 * r49);
    r49 = fmaf(r1, r48, r23);
    r58 = 1.0 / r46;
    r56 = r49 * r58;
    r4 = fmaf(r47, r56, r4);
    r5 = fmaf(r5, r6, r3);
    r3 = r0 * r58;
    r3 = r3 * r49;
    r5 = fmaf(r7, r3, r5);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r4, r5);
    r61 = fmaf(r5, r5, r4 * r4);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r61 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r61 = r31 * r24;
    r62 = r13 * r18;
    r63 = 5.00000000000000000e-01;
    r64 = -5.00000000000000000e-01;
    r65 = r12 * r64;
    r66 = r19 * r65;
    r62 = fmaf(r63, r62, r66);
    r67 = r15 * r16;
    r68 = r14 * r17;
    r68 = r68 * r64;
    r67 = fmaf(r64, r67, r68);
    r62 = r62 + r67;
    r69 = r14 * r19;
    r70 = r17 * r65;
    r69 = fmaf(r63, r69, r70);
    r71 = r15 * r18;
    r72 = r13 * r16;
    r72 = r72 * r64;
    r71 = fmaf(r64, r71, r72);
    r69 = r69 + r71;
    r73 = r30 * r69;
    r61 = fmaf(r31, r73, r62 * r61);
    r74 = r31 * r20;
    r75 = r14 * r18;
    r75 = r75 * r63;
    r76 = fmaf(r16, r65, r75);
    r77 = r13 * r17;
    r78 = r15 * r63;
    r79 = r19 * r78;
    r77 = fmaf(r63, r77, r79);
    r76 = r76 + r77;
    r80 = r64 * r26;
    r81 = fmaf(r17, r78, r80);
    r65 = r18 * r65;
    r82 = fmaf(r64, r25, r65);
    r81 = r81 + r82;
    r74 = fmaf(r81, r33, r76 * r74);
    r61 = r61 + r74;
    r42 = fmaf(r38, r42, r11 * r61);
    r61 = r12 * r13;
    r61 = r61 * r22;
    r34 = r34 + r61;
    r83 = r24 * r69;
    r84 = -4.00000000000000000e+00;
    r83 = r83 * r84;
    r85 = r20 * r84;
    r86 = r81 * r85;
    r87 = r83 + r86;
    r88 = r20 * r22;
    r89 = r22 * r30;
    r89 = fmaf(r81, r89, r62 * r88);
    r88 = r31 * r24;
    r88 = fmaf(r69, r33, r76 * r88);
    r89 = r89 + r88;
    r42 = fmaf(r39, r34, r42);
    r42 = fmaf(r9, r87, r42);
    r42 = fmaf(r10, r89, r42);
    r89 = r31 * r30;
    r89 = fmaf(r62, r33, r76 * r89);
    r87 = r31 * r24;
    r34 = r31 * r20;
    r34 = fmaf(r69, r34, r81 * r87);
    r89 = r89 + r34;
    r87 = r22 * r24;
    r73 = fmaf(r22, r73, r62 * r87);
    r73 = r73 + r74;
    r73 = fmaf(r9, r73, r10 * r89);
    r89 = r14 * r14;
    r74 = r12 * r12;
    r74 = r74 * r6;
    r87 = r89 + r74;
    r69 = r15 * r15;
    r90 = r13 * r13;
    r90 = r90 * r6;
    r91 = r69 + r90;
    r92 = r87 + r91;
    r93 = r13 * r14;
    r93 = r93 * r22;
    r52 = r52 + r93;
    r94 = r32 * r76;
    r94 = r94 * r84;
    r83 = r83 + r94;
    r73 = fmaf(r38, r92, r73);
    r73 = fmaf(r39, r52, r73);
    r73 = fmaf(r11, r83, r73);
    r83 = r7 * r7;
    r83 = r22 * r83;
    r50 = r46 * r50;
    r46 = 1.0 / r50;
    r83 = r83 * r46;
    r52 = r31 * r2;
    r52 = r52 * r42;
    r52 = fmaf(r8, r52, r73 * r83);
    r92 = r31 * r7;
    r86 = r94 + r86;
    r94 = r32 * r22;
    r95 = r22 * r30;
    r95 = fmaf(r76, r95, r62 * r94);
    r95 = r95 + r34;
    r95 = fmaf(r11, r95, r10 * r86);
    r90 = r89 + r90;
    r89 = r12 * r12;
    r86 = r15 * r15;
    r86 = r86 * r6;
    r34 = r89 + r86;
    r90 = r90 + r34;
    r94 = r31 * r20;
    r76 = r31 * r30;
    r76 = fmaf(r81, r76, r62 * r94);
    r76 = r76 + r88;
    r95 = fmaf(r39, r90, r95);
    r95 = fmaf(r38, r53, r95);
    r95 = fmaf(r9, r76, r95);
    r92 = r92 * r95;
    r52 = fmaf(r8, r92, r52);
    r76 = r2 * r2;
    r76 = r22 * r76;
    r76 = r76 * r46;
    r52 = fmaf(r73, r76, r52);
    r92 = r1 * r52;
    r92 = r92 * r58;
    r92 = fmaf(r47, r92, r42 * r3);
    r42 = r73 * r47;
    r53 = r6 * r49;
    r53 = r53 * r8;
    r92 = fmaf(r53, r42, r92);
    r42 = r0 * r52;
    r90 = r1 * r7;
    r42 = r42 * r58;
    r42 = fmaf(r90, r42, r95 * r3);
    r95 = r0 * r7;
    r95 = r95 * r73;
    r42 = fmaf(r53, r95, r42);
    r95 = r31 * r24;
    r88 = r15 * r17;
    r88 = r88 * r64;
    r26 = fmaf(r63, r26, r88);
    r26 = r26 + r82;
    r82 = r31 * r30;
    r94 = r12 * r16;
    r94 = r94 * r63;
    r75 = r75 + r94;
    r81 = r13 * r17;
    r75 = fmaf(r64, r81, r75);
    r75 = r75 + r79;
    r82 = fmaf(r75, r82, r26 * r95);
    r95 = r31 * r20;
    r79 = r14 * r19;
    r79 = r79 * r64;
    r72 = r72 + r79;
    r72 = r72 + r70;
    r72 = fmaf(r18, r78, r72);
    r70 = r12 * r19;
    r81 = r13 * r18;
    r81 = r81 * r64;
    r70 = fmaf(r63, r70, r81);
    r70 = r70 + r67;
    r95 = fmaf(r70, r33, r72 * r95);
    r82 = r82 + r95;
    r67 = r12 * r14;
    r67 = r67 * r22;
    r36 = r36 + r67;
    r36 = fmaf(r37, r36, r11 * r82);
    r82 = r14 * r14;
    r82 = r82 * r6;
    r89 = r89 + r82;
    r89 = r89 + r91;
    r91 = r24 * r84;
    r91 = r91 * r75;
    r62 = r70 * r85;
    r96 = r91 + r62;
    r97 = r20 * r22;
    r98 = r22 * r30;
    r98 = fmaf(r70, r98, r26 * r97);
    r97 = r31 * r24;
    r97 = fmaf(r75, r33, r72 * r97);
    r98 = r98 + r97;
    r36 = fmaf(r39, r89, r36);
    r36 = fmaf(r9, r96, r36);
    r36 = fmaf(r10, r98, r36);
    r98 = r31 * r30;
    r98 = fmaf(r26, r33, r72 * r98);
    r96 = r31 * r20;
    r89 = r31 * r24;
    r89 = fmaf(r70, r89, r75 * r96);
    r98 = r98 + r89;
    r96 = r22 * r24;
    r99 = r22 * r30;
    r99 = fmaf(r75, r99, r26 * r96);
    r99 = r99 + r95;
    r99 = fmaf(r9, r99, r10 * r98);
    r98 = r13 * r13;
    r82 = r98 + r82;
    r34 = r34 + r82;
    r95 = r32 * r84;
    r95 = r95 * r72;
    r91 = r91 + r95;
    r99 = fmaf(r39, r40, r99);
    r99 = fmaf(r37, r34, r99);
    r99 = fmaf(r11, r91, r99);
    r91 = r99 * r47;
    r91 = fmaf(r53, r91, r36 * r3);
    r34 = r31 * r7;
    r40 = r32 * r22;
    r96 = r22 * r30;
    r96 = fmaf(r72, r96, r26 * r40);
    r96 = r96 + r89;
    r44 = fmaf(r39, r44, r11 * r96);
    r93 = r54 + r93;
    r54 = r31 * r20;
    r39 = r31 * r30;
    r39 = fmaf(r70, r39, r26 * r54);
    r39 = r39 + r97;
    r62 = r95 + r62;
    r44 = fmaf(r37, r93, r44);
    r44 = fmaf(r9, r39, r44);
    r44 = fmaf(r10, r62, r44);
    r34 = r34 * r44;
    r34 = fmaf(r8, r34, r99 * r83);
    r62 = r31 * r2;
    r62 = r62 * r36;
    r34 = fmaf(r8, r62, r34);
    r34 = fmaf(r99, r76, r34);
    r62 = r1 * r34;
    r62 = r62 * r58;
    r91 = fmaf(r47, r62, r91);
    r62 = r0 * r34;
    r62 = r62 * r58;
    r36 = r0 * r7;
    r36 = r36 * r99;
    r36 = fmaf(r53, r36, r90 * r62);
    r36 = fmaf(r44, r3, r36);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r92, r42, r91, r36);
    r44 = r0 * r1;
    r44 = r44 * r31;
    r44 = r44 * r2;
    r44 = r44 * r7;
    r44 = r44 * r46;
    r62 = r32 * r84;
    r65 = r88 + r65;
    r65 = r65 + r80;
    r65 = fmaf(r63, r25, r65);
    r62 = r62 * r65;
    r84 = r24 * r84;
    r81 = r68 + r81;
    r81 = r81 + r66;
    r81 = fmaf(r16, r78, r81);
    r84 = r84 * r81;
    r78 = r62 + r84;
    r66 = r31 * r30;
    r68 = r12 * r17;
    r68 = fmaf(r63, r68, r79);
    r68 = r68 + r71;
    r66 = fmaf(r68, r33, r65 * r66);
    r71 = r31 * r24;
    r79 = r14 * r18;
    r79 = fmaf(r64, r79, r94);
    r79 = r79 + r77;
    r77 = r31 * r20;
    r77 = fmaf(r81, r77, r79 * r71);
    r66 = r66 + r77;
    r66 = fmaf(r10, r66, r11 * r78);
    r67 = r41 + r67;
    r41 = r22 * r24;
    r78 = r22 * r30;
    r78 = fmaf(r81, r78, r68 * r41);
    r41 = r31 * r20;
    r41 = fmaf(r79, r33, r65 * r41);
    r78 = r78 + r41;
    r66 = fmaf(r38, r67, r66);
    r66 = fmaf(r37, r55, r66);
    r66 = fmaf(r9, r78, r66);
    r78 = r66 * r47;
    r55 = fmaf(r66, r76, r66 * r83);
    r67 = r31 * r7;
    r85 = r79 * r85;
    r62 = r62 + r85;
    r71 = r31 * r20;
    r94 = r31 * r30;
    r94 = fmaf(r79, r94, r68 * r71);
    r71 = r31 * r24;
    r33 = fmaf(r81, r33, r65 * r71);
    r94 = r94 + r33;
    r94 = fmaf(r9, r94, r10 * r62);
    r62 = r32 * r22;
    r71 = r22 * r30;
    r71 = fmaf(r65, r71, r68 * r62);
    r71 = r71 + r77;
    r61 = r43 + r61;
    r74 = r69 + r74;
    r74 = r74 + r82;
    r94 = fmaf(r11, r71, r94);
    r94 = fmaf(r38, r61, r94);
    r94 = fmaf(r37, r74, r94);
    r67 = r67 * r94;
    r55 = fmaf(r8, r67, r55);
    r74 = r31 * r2;
    r61 = r20 * r22;
    r71 = r22 * r30;
    r71 = fmaf(r79, r71, r68 * r61);
    r71 = r71 + r33;
    r85 = r84 + r85;
    r85 = fmaf(r9, r85, r10 * r71);
    r86 = r98 + r86;
    r86 = r86 + r87;
    r87 = r31 * r24;
    r98 = r31 * r30;
    r98 = fmaf(r81, r98, r68 * r87);
    r98 = r98 + r41;
    r85 = fmaf(r37, r45, r85);
    r85 = fmaf(r38, r86, r85);
    r85 = fmaf(r11, r98, r85);
    r74 = r74 * r85;
    r55 = fmaf(r8, r74, r55);
    r74 = r1 * r55;
    r74 = r74 * r58;
    r74 = fmaf(r47, r74, r53 * r78);
    r74 = fmaf(r85, r3, r74);
    r85 = r0 * r7;
    r85 = r85 * r66;
    r85 = fmaf(r53, r85, r94 * r3);
    r94 = r0 * r55;
    r94 = r94 * r58;
    r85 = fmaf(r90, r94, r85);
    r94 = r1 * r31;
    r94 = r94 * r2;
    r94 = r94 * r46;
    r94 = fmaf(r47, r94, r3);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r74, r85, r94, r44);
    r78 = r0 * r31;
    r78 = r78 * r7;
    r78 = r78 * r46;
    r78 = fmaf(r90, r78, r3);
    r67 = r76 + r83;
    r98 = r1 * r67;
    r98 = r98 * r58;
    r98 = fmaf(r47, r53, r47 * r98);
    r11 = r0 * r67;
    r11 = r11 * r58;
    r86 = r0 * r7;
    r86 = fmaf(r53, r86, r90 * r11);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r44, r78, r98, r86);
    r11 = r6 * r5;
    r38 = r6 * r4;
    r38 = fmaf(r92, r38, r42 * r11);
    r11 = r6 * r4;
    r45 = r6 * r5;
    r45 = fmaf(r36, r45, r91 * r11);
    r11 = r6 * r5;
    r37 = r6 * r4;
    r37 = fmaf(r74, r37, r85 * r11);
    r11 = r6 * r4;
    r46 = r22 * r46;
    r41 = r5 * r46;
    r87 = r47 * r90;
    r41 = fmaf(r87, r41, r94 * r11);
    WriteSum4<float, float>((float *)inout_shared, r38, r45, r37, r41);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r41 = r6 * r4;
    r37 = r6 * r5;
    r37 = fmaf(r86, r37, r98 * r41);
    r41 = r6 * r5;
    r45 = r4 * r46;
    r45 = fmaf(r87, r45, r78 * r41);
    WriteSum2<float, float>((float *)inout_shared, r45, r37);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r37 = fmaf(r92, r92, r42 * r42);
    r45 = fmaf(r91, r91, r36 * r36);
    r41 = fmaf(r85, r85, r74 * r74);
    r38 = r0 * r1;
    r11 = 4.00000000000000000e+00;
    r50 = r50 * r50;
    r50 = 1.0 / r50;
    r38 = r38 * r2;
    r38 = r38 * r7;
    r38 = r38 * r11;
    r38 = r38 * r50;
    r38 = r38 * r87;
    r87 = fmaf(r94, r94, r38);
    WriteSum4<float, float>((float *)inout_shared, r37, r45, r41, r87);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r38 = fmaf(r78, r78, r38);
    r87 = fmaf(r98, r98, r86 * r86);
    WriteSum2<float, float>((float *)inout_shared, r38, r87);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r87 = fmaf(r42, r36, r92 * r91);
    r38 = fmaf(r92, r74, r42 * r85);
    r41 = fmaf(r42, r44, r92 * r94);
    r45 = fmaf(r92, r44, r42 * r78);
    WriteSum4<float, float>((float *)inout_shared, r87, r38, r41, r45);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r42 = fmaf(r42, r86, r92 * r98);
    r92 = fmaf(r36, r85, r91 * r74);
    r45 = fmaf(r36, r44, r91 * r94);
    r41 = fmaf(r91, r44, r36 * r78);
    WriteSum4<float, float>((float *)inout_shared, r42, r92, r45, r41);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r36 = fmaf(r36, r86, r91 * r98);
    r91 = fmaf(r74, r98, r85 * r86);
    r41 = fmaf(r85, r44, r74 * r94);
    r74 = fmaf(r74, r44, r85 * r78);
    WriteSum4<float, float>((float *)inout_shared, r36, r41, r74, r91);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r91 = fmaf(r94, r44, r78 * r44);
    r94 = fmaf(r86, r44, r94 * r98);
    r44 = fmaf(r98, r44, r78 * r86);
    WriteSum3<float, float>((float *)inout_shared, r91, r94, r44);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r44 = r2 * r56;
    r94 = r7 * r56;
    r91 = r48 * r58;
    r91 = r91 * r47;
    r98 = r0 * r7;
    r98 = r98 * r48;
    r98 = r98 * r58;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 0 * out_calib_jac_num_alloc, global_thread_idx, r44, r94,
        r91, r98);
    r86 = r6 * r4;
    r78 = r6 * r5;
    r74 = r6 * r2;
    r74 = r74 * r4;
    r41 = r6 * r7;
    r41 = r41 * r5;
    r41 = fmaf(r56, r41, r56 * r74);
    r74 = r6 * r48;
    r74 = r74 * r4;
    r74 = r74 * r58;
    r56 = r0 * r6;
    r56 = r56 * r7;
    r56 = r56 * r48;
    r56 = r56 * r5;
    r56 = fmaf(r58, r56, r47 * r74);
    WriteSum4<float, float>((float *)inout_shared, r41, r56, r86, r78);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r78 = r2 * r2;
    r78 = r78 * r49;
    r78 = r78 * r49;
    r86 = r7 * r7;
    r86 = r86 * r49;
    r86 = r86 * r49;
    r86 = fmaf(r8, r86, r8 * r78);
    r78 = r0 * r8;
    r56 = r48 * r48;
    r78 = r78 * r56;
    r56 = r7 * r78;
    r41 = r0 * r7;
    r74 = r2 * r47;
    r74 = fmaf(r78, r74, r41 * r56);
    WriteSum4<float, float>((float *)inout_shared, r86, r74, r23, r23);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r23 = r2 * r48;
    r23 = r23 * r49;
    r23 = r23 * r8;
    r74 = r0 * r7;
    r74 = r74 * r7;
    r74 = r74 * r48;
    r74 = r74 * r49;
    r74 = fmaf(r8, r74, r47 * r23);
    WriteSum4<float, float>((float *)inout_shared, r74, r44, r94, r91);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r91 = 0.00000000000000000e+00;
    WriteSum2<float, float>((float *)inout_shared, r98, r91);
  };
  FlushSumShared<2, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r91 = r31 * r59;
    r91 = r91 * r7;
    r98 = r31 * r28;
    r98 = r98 * r2;
    r98 = fmaf(r8, r98, r8 * r91);
    r98 = fmaf(r51, r76, r98);
    r98 = fmaf(r51, r83, r98);
    r91 = r1 * r98;
    r91 = r91 * r58;
    r94 = r51 * r47;
    r94 = fmaf(r53, r94, r47 * r91);
    r94 = fmaf(r28, r3, r94);
    r91 = r0 * r51;
    r91 = r91 * r7;
    r91 = fmaf(r59, r3, r53 * r91);
    r44 = r0 * r98;
    r44 = r44 * r58;
    r91 = fmaf(r90, r44, r91);
    r44 = r31 * r29;
    r44 = r44 * r2;
    r44 = fmaf(r8, r44, r57 * r83);
    r74 = r31 * r21;
    r74 = r74 * r7;
    r44 = fmaf(r8, r74, r44);
    r44 = fmaf(r57, r76, r44);
    r74 = r1 * r44;
    r74 = r74 * r58;
    r74 = fmaf(r47, r74, r29 * r3);
    r57 = r57 * r53;
    r74 = fmaf(r47, r57, r74);
    r41 = fmaf(r57, r41, r21 * r3);
    r57 = r0 * r44;
    r57 = r57 * r58;
    r41 = fmaf(r90, r57, r41);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r94, r91,
        r74, r41);
    r57 = r27 * r47;
    r57 = fmaf(r35, r3, r53 * r57);
    r23 = r31 * r60;
    r23 = r23 * r7;
    r83 = fmaf(r27, r83, r8 * r23);
    r23 = r31 * r35;
    r23 = r23 * r2;
    r83 = fmaf(r8, r23, r83);
    r83 = fmaf(r27, r76, r83);
    r23 = r1 * r83;
    r23 = r23 * r58;
    r57 = fmaf(r47, r23, r57);
    r23 = r0 * r83;
    r23 = r23 * r58;
    r23 = fmaf(r90, r23, r60 * r3);
    r3 = r0 * r27;
    r3 = r3 * r7;
    r23 = fmaf(r53, r3, r23);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r57, r23);
    r3 = r6 * r4;
    r53 = r6 * r5;
    r53 = fmaf(r91, r53, r94 * r3);
    r3 = r6 * r5;
    r90 = r6 * r4;
    r90 = fmaf(r74, r90, r41 * r3);
    r3 = r6 * r4;
    r58 = r6 * r5;
    r58 = fmaf(r23, r58, r57 * r3);
    WriteSum3<float, float>((float *)inout_shared, r53, r90, r58);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r58 = fmaf(r91, r91, r94 * r94);
    r90 = fmaf(r41, r41, r74 * r74);
    r53 = fmaf(r57, r57, r23 * r23);
    WriteSum3<float, float>((float *)inout_shared, r58, r90, r53);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r53 = fmaf(r91, r41, r94 * r74);
    r91 = fmaf(r91, r23, r94 * r57);
    r23 = fmaf(r41, r23, r74 * r57);
    WriteSum3<float, float>((float *)inout_shared, r53, r91, r23);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialRigFixedPoseResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *calib,
    unsigned int calib_num_alloc, SharedIndex *calib_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
    float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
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
  SimpleRadialRigFixedPoseResJacFirstKernel<<<n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, sensor_from_rig_indices,
      calib, calib_num_alloc, calib_indices, point, point_num_alloc,
      point_indices, pixel, pixel_num_alloc, pose, pose_num_alloc, out_res,
      out_res_num_alloc, out_rTr, out_sensor_from_rig_jac,
      out_sensor_from_rig_jac_num_alloc, out_sensor_from_rig_njtr,
      out_sensor_from_rig_njtr_num_alloc, out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, out_calib_jac,
      out_calib_jac_num_alloc, out_calib_njtr, out_calib_njtr_num_alloc,
      out_calib_precond_diag, out_calib_precond_diag_num_alloc,
      out_calib_precond_tril, out_calib_precond_tril_num_alloc, out_point_jac,
      out_point_jac_num_alloc, out_point_njtr, out_point_njtr_num_alloc,
      out_point_precond_diag, out_point_precond_diag_num_alloc,
      out_point_precond_tril, out_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar