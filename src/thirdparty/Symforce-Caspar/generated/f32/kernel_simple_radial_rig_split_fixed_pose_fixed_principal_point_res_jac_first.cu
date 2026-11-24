#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_rig_split_fixed_pose_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialRigSplitFixedPoseFixedPrincipalPointResJacFirstKernel(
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
      r91, r92, r93, r94, r95, r96, r97, r98, r99;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(principal_point,
                                         0 * principal_point_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r2 = fmaf(r2, r4, r0);
  };
  LoadShared<2, float, float>(focal_and_extra, 0 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r0, r5);
  };
  __syncthreads();
  LoadShared<3, float, float>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r6, r7,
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
    r20 = fmaf(r4, r21, r20);
    r20 = fmaf(r14, r19, r20);
    r21 = r20 * r20;
    r22 = -2.00000000000000000e+00;
    r21 = r21 * r22;
    r23 = 1.00000000000000000e+00;
    r24 = r12 * r18;
    r24 = fmaf(r4, r24, r15 * r17);
    r25 = r13 * r19;
    r26 = r14 * r16;
    r24 = r24 + r25;
    r24 = r24 + r26;
    r27 = r24 * r24;
    r27 = fmaf(r22, r27, r23);
    r28 = r21 + r27;
    r6 = fmaf(r9, r28, r6);
    r29 = r20 * r22;
    r30 = fmaf(r13, r17, r12 * r16);
    r30 = fmaf(r14, r18, r30);
    r30 = fmaf(r4, r30, r15 * r19);
    r31 = 2.00000000000000000e+00;
    r32 = fmaf(r12, r19, r15 * r16);
    r33 = r14 * r17;
    r32 = fmaf(r4, r33, r32);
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
    r6 = fmaf(r10, r29, r6);
    r6 = fmaf(r11, r35, r6);
    r6 = fmaf(r39, r42, r6);
    r6 = fmaf(r38, r45, r6);
    r6 = fmaf(r37, r47, r6);
    r47 = r0 * r6;
    r49 = r6 * r6;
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
    r23 = fmaf(r5, r48, r23);
    r49 = 1.0 / r46;
    r58 = r23 * r49;
    r2 = fmaf(r47, r58, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r0 * r49;
    r1 = r1 * r23;
    r3 = fmaf(r7, r1, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r56 = fmaf(r3, r3, r2 * r2);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r56 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r56 = r31 * r24;
    r61 = r13 * r18;
    r62 = 5.00000000000000000e-01;
    r63 = -5.00000000000000000e-01;
    r64 = r12 * r63;
    r65 = r19 * r64;
    r61 = fmaf(r62, r61, r65);
    r66 = r15 * r16;
    r67 = r14 * r17;
    r67 = r67 * r63;
    r66 = fmaf(r63, r66, r67);
    r61 = r61 + r66;
    r68 = r14 * r19;
    r69 = r17 * r64;
    r68 = fmaf(r62, r68, r69);
    r70 = r15 * r18;
    r71 = r13 * r16;
    r71 = r71 * r63;
    r70 = fmaf(r63, r70, r71);
    r68 = r68 + r70;
    r72 = r30 * r68;
    r56 = fmaf(r31, r72, r61 * r56);
    r73 = r31 * r20;
    r74 = r14 * r18;
    r74 = r74 * r62;
    r75 = fmaf(r16, r64, r74);
    r76 = r13 * r17;
    r77 = r15 * r62;
    r78 = r19 * r77;
    r76 = fmaf(r62, r76, r78);
    r75 = r75 + r76;
    r79 = r63 * r26;
    r80 = fmaf(r17, r77, r79);
    r64 = r18 * r64;
    r81 = fmaf(r63, r25, r64);
    r80 = r80 + r81;
    r73 = fmaf(r80, r33, r75 * r73);
    r56 = r56 + r73;
    r42 = fmaf(r38, r42, r11 * r56);
    r56 = r12 * r13;
    r56 = r56 * r22;
    r34 = r34 + r56;
    r82 = r24 * r68;
    r83 = -4.00000000000000000e+00;
    r82 = r82 * r83;
    r84 = r20 * r83;
    r85 = r80 * r84;
    r86 = r82 + r85;
    r87 = r20 * r22;
    r88 = r22 * r30;
    r88 = fmaf(r80, r88, r61 * r87);
    r87 = r31 * r24;
    r87 = fmaf(r68, r33, r75 * r87);
    r88 = r88 + r87;
    r42 = fmaf(r39, r34, r42);
    r42 = fmaf(r9, r86, r42);
    r42 = fmaf(r10, r88, r42);
    r88 = r31 * r30;
    r88 = fmaf(r61, r33, r75 * r88);
    r86 = r31 * r24;
    r34 = r31 * r20;
    r34 = fmaf(r68, r34, r80 * r86);
    r88 = r88 + r34;
    r86 = r22 * r24;
    r72 = fmaf(r22, r72, r61 * r86);
    r72 = r72 + r73;
    r72 = fmaf(r9, r72, r10 * r88);
    r88 = r14 * r14;
    r73 = r12 * r12;
    r73 = r73 * r4;
    r86 = r88 + r73;
    r68 = r15 * r15;
    r89 = r13 * r13;
    r89 = r89 * r4;
    r90 = r68 + r89;
    r91 = r86 + r90;
    r92 = r13 * r14;
    r92 = r92 * r22;
    r52 = r52 + r92;
    r93 = r32 * r75;
    r93 = r93 * r83;
    r82 = r82 + r93;
    r72 = fmaf(r38, r91, r72);
    r72 = fmaf(r39, r52, r72);
    r72 = fmaf(r11, r82, r72);
    r82 = r72 * r47;
    r52 = r4 * r23;
    r52 = r52 * r8;
    r82 = fmaf(r52, r82, r42 * r1);
    r91 = r7 * r7;
    r91 = r22 * r91;
    r50 = r46 * r50;
    r46 = 1.0 / r50;
    r91 = r91 * r46;
    r94 = r31 * r6;
    r94 = r94 * r42;
    r94 = fmaf(r8, r94, r72 * r91);
    r42 = r31 * r7;
    r85 = r93 + r85;
    r93 = r32 * r22;
    r95 = r22 * r30;
    r95 = fmaf(r75, r95, r61 * r93);
    r95 = r95 + r34;
    r95 = fmaf(r11, r95, r10 * r85);
    r89 = r88 + r89;
    r88 = r12 * r12;
    r85 = r15 * r15;
    r85 = r85 * r4;
    r34 = r88 + r85;
    r89 = r89 + r34;
    r93 = r31 * r20;
    r75 = r31 * r30;
    r75 = fmaf(r80, r75, r61 * r93);
    r75 = r75 + r87;
    r95 = fmaf(r39, r89, r95);
    r95 = fmaf(r38, r53, r95);
    r95 = fmaf(r9, r75, r95);
    r42 = r42 * r95;
    r94 = fmaf(r8, r42, r94);
    r75 = r6 * r6;
    r75 = r22 * r75;
    r75 = r75 * r46;
    r94 = fmaf(r72, r75, r94);
    r42 = r5 * r94;
    r42 = r42 * r49;
    r82 = fmaf(r47, r42, r82);
    r42 = r0 * r7;
    r42 = r42 * r72;
    r53 = r0 * r94;
    r89 = r5 * r7;
    r53 = r53 * r49;
    r53 = fmaf(r89, r53, r52 * r42);
    r53 = fmaf(r95, r1, r53);
    r95 = r31 * r30;
    r42 = r14 * r19;
    r42 = r42 * r63;
    r71 = r71 + r42;
    r71 = r71 + r69;
    r71 = fmaf(r18, r77, r71);
    r69 = r15 * r17;
    r69 = r69 * r63;
    r26 = fmaf(r62, r26, r69);
    r26 = r26 + r81;
    r95 = fmaf(r26, r33, r71 * r95);
    r81 = r31 * r20;
    r87 = r12 * r16;
    r87 = r87 * r62;
    r74 = r74 + r87;
    r93 = r13 * r17;
    r74 = fmaf(r63, r93, r74);
    r74 = r74 + r78;
    r78 = r31 * r24;
    r93 = r12 * r19;
    r80 = r13 * r18;
    r80 = r80 * r63;
    r93 = fmaf(r62, r93, r80);
    r93 = r93 + r66;
    r78 = fmaf(r93, r78, r74 * r81);
    r95 = r95 + r78;
    r81 = r22 * r24;
    r66 = r22 * r30;
    r66 = fmaf(r74, r66, r26 * r81);
    r81 = r31 * r20;
    r81 = fmaf(r93, r33, r71 * r81);
    r66 = r66 + r81;
    r66 = fmaf(r9, r66, r10 * r95);
    r95 = r13 * r13;
    r61 = r14 * r14;
    r61 = r61 * r4;
    r96 = r95 + r61;
    r34 = r34 + r96;
    r97 = r24 * r83;
    r97 = r97 * r74;
    r98 = r32 * r83;
    r98 = r98 * r71;
    r99 = r97 + r98;
    r66 = fmaf(r39, r40, r66);
    r66 = fmaf(r37, r34, r66);
    r66 = fmaf(r11, r99, r66);
    r99 = r66 * r47;
    r34 = r31 * r24;
    r40 = r31 * r30;
    r40 = fmaf(r74, r40, r26 * r34);
    r40 = r40 + r81;
    r81 = r12 * r14;
    r81 = r81 * r22;
    r36 = r36 + r81;
    r36 = fmaf(r37, r36, r11 * r40);
    r61 = r88 + r61;
    r61 = r61 + r90;
    r90 = r93 * r84;
    r97 = r97 + r90;
    r88 = r20 * r22;
    r40 = r22 * r30;
    r40 = fmaf(r93, r40, r26 * r88);
    r88 = r31 * r24;
    r74 = fmaf(r74, r33, r71 * r88);
    r40 = r40 + r74;
    r36 = fmaf(r39, r61, r36);
    r36 = fmaf(r9, r97, r36);
    r36 = fmaf(r10, r40, r36);
    r99 = fmaf(r36, r1, r52 * r99);
    r40 = r31 * r7;
    r97 = r32 * r22;
    r61 = r22 * r30;
    r61 = fmaf(r71, r61, r26 * r97);
    r61 = r61 + r78;
    r44 = fmaf(r39, r44, r11 * r61);
    r92 = r54 + r92;
    r54 = r31 * r20;
    r39 = r31 * r30;
    r39 = fmaf(r93, r39, r26 * r54);
    r39 = r39 + r74;
    r90 = r98 + r90;
    r44 = fmaf(r37, r92, r44);
    r44 = fmaf(r9, r39, r44);
    r44 = fmaf(r10, r90, r44);
    r40 = r40 * r44;
    r40 = fmaf(r8, r40, r66 * r91);
    r90 = r31 * r6;
    r90 = r90 * r36;
    r40 = fmaf(r8, r90, r40);
    r40 = fmaf(r66, r75, r40);
    r90 = r5 * r40;
    r90 = r90 * r49;
    r99 = fmaf(r47, r90, r99);
    r90 = r0 * r40;
    r90 = r90 * r49;
    r44 = fmaf(r44, r1, r89 * r90);
    r90 = r0 * r7;
    r90 = r90 * r66;
    r44 = fmaf(r52, r90, r44);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r82, r53, r99, r44);
    r90 = r0 * r5;
    r90 = r90 * r31;
    r90 = r90 * r6;
    r90 = r90 * r7;
    r90 = r90 * r46;
    r36 = r20 * r22;
    r39 = r12 * r17;
    r39 = fmaf(r62, r39, r42);
    r39 = r39 + r70;
    r70 = r22 * r30;
    r42 = r14 * r18;
    r42 = fmaf(r63, r42, r87);
    r42 = r42 + r76;
    r70 = fmaf(r42, r70, r39 * r36);
    r36 = r31 * r24;
    r64 = r69 + r64;
    r64 = r64 + r79;
    r64 = fmaf(r62, r25, r64);
    r80 = r67 + r80;
    r80 = r80 + r65;
    r80 = fmaf(r16, r77, r80);
    r36 = fmaf(r80, r33, r64 * r36);
    r70 = r70 + r36;
    r77 = r24 * r83;
    r77 = r77 * r80;
    r84 = r42 * r84;
    r65 = r77 + r84;
    r65 = fmaf(r9, r65, r10 * r70);
    r85 = r95 + r85;
    r85 = r85 + r86;
    r86 = r31 * r24;
    r95 = r31 * r30;
    r95 = fmaf(r80, r95, r39 * r86);
    r86 = r31 * r20;
    r86 = fmaf(r42, r33, r64 * r86);
    r95 = r95 + r86;
    r65 = fmaf(r37, r45, r65);
    r65 = fmaf(r38, r85, r65);
    r65 = fmaf(r11, r95, r65);
    r83 = r32 * r83;
    r83 = r83 * r64;
    r77 = r77 + r83;
    r95 = r31 * r30;
    r33 = fmaf(r39, r33, r64 * r95);
    r95 = r31 * r24;
    r85 = r31 * r20;
    r85 = fmaf(r80, r85, r42 * r95);
    r33 = r33 + r85;
    r33 = fmaf(r10, r33, r11 * r77);
    r81 = r41 + r81;
    r41 = r22 * r24;
    r77 = r22 * r30;
    r77 = fmaf(r80, r77, r39 * r41);
    r77 = r77 + r86;
    r33 = fmaf(r38, r81, r33);
    r33 = fmaf(r37, r55, r33);
    r33 = fmaf(r9, r77, r33);
    r77 = r33 * r47;
    r77 = fmaf(r52, r77, r65 * r1);
    r55 = fmaf(r33, r75, r33 * r91);
    r81 = r31 * r7;
    r84 = r83 + r84;
    r83 = r31 * r20;
    r86 = r31 * r30;
    r86 = fmaf(r42, r86, r39 * r83);
    r86 = r86 + r36;
    r86 = fmaf(r9, r86, r10 * r84);
    r9 = r32 * r22;
    r84 = r22 * r30;
    r84 = fmaf(r64, r84, r39 * r9);
    r84 = r84 + r85;
    r56 = r43 + r56;
    r73 = r68 + r73;
    r73 = r73 + r96;
    r86 = fmaf(r11, r84, r86);
    r86 = fmaf(r38, r56, r86);
    r86 = fmaf(r37, r73, r86);
    r81 = r81 * r86;
    r55 = fmaf(r8, r81, r55);
    r73 = r31 * r6;
    r73 = r73 * r65;
    r55 = fmaf(r8, r73, r55);
    r73 = r5 * r55;
    r73 = r73 * r49;
    r77 = fmaf(r47, r73, r77);
    r73 = r0 * r55;
    r73 = r73 * r49;
    r81 = r0 * r7;
    r81 = r81 * r33;
    r81 = fmaf(r52, r81, r89 * r73);
    r81 = fmaf(r86, r1, r81);
    r86 = r5 * r31;
    r86 = r86 * r6;
    r86 = r86 * r46;
    r86 = fmaf(r47, r86, r1);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r77, r81, r86, r90);
    r73 = r0 * r31;
    r73 = r73 * r7;
    r73 = r73 * r46;
    r73 = fmaf(r89, r73, r1);
    r65 = r75 + r91;
    r37 = r5 * r65;
    r37 = r37 * r49;
    r37 = fmaf(r47, r37, r47 * r52);
    r56 = r0 * r7;
    r38 = r0 * r65;
    r38 = r38 * r49;
    r38 = fmaf(r89, r38, r52 * r56);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r90, r73, r37, r38);
    r56 = r4 * r2;
    r84 = r4 * r3;
    r84 = fmaf(r53, r84, r82 * r56);
    r56 = r4 * r2;
    r11 = r4 * r3;
    r11 = fmaf(r44, r11, r99 * r56);
    r56 = r4 * r3;
    r96 = r4 * r2;
    r96 = fmaf(r77, r96, r81 * r56);
    r56 = r4 * r2;
    r46 = r22 * r46;
    r68 = r3 * r46;
    r43 = r47 * r89;
    r68 = fmaf(r43, r68, r86 * r56);
    WriteSum4<float, float>((float *)inout_shared, r84, r11, r96, r68);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r68 = r4 * r2;
    r96 = r4 * r3;
    r96 = fmaf(r38, r96, r37 * r68);
    r68 = r4 * r3;
    r11 = r2 * r46;
    r11 = fmaf(r43, r11, r73 * r68);
    WriteSum2<float, float>((float *)inout_shared, r11, r96);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r96 = fmaf(r53, r53, r82 * r82);
    r11 = fmaf(r99, r99, r44 * r44);
    r68 = fmaf(r77, r77, r81 * r81);
    r84 = r0 * r5;
    r56 = 4.00000000000000000e+00;
    r50 = r50 * r50;
    r50 = 1.0 / r50;
    r84 = r84 * r6;
    r84 = r84 * r7;
    r84 = r84 * r56;
    r84 = r84 * r50;
    r84 = r84 * r43;
    r43 = fmaf(r86, r86, r84);
    WriteSum4<float, float>((float *)inout_shared, r96, r11, r68, r43);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r84 = fmaf(r73, r73, r84);
    r43 = fmaf(r37, r37, r38 * r38);
    WriteSum2<float, float>((float *)inout_shared, r84, r43);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r43 = fmaf(r82, r99, r53 * r44);
    r84 = fmaf(r53, r81, r82 * r77);
    r68 = fmaf(r53, r90, r82 * r86);
    r11 = fmaf(r82, r90, r53 * r73);
    WriteSum4<float, float>((float *)inout_shared, r43, r84, r68, r11);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r82 = fmaf(r82, r37, r53 * r38);
    r53 = fmaf(r99, r77, r44 * r81);
    r11 = fmaf(r44, r90, r99 * r86);
    r68 = fmaf(r99, r90, r44 * r73);
    WriteSum4<float, float>((float *)inout_shared, r82, r53, r11, r68);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r44 = fmaf(r44, r38, r99 * r37);
    r99 = fmaf(r77, r37, r81 * r38);
    r68 = fmaf(r81, r90, r77 * r86);
    r77 = fmaf(r77, r90, r81 * r73);
    WriteSum4<float, float>((float *)inout_shared, r44, r68, r77, r99);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r99 = fmaf(r86, r90, r73 * r90);
    r86 = fmaf(r38, r90, r86 * r37);
    r90 = fmaf(r37, r90, r73 * r38);
    WriteSum3<float, float>((float *)inout_shared, r99, r86, r90);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r90 = r6 * r58;
    r86 = r7 * r58;
    r99 = r48 * r49;
    r99 = r99 * r47;
    r37 = r0 * r7;
    r37 = r37 * r48;
    r37 = r37 * r49;
    WriteIdx4<1024, float, float, float4>(
        out_focal_and_extra_jac, 0 * out_focal_and_extra_jac_num_alloc,
        global_thread_idx, r90, r86, r99, r37);
    r37 = r4 * r6;
    r37 = r37 * r2;
    r99 = r4 * r7;
    r99 = r99 * r3;
    r99 = fmaf(r58, r99, r58 * r37);
    r37 = r4 * r48;
    r37 = r37 * r2;
    r37 = r37 * r49;
    r58 = r0 * r4;
    r58 = r58 * r7;
    r58 = r58 * r48;
    r58 = r58 * r3;
    r58 = fmaf(r49, r58, r47 * r37);
    WriteSum2<float, float>((float *)inout_shared, r99, r58);
  };
  FlushSumShared<2, float>(out_focal_and_extra_njtr,
                           0 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r58 = r6 * r6;
    r58 = r58 * r23;
    r58 = r58 * r23;
    r99 = r7 * r7;
    r99 = r99 * r23;
    r99 = r99 * r23;
    r99 = fmaf(r8, r99, r8 * r58);
    r58 = r0 * r8;
    r37 = r48 * r48;
    r58 = r58 * r37;
    r37 = r7 * r58;
    r86 = r0 * r7;
    r90 = r6 * r47;
    r90 = fmaf(r58, r90, r86 * r37);
    WriteSum2<float, float>((float *)inout_shared, r99, r90);
  };
  FlushSumShared<2, float>(out_focal_and_extra_precond_diag,
                           0 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r90 = r6 * r48;
    r90 = r90 * r23;
    r90 = r90 * r8;
    r99 = r0 * r7;
    r99 = r99 * r7;
    r99 = r99 * r48;
    r99 = r99 * r23;
    r99 = fmaf(r8, r99, r47 * r90);
    WriteSum1<float, float>((float *)inout_shared, r99);
  };
  FlushSumShared<1, float>(out_focal_and_extra_precond_tril,
                           0 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r99 = r31 * r59;
    r99 = r99 * r7;
    r90 = r31 * r28;
    r90 = r90 * r6;
    r90 = fmaf(r8, r90, r8 * r99);
    r90 = fmaf(r51, r75, r90);
    r90 = fmaf(r51, r91, r90);
    r99 = r5 * r90;
    r99 = r99 * r49;
    r99 = fmaf(r28, r1, r47 * r99);
    r23 = r51 * r47;
    r99 = fmaf(r52, r23, r99);
    r23 = r0 * r90;
    r23 = r23 * r49;
    r23 = fmaf(r89, r23, r59 * r1);
    r37 = r0 * r51;
    r37 = r37 * r7;
    r23 = fmaf(r52, r37, r23);
    r37 = r57 * r47;
    r37 = fmaf(r52, r37, r29 * r1);
    r38 = r31 * r29;
    r38 = r38 * r6;
    r38 = fmaf(r8, r38, r57 * r91);
    r73 = r31 * r21;
    r73 = r73 * r7;
    r38 = fmaf(r8, r73, r38);
    r38 = fmaf(r57, r75, r38);
    r73 = r5 * r38;
    r73 = r73 * r49;
    r37 = fmaf(r47, r73, r37);
    r73 = r0 * r57;
    r73 = r73 * r7;
    r77 = r0 * r38;
    r77 = r77 * r49;
    r77 = fmaf(r89, r77, r52 * r73);
    r77 = fmaf(r21, r1, r77);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r99, r23,
        r37, r77);
    r52 = r27 * r52;
    r73 = fmaf(r35, r1, r47 * r52);
    r68 = r31 * r60;
    r68 = r68 * r7;
    r91 = fmaf(r27, r91, r8 * r68);
    r68 = r31 * r35;
    r68 = r68 * r6;
    r91 = fmaf(r8, r68, r91);
    r91 = fmaf(r27, r75, r91);
    r68 = r5 * r91;
    r68 = r68 * r49;
    r73 = fmaf(r47, r68, r73);
    r68 = r0 * r91;
    r68 = r68 * r49;
    r86 = fmaf(r52, r86, r89 * r68);
    r86 = fmaf(r60, r1, r86);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r73, r86);
    r1 = r4 * r3;
    r52 = r4 * r2;
    r52 = fmaf(r99, r52, r23 * r1);
    r1 = r4 * r3;
    r68 = r4 * r2;
    r68 = fmaf(r37, r68, r77 * r1);
    r1 = r4 * r2;
    r89 = r4 * r3;
    r89 = fmaf(r86, r89, r73 * r1);
    WriteSum3<float, float>((float *)inout_shared, r52, r68, r89);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r89 = fmaf(r99, r99, r23 * r23);
    r68 = fmaf(r77, r77, r37 * r37);
    r52 = fmaf(r73, r73, r86 * r86);
    WriteSum3<float, float>((float *)inout_shared, r89, r68, r52);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r52 = fmaf(r23, r77, r99 * r37);
    r99 = fmaf(r99, r73, r23 * r86);
    r73 = fmaf(r37, r73, r77 * r86);
    WriteSum3<float, float>((float *)inout_shared, r52, r99, r73);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialRigSplitFixedPoseFixedPrincipalPointResJacFirst(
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
  SimpleRadialRigSplitFixedPoseFixedPrincipalPointResJacFirstKernel<<<n_blocks,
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