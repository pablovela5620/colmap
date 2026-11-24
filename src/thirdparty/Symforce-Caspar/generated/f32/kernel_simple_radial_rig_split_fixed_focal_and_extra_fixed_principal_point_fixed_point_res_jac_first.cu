#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirstKernel(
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
      r105, r106, r107, r108, r109, r110, r111;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(principal_point,
                                         0 * principal_point_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r2 = fmaf(r2, r4, r0);
  };
  LoadShared<3, float, float>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r0, r5,
                       r6);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r7, r8, r9);
  };
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r10, r11, r12,
                       r13);
  };
  __syncthreads();
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r14,
                       r15, r16, r17);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r18 = fmaf(r11, r14, r12 * r17);
    r19 = r10 * r15;
    r18 = fmaf(r4, r19, r18);
    r18 = fmaf(r13, r16, r18);
    r19 = r18 * r18;
    r20 = -2.00000000000000000e+00;
    r19 = r19 * r20;
    r21 = 1.00000000000000000e+00;
    r22 = r12 * r14;
    r22 = fmaf(r4, r22, r11 * r17);
    r23 = r13 * r15;
    r24 = r10 * r16;
    r22 = r22 + r23;
    r22 = r22 + r24;
    r25 = r20 * r22;
    r25 = fmaf(r22, r25, r21);
    r26 = r19 + r25;
    r26 = fmaf(r7, r26, r0);
    r0 = 2.00000000000000000e+00;
    r27 = fmaf(r13, r14, r10 * r17);
    r28 = r11 * r16;
    r27 = fmaf(r4, r28, r27);
    r27 = fmaf(r12, r15, r27);
    r28 = r0 * r27;
    r29 = r22 * r28;
    r30 = fmaf(r11, r15, r10 * r14);
    r30 = fmaf(r12, r16, r30);
    r30 = fmaf(r4, r30, r13 * r17);
    r31 = r20 * r30;
    r32 = fmaf(r18, r31, r29);
    r33 = r0 * r22;
    r34 = r18 * r28;
    r33 = fmaf(r30, r33, r34);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r35, r36, r37);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r38 = r14 * r16;
    r38 = r38 * r0;
    r39 = r15 * r17;
    r39 = r39 * r0;
    r40 = r38 + r39;
    r41 = r16 * r17;
    r41 = r41 * r20;
    r42 = r14 * r15;
    r42 = r42 * r0;
    r43 = r41 + r42;
    r44 = r15 * r15;
    r44 = r44 * r20;
    r45 = r21 + r44;
    r46 = r16 * r16;
    r46 = r46 * r20;
    r45 = r45 + r46;
    r26 = fmaf(r8, r32, r26);
    r26 = fmaf(r9, r33, r26);
    r26 = fmaf(r37, r40, r26);
    r26 = fmaf(r36, r43, r26);
    r26 = fmaf(r35, r45, r26);
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         0 * focal_and_extra_num_alloc,
                                         global_thread_idx, r33, r32);
    r47 = 9.99999999999999955e-07;
    r34 = fmaf(r22, r31, r34);
    r34 = fmaf(r7, r34, r6);
    r6 = r15 * r17;
    r6 = r6 * r20;
    r38 = r38 + r6;
    r44 = r21 + r44;
    r48 = r14 * r14;
    r49 = r20 * r48;
    r44 = r44 + r49;
    r50 = r15 * r16;
    r50 = r50 * r0;
    r51 = r14 * r17;
    r51 = r51 * r0;
    r52 = r50 + r51;
    r53 = r0 * r18;
    r53 = r53 * r22;
    r54 = fmaf(r30, r28, r53);
    r55 = r27 * r27;
    r55 = r55 * r20;
    r25 = r55 + r25;
    r34 = fmaf(r35, r38, r34);
    r34 = fmaf(r37, r44, r34);
    r34 = fmaf(r36, r52, r34);
    r34 = fmaf(r8, r54, r34);
    r34 = fmaf(r9, r25, r34);
    r25 = copysign(1.0, r34);
    r25 = fmaf(r47, r25, r34);
    r47 = 1.0 / r25;
    r34 = r33 * r47;
    r54 = r26 * r26;
    r56 = r25 * r25;
    r57 = 1.0 / r56;
    r58 = r0 * r18;
    r58 = fmaf(r30, r58, r29);
    r58 = fmaf(r7, r58, r5);
    r5 = r16 * r17;
    r5 = r5 * r0;
    r42 = r42 + r5;
    r46 = r21 + r46;
    r46 = r46 + r49;
    r49 = r14 * r17;
    r49 = r49 * r20;
    r50 = r50 + r49;
    r53 = fmaf(r27, r31, r53);
    r19 = r21 + r19;
    r19 = r19 + r55;
    r58 = fmaf(r35, r42, r58);
    r58 = fmaf(r36, r46, r58);
    r58 = fmaf(r37, r50, r58);
    r58 = fmaf(r9, r53, r58);
    r58 = fmaf(r8, r19, r58);
    r19 = r58 * r58;
    r19 = fmaf(r57, r19, r57 * r54);
    r19 = fmaf(r32, r19, r21);
    r34 = r34 * r19;
    r2 = fmaf(r26, r34, r2);
    r3 = fmaf(r3, r4, r1);
    r3 = fmaf(r58, r34, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r1 = fmaf(r3, r3, r2 * r2);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r1 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r1 = r0 * r30;
    r21 = r13 * r16;
    r54 = 5.00000000000000000e-01;
    r21 = r21 * r54;
    r53 = r12 * r54;
    r55 = r17 * r53;
    r29 = r21 + r55;
    r59 = r11 * r14;
    r60 = r10 * r15;
    r61 = -5.00000000000000000e-01;
    r60 = r60 * r61;
    r59 = fmaf(r54, r59, r60);
    r29 = r29 + r59;
    r62 = r12 * r15;
    r62 = r62 * r61;
    r63 = r11 * r16;
    r63 = fmaf(r54, r63, r62);
    r64 = r10 * r17;
    r64 = r64 * r61;
    r65 = r13 * r14;
    r65 = r65 * r61;
    r66 = r64 + r65;
    r63 = r63 + r66;
    r67 = r22 * r63;
    r1 = fmaf(r0, r67, r29 * r1);
    r68 = r0 * r18;
    r69 = r12 * r16;
    r69 = r69 * r61;
    r70 = r11 * r61;
    r71 = r15 * r70;
    r72 = r69 + r71;
    r73 = r13 * r17;
    r73 = r73 * r54;
    r74 = r10 * r14;
    r74 = fmaf(r61, r74, r73);
    r72 = r72 + r74;
    r68 = r68 * r72;
    r75 = r61 * r24;
    r76 = fmaf(r14, r53, r75);
    r77 = r17 * r70;
    r78 = r61 * r23;
    r79 = r77 + r78;
    r76 = r76 + r79;
    r80 = fmaf(r76, r28, r68);
    r1 = r1 + r80;
    r81 = r0 * r22;
    r81 = r81 * r72;
    r82 = r18 * r20;
    r82 = fmaf(r63, r82, r81);
    r83 = r29 * r28;
    r82 = r82 + r83;
    r82 = fmaf(r76, r31, r82);
    r82 = fmaf(r8, r82, r9 * r1);
    r1 = r22 * r29;
    r84 = -4.00000000000000000e+00;
    r1 = r1 * r84;
    r85 = r18 * r84;
    r86 = r76 * r85;
    r87 = r1 + r86;
    r82 = fmaf(r7, r87, r82);
    r87 = r0 * r22;
    r87 = r87 * r76;
    r88 = r0 * r18;
    r88 = fmaf(r29, r88, r87);
    r89 = r0 * r30;
    r89 = r89 * r72;
    r90 = r63 * r28;
    r91 = r89 + r90;
    r92 = r88 + r91;
    r29 = fmaf(r29, r31, r20 * r67);
    r29 = r29 + r80;
    r29 = fmaf(r7, r29, r8 * r92);
    r92 = r27 * r72;
    r92 = r92 * r84;
    r1 = r1 + r92;
    r29 = fmaf(r9, r1, r29);
    r1 = r26 * r29;
    r93 = r4 * r57;
    r94 = r33 * r19;
    r93 = r93 * r94;
    r1 = fmaf(r93, r1, r82 * r34);
    r94 = r0 * r58;
    r95 = r27 * r20;
    r96 = r72 * r31;
    r95 = fmaf(r63, r95, r96);
    r95 = r95 + r88;
    r86 = r92 + r86;
    r86 = fmaf(r8, r86, r9 * r95);
    r95 = r0 * r30;
    r95 = fmaf(r76, r95, r83);
    r83 = r0 * r18;
    r83 = fmaf(r63, r83, r81);
    r95 = r95 + r83;
    r86 = fmaf(r7, r95, r86);
    r94 = r94 * r86;
    r95 = r0 * r26;
    r95 = r95 * r82;
    r95 = fmaf(r57, r95, r57 * r94);
    r94 = r20 * r58;
    r56 = r25 * r56;
    r25 = 1.0 / r56;
    r82 = r58 * r25;
    r94 = r94 * r29;
    r95 = fmaf(r82, r94, r95);
    r81 = r20 * r26;
    r81 = r81 * r26;
    r81 = r81 * r29;
    r95 = fmaf(r25, r81, r95);
    r81 = r95 * r47;
    r94 = r33 * r32;
    r94 = r94 * r26;
    r1 = fmaf(r94, r81, r1);
    r81 = r33 * r4;
    r81 = r81 * r57;
    r81 = r81 * r58;
    r81 = r81 * r19;
    r86 = fmaf(r29, r81, r86 * r34);
    r19 = r33 * r32;
    r19 = r19 * r58;
    r19 = r19 * r95;
    r86 = fmaf(r47, r19, r86);
    r19 = r20 * r22;
    r19 = fmaf(r76, r19, r96);
    r92 = r0 * r18;
    r88 = r10 * r15;
    r97 = r14 * r70;
    r88 = fmaf(r54, r88, r97);
    r98 = r12 * r17;
    r98 = r98 * r61;
    r99 = r13 * r16;
    r99 = r99 * r61;
    r100 = r98 + r99;
    r88 = r88 + r100;
    r92 = r92 * r88;
    r13 = r13 * r14;
    r13 = r13 * r54;
    r101 = r15 * r53;
    r102 = r13 + r101;
    r103 = r10 * r17;
    r70 = r16 * r70;
    r103 = fmaf(r54, r103, r70);
    r102 = r102 + r103;
    r104 = fmaf(r102, r28, r92);
    r19 = r19 + r104;
    r105 = r0 * r22;
    r105 = r105 * r102;
    r106 = r0 * r30;
    r106 = fmaf(r88, r106, r105);
    r106 = r106 + r80;
    r106 = fmaf(r8, r106, r7 * r19);
    r19 = r22 * r72;
    r19 = r19 * r84;
    r80 = r27 * r84;
    r80 = r80 * r88;
    r107 = r19 + r80;
    r106 = fmaf(r9, r107, r106);
    r107 = r26 * r106;
    r108 = r0 * r26;
    r89 = r87 + r89;
    r89 = r89 + r104;
    r104 = r102 * r85;
    r19 = r19 + r104;
    r19 = fmaf(r7, r19, r9 * r89);
    r89 = r18 * r20;
    r89 = fmaf(r102, r31, r76 * r89);
    r87 = r0 * r22;
    r109 = r72 * r28;
    r87 = fmaf(r88, r87, r109);
    r89 = r89 + r87;
    r19 = fmaf(r8, r89, r19);
    r108 = r108 * r19;
    r89 = r20 * r26;
    r89 = r89 * r26;
    r89 = r89 * r106;
    r89 = fmaf(r25, r89, r57 * r108);
    r108 = r20 * r58;
    r108 = r108 * r106;
    r89 = fmaf(r82, r108, r89);
    r110 = r0 * r58;
    r105 = r68 + r105;
    r68 = r27 * r20;
    r105 = fmaf(r76, r68, r105);
    r105 = fmaf(r88, r31, r105);
    r68 = r0 * r18;
    r111 = r0 * r30;
    r111 = fmaf(r102, r111, r76 * r68);
    r111 = r111 + r87;
    r111 = fmaf(r7, r111, r9 * r105);
    r104 = r80 + r104;
    r111 = fmaf(r8, r104, r111);
    r110 = r110 * r111;
    r89 = fmaf(r57, r110, r89);
    r110 = r89 * r47;
    r110 = fmaf(r94, r110, r93 * r107);
    r110 = fmaf(r19, r34, r110);
    r111 = fmaf(r111, r34, r106 * r81);
    r19 = r33 * r32;
    r19 = r19 * r58;
    r19 = r19 * r89;
    r111 = fmaf(r47, r19, r111);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r1, r86,
        r110, r111);
    r19 = r20 * r26;
    r107 = r27 * r84;
    r23 = r54 * r23;
    r24 = r54 * r24;
    r108 = r23 + r24;
    r104 = r11 * r17;
    r80 = r12 * r14;
    r80 = r80 * r61;
    r104 = fmaf(r54, r104, r80);
    r108 = r108 + r104;
    r107 = r107 * r108;
    r67 = r84 * r67;
    r61 = r107 + r67;
    r105 = r0 * r18;
    r105 = r105 * r108;
    r68 = r20 * r22;
    r68 = fmaf(r88, r68, r105);
    r68 = r68 + r109;
    r68 = fmaf(r63, r31, r68);
    r68 = fmaf(r7, r68, r9 * r61);
    r61 = r0 * r30;
    r61 = fmaf(r88, r28, r108 * r61);
    r61 = r61 + r83;
    r68 = fmaf(r8, r61, r68);
    r19 = r19 * r26;
    r19 = r19 * r68;
    r61 = r0 * r26;
    r109 = r0 * r22;
    r109 = r109 * r108;
    r102 = r18 * r20;
    r102 = fmaf(r88, r102, r109);
    r102 = r102 + r90;
    r102 = r102 + r96;
    r72 = r72 * r85;
    r67 = r67 + r72;
    r67 = fmaf(r7, r67, r8 * r102);
    r102 = r0 * r30;
    r102 = fmaf(r63, r102, r105);
    r102 = r102 + r87;
    r67 = fmaf(r9, r102, r67);
    r61 = r61 * r67;
    r61 = fmaf(r57, r61, r25 * r19);
    r19 = r20 * r58;
    r19 = r19 * r68;
    r61 = fmaf(r82, r19, r61);
    r102 = r0 * r58;
    r109 = r92 + r109;
    r109 = r109 + r91;
    r91 = r27 * r20;
    r108 = fmaf(r108, r31, r88 * r91);
    r108 = r108 + r83;
    r108 = fmaf(r9, r108, r7 * r109);
    r72 = r107 + r72;
    r108 = fmaf(r8, r72, r108);
    r102 = r102 * r108;
    r61 = fmaf(r57, r102, r61);
    r102 = r61 * r47;
    r19 = r26 * r68;
    r19 = fmaf(r93, r19, r94 * r102);
    r19 = fmaf(r67, r34, r19);
    r108 = fmaf(r68, r81, r108 * r34);
    r67 = r33 * r32;
    r67 = r67 * r58;
    r67 = r67 * r61;
    r108 = fmaf(r47, r67, r108);
    r67 = r38 * r26;
    r67 = fmaf(r93, r67, r45 * r34);
    r102 = r20 * r38;
    r102 = r102 * r58;
    r72 = r0 * r42;
    r72 = r72 * r58;
    r72 = fmaf(r57, r72, r82 * r102);
    r102 = r20 * r38;
    r102 = r102 * r26;
    r102 = r102 * r26;
    r72 = fmaf(r25, r102, r72);
    r107 = r0 * r45;
    r107 = r107 * r26;
    r72 = fmaf(r57, r107, r72);
    r107 = r72 * r47;
    r67 = fmaf(r94, r107, r67);
    r107 = r33 * r32;
    r107 = r107 * r58;
    r107 = r107 * r72;
    r107 = fmaf(r38, r81, r47 * r107);
    r107 = fmaf(r42, r34, r107);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r19, r108,
        r67, r107);
    r102 = r20 * r52;
    r102 = r102 * r58;
    r109 = r0 * r46;
    r109 = r109 * r58;
    r109 = fmaf(r57, r109, r82 * r102);
    r102 = r20 * r52;
    r102 = r102 * r26;
    r102 = r102 * r26;
    r109 = fmaf(r25, r102, r109);
    r83 = r0 * r43;
    r83 = r83 * r26;
    r109 = fmaf(r57, r83, r109);
    r83 = r109 * r47;
    r102 = r52 * r26;
    r102 = fmaf(r93, r102, r94 * r83);
    r102 = fmaf(r43, r34, r102);
    r83 = r33 * r32;
    r83 = r83 * r58;
    r83 = r83 * r109;
    r83 = fmaf(r46, r34, r47 * r83);
    r83 = fmaf(r52, r81, r83);
    r91 = r44 * r26;
    r88 = r0 * r50;
    r88 = r88 * r58;
    r92 = r20 * r44;
    r92 = r92 * r58;
    r92 = fmaf(r82, r92, r57 * r88);
    r88 = r0 * r40;
    r88 = r88 * r26;
    r92 = fmaf(r57, r88, r92);
    r87 = r20 * r44;
    r87 = r87 * r26;
    r87 = r87 * r26;
    r92 = fmaf(r25, r87, r92);
    r87 = r92 * r47;
    r87 = fmaf(r94, r87, r93 * r91);
    r87 = fmaf(r40, r34, r87);
    r91 = fmaf(r44, r81, r50 * r34);
    r88 = r33 * r32;
    r88 = r88 * r58;
    r88 = r88 * r92;
    r91 = fmaf(r47, r88, r91);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r102, r83,
        r87, r91);
    r88 = r4 * r3;
    r105 = r4 * r2;
    r105 = fmaf(r1, r105, r86 * r88);
    r88 = r4 * r3;
    r63 = r4 * r2;
    r63 = fmaf(r110, r63, r111 * r88);
    r88 = r4 * r2;
    r96 = r4 * r3;
    r96 = fmaf(r108, r96, r19 * r88);
    r88 = r4 * r2;
    r90 = r4 * r3;
    r90 = fmaf(r107, r90, r67 * r88);
    WriteSum4<float, float>((float *)inout_shared, r105, r63, r96, r90);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r90 = r4 * r2;
    r96 = r4 * r3;
    r96 = fmaf(r83, r96, r102 * r90);
    r90 = r4 * r2;
    r63 = r4 * r3;
    r63 = fmaf(r91, r63, r87 * r90);
    WriteSum2<float, float>((float *)inout_shared, r96, r63);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r63 = fmaf(r1, r1, r86 * r86);
    r96 = fmaf(r111, r111, r110 * r110);
    r90 = fmaf(r108, r108, r19 * r19);
    r105 = fmaf(r67, r67, r107 * r107);
    WriteSum4<float, float>((float *)inout_shared, r63, r96, r90, r105);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r105 = fmaf(r83, r83, r102 * r102);
    r90 = fmaf(r91, r91, r87 * r87);
    WriteSum2<float, float>((float *)inout_shared, r105, r90);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r90 = fmaf(r1, r110, r86 * r111);
    r105 = fmaf(r1, r19, r86 * r108);
    r96 = fmaf(r1, r67, r86 * r107);
    r63 = fmaf(r86, r83, r1 * r102);
    WriteSum4<float, float>((float *)inout_shared, r90, r105, r96, r63);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r86 = fmaf(r86, r91, r1 * r87);
    r1 = fmaf(r110, r19, r111 * r108);
    r63 = fmaf(r110, r67, r111 * r107);
    r96 = fmaf(r111, r83, r110 * r102);
    WriteSum4<float, float>((float *)inout_shared, r86, r1, r63, r96);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r110 = fmaf(r110, r87, r111 * r91);
    r111 = fmaf(r108, r107, r19 * r67);
    r96 = fmaf(r108, r83, r19 * r102);
    r108 = fmaf(r108, r91, r19 * r87);
    WriteSum4<float, float>((float *)inout_shared, r110, r111, r96, r108);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r108 = fmaf(r67, r102, r107 * r83);
    r67 = fmaf(r67, r87, r107 * r91);
    r91 = fmaf(r83, r91, r102 * r87);
    WriteSum3<float, float>((float *)inout_shared, r108, r67, r91);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r91 = r0 * r22;
    r101 = r101 + r70;
    r101 = r101 + r66;
    r66 = r0 * r30;
    r21 = r60 + r21;
    r21 = r21 + r98;
    r21 = r21 + r97;
    r66 = fmaf(r21, r66, r101 * r91);
    r91 = r0 * r18;
    r98 = r11 * r15;
    r98 = r98 * r54;
    r53 = r16 * r53;
    r67 = r98 + r53;
    r67 = r67 + r74;
    r78 = r78 + r75;
    r78 = r78 + r104;
    r91 = fmaf(r78, r28, r67 * r91);
    r66 = r66 + r91;
    r66 = fmaf(r36, r40, r9 * r66);
    r104 = r14 * r15;
    r104 = r104 * r20;
    r5 = r5 + r104;
    r74 = r22 * r84;
    r74 = r74 * r21;
    r108 = r78 * r85;
    r83 = r74 + r108;
    r87 = r18 * r20;
    r87 = fmaf(r78, r31, r101 * r87);
    r102 = r0 * r22;
    r102 = fmaf(r21, r28, r67 * r102);
    r87 = r87 + r102;
    r66 = fmaf(r37, r5, r66);
    r66 = fmaf(r7, r83, r66);
    r66 = fmaf(r8, r87, r66);
    r87 = r0 * r30;
    r87 = fmaf(r101, r28, r67 * r87);
    r83 = r0 * r22;
    r5 = r0 * r18;
    r5 = fmaf(r21, r5, r78 * r83);
    r87 = r87 + r5;
    r83 = r20 * r22;
    r21 = fmaf(r21, r31, r101 * r83);
    r21 = r21 + r91;
    r21 = fmaf(r7, r21, r8 * r87);
    r87 = r16 * r16;
    r91 = r4 * r48;
    r83 = r87 + r91;
    r107 = r17 * r17;
    r96 = r15 * r15;
    r96 = r96 * r4;
    r111 = r107 + r96;
    r110 = r83 + r111;
    r19 = r15 * r16;
    r19 = r19 * r20;
    r49 = r49 + r19;
    r63 = r27 * r84;
    r63 = r63 * r67;
    r74 = r74 + r63;
    r21 = fmaf(r36, r110, r21);
    r21 = fmaf(r37, r49, r21);
    r21 = fmaf(r9, r74, r21);
    r74 = r26 * r21;
    r74 = fmaf(r93, r74, r66 * r34);
    r49 = r20 * r58;
    r49 = r49 * r21;
    r110 = r0 * r26;
    r110 = r110 * r66;
    r110 = fmaf(r57, r110, r82 * r49);
    r49 = r0 * r58;
    r108 = r63 + r108;
    r63 = r27 * r20;
    r67 = fmaf(r67, r31, r101 * r63);
    r67 = r67 + r5;
    r67 = fmaf(r9, r67, r8 * r108);
    r96 = r87 + r96;
    r87 = r4 * r107;
    r108 = r48 + r87;
    r96 = r96 + r108;
    r5 = r0 * r18;
    r63 = r0 * r30;
    r63 = fmaf(r78, r63, r101 * r5);
    r63 = r63 + r102;
    r67 = fmaf(r37, r96, r67);
    r67 = fmaf(r36, r50, r67);
    r67 = fmaf(r7, r63, r67);
    r49 = r49 * r67;
    r110 = fmaf(r57, r49, r110);
    r63 = r20 * r26;
    r63 = r63 * r26;
    r63 = r63 * r21;
    r110 = fmaf(r25, r63, r110);
    r63 = r110 * r47;
    r74 = fmaf(r94, r63, r74);
    r63 = r33 * r32;
    r63 = r63 * r58;
    r63 = r63 * r110;
    r63 = fmaf(r47, r63, r21 * r81);
    r63 = fmaf(r67, r34, r63);
    r67 = r0 * r30;
    r99 = r60 + r99;
    r99 = r99 + r55;
    r99 = r99 + r97;
    r24 = r80 + r24;
    r24 = r24 + r79;
    r67 = fmaf(r24, r28, r99 * r67);
    r79 = r0 * r18;
    r97 = r10 * r14;
    r97 = r97 * r54;
    r54 = r73 + r97;
    r54 = r54 + r71;
    r54 = r54 + r53;
    r53 = r0 * r22;
    r64 = r64 + r62;
    r64 = r64 + r13;
    r64 = r64 + r70;
    r53 = fmaf(r64, r53, r54 * r79);
    r67 = r67 + r53;
    r79 = r20 * r22;
    r79 = fmaf(r54, r31, r24 * r79);
    r70 = r0 * r18;
    r70 = fmaf(r64, r28, r99 * r70);
    r79 = r79 + r70;
    r79 = fmaf(r7, r79, r8 * r67);
    r67 = r15 * r15;
    r13 = r16 * r16;
    r13 = r13 * r4;
    r71 = r67 + r13;
    r108 = r108 + r71;
    r55 = r22 * r84;
    r55 = r55 * r54;
    r60 = r27 * r84;
    r60 = r60 * r99;
    r49 = r55 + r60;
    r79 = fmaf(r37, r38, r79);
    r79 = fmaf(r35, r108, r79);
    r79 = fmaf(r9, r49, r79);
    r49 = r26 * r79;
    r108 = r0 * r22;
    r96 = r0 * r30;
    r96 = fmaf(r54, r96, r24 * r108);
    r96 = r96 + r70;
    r70 = r14 * r16;
    r70 = r70 * r20;
    r6 = r6 + r70;
    r6 = fmaf(r35, r6, r9 * r96);
    r13 = r48 + r13;
    r13 = r13 + r111;
    r111 = r64 * r85;
    r55 = r55 + r111;
    r48 = r18 * r20;
    r48 = fmaf(r64, r31, r24 * r48);
    r96 = r0 * r22;
    r54 = fmaf(r54, r28, r99 * r96);
    r48 = r48 + r54;
    r6 = fmaf(r37, r13, r6);
    r6 = fmaf(r7, r55, r6);
    r6 = fmaf(r8, r48, r6);
    r49 = fmaf(r6, r34, r93 * r49);
    r48 = r20 * r58;
    r48 = r48 * r79;
    r55 = r0 * r58;
    r13 = r27 * r20;
    r99 = fmaf(r99, r31, r24 * r13);
    r99 = r99 + r53;
    r37 = fmaf(r37, r42, r9 * r99);
    r19 = r51 + r19;
    r51 = r0 * r18;
    r99 = r0 * r30;
    r99 = fmaf(r64, r99, r24 * r51);
    r99 = r99 + r54;
    r111 = r60 + r111;
    r37 = fmaf(r35, r19, r37);
    r37 = fmaf(r7, r99, r37);
    r37 = fmaf(r8, r111, r37);
    r55 = r55 * r37;
    r55 = fmaf(r57, r55, r82 * r48);
    r48 = r0 * r26;
    r48 = r48 * r6;
    r55 = fmaf(r57, r48, r55);
    r6 = r20 * r26;
    r6 = r6 * r26;
    r6 = r6 * r79;
    r55 = fmaf(r25, r6, r55);
    r6 = r55 * r47;
    r49 = fmaf(r94, r6, r49);
    r6 = r33 * r32;
    r6 = r6 * r58;
    r6 = r6 * r55;
    r37 = fmaf(r37, r34, r47 * r6);
    r37 = fmaf(r79, r81, r37);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r74, r63, r49, r37);
    r6 = r33 * r32;
    r6 = r6 * r0;
    r6 = r6 * r26;
    r6 = r6 * r58;
    r6 = r6 * r25;
    r48 = r18 * r20;
    r100 = r59 + r100;
    r69 = r73 + r69;
    r69 = r69 + r98;
    r69 = r69 + r97;
    r48 = fmaf(r69, r31, r100 * r48);
    r97 = r0 * r22;
    r77 = r80 + r77;
    r77 = r77 + r75;
    r77 = r77 + r23;
    r62 = r65 + r62;
    r62 = r62 + r103;
    r97 = fmaf(r62, r28, r77 * r97);
    r48 = r48 + r97;
    r103 = r22 * r84;
    r103 = r103 * r62;
    r85 = r69 * r85;
    r65 = r103 + r85;
    r65 = fmaf(r7, r65, r8 * r48);
    r87 = r67 + r87;
    r87 = r87 + r83;
    r83 = r0 * r22;
    r67 = r0 * r30;
    r67 = fmaf(r62, r67, r100 * r83);
    r83 = r0 * r18;
    r83 = fmaf(r69, r28, r77 * r83);
    r67 = r67 + r83;
    r65 = fmaf(r35, r43, r65);
    r65 = fmaf(r36, r87, r65);
    r65 = fmaf(r9, r67, r65);
    r84 = r27 * r84;
    r84 = r84 * r77;
    r103 = r103 + r84;
    r67 = r0 * r30;
    r28 = fmaf(r100, r28, r77 * r67);
    r67 = r0 * r22;
    r87 = r0 * r18;
    r87 = fmaf(r62, r87, r69 * r67);
    r28 = r28 + r87;
    r28 = fmaf(r8, r28, r9 * r103);
    r70 = r39 + r70;
    r39 = r20 * r22;
    r62 = fmaf(r62, r31, r100 * r39);
    r62 = r62 + r83;
    r28 = fmaf(r36, r70, r28);
    r28 = fmaf(r35, r52, r28);
    r28 = fmaf(r7, r62, r28);
    r62 = r26 * r28;
    r62 = fmaf(r93, r62, r65 * r34);
    r70 = r20 * r58;
    r70 = r70 * r28;
    r83 = r20 * r26;
    r83 = r83 * r26;
    r83 = r83 * r28;
    r83 = fmaf(r25, r83, r82 * r70);
    r70 = r0 * r58;
    r85 = r84 + r85;
    r84 = r0 * r18;
    r39 = r0 * r30;
    r39 = fmaf(r69, r39, r100 * r84);
    r39 = r39 + r97;
    r39 = fmaf(r7, r39, r8 * r85);
    r7 = r27 * r20;
    r31 = fmaf(r77, r31, r100 * r7);
    r31 = r31 + r87;
    r104 = r41 + r104;
    r91 = r107 + r91;
    r91 = r91 + r71;
    r39 = fmaf(r9, r31, r39);
    r39 = fmaf(r36, r104, r39);
    r39 = fmaf(r35, r91, r39);
    r70 = r70 * r39;
    r83 = fmaf(r57, r70, r83);
    r91 = r0 * r26;
    r91 = r91 * r65;
    r83 = fmaf(r57, r91, r83);
    r91 = r83 * r47;
    r62 = fmaf(r94, r91, r62);
    r91 = r33 * r32;
    r91 = r91 * r58;
    r91 = r91 * r83;
    r91 = fmaf(r28, r81, r47 * r91);
    r91 = fmaf(r39, r34, r91);
    r39 = r0 * r26;
    r39 = r39 * r25;
    r39 = fmaf(r94, r39, r34);
    WriteIdx4<1024, float, float, float4>(out_sensor_from_rig_jac,
                                          4 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r62, r91, r39, r6);
    r70 = r0 * r82;
    r57 = r33 * r32;
    r57 = r57 * r58;
    r70 = fmaf(r57, r70, r34);
    r34 = r20 * r26;
    r34 = r34 * r26;
    r65 = r20 * r58;
    r65 = fmaf(r82, r65, r25 * r34);
    r34 = r65 * r47;
    r34 = fmaf(r94, r34, r26 * r93);
    r93 = r33 * r32;
    r93 = r93 * r58;
    r93 = r93 * r65;
    r93 = fmaf(r47, r93, r81);
    WriteIdx4<1024, float, float, float4>(out_sensor_from_rig_jac,
                                          8 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r6, r70, r34, r93);
    r81 = r4 * r2;
    r25 = r4 * r3;
    r25 = fmaf(r63, r25, r74 * r81);
    r81 = r4 * r2;
    r35 = r4 * r3;
    r35 = fmaf(r37, r35, r49 * r81);
    r81 = r4 * r3;
    r104 = r4 * r2;
    r104 = fmaf(r62, r104, r91 * r81);
    r81 = r4 * r2;
    r36 = r20 * r3;
    r31 = r94 * r82;
    r36 = fmaf(r31, r36, r39 * r81);
    WriteSum4<float, float>((float *)inout_shared, r25, r35, r104, r36);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r36 = r4 * r2;
    r104 = r4 * r3;
    r104 = fmaf(r93, r104, r34 * r36);
    r36 = r4 * r3;
    r35 = r20 * r2;
    r35 = fmaf(r31, r35, r70 * r36);
    WriteSum2<float, float>((float *)inout_shared, r35, r104);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r104 = fmaf(r63, r63, r74 * r74);
    r35 = fmaf(r49, r49, r37 * r37);
    r36 = fmaf(r62, r62, r91 * r91);
    r31 = r26 * r58;
    r25 = 4.00000000000000000e+00;
    r56 = r56 * r56;
    r56 = 1.0 / r56;
    r31 = r31 * r25;
    r31 = r31 * r56;
    r31 = r31 * r94;
    r31 = r31 * r57;
    r57 = fmaf(r39, r39, r31);
    WriteSum4<float, float>((float *)inout_shared, r104, r35, r36, r57);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r31 = fmaf(r70, r70, r31);
    r57 = fmaf(r34, r34, r93 * r93);
    WriteSum2<float, float>((float *)inout_shared, r31, r57);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r57 = fmaf(r74, r49, r63 * r37);
    r31 = fmaf(r63, r91, r74 * r62);
    r36 = fmaf(r63, r6, r74 * r39);
    r35 = fmaf(r74, r6, r63 * r70);
    WriteSum4<float, float>((float *)inout_shared, r57, r31, r36, r35);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r74 = fmaf(r74, r34, r63 * r93);
    r63 = fmaf(r49, r62, r37 * r91);
    r35 = fmaf(r37, r6, r49 * r39);
    r36 = fmaf(r49, r6, r37 * r70);
    WriteSum4<float, float>((float *)inout_shared, r74, r63, r35, r36);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r37 = fmaf(r37, r93, r49 * r34);
    r49 = fmaf(r62, r34, r91 * r93);
    r36 = fmaf(r91, r6, r62 * r39);
    r62 = fmaf(r62, r6, r91 * r70);
    WriteSum4<float, float>((float *)inout_shared, r37, r36, r62, r49);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r49 = fmaf(r39, r6, r70 * r6);
    r39 = fmaf(r93, r6, r39 * r34);
    r6 = fmaf(r34, r6, r70 * r93);
    WriteSum3<float, float>((float *)inout_shared, r49, r39, r6);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirst(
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
  SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirstKernel<<<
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