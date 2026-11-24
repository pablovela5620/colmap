#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel(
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
      r117, r118, r119;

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
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r7, r8, r9);
  };
  __syncthreads();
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
    r0 = fmaf(r7, r26, r0);
    r27 = 2.00000000000000000e+00;
    r28 = fmaf(r13, r14, r10 * r17);
    r29 = r11 * r16;
    r28 = fmaf(r4, r29, r28);
    r28 = fmaf(r12, r15, r28);
    r29 = r27 * r28;
    r29 = r29 * r22;
    r30 = r18 * r20;
    r31 = fmaf(r11, r15, r10 * r14);
    r31 = fmaf(r12, r16, r31);
    r31 = fmaf(r4, r31, r13 * r17);
    r30 = fmaf(r31, r30, r29);
    r32 = r27 * r18;
    r32 = r32 * r28;
    r33 = r27 * r22;
    r33 = fmaf(r31, r33, r32);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r34, r35, r36);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r37 = r14 * r16;
    r37 = r37 * r27;
    r38 = r15 * r17;
    r38 = r38 * r27;
    r39 = r37 + r38;
    r40 = r16 * r17;
    r40 = r40 * r20;
    r41 = r14 * r15;
    r41 = r41 * r27;
    r42 = r40 + r41;
    r43 = r15 * r15;
    r43 = r43 * r20;
    r44 = r21 + r43;
    r45 = r16 * r16;
    r45 = r45 * r20;
    r44 = r44 + r45;
    r0 = fmaf(r8, r30, r0);
    r0 = fmaf(r9, r33, r0);
    r0 = fmaf(r36, r39, r0);
    r0 = fmaf(r35, r42, r0);
    r0 = fmaf(r34, r44, r0);
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         0 * focal_and_extra_num_alloc,
                                         global_thread_idx, r46, r47);
    r48 = 9.99999999999999955e-07;
    r49 = r20 * r22;
    r49 = fmaf(r31, r49, r32);
    r6 = fmaf(r7, r49, r6);
    r32 = r15 * r17;
    r32 = r32 * r20;
    r37 = r37 + r32;
    r43 = r21 + r43;
    r50 = r14 * r14;
    r51 = r20 * r50;
    r43 = r43 + r51;
    r52 = r15 * r16;
    r52 = r52 * r27;
    r53 = r14 * r17;
    r53 = r53 * r27;
    r54 = r52 + r53;
    r55 = r27 * r18;
    r55 = r55 * r22;
    r56 = r27 * r28;
    r56 = fmaf(r31, r56, r55);
    r57 = r28 * r28;
    r57 = r57 * r20;
    r25 = r57 + r25;
    r6 = fmaf(r34, r37, r6);
    r6 = fmaf(r36, r43, r6);
    r6 = fmaf(r35, r54, r6);
    r6 = fmaf(r8, r56, r6);
    r6 = fmaf(r9, r25, r6);
    r58 = copysign(1.0, r6);
    r58 = fmaf(r48, r58, r6);
    r48 = 1.0 / r58;
    r6 = r46 * r48;
    r59 = r0 * r0;
    r60 = r58 * r58;
    r61 = 1.0 / r60;
    r62 = r27 * r18;
    r62 = fmaf(r31, r62, r29);
    r5 = fmaf(r7, r62, r5);
    r29 = r16 * r17;
    r29 = r29 * r27;
    r41 = r41 + r29;
    r45 = r21 + r45;
    r45 = r45 + r51;
    r51 = r14 * r17;
    r51 = r51 * r20;
    r52 = r52 + r51;
    r63 = r28 * r20;
    r63 = fmaf(r31, r63, r55);
    r19 = r21 + r19;
    r19 = r19 + r57;
    r5 = fmaf(r34, r41, r5);
    r5 = fmaf(r35, r45, r5);
    r5 = fmaf(r36, r52, r5);
    r5 = fmaf(r9, r63, r5);
    r5 = fmaf(r8, r19, r5);
    r57 = r5 * r5;
    r57 = fmaf(r61, r57, r61 * r59);
    r57 = fmaf(r47, r57, r21);
    r6 = r6 * r57;
    r2 = fmaf(r0, r6, r2);
    r3 = fmaf(r3, r4, r1);
    r3 = fmaf(r5, r6, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r1 = fmaf(r3, r3, r2 * r2);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r1 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r1 = r12 * r15;
    r21 = -5.00000000000000000e-01;
    r1 = r1 * r21;
    r59 = r11 * r16;
    r55 = 5.00000000000000000e-01;
    r59 = fmaf(r55, r59, r1);
    r64 = r10 * r17;
    r64 = r64 * r21;
    r65 = r13 * r14;
    r65 = r65 * r21;
    r66 = r64 + r65;
    r59 = r59 + r66;
    r67 = r22 * r59;
    r68 = r13 * r16;
    r68 = r68 * r55;
    r69 = r12 * r55;
    r70 = r17 * r69;
    r71 = r68 + r70;
    r72 = r11 * r14;
    r73 = r10 * r15;
    r73 = r73 * r21;
    r72 = fmaf(r55, r72, r73);
    r71 = r71 + r72;
    r74 = r31 * r71;
    r75 = fmaf(r27, r74, r27 * r67);
    r76 = r27 * r28;
    r77 = r21 * r24;
    r78 = fmaf(r14, r69, r77);
    r79 = r11 * r21;
    r80 = r17 * r79;
    r81 = r21 * r23;
    r82 = r80 + r81;
    r78 = r78 + r82;
    r83 = r27 * r18;
    r84 = r12 * r16;
    r84 = r84 * r21;
    r85 = r15 * r79;
    r86 = r84 + r85;
    r87 = r13 * r17;
    r87 = r87 * r55;
    r88 = r10 * r14;
    r88 = fmaf(r21, r88, r87);
    r86 = r86 + r88;
    r83 = r83 * r86;
    r76 = fmaf(r78, r76, r83);
    r75 = r75 + r76;
    r89 = r27 * r22;
    r89 = r89 * r86;
    r90 = r27 * r28;
    r90 = r90 * r71;
    r91 = r89 + r90;
    r92 = r18 * r20;
    r91 = fmaf(r59, r92, r91);
    r93 = r20 * r31;
    r91 = fmaf(r78, r93, r91);
    r91 = fmaf(r8, r91, r9 * r75);
    r75 = r22 * r71;
    r93 = -4.00000000000000000e+00;
    r75 = r75 * r93;
    r92 = r18 * r93;
    r94 = r78 * r92;
    r95 = r75 + r94;
    r91 = fmaf(r7, r95, r91);
    r95 = r27 * r22;
    r95 = r95 * r78;
    r96 = r27 * r18;
    r96 = fmaf(r71, r96, r95);
    r71 = r27 * r28;
    r71 = r71 * r59;
    r97 = r27 * r31;
    r97 = r97 * r86;
    r98 = r71 + r97;
    r99 = r96 + r98;
    r74 = fmaf(r20, r74, r20 * r67);
    r74 = r74 + r76;
    r74 = fmaf(r7, r74, r8 * r99);
    r99 = r28 * r86;
    r99 = r99 * r93;
    r75 = r75 + r99;
    r74 = fmaf(r9, r75, r74);
    r75 = r4 * r61;
    r57 = r46 * r57;
    r75 = r75 * r57;
    r57 = r74 * r75;
    r100 = fmaf(r0, r57, r91 * r6);
    r101 = r28 * r20;
    r102 = r20 * r31;
    r102 = r102 * r86;
    r101 = fmaf(r59, r101, r102);
    r101 = r101 + r96;
    r94 = r99 + r94;
    r94 = fmaf(r8, r94, r9 * r101);
    r101 = r27 * r31;
    r101 = fmaf(r78, r101, r90);
    r90 = r27 * r18;
    r90 = fmaf(r59, r90, r89);
    r101 = r101 + r90;
    r94 = fmaf(r7, r101, r94);
    r101 = r27 * r5;
    r89 = r61 * r101;
    r99 = r27 * r0;
    r99 = r99 * r91;
    r99 = fmaf(r61, r99, r94 * r89);
    r91 = r5 * r5;
    r60 = r58 * r60;
    r58 = 1.0 / r60;
    r96 = r20 * r58;
    r91 = r91 * r74;
    r99 = fmaf(r96, r91, r99);
    r103 = r0 * r0;
    r103 = r20 * r103;
    r103 = r103 * r58;
    r99 = fmaf(r74, r103, r99);
    r74 = r99 * r48;
    r91 = r46 * r47;
    r91 = r91 * r0;
    r100 = fmaf(r91, r74, r100);
    r57 = fmaf(r5, r57, r94 * r6);
    r94 = r46 * r47;
    r94 = r94 * r5;
    r94 = r94 * r99;
    r57 = fmaf(r48, r94, r57);
    r94 = r20 * r22;
    r94 = fmaf(r78, r94, r102);
    r74 = r27 * r18;
    r104 = r10 * r15;
    r105 = r14 * r79;
    r104 = fmaf(r55, r104, r105);
    r106 = r12 * r17;
    r106 = r106 * r21;
    r107 = r13 * r16;
    r107 = r107 * r21;
    r108 = r106 + r107;
    r104 = r104 + r108;
    r74 = r74 * r104;
    r109 = r27 * r28;
    r13 = r13 * r14;
    r13 = r13 * r55;
    r110 = r15 * r69;
    r111 = r13 + r110;
    r112 = r10 * r17;
    r79 = r16 * r79;
    r112 = fmaf(r55, r112, r79);
    r111 = r111 + r112;
    r109 = fmaf(r111, r109, r74);
    r94 = r94 + r109;
    r113 = r27 * r22;
    r113 = r113 * r111;
    r114 = r27 * r31;
    r114 = fmaf(r104, r114, r113);
    r114 = r114 + r76;
    r114 = fmaf(r8, r114, r7 * r94);
    r94 = r22 * r86;
    r94 = r94 * r93;
    r76 = r28 * r104;
    r115 = r93 * r76;
    r116 = r94 + r115;
    r114 = fmaf(r9, r116, r114);
    r116 = r0 * r114;
    r117 = r27 * r0;
    r97 = r95 + r97;
    r97 = r97 + r109;
    r109 = r111 * r92;
    r94 = r94 + r109;
    r94 = fmaf(r7, r94, r9 * r97);
    r97 = r18 * r20;
    r95 = r20 * r31;
    r95 = fmaf(r111, r95, r78 * r97);
    r97 = r27 * r28;
    r97 = r97 * r86;
    r118 = r27 * r22;
    r118 = fmaf(r104, r118, r97);
    r95 = r95 + r118;
    r94 = fmaf(r8, r95, r94);
    r117 = r117 * r94;
    r117 = fmaf(r114, r103, r61 * r117);
    r95 = r5 * r5;
    r95 = r95 * r114;
    r117 = fmaf(r96, r95, r117);
    r113 = r83 + r113;
    r83 = r28 * r20;
    r113 = fmaf(r78, r83, r113);
    r119 = r20 * r31;
    r113 = fmaf(r104, r119, r113);
    r119 = r27 * r18;
    r83 = r27 * r31;
    r83 = fmaf(r111, r83, r78 * r119);
    r83 = r83 + r118;
    r83 = fmaf(r7, r83, r9 * r113);
    r109 = r115 + r109;
    r83 = fmaf(r8, r109, r83);
    r117 = fmaf(r83, r89, r117);
    r95 = r117 * r48;
    r95 = fmaf(r91, r95, r75 * r116);
    r95 = fmaf(r94, r6, r95);
    r94 = r5 * r114;
    r83 = fmaf(r83, r6, r75 * r94);
    r94 = r46 * r47;
    r94 = r94 * r5;
    r94 = r94 * r117;
    r83 = fmaf(r48, r94, r83);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r100, r57,
        r95, r83);
    r94 = r28 * r93;
    r23 = r55 * r23;
    r24 = r55 * r24;
    r116 = r23 + r24;
    r109 = r11 * r17;
    r115 = r12 * r14;
    r115 = r115 * r21;
    r109 = fmaf(r55, r109, r115);
    r116 = r116 + r109;
    r94 = r94 * r116;
    r67 = r93 * r67;
    r21 = r94 + r67;
    r113 = r27 * r18;
    r113 = r113 * r116;
    r97 = r97 + r113;
    r119 = r20 * r22;
    r97 = fmaf(r104, r119, r97);
    r111 = r20 * r31;
    r97 = fmaf(r59, r111, r97);
    r97 = fmaf(r7, r97, r9 * r21);
    r21 = r27 * r31;
    r21 = fmaf(r27, r76, r116 * r21);
    r21 = r21 + r90;
    r97 = fmaf(r8, r21, r97);
    r21 = r27 * r0;
    r102 = r71 + r102;
    r71 = r27 * r22;
    r71 = r71 * r116;
    r111 = r18 * r20;
    r102 = fmaf(r104, r111, r102);
    r102 = r102 + r71;
    r86 = r86 * r92;
    r67 = r67 + r86;
    r67 = fmaf(r7, r67, r8 * r102);
    r102 = r27 * r31;
    r102 = fmaf(r59, r102, r113);
    r102 = r102 + r118;
    r67 = fmaf(r9, r102, r67);
    r21 = r21 * r67;
    r21 = fmaf(r61, r21, r97 * r103);
    r102 = r5 * r5;
    r102 = r102 * r97;
    r21 = fmaf(r96, r102, r21);
    r71 = r74 + r71;
    r71 = r71 + r98;
    r98 = r20 * r31;
    r76 = fmaf(r20, r76, r116 * r98);
    r76 = r76 + r90;
    r76 = fmaf(r9, r76, r7 * r71);
    r86 = r94 + r86;
    r76 = fmaf(r8, r86, r76);
    r21 = fmaf(r76, r89, r21);
    r102 = r21 * r48;
    r86 = r0 * r97;
    r86 = fmaf(r75, r86, r91 * r102);
    r86 = fmaf(r67, r6, r86);
    r67 = r5 * r97;
    r67 = fmaf(r75, r67, r76 * r6);
    r76 = r46 * r47;
    r76 = r76 * r5;
    r76 = r76 * r21;
    r67 = fmaf(r48, r76, r67);
    r76 = r37 * r0;
    r76 = fmaf(r75, r76, r44 * r6);
    r102 = r37 * r5;
    r102 = r102 * r5;
    r102 = fmaf(r41, r89, r96 * r102);
    r94 = r27 * r44;
    r94 = r94 * r0;
    r102 = fmaf(r61, r94, r102);
    r102 = fmaf(r37, r103, r102);
    r94 = r102 * r48;
    r76 = fmaf(r91, r94, r76);
    r94 = r46 * r47;
    r94 = r94 * r5;
    r94 = r94 * r102;
    r71 = r37 * r5;
    r71 = fmaf(r75, r71, r48 * r94);
    r71 = fmaf(r41, r6, r71);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r86, r67,
        r76, r71);
    r94 = r54 * r5;
    r94 = r94 * r5;
    r94 = fmaf(r45, r89, r96 * r94);
    r90 = r27 * r42;
    r90 = r90 * r0;
    r94 = fmaf(r61, r90, r94);
    r94 = fmaf(r54, r103, r94);
    r90 = r94 * r48;
    r98 = r54 * r0;
    r98 = fmaf(r75, r98, r91 * r90);
    r98 = fmaf(r42, r6, r98);
    r90 = r46 * r47;
    r90 = r90 * r5;
    r90 = r90 * r94;
    r45 = fmaf(r45, r6, r48 * r90);
    r90 = r54 * r5;
    r45 = fmaf(r75, r90, r45);
    r90 = r43 * r0;
    r116 = r43 * r5;
    r116 = r116 * r5;
    r116 = fmaf(r96, r116, r52 * r89);
    r74 = r27 * r39;
    r74 = r74 * r0;
    r116 = fmaf(r61, r74, r116);
    r116 = fmaf(r43, r103, r116);
    r74 = r116 * r48;
    r74 = fmaf(r91, r74, r75 * r90);
    r74 = fmaf(r39, r6, r74);
    r90 = r43 * r5;
    r90 = fmaf(r75, r90, r52 * r6);
    r118 = r46 * r47;
    r118 = r118 * r5;
    r118 = r118 * r116;
    r90 = fmaf(r48, r118, r90);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r98, r45,
        r74, r90);
    r118 = r4 * r3;
    r113 = r4 * r2;
    r113 = fmaf(r100, r113, r57 * r118);
    r118 = r4 * r3;
    r59 = r4 * r2;
    r59 = fmaf(r95, r59, r83 * r118);
    r118 = r4 * r2;
    r111 = r4 * r3;
    r111 = fmaf(r67, r111, r86 * r118);
    r118 = r4 * r2;
    r104 = r4 * r3;
    r104 = fmaf(r71, r104, r76 * r118);
    WriteSum4<float, float>((float *)inout_shared, r113, r59, r111, r104);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r104 = r4 * r2;
    r111 = r4 * r3;
    r111 = fmaf(r45, r111, r98 * r104);
    r104 = r4 * r2;
    r59 = r4 * r3;
    r59 = fmaf(r90, r59, r74 * r104);
    WriteSum2<float, float>((float *)inout_shared, r111, r59);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r59 = fmaf(r100, r100, r57 * r57);
    r111 = fmaf(r83, r83, r95 * r95);
    r104 = fmaf(r67, r67, r86 * r86);
    r113 = fmaf(r76, r76, r71 * r71);
    WriteSum4<float, float>((float *)inout_shared, r59, r111, r104, r113);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r113 = fmaf(r45, r45, r98 * r98);
    r104 = fmaf(r90, r90, r74 * r74);
    WriteSum2<float, float>((float *)inout_shared, r113, r104);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r104 = fmaf(r100, r95, r57 * r83);
    r113 = fmaf(r100, r86, r57 * r67);
    r111 = fmaf(r100, r76, r57 * r71);
    r59 = fmaf(r57, r45, r100 * r98);
    WriteSum4<float, float>((float *)inout_shared, r104, r113, r111, r59);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r57 = fmaf(r57, r90, r100 * r74);
    r100 = fmaf(r95, r86, r83 * r67);
    r59 = fmaf(r95, r76, r83 * r71);
    r111 = fmaf(r83, r45, r95 * r98);
    WriteSum4<float, float>((float *)inout_shared, r57, r100, r59, r111);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r95 = fmaf(r95, r74, r83 * r90);
    r83 = fmaf(r67, r71, r86 * r76);
    r111 = fmaf(r67, r45, r86 * r98);
    r67 = fmaf(r67, r90, r86 * r74);
    WriteSum4<float, float>((float *)inout_shared, r95, r83, r111, r67);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r67 = fmaf(r76, r98, r71 * r45);
    r76 = fmaf(r76, r74, r71 * r90);
    r90 = fmaf(r45, r90, r98 * r74);
    WriteSum3<float, float>((float *)inout_shared, r67, r76, r90);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r90 = r27 * r22;
    r110 = r110 + r79;
    r110 = r110 + r66;
    r66 = r27 * r31;
    r68 = r73 + r68;
    r68 = r68 + r106;
    r68 = r68 + r105;
    r66 = fmaf(r68, r66, r110 * r90);
    r90 = r27 * r18;
    r106 = r11 * r15;
    r106 = r106 * r55;
    r69 = r16 * r69;
    r76 = r106 + r69;
    r76 = r76 + r88;
    r88 = r27 * r28;
    r81 = r81 + r77;
    r81 = r81 + r109;
    r88 = fmaf(r81, r88, r76 * r90);
    r66 = r66 + r88;
    r66 = fmaf(r35, r39, r9 * r66);
    r90 = r14 * r15;
    r90 = r90 * r20;
    r29 = r29 + r90;
    r109 = r22 * r93;
    r109 = r109 * r68;
    r67 = r81 * r92;
    r45 = r109 + r67;
    r74 = r18 * r20;
    r98 = r20 * r31;
    r98 = fmaf(r81, r98, r110 * r74);
    r74 = r27 * r22;
    r71 = r27 * r28;
    r71 = fmaf(r68, r71, r76 * r74);
    r98 = r98 + r71;
    r66 = fmaf(r36, r29, r66);
    r66 = fmaf(r7, r45, r66);
    r66 = fmaf(r8, r98, r66);
    r98 = r27 * r28;
    r45 = r27 * r31;
    r45 = fmaf(r76, r45, r110 * r98);
    r98 = r27 * r22;
    r29 = r27 * r18;
    r29 = fmaf(r68, r29, r81 * r98);
    r45 = r45 + r29;
    r98 = r20 * r22;
    r74 = r20 * r31;
    r74 = fmaf(r68, r74, r110 * r98);
    r74 = r74 + r88;
    r74 = fmaf(r7, r74, r8 * r45);
    r45 = r16 * r16;
    r88 = r4 * r50;
    r98 = r45 + r88;
    r68 = r17 * r17;
    r111 = r15 * r15;
    r111 = r111 * r4;
    r83 = r68 + r111;
    r95 = r98 + r83;
    r86 = r15 * r16;
    r86 = r86 * r20;
    r51 = r51 + r86;
    r59 = r28 * r93;
    r59 = r59 * r76;
    r109 = r109 + r59;
    r74 = fmaf(r35, r95, r74);
    r74 = fmaf(r36, r51, r74);
    r74 = fmaf(r9, r109, r74);
    r109 = r0 * r74;
    r109 = fmaf(r75, r109, r66 * r6);
    r51 = r5 * r5;
    r51 = r51 * r74;
    r95 = r27 * r0;
    r95 = r95 * r66;
    r95 = fmaf(r61, r95, r96 * r51);
    r67 = r59 + r67;
    r59 = r28 * r20;
    r51 = r20 * r31;
    r51 = fmaf(r76, r51, r110 * r59);
    r51 = r51 + r29;
    r51 = fmaf(r9, r51, r8 * r67);
    r111 = r45 + r111;
    r45 = r4 * r68;
    r67 = r50 + r45;
    r111 = r111 + r67;
    r29 = r27 * r18;
    r59 = r27 * r31;
    r59 = fmaf(r81, r59, r110 * r29);
    r59 = r59 + r71;
    r51 = fmaf(r36, r111, r51);
    r51 = fmaf(r35, r52, r51);
    r51 = fmaf(r7, r59, r51);
    r95 = fmaf(r51, r89, r95);
    r95 = fmaf(r74, r103, r95);
    r59 = r95 * r48;
    r109 = fmaf(r91, r59, r109);
    r59 = r5 * r74;
    r52 = r46 * r47;
    r52 = r52 * r5;
    r52 = r52 * r95;
    r52 = fmaf(r48, r52, r75 * r59);
    r52 = fmaf(r51, r6, r52);
    r51 = r27 * r28;
    r24 = r115 + r24;
    r24 = r24 + r82;
    r82 = r27 * r31;
    r107 = r73 + r107;
    r107 = r107 + r70;
    r107 = r107 + r105;
    r82 = fmaf(r107, r82, r24 * r51);
    r51 = r27 * r18;
    r105 = r10 * r14;
    r105 = r105 * r55;
    r55 = r87 + r105;
    r55 = r55 + r85;
    r55 = r55 + r69;
    r69 = r27 * r22;
    r64 = r64 + r1;
    r64 = r64 + r13;
    r64 = r64 + r79;
    r69 = fmaf(r64, r69, r55 * r51);
    r82 = r82 + r69;
    r51 = r20 * r22;
    r79 = r20 * r31;
    r79 = fmaf(r55, r79, r24 * r51);
    r51 = r27 * r18;
    r13 = r27 * r28;
    r13 = fmaf(r64, r13, r107 * r51);
    r79 = r79 + r13;
    r79 = fmaf(r7, r79, r8 * r82);
    r82 = r15 * r15;
    r51 = r16 * r16;
    r51 = r51 * r4;
    r85 = r82 + r51;
    r67 = r67 + r85;
    r70 = r22 * r93;
    r70 = r70 * r55;
    r73 = r28 * r93;
    r73 = r73 * r107;
    r59 = r70 + r73;
    r79 = fmaf(r36, r37, r79);
    r79 = fmaf(r34, r67, r79);
    r79 = fmaf(r9, r59, r79);
    r59 = r0 * r79;
    r67 = r27 * r22;
    r111 = r27 * r31;
    r111 = fmaf(r55, r111, r24 * r67);
    r111 = r111 + r13;
    r13 = r14 * r16;
    r13 = r13 * r20;
    r32 = r32 + r13;
    r32 = fmaf(r34, r32, r9 * r111);
    r51 = r50 + r51;
    r51 = r51 + r83;
    r83 = r64 * r92;
    r70 = r70 + r83;
    r50 = r18 * r20;
    r111 = r20 * r31;
    r111 = fmaf(r64, r111, r24 * r50);
    r50 = r27 * r28;
    r67 = r27 * r22;
    r67 = fmaf(r107, r67, r55 * r50);
    r111 = r111 + r67;
    r32 = fmaf(r36, r51, r32);
    r32 = fmaf(r7, r70, r32);
    r32 = fmaf(r8, r111, r32);
    r59 = fmaf(r32, r6, r75 * r59);
    r111 = r5 * r5;
    r111 = r111 * r79;
    r70 = r28 * r20;
    r51 = r20 * r31;
    r51 = fmaf(r107, r51, r24 * r70);
    r51 = r51 + r69;
    r41 = fmaf(r36, r41, r9 * r51);
    r86 = r53 + r86;
    r53 = r27 * r18;
    r36 = r27 * r31;
    r36 = fmaf(r64, r36, r24 * r53);
    r36 = r36 + r67;
    r83 = r73 + r83;
    r41 = fmaf(r34, r86, r41);
    r41 = fmaf(r7, r36, r41);
    r41 = fmaf(r8, r83, r41);
    r111 = fmaf(r41, r89, r96 * r111);
    r83 = r27 * r0;
    r83 = r83 * r32;
    r111 = fmaf(r61, r83, r111);
    r111 = fmaf(r79, r103, r111);
    r83 = r111 * r48;
    r59 = fmaf(r91, r83, r59);
    r83 = r46 * r47;
    r83 = r83 * r5;
    r83 = r83 * r111;
    r41 = fmaf(r41, r6, r48 * r83);
    r83 = r5 * r79;
    r41 = fmaf(r75, r83, r41);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r109, r52, r59, r41);
    r83 = r46 * r47;
    r83 = r83 * r27;
    r83 = r83 * r0;
    r83 = r83 * r5;
    r83 = r83 * r58;
    r32 = r18 * r20;
    r108 = r72 + r108;
    r72 = r20 * r31;
    r84 = r87 + r84;
    r84 = r84 + r106;
    r84 = r84 + r105;
    r72 = fmaf(r84, r72, r108 * r32);
    r32 = r27 * r22;
    r80 = r115 + r80;
    r80 = r80 + r77;
    r80 = r80 + r23;
    r23 = r27 * r28;
    r1 = r65 + r1;
    r1 = r1 + r112;
    r23 = fmaf(r1, r23, r80 * r32);
    r72 = r72 + r23;
    r32 = r22 * r93;
    r32 = r32 * r1;
    r92 = r84 * r92;
    r112 = r32 + r92;
    r112 = fmaf(r7, r112, r8 * r72);
    r45 = r82 + r45;
    r45 = r45 + r98;
    r98 = r27 * r22;
    r82 = r27 * r31;
    r82 = fmaf(r1, r82, r108 * r98);
    r98 = r27 * r28;
    r72 = r27 * r18;
    r72 = fmaf(r80, r72, r84 * r98);
    r82 = r82 + r72;
    r112 = fmaf(r34, r42, r112);
    r112 = fmaf(r35, r45, r112);
    r112 = fmaf(r9, r82, r112);
    r93 = r28 * r93;
    r93 = r93 * r80;
    r32 = r32 + r93;
    r82 = r27 * r28;
    r45 = r27 * r31;
    r45 = fmaf(r80, r45, r108 * r82);
    r82 = r27 * r22;
    r98 = r27 * r18;
    r98 = fmaf(r1, r98, r84 * r82);
    r45 = r45 + r98;
    r45 = fmaf(r8, r45, r9 * r32);
    r13 = r38 + r13;
    r38 = r20 * r22;
    r32 = r20 * r31;
    r32 = fmaf(r1, r32, r108 * r38);
    r32 = r32 + r72;
    r45 = fmaf(r35, r13, r45);
    r45 = fmaf(r34, r54, r45);
    r45 = fmaf(r7, r32, r45);
    r32 = r0 * r45;
    r32 = fmaf(r75, r32, r112 * r6);
    r13 = r5 * r5;
    r13 = r13 * r45;
    r13 = fmaf(r45, r103, r96 * r13);
    r92 = r93 + r92;
    r93 = r27 * r18;
    r72 = r27 * r31;
    r72 = fmaf(r84, r72, r108 * r93);
    r72 = r72 + r23;
    r72 = fmaf(r7, r72, r8 * r92);
    r7 = r28 * r20;
    r92 = r20 * r31;
    r92 = fmaf(r80, r92, r108 * r7);
    r92 = r92 + r98;
    r90 = r40 + r90;
    r88 = r68 + r88;
    r88 = r88 + r85;
    r72 = fmaf(r9, r92, r72);
    r72 = fmaf(r35, r90, r72);
    r72 = fmaf(r34, r88, r72);
    r88 = r27 * r0;
    r88 = r88 * r112;
    r13 = fmaf(r61, r88, r13);
    r13 = fmaf(r72, r89, r13);
    r88 = r13 * r48;
    r32 = fmaf(r91, r88, r32);
    r88 = r46 * r47;
    r88 = r88 * r5;
    r88 = r88 * r13;
    r112 = r5 * r45;
    r112 = fmaf(r75, r112, r48 * r88);
    r112 = fmaf(r72, r6, r112);
    r72 = r27 * r0;
    r72 = r72 * r58;
    r72 = fmaf(r91, r72, r6);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r32, r112, r72, r83);
    r88 = r58 * r101;
    r34 = r46 * r47;
    r34 = r34 * r5;
    r88 = fmaf(r34, r88, r6);
    r90 = r5 * r5;
    r90 = fmaf(r96, r90, r103);
    r35 = r90 * r48;
    r35 = fmaf(r91, r35, r0 * r75);
    r92 = r46 * r47;
    r92 = r92 * r5;
    r92 = r92 * r90;
    r92 = fmaf(r48, r92, r5 * r75);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r83, r88, r35, r92);
    r9 = r4 * r2;
    r85 = r4 * r3;
    r85 = fmaf(r52, r85, r109 * r9);
    r9 = r4 * r2;
    r68 = r4 * r3;
    r68 = fmaf(r41, r68, r59 * r9);
    r9 = r4 * r3;
    r40 = r4 * r2;
    r40 = fmaf(r32, r40, r112 * r9);
    r9 = r4 * r2;
    r98 = r5 * r3;
    r98 = r98 * r91;
    r98 = fmaf(r96, r98, r72 * r9);
    WriteSum4<float, float>((float *)inout_shared, r85, r68, r40, r98);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r98 = r4 * r2;
    r40 = r4 * r3;
    r40 = fmaf(r92, r40, r35 * r98);
    r98 = r4 * r3;
    r68 = r5 * r2;
    r68 = r68 * r91;
    r68 = fmaf(r96, r68, r88 * r98);
    WriteSum2<float, float>((float *)inout_shared, r68, r40);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r40 = fmaf(r52, r52, r109 * r109);
    r68 = fmaf(r59, r59, r41 * r41);
    r98 = fmaf(r32, r32, r112 * r112);
    r85 = r0 * r5;
    r9 = 4.00000000000000000e+00;
    r60 = r60 * r60;
    r60 = 1.0 / r60;
    r85 = r85 * r9;
    r85 = r85 * r60;
    r85 = r85 * r91;
    r85 = r85 * r34;
    r34 = fmaf(r72, r72, r85);
    WriteSum4<float, float>((float *)inout_shared, r40, r68, r98, r34);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r85 = fmaf(r88, r88, r85);
    r34 = fmaf(r35, r35, r92 * r92);
    WriteSum2<float, float>((float *)inout_shared, r85, r34);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r34 = fmaf(r109, r59, r52 * r41);
    r85 = fmaf(r52, r112, r109 * r32);
    r98 = fmaf(r52, r83, r109 * r72);
    r68 = fmaf(r109, r83, r52 * r88);
    WriteSum4<float, float>((float *)inout_shared, r34, r85, r98, r68);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r109 = fmaf(r109, r35, r52 * r92);
    r52 = fmaf(r59, r32, r41 * r112);
    r68 = fmaf(r41, r83, r59 * r72);
    r98 = fmaf(r59, r83, r41 * r88);
    WriteSum4<float, float>((float *)inout_shared, r109, r52, r68, r98);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r41 = fmaf(r41, r92, r59 * r35);
    r59 = fmaf(r32, r35, r112 * r92);
    r98 = fmaf(r112, r83, r32 * r72);
    r32 = fmaf(r32, r83, r112 * r88);
    WriteSum4<float, float>((float *)inout_shared, r41, r98, r32, r59);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r59 = fmaf(r72, r83, r88 * r83);
    r72 = fmaf(r92, r83, r72 * r35);
    r83 = fmaf(r35, r83, r88 * r92);
    WriteSum3<float, float>((float *)inout_shared, r59, r72, r83);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r83 = r27 * r26;
    r83 = r83 * r0;
    r83 = fmaf(r61, r83, r62 * r89);
    r72 = r49 * r5;
    r72 = r72 * r5;
    r83 = fmaf(r96, r72, r83);
    r83 = fmaf(r49, r103, r83);
    r72 = r83 * r48;
    r72 = fmaf(r26, r6, r91 * r72);
    r59 = r49 * r0;
    r72 = fmaf(r75, r59, r72);
    r59 = r46 * r47;
    r59 = r59 * r5;
    r59 = r59 * r83;
    r59 = fmaf(r48, r59, r62 * r6);
    r62 = r49 * r5;
    r59 = fmaf(r75, r62, r59);
    r62 = r56 * r0;
    r62 = fmaf(r75, r62, r30 * r6);
    r35 = r56 * r5;
    r35 = r35 * r5;
    r92 = r27 * r30;
    r92 = r92 * r0;
    r92 = fmaf(r61, r92, r96 * r35);
    r92 = fmaf(r19, r89, r92);
    r92 = fmaf(r56, r103, r92);
    r35 = r92 * r48;
    r62 = fmaf(r91, r35, r62);
    r35 = r56 * r5;
    r88 = r46 * r47;
    r88 = r88 * r5;
    r88 = r88 * r92;
    r88 = fmaf(r48, r88, r75 * r35);
    r88 = fmaf(r19, r6, r88);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r72, r59,
        r62, r88);
    r19 = r25 * r0;
    r19 = fmaf(r33, r6, r75 * r19);
    r35 = r25 * r5;
    r35 = r35 * r5;
    r35 = fmaf(r96, r35, r63 * r89);
    r89 = r27 * r33;
    r89 = r89 * r0;
    r35 = fmaf(r61, r89, r35);
    r35 = fmaf(r25, r103, r35);
    r89 = r35 * r48;
    r19 = fmaf(r91, r89, r19);
    r89 = r46 * r47;
    r89 = r89 * r5;
    r89 = r89 * r35;
    r91 = r25 * r5;
    r91 = fmaf(r75, r91, r48 * r89);
    r91 = fmaf(r63, r6, r91);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r19, r91);
    r6 = r4 * r3;
    r63 = r4 * r2;
    r63 = fmaf(r72, r63, r59 * r6);
    r6 = r4 * r3;
    r89 = r4 * r2;
    r89 = fmaf(r62, r89, r88 * r6);
    r6 = r4 * r2;
    r75 = r4 * r3;
    r75 = fmaf(r91, r75, r19 * r6);
    WriteSum3<float, float>((float *)inout_shared, r63, r89, r75);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r75 = fmaf(r72, r72, r59 * r59);
    r89 = fmaf(r88, r88, r62 * r62);
    r63 = fmaf(r19, r19, r91 * r91);
    WriteSum3<float, float>((float *)inout_shared, r75, r89, r63);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r63 = fmaf(r59, r88, r72 * r62);
    r72 = fmaf(r72, r19, r59 * r91);
    r19 = fmaf(r62, r19, r88 * r91);
    WriteSum3<float, float>((float *)inout_shared, r63, r72, r19);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointResJacFirst(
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
  SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel<<<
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