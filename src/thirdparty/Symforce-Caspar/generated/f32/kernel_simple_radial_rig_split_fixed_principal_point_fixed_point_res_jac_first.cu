#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_rig_split_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialRigSplitFixedPrincipalPointFixedPointResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc,
        SharedIndex *focal_and_extra_indices, float *pixel,
        unsigned int pixel_num_alloc, float *principal_point,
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
        float *out_focal_and_extra_jac,
        unsigned int out_focal_and_extra_jac_num_alloc,
        float *const out_focal_and_extra_njtr,
        unsigned int out_focal_and_extra_njtr_num_alloc,
        float *const out_focal_and_extra_precond_diag,
        unsigned int out_focal_and_extra_precond_diag_num_alloc,
        float *const out_focal_and_extra_precond_tril,
        unsigned int out_focal_and_extra_precond_tril_num_alloc,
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
  __shared__ SharedIndex focal_and_extra_indices_loc[1024];
  focal_and_extra_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? focal_and_extra_indices[global_thread_idx]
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
    r28 = r28 * r22;
    r29 = r18 * r20;
    r30 = fmaf(r11, r15, r10 * r14);
    r30 = fmaf(r12, r16, r30);
    r30 = fmaf(r4, r30, r13 * r17);
    r29 = fmaf(r30, r29, r28);
    r31 = r0 * r18;
    r31 = r31 * r27;
    r32 = r0 * r30;
    r33 = fmaf(r22, r32, r31);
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
    r37 = r37 * r0;
    r38 = r15 * r17;
    r38 = r38 * r0;
    r39 = r37 + r38;
    r40 = r16 * r17;
    r40 = r40 * r20;
    r41 = r14 * r15;
    r41 = r41 * r0;
    r42 = r40 + r41;
    r43 = r15 * r15;
    r43 = r43 * r20;
    r44 = r21 + r43;
    r45 = r16 * r16;
    r45 = r45 * r20;
    r44 = r44 + r45;
    r26 = fmaf(r8, r29, r26);
    r26 = fmaf(r9, r33, r26);
    r26 = fmaf(r36, r39, r26);
    r26 = fmaf(r35, r42, r26);
    r26 = fmaf(r34, r44, r26);
  };
  LoadShared<2, float, float>(focal_and_extra, 0 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r33,
                       r29);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r46 = r26 * r26;
    r47 = 9.99999999999999955e-07;
    r48 = r20 * r22;
    r48 = fmaf(r30, r48, r31);
    r48 = fmaf(r7, r48, r6);
    r6 = r15 * r17;
    r6 = r6 * r20;
    r37 = r37 + r6;
    r43 = r21 + r43;
    r31 = r14 * r14;
    r49 = r20 * r31;
    r43 = r43 + r49;
    r50 = r15 * r16;
    r50 = r50 * r0;
    r51 = r14 * r17;
    r51 = r51 * r0;
    r52 = r50 + r51;
    r53 = r0 * r18;
    r53 = r53 * r22;
    r54 = fmaf(r27, r32, r53);
    r55 = r27 * r27;
    r55 = r55 * r20;
    r25 = r55 + r25;
    r48 = fmaf(r34, r37, r48);
    r48 = fmaf(r36, r43, r48);
    r48 = fmaf(r35, r52, r48);
    r48 = fmaf(r8, r54, r48);
    r48 = fmaf(r9, r25, r48);
    r25 = copysign(1.0, r48);
    r25 = fmaf(r47, r25, r48);
    r47 = r25 * r25;
    r48 = 1.0 / r47;
    r28 = fmaf(r18, r32, r28);
    r28 = fmaf(r7, r28, r5);
    r5 = r16 * r17;
    r5 = r5 * r0;
    r41 = r41 + r5;
    r45 = r21 + r45;
    r45 = r45 + r49;
    r49 = r14 * r17;
    r49 = r49 * r20;
    r50 = r50 + r49;
    r54 = r27 * r20;
    r54 = fmaf(r30, r54, r53);
    r19 = r21 + r19;
    r19 = r19 + r55;
    r28 = fmaf(r34, r41, r28);
    r28 = fmaf(r35, r45, r28);
    r28 = fmaf(r36, r50, r28);
    r28 = fmaf(r9, r54, r28);
    r28 = fmaf(r8, r19, r28);
    r19 = r28 * r28;
    r19 = fmaf(r48, r19, r48 * r46);
    r21 = fmaf(r29, r19, r21);
    r46 = r26 * r21;
    r54 = 1.0 / r25;
    r55 = r33 * r54;
    r2 = fmaf(r55, r46, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r28 * r21;
    r3 = fmaf(r55, r1, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r1 = fmaf(r3, r3, r2 * r2);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r1 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r1 = r12 * r15;
    r46 = -5.00000000000000000e-01;
    r1 = r1 * r46;
    r53 = r11 * r16;
    r56 = 5.00000000000000000e-01;
    r53 = fmaf(r56, r53, r1);
    r57 = r10 * r17;
    r57 = r57 * r46;
    r58 = r13 * r14;
    r58 = r58 * r46;
    r59 = r57 + r58;
    r53 = r53 + r59;
    r60 = r22 * r53;
    r61 = r13 * r16;
    r61 = r61 * r56;
    r62 = r12 * r56;
    r63 = r17 * r62;
    r64 = r61 + r63;
    r65 = r11 * r14;
    r66 = r10 * r15;
    r66 = r66 * r46;
    r65 = fmaf(r56, r65, r66);
    r64 = r64 + r65;
    r67 = fmaf(r64, r32, r0 * r60);
    r68 = r0 * r27;
    r69 = r46 * r24;
    r70 = fmaf(r14, r62, r69);
    r71 = r11 * r46;
    r72 = r17 * r71;
    r73 = r46 * r23;
    r74 = r72 + r73;
    r70 = r70 + r74;
    r75 = r0 * r18;
    r76 = r12 * r16;
    r76 = r76 * r46;
    r77 = r15 * r71;
    r78 = r76 + r77;
    r79 = r13 * r17;
    r79 = r79 * r56;
    r80 = r10 * r14;
    r80 = fmaf(r46, r80, r79);
    r78 = r78 + r80;
    r75 = r75 * r78;
    r68 = fmaf(r70, r68, r75);
    r67 = r67 + r68;
    r81 = r0 * r22;
    r81 = r81 * r78;
    r82 = r0 * r27;
    r82 = r82 * r64;
    r83 = r81 + r82;
    r84 = r18 * r20;
    r83 = fmaf(r53, r84, r83);
    r85 = r20 * r30;
    r83 = fmaf(r70, r85, r83);
    r83 = fmaf(r8, r83, r9 * r67);
    r67 = r22 * r64;
    r85 = -4.00000000000000000e+00;
    r67 = r67 * r85;
    r84 = r18 * r85;
    r86 = r70 * r84;
    r87 = r67 + r86;
    r83 = fmaf(r7, r87, r83);
    r87 = r21 * r83;
    r88 = r0 * r22;
    r88 = r88 * r70;
    r89 = r0 * r18;
    r89 = fmaf(r64, r89, r88);
    r90 = r0 * r27;
    r90 = r90 * r53;
    r91 = r78 * r32;
    r92 = r90 + r91;
    r93 = r89 + r92;
    r94 = r20 * r30;
    r94 = fmaf(r20, r60, r64 * r94);
    r94 = r94 + r68;
    r94 = fmaf(r7, r94, r8 * r93);
    r93 = r27 * r78;
    r93 = r93 * r85;
    r67 = r67 + r93;
    r94 = fmaf(r9, r67, r94);
    r67 = r33 * r4;
    r67 = r67 * r48;
    r67 = r67 * r26;
    r67 = r67 * r21;
    r87 = fmaf(r94, r67, r55 * r87);
    r64 = r0 * r28;
    r95 = r27 * r20;
    r96 = r20 * r30;
    r96 = r96 * r78;
    r95 = fmaf(r53, r95, r96);
    r95 = r95 + r89;
    r86 = r93 + r86;
    r86 = fmaf(r8, r86, r9 * r95);
    r82 = fmaf(r70, r32, r82);
    r95 = r0 * r18;
    r95 = fmaf(r53, r95, r81);
    r82 = r82 + r95;
    r86 = fmaf(r7, r82, r86);
    r64 = r64 * r86;
    r82 = r0 * r26;
    r82 = r82 * r83;
    r82 = fmaf(r48, r82, r48 * r64);
    r64 = r28 * r28;
    r64 = r20 * r64;
    r47 = r25 * r47;
    r25 = 1.0 / r47;
    r64 = r64 * r25;
    r81 = r20 * r25;
    r93 = r94 * r81;
    r89 = r26 * r26;
    r82 = fmaf(r89, r93, r82);
    r82 = fmaf(r94, r64, r82);
    r93 = r82 * r55;
    r97 = r29 * r26;
    r87 = fmaf(r97, r93, r87);
    r93 = r21 * r86;
    r98 = r33 * r28;
    r99 = r94 * r98;
    r100 = r21 * r48;
    r101 = r4 * r100;
    r99 = fmaf(r101, r99, r55 * r93);
    r93 = r29 * r28;
    r93 = r93 * r82;
    r99 = fmaf(r55, r93, r99);
    r93 = r20 * r22;
    r93 = fmaf(r70, r93, r96);
    r102 = r0 * r18;
    r103 = r10 * r15;
    r104 = r14 * r71;
    r103 = fmaf(r56, r103, r104);
    r105 = r12 * r17;
    r105 = r105 * r46;
    r106 = r13 * r16;
    r106 = r106 * r46;
    r107 = r105 + r106;
    r103 = r103 + r107;
    r102 = r102 * r103;
    r108 = r0 * r27;
    r13 = r13 * r14;
    r13 = r13 * r56;
    r109 = r15 * r62;
    r110 = r13 + r109;
    r111 = r10 * r17;
    r71 = r16 * r71;
    r111 = fmaf(r56, r111, r71);
    r110 = r110 + r111;
    r108 = fmaf(r110, r108, r102);
    r93 = r93 + r108;
    r112 = r0 * r22;
    r112 = r112 * r110;
    r113 = fmaf(r103, r32, r112);
    r113 = r113 + r68;
    r113 = fmaf(r8, r113, r7 * r93);
    r93 = r22 * r78;
    r93 = r93 * r85;
    r68 = r27 * r103;
    r114 = r85 * r68;
    r115 = r93 + r114;
    r113 = fmaf(r9, r115, r113);
    r115 = r0 * r26;
    r91 = r88 + r91;
    r91 = r91 + r108;
    r108 = r110 * r84;
    r93 = r93 + r108;
    r93 = fmaf(r7, r93, r9 * r91);
    r91 = r18 * r20;
    r88 = r20 * r30;
    r88 = fmaf(r110, r88, r70 * r91);
    r91 = r0 * r27;
    r91 = r91 * r78;
    r116 = r0 * r22;
    r116 = fmaf(r103, r116, r91);
    r88 = r88 + r116;
    r93 = fmaf(r8, r88, r93);
    r115 = r115 * r93;
    r88 = r113 * r81;
    r88 = fmaf(r89, r88, r48 * r115);
    r115 = r0 * r28;
    r112 = r75 + r112;
    r75 = r27 * r20;
    r112 = fmaf(r70, r75, r112);
    r117 = r20 * r30;
    r112 = fmaf(r103, r117, r112);
    r117 = r0 * r18;
    r110 = fmaf(r110, r32, r70 * r117);
    r110 = r110 + r116;
    r110 = fmaf(r7, r110, r9 * r112);
    r108 = r114 + r108;
    r110 = fmaf(r8, r108, r110);
    r115 = r115 * r110;
    r88 = fmaf(r48, r115, r88);
    r88 = fmaf(r113, r64, r88);
    r115 = r88 * r55;
    r115 = fmaf(r97, r115, r113 * r67);
    r108 = r21 * r93;
    r115 = fmaf(r55, r108, r115);
    r108 = r113 * r98;
    r114 = r21 * r110;
    r114 = fmaf(r55, r114, r101 * r108);
    r108 = r29 * r28;
    r108 = r108 * r88;
    r114 = fmaf(r55, r108, r114);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r87, r99,
        r115, r114);
    r108 = r27 * r85;
    r23 = r56 * r23;
    r24 = r56 * r24;
    r112 = r23 + r24;
    r117 = r11 * r17;
    r70 = r12 * r14;
    r70 = r70 * r46;
    r117 = fmaf(r56, r117, r70);
    r112 = r112 + r117;
    r108 = r108 * r112;
    r60 = r85 * r60;
    r46 = r108 + r60;
    r75 = r0 * r18;
    r75 = r75 * r112;
    r91 = r91 + r75;
    r118 = r20 * r22;
    r91 = fmaf(r103, r118, r91);
    r119 = r20 * r30;
    r91 = fmaf(r53, r119, r91);
    r91 = fmaf(r7, r91, r9 * r46);
    r46 = fmaf(r112, r32, r0 * r68);
    r46 = r46 + r95;
    r91 = fmaf(r8, r46, r91);
    r46 = r91 * r81;
    r119 = r0 * r26;
    r96 = r90 + r96;
    r90 = r0 * r22;
    r90 = r90 * r112;
    r118 = r18 * r20;
    r96 = fmaf(r103, r118, r96);
    r96 = r96 + r90;
    r78 = r78 * r84;
    r60 = r60 + r78;
    r60 = fmaf(r7, r60, r8 * r96);
    r53 = fmaf(r53, r32, r75);
    r53 = r53 + r116;
    r60 = fmaf(r9, r53, r60);
    r119 = r119 * r60;
    r119 = fmaf(r48, r119, r89 * r46);
    r46 = r0 * r28;
    r90 = r102 + r90;
    r90 = r90 + r92;
    r92 = r20 * r30;
    r68 = fmaf(r20, r68, r112 * r92);
    r68 = r68 + r95;
    r68 = fmaf(r9, r68, r7 * r90);
    r78 = r108 + r78;
    r68 = fmaf(r8, r78, r68);
    r46 = r46 * r68;
    r119 = fmaf(r48, r46, r119);
    r119 = fmaf(r91, r64, r119);
    r46 = r119 * r55;
    r46 = fmaf(r91, r67, r97 * r46);
    r78 = r21 * r60;
    r46 = fmaf(r55, r78, r46);
    r78 = r21 * r68;
    r108 = r91 * r98;
    r108 = fmaf(r101, r108, r55 * r78);
    r78 = r29 * r28;
    r78 = r78 * r119;
    r108 = fmaf(r55, r78, r108);
    r78 = r44 * r21;
    r78 = fmaf(r37, r67, r55 * r78);
    r90 = r0 * r41;
    r90 = r90 * r28;
    r90 = fmaf(r48, r90, r37 * r64);
    r95 = r37 * r81;
    r90 = fmaf(r89, r95, r90);
    r92 = r0 * r44;
    r92 = r92 * r26;
    r90 = fmaf(r48, r92, r90);
    r92 = r90 * r55;
    r78 = fmaf(r97, r92, r78);
    r92 = r29 * r28;
    r92 = r92 * r90;
    r95 = r37 * r98;
    r95 = fmaf(r101, r95, r55 * r92);
    r92 = r41 * r21;
    r95 = fmaf(r55, r92, r95);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r46, r108,
        r78, r95);
    r92 = r0 * r45;
    r92 = r92 * r28;
    r92 = fmaf(r48, r92, r52 * r64);
    r112 = r52 * r81;
    r92 = fmaf(r89, r112, r92);
    r102 = r0 * r42;
    r102 = r102 * r26;
    r92 = fmaf(r48, r102, r92);
    r102 = r92 * r55;
    r102 = fmaf(r52, r67, r97 * r102);
    r112 = r42 * r21;
    r102 = fmaf(r55, r112, r102);
    r112 = r29 * r28;
    r112 = r112 * r92;
    r53 = r45 * r21;
    r53 = fmaf(r55, r53, r55 * r112);
    r112 = r52 * r98;
    r53 = fmaf(r101, r112, r53);
    r112 = r0 * r50;
    r112 = r112 * r28;
    r112 = fmaf(r43, r64, r48 * r112);
    r116 = r0 * r39;
    r116 = r116 * r26;
    r112 = fmaf(r48, r116, r112);
    r75 = r43 * r81;
    r112 = fmaf(r89, r75, r112);
    r75 = r112 * r55;
    r75 = fmaf(r97, r75, r43 * r67);
    r116 = r39 * r21;
    r75 = fmaf(r55, r116, r75);
    r116 = r50 * r21;
    r96 = r43 * r98;
    r96 = fmaf(r101, r96, r55 * r116);
    r116 = r29 * r28;
    r116 = r116 * r112;
    r96 = fmaf(r55, r116, r96);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r102, r53,
        r75, r96);
    r116 = r4 * r3;
    r118 = r4 * r2;
    r118 = fmaf(r87, r118, r99 * r116);
    r116 = r4 * r3;
    r103 = r4 * r2;
    r103 = fmaf(r115, r103, r114 * r116);
    r116 = r4 * r2;
    r120 = r4 * r3;
    r120 = fmaf(r108, r120, r46 * r116);
    r116 = r4 * r2;
    r121 = r4 * r3;
    r121 = fmaf(r95, r121, r78 * r116);
    WriteSum4<float, float>((float *)inout_shared, r118, r103, r120, r121);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r121 = r4 * r2;
    r120 = r4 * r3;
    r120 = fmaf(r53, r120, r102 * r121);
    r121 = r4 * r2;
    r103 = r4 * r3;
    r103 = fmaf(r96, r103, r75 * r121);
    WriteSum2<float, float>((float *)inout_shared, r120, r103);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r103 = fmaf(r87, r87, r99 * r99);
    r120 = fmaf(r114, r114, r115 * r115);
    r121 = fmaf(r108, r108, r46 * r46);
    r118 = fmaf(r78, r78, r95 * r95);
    WriteSum4<float, float>((float *)inout_shared, r103, r120, r121, r118);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r118 = fmaf(r53, r53, r102 * r102);
    r121 = fmaf(r96, r96, r75 * r75);
    WriteSum2<float, float>((float *)inout_shared, r118, r121);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r121 = fmaf(r87, r115, r99 * r114);
    r118 = fmaf(r87, r46, r99 * r108);
    r120 = fmaf(r87, r78, r99 * r95);
    r103 = fmaf(r99, r53, r87 * r102);
    WriteSum4<float, float>((float *)inout_shared, r121, r118, r120, r103);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r99 = fmaf(r99, r96, r87 * r75);
    r87 = fmaf(r115, r46, r114 * r108);
    r103 = fmaf(r115, r78, r114 * r95);
    r120 = fmaf(r114, r53, r115 * r102);
    WriteSum4<float, float>((float *)inout_shared, r99, r87, r103, r120);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r115 = fmaf(r115, r75, r114 * r96);
    r114 = fmaf(r108, r95, r46 * r78);
    r120 = fmaf(r108, r53, r46 * r102);
    r108 = fmaf(r108, r96, r46 * r75);
    WriteSum4<float, float>((float *)inout_shared, r115, r114, r120, r108);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r108 = fmaf(r78, r102, r95 * r53);
    r78 = fmaf(r78, r75, r95 * r96);
    r96 = fmaf(r53, r96, r102 * r75);
    WriteSum3<float, float>((float *)inout_shared, r108, r78, r96);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r96 = r0 * r22;
    r109 = r109 + r71;
    r109 = r109 + r59;
    r61 = r66 + r61;
    r61 = r61 + r105;
    r61 = r61 + r104;
    r96 = fmaf(r61, r32, r109 * r96);
    r105 = r0 * r18;
    r59 = r11 * r15;
    r59 = r59 * r56;
    r62 = r16 * r62;
    r78 = r59 + r62;
    r78 = r78 + r80;
    r80 = r0 * r27;
    r73 = r73 + r69;
    r73 = r73 + r117;
    r80 = fmaf(r73, r80, r78 * r105);
    r96 = r96 + r80;
    r96 = fmaf(r35, r39, r9 * r96);
    r105 = r14 * r15;
    r105 = r105 * r20;
    r5 = r5 + r105;
    r117 = r22 * r85;
    r117 = r117 * r61;
    r108 = r73 * r84;
    r53 = r117 + r108;
    r75 = r18 * r20;
    r102 = r20 * r30;
    r102 = fmaf(r73, r102, r109 * r75);
    r75 = r0 * r22;
    r95 = r0 * r27;
    r95 = fmaf(r61, r95, r78 * r75);
    r102 = r102 + r95;
    r96 = fmaf(r36, r5, r96);
    r96 = fmaf(r7, r53, r96);
    r96 = fmaf(r8, r102, r96);
    r102 = r21 * r96;
    r53 = r0 * r27;
    r53 = fmaf(r78, r32, r109 * r53);
    r5 = r0 * r22;
    r75 = r0 * r18;
    r75 = fmaf(r61, r75, r73 * r5);
    r53 = r53 + r75;
    r5 = r20 * r22;
    r120 = r20 * r30;
    r120 = fmaf(r61, r120, r109 * r5);
    r120 = r120 + r80;
    r120 = fmaf(r7, r120, r8 * r53);
    r53 = r16 * r16;
    r80 = r4 * r31;
    r5 = r53 + r80;
    r61 = r17 * r17;
    r114 = r15 * r15;
    r114 = r114 * r4;
    r115 = r61 + r114;
    r46 = r5 + r115;
    r103 = r15 * r16;
    r103 = r103 * r20;
    r49 = r49 + r103;
    r87 = r27 * r85;
    r87 = r87 * r78;
    r117 = r117 + r87;
    r120 = fmaf(r35, r46, r120);
    r120 = fmaf(r36, r49, r120);
    r120 = fmaf(r9, r117, r120);
    r102 = fmaf(r120, r67, r55 * r102);
    r117 = r0 * r26;
    r117 = r117 * r96;
    r117 = fmaf(r48, r117, r120 * r64);
    r49 = r0 * r28;
    r108 = r87 + r108;
    r87 = r27 * r20;
    r46 = r20 * r30;
    r46 = fmaf(r78, r46, r109 * r87);
    r46 = r46 + r75;
    r46 = fmaf(r9, r46, r8 * r108);
    r114 = r53 + r114;
    r53 = r4 * r61;
    r108 = r31 + r53;
    r114 = r114 + r108;
    r75 = r0 * r18;
    r73 = fmaf(r73, r32, r109 * r75);
    r73 = r73 + r95;
    r46 = fmaf(r36, r114, r46);
    r46 = fmaf(r35, r50, r46);
    r46 = fmaf(r7, r73, r46);
    r49 = r49 * r46;
    r117 = fmaf(r48, r49, r117);
    r73 = r120 * r81;
    r117 = fmaf(r89, r73, r117);
    r73 = r117 * r55;
    r102 = fmaf(r97, r73, r102);
    r73 = r120 * r98;
    r49 = r29 * r28;
    r49 = r49 * r117;
    r49 = fmaf(r55, r49, r101 * r73);
    r73 = r21 * r46;
    r49 = fmaf(r55, r73, r49);
    r73 = r0 * r27;
    r24 = r70 + r24;
    r24 = r24 + r74;
    r106 = r66 + r106;
    r106 = r106 + r63;
    r106 = r106 + r104;
    r73 = fmaf(r106, r32, r24 * r73);
    r104 = r0 * r18;
    r63 = r10 * r14;
    r63 = r63 * r56;
    r56 = r79 + r63;
    r56 = r56 + r77;
    r56 = r56 + r62;
    r62 = r0 * r22;
    r57 = r57 + r1;
    r57 = r57 + r13;
    r57 = r57 + r71;
    r62 = fmaf(r57, r62, r56 * r104);
    r73 = r73 + r62;
    r104 = r20 * r22;
    r71 = r20 * r30;
    r71 = fmaf(r56, r71, r24 * r104);
    r104 = r0 * r18;
    r13 = r0 * r27;
    r13 = fmaf(r57, r13, r106 * r104);
    r71 = r71 + r13;
    r71 = fmaf(r7, r71, r8 * r73);
    r73 = r15 * r15;
    r104 = r16 * r16;
    r104 = r104 * r4;
    r77 = r73 + r104;
    r108 = r108 + r77;
    r66 = r22 * r85;
    r66 = r66 * r56;
    r74 = r27 * r85;
    r74 = r74 * r106;
    r114 = r66 + r74;
    r71 = fmaf(r36, r37, r71);
    r71 = fmaf(r34, r108, r71);
    r71 = fmaf(r9, r114, r71);
    r114 = r0 * r22;
    r114 = fmaf(r56, r32, r24 * r114);
    r114 = r114 + r13;
    r13 = r14 * r16;
    r13 = r13 * r20;
    r6 = r6 + r13;
    r6 = fmaf(r34, r6, r9 * r114);
    r104 = r31 + r104;
    r104 = r104 + r115;
    r115 = r57 * r84;
    r66 = r66 + r115;
    r31 = r18 * r20;
    r114 = r20 * r30;
    r114 = fmaf(r57, r114, r24 * r31);
    r31 = r0 * r27;
    r108 = r0 * r22;
    r108 = fmaf(r106, r108, r56 * r31);
    r114 = r114 + r108;
    r6 = fmaf(r36, r104, r6);
    r6 = fmaf(r7, r66, r6);
    r6 = fmaf(r8, r114, r6);
    r114 = r21 * r6;
    r114 = fmaf(r55, r114, r71 * r67);
    r66 = r0 * r28;
    r104 = r27 * r20;
    r31 = r20 * r30;
    r31 = fmaf(r106, r31, r24 * r104);
    r31 = r31 + r62;
    r36 = fmaf(r36, r41, r9 * r31);
    r103 = r51 + r103;
    r51 = r0 * r18;
    r57 = fmaf(r57, r32, r24 * r51);
    r57 = r57 + r108;
    r115 = r74 + r115;
    r36 = fmaf(r34, r103, r36);
    r36 = fmaf(r7, r57, r36);
    r36 = fmaf(r8, r115, r36);
    r66 = r66 * r36;
    r66 = fmaf(r48, r66, r71 * r64);
    r115 = r0 * r26;
    r115 = r115 * r6;
    r66 = fmaf(r48, r115, r66);
    r57 = r71 * r81;
    r66 = fmaf(r89, r57, r66);
    r57 = r66 * r55;
    r114 = fmaf(r97, r57, r114);
    r57 = r29 * r28;
    r57 = r57 * r66;
    r115 = r21 * r36;
    r115 = fmaf(r55, r115, r55 * r57);
    r57 = r71 * r98;
    r115 = fmaf(r101, r57, r115);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r102, r49, r114, r115);
    r57 = r33 * r29;
    r57 = r57 * r0;
    r57 = r57 * r26;
    r57 = r57 * r28;
    r57 = r57 * r25;
    r103 = r18 * r20;
    r107 = r65 + r107;
    r65 = r20 * r30;
    r76 = r79 + r76;
    r76 = r76 + r59;
    r76 = r76 + r63;
    r65 = fmaf(r76, r65, r107 * r103);
    r103 = r0 * r22;
    r72 = r70 + r72;
    r72 = r72 + r69;
    r72 = r72 + r23;
    r23 = r0 * r27;
    r1 = r58 + r1;
    r1 = r1 + r111;
    r23 = fmaf(r1, r23, r72 * r103);
    r65 = r65 + r23;
    r103 = r22 * r85;
    r103 = r103 * r1;
    r84 = r76 * r84;
    r111 = r103 + r84;
    r111 = fmaf(r7, r111, r8 * r65);
    r53 = r73 + r53;
    r53 = r53 + r5;
    r5 = r0 * r22;
    r5 = fmaf(r1, r32, r107 * r5);
    r73 = r0 * r27;
    r65 = r0 * r18;
    r65 = fmaf(r72, r65, r76 * r73);
    r5 = r5 + r65;
    r111 = fmaf(r34, r42, r111);
    r111 = fmaf(r35, r53, r111);
    r111 = fmaf(r9, r5, r111);
    r5 = r21 * r111;
    r85 = r27 * r85;
    r85 = r85 * r72;
    r103 = r103 + r85;
    r53 = r0 * r27;
    r53 = fmaf(r72, r32, r107 * r53);
    r73 = r0 * r22;
    r58 = r0 * r18;
    r58 = fmaf(r1, r58, r76 * r73);
    r53 = r53 + r58;
    r53 = fmaf(r8, r53, r9 * r103);
    r13 = r38 + r13;
    r38 = r20 * r22;
    r103 = r20 * r30;
    r103 = fmaf(r1, r103, r107 * r38);
    r103 = r103 + r65;
    r53 = fmaf(r35, r13, r53);
    r53 = fmaf(r34, r52, r53);
    r53 = fmaf(r7, r103, r53);
    r5 = fmaf(r53, r67, r55 * r5);
    r103 = r53 * r81;
    r103 = fmaf(r89, r103, r53 * r64);
    r13 = r0 * r28;
    r84 = r85 + r84;
    r85 = r0 * r18;
    r32 = fmaf(r76, r32, r107 * r85);
    r32 = r32 + r23;
    r32 = fmaf(r7, r32, r8 * r84);
    r7 = r27 * r20;
    r84 = r20 * r30;
    r84 = fmaf(r72, r84, r107 * r7);
    r84 = r84 + r58;
    r105 = r40 + r105;
    r80 = r61 + r80;
    r80 = r80 + r77;
    r32 = fmaf(r9, r84, r32);
    r32 = fmaf(r35, r105, r32);
    r32 = fmaf(r34, r80, r32);
    r13 = r13 * r32;
    r103 = fmaf(r48, r13, r103);
    r80 = r0 * r26;
    r80 = r80 * r111;
    r103 = fmaf(r48, r80, r103);
    r80 = r103 * r55;
    r5 = fmaf(r97, r80, r5);
    r80 = r29 * r28;
    r80 = r80 * r103;
    r13 = r53 * r98;
    r13 = fmaf(r101, r13, r55 * r80);
    r80 = r21 * r32;
    r13 = fmaf(r55, r80, r13);
    r80 = r33 * r0;
    r80 = r80 * r26;
    r80 = r80 * r25;
    r34 = r21 * r55;
    r80 = fmaf(r97, r80, r34);
    WriteIdx4<1024, float, float, float4>(out_sensor_from_rig_jac,
                                          4 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r5, r13, r80, r57);
    r105 = r33 * r29;
    r105 = r105 * r0;
    r105 = r105 * r28;
    r105 = r105 * r28;
    r105 = fmaf(r25, r105, r34);
    r64 = fmaf(r81, r89, r64);
    r34 = r64 * r55;
    r34 = fmaf(r97, r34, r67);
    r67 = r29 * r28;
    r67 = r67 * r64;
    r67 = fmaf(r55, r67, r98 * r101);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r57, r105, r34, r67);
    r101 = r4 * r2;
    r25 = r4 * r3;
    r25 = fmaf(r49, r25, r102 * r101);
    r101 = r4 * r2;
    r35 = r4 * r3;
    r35 = fmaf(r115, r35, r114 * r101);
    r101 = r4 * r3;
    r84 = r4 * r2;
    r84 = fmaf(r5, r84, r13 * r101);
    r101 = r4 * r2;
    r9 = r3 * r81;
    r97 = r97 * r98;
    r9 = fmaf(r97, r9, r80 * r101);
    WriteSum4<float, float>((float *)inout_shared, r25, r35, r84, r9);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r9 = r4 * r2;
    r84 = r4 * r3;
    r84 = fmaf(r67, r84, r34 * r9);
    r9 = r4 * r3;
    r35 = r2 * r81;
    r35 = fmaf(r97, r35, r105 * r9);
    WriteSum2<float, float>((float *)inout_shared, r35, r84);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r84 = fmaf(r49, r49, r102 * r102);
    r35 = fmaf(r114, r114, r115 * r115);
    r9 = fmaf(r5, r5, r13 * r13);
    r25 = r33 * r29;
    r101 = 4.00000000000000000e+00;
    r47 = r47 * r47;
    r47 = 1.0 / r47;
    r25 = r25 * r26;
    r25 = r25 * r28;
    r25 = r25 * r101;
    r25 = r25 * r47;
    r25 = r25 * r97;
    r97 = fmaf(r80, r80, r25);
    WriteSum4<float, float>((float *)inout_shared, r84, r35, r9, r97);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r25 = fmaf(r105, r105, r25);
    r97 = fmaf(r34, r34, r67 * r67);
    WriteSum2<float, float>((float *)inout_shared, r25, r97);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r97 = fmaf(r102, r114, r49 * r115);
    r25 = fmaf(r49, r13, r102 * r5);
    r9 = fmaf(r49, r57, r102 * r80);
    r35 = fmaf(r102, r57, r49 * r105);
    WriteSum4<float, float>((float *)inout_shared, r97, r25, r9, r35);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r102 = fmaf(r102, r34, r49 * r67);
    r49 = fmaf(r114, r5, r115 * r13);
    r35 = fmaf(r115, r57, r114 * r80);
    r9 = fmaf(r114, r57, r115 * r105);
    WriteSum4<float, float>((float *)inout_shared, r102, r49, r35, r9);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r115 = fmaf(r115, r67, r114 * r34);
    r114 = fmaf(r5, r34, r13 * r67);
    r9 = fmaf(r13, r57, r5 * r80);
    r5 = fmaf(r5, r57, r13 * r105);
    WriteSum4<float, float>((float *)inout_shared, r115, r9, r5, r114);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r114 = fmaf(r80, r57, r105 * r57);
    r80 = fmaf(r67, r57, r80 * r34);
    r57 = fmaf(r34, r57, r105 * r67);
    WriteSum3<float, float>((float *)inout_shared, r114, r80, r57);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r57 = r33 * r54;
    r57 = r57 * r26;
    r57 = r57 * r19;
    r80 = r26 * r21;
    r80 = r80 * r54;
    r114 = r28 * r21;
    r114 = r114 * r54;
    r34 = r19 * r55;
    r67 = r28 * r34;
    WriteIdx4<1024, float, float, float4>(
        out_focal_and_extra_jac, 0 * out_focal_and_extra_jac_num_alloc,
        global_thread_idx, r80, r114, r57, r67);
    r67 = r4 * r26;
    r67 = r67 * r21;
    r67 = r67 * r2;
    r114 = r4 * r28;
    r114 = r114 * r21;
    r114 = r114 * r3;
    r114 = fmaf(r54, r114, r54 * r67);
    r67 = r4 * r2;
    r54 = r4 * r28;
    r54 = r54 * r3;
    r54 = fmaf(r34, r54, r57 * r67);
    WriteSum2<float, float>((float *)inout_shared, r114, r54);
  };
  FlushSumShared<2, float>(out_focal_and_extra_njtr,
                           0 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r89 = r100 * r89;
    r54 = r28 * r28;
    r54 = r54 * r21;
    r54 = fmaf(r100, r54, r21 * r89);
    r114 = r33 * r33;
    r114 = r114 * r28;
    r114 = r114 * r28;
    r114 = r114 * r19;
    r114 = r114 * r19;
    r67 = r33 * r33;
    r67 = r67 * r26;
    r67 = r67 * r26;
    r67 = r67 * r19;
    r67 = r67 * r19;
    r67 = fmaf(r48, r67, r48 * r114);
    WriteSum2<float, float>((float *)inout_shared, r54, r67);
  };
  FlushSumShared<2, float>(out_focal_and_extra_precond_diag,
                           0 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r67 = r33 * r19;
    r54 = r28 * r19;
    r54 = r54 * r100;
    r54 = fmaf(r98, r54, r89 * r67);
    WriteSum1<float, float>((float *)inout_shared, r54);
  };
  FlushSumShared<1, float>(out_focal_and_extra_precond_tril,
                           0 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialRigSplitFixedPrincipalPointFixedPointResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc,
    SharedIndex *focal_and_extra_indices, float *pixel,
    unsigned int pixel_num_alloc, float *principal_point,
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
    float *out_focal_and_extra_jac,
    unsigned int out_focal_and_extra_jac_num_alloc,
    float *const out_focal_and_extra_njtr,
    unsigned int out_focal_and_extra_njtr_num_alloc,
    float *const out_focal_and_extra_precond_diag,
    unsigned int out_focal_and_extra_precond_diag_num_alloc,
    float *const out_focal_and_extra_precond_tril,
    unsigned int out_focal_and_extra_precond_tril_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  SimpleRadialRigSplitFixedPrincipalPointFixedPointResJacFirstKernel<<<n_blocks,
                                                                       1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, sensor_from_rig_indices, focal_and_extra,
      focal_and_extra_num_alloc, focal_and_extra_indices, pixel,
      pixel_num_alloc, principal_point, principal_point_num_alloc, point,
      point_num_alloc, out_res, out_res_num_alloc, out_rTr, out_pose_jac,
      out_pose_jac_num_alloc, out_pose_njtr, out_pose_njtr_num_alloc,
      out_pose_precond_diag, out_pose_precond_diag_num_alloc,
      out_pose_precond_tril, out_pose_precond_tril_num_alloc,
      out_sensor_from_rig_jac, out_sensor_from_rig_jac_num_alloc,
      out_sensor_from_rig_njtr, out_sensor_from_rig_njtr_num_alloc,
      out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, out_focal_and_extra_jac,
      out_focal_and_extra_jac_num_alloc, out_focal_and_extra_njtr,
      out_focal_and_extra_njtr_num_alloc, out_focal_and_extra_precond_diag,
      out_focal_and_extra_precond_diag_num_alloc,
      out_focal_and_extra_precond_tril,
      out_focal_and_extra_precond_tril_num_alloc, problem_size);
}

} // namespace caspar