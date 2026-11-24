#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc,
        SharedIndex *focal_and_extra_indices, float *pixel,
        unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
        float *principal_point, unsigned int principal_point_num_alloc,
        float *point, unsigned int point_num_alloc, float *out_res,
        unsigned int out_res_num_alloc, float *const out_rTr,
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
      r105, r106;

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
  if (global_thread_idx < problem_size) {
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r8, r9, r10);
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
    r26 = fmaf(r8, r26, r5);
    r5 = 2.00000000000000000e+00;
    r29 = r5 * r27;
    r30 = fmaf(r13, r20, r16 * r17);
    r31 = r15 * r18;
    r30 = fmaf(r4, r31, r30);
    r30 = fmaf(r14, r19, r30);
    r29 = r29 * r30;
    r31 = fmaf(r14, r18, r13 * r17);
    r31 = fmaf(r15, r19, r31);
    r31 = fmaf(r4, r31, r16 * r20);
    r32 = r12 * r31;
    r33 = fmaf(r23, r32, r29);
    r34 = r23 * r5;
    r34 = r34 * r30;
    r35 = r5 * r27;
    r35 = fmaf(r31, r35, r34);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r36, r37, r38);
    r39 = r13 * r15;
    r39 = r39 * r5;
    r40 = r14 * r16;
    r40 = r40 * r5;
    r41 = r39 + r40;
    r42 = r15 * r16;
    r42 = r42 * r12;
    r43 = r13 * r14;
    r43 = r43 * r5;
    r44 = r42 + r43;
    r45 = r15 * r15;
    r45 = r45 * r12;
    r46 = r14 * r14;
    r47 = fmaf(r12, r46, r11);
    r48 = r45 + r47;
    r26 = fmaf(r9, r33, r26);
    r26 = fmaf(r10, r35, r26);
    r26 = fmaf(r38, r41, r26);
    r26 = fmaf(r37, r44, r26);
    r26 = fmaf(r36, r48, r26);
    r48 = r26 * r26;
    r35 = fmaf(r26, r26, r0);
    r33 = r23 * r5;
    r33 = fmaf(r31, r33, r29);
    r33 = fmaf(r8, r33, r6);
    r6 = r15 * r16;
    r6 = r6 * r5;
    r43 = r43 + r6;
    r45 = r11 + r45;
    r29 = r13 * r13;
    r29 = r29 * r12;
    r45 = r45 + r29;
    r49 = r14 * r15;
    r49 = r49 * r5;
    r50 = r13 * r16;
    r50 = r50 * r12;
    r51 = r49 + r50;
    r52 = r23 * r5;
    r52 = r52 * r27;
    r53 = fmaf(r30, r32, r52);
    r24 = r11 + r24;
    r54 = r30 * r30;
    r54 = r12 * r54;
    r24 = r24 + r54;
    r33 = fmaf(r36, r43, r33);
    r33 = fmaf(r37, r45, r33);
    r33 = fmaf(r38, r51, r33);
    r33 = fmaf(r10, r53, r33);
    r33 = fmaf(r9, r24, r33);
    r34 = fmaf(r27, r32, r34);
    r34 = fmaf(r8, r34, r7);
    r7 = r14 * r16;
    r7 = r7 * r12;
    r39 = r39 + r7;
    r47 = r29 + r47;
    r29 = r13 * r16;
    r29 = r29 * r5;
    r49 = r49 + r29;
    r24 = r5 * r30;
    r24 = fmaf(r31, r24, r52);
    r28 = r11 + r28;
    r28 = r28 + r54;
    r34 = fmaf(r36, r39, r34);
    r34 = fmaf(r38, r47, r34);
    r34 = fmaf(r37, r49, r34);
    r34 = fmaf(r9, r24, r34);
    r34 = fmaf(r10, r28, r34);
    r35 = fmaf(r33, r33, r35);
    r35 = fmaf(r34, r34, r35);
    r28 = 1.0 / r35;
    r48 = fmaf(r28, r48, r0);
    r24 = r33 * r33;
    r48 = fmaf(r28, r24, r48);
    r24 = sqrtf(r48);
    r47 = rsqrtf(r35);
    r54 = r34 * r47;
    r0 = copysignf(r0, r54);
    r54 = r0 + r54;
    r0 = atan2f(r24, r54);
  };
  LoadShared<4, float, float>(focal_and_extra, 0 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r52,
                       r53, r45, r55);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r56 = r52 * r26;
    r57 = r0 * r56;
    r58 = r0 * r0;
  };
  LoadShared<2, float, float>(focal_and_extra, 4 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r59,
                       r60);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r59 = fmaf(r60, r58, r59);
    r55 = fmaf(r59, r58, r55);
    r45 = fmaf(r55, r58, r45);
    r11 = fmaf(r45, r58, r11);
    r61 = rsqrtf(r48);
    r62 = r47 * r61;
    r63 = r11 * r62;
    r2 = fmaf(r63, r57, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r53 * r33;
    r57 = r0 * r1;
    r3 = fmaf(r63, r57, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r57 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r57 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r57 = r0 * r59;
    r64 = 5.00000000000000000e-01;
    r65 = r64 * r61;
    r66 = 1.0 / r54;
    r65 = r65 * r66;
    r66 = r5 * r26;
    r67 = r5 * r27;
    r68 = r13 * r20;
    r69 = -5.00000000000000000e-01;
    r68 = r68 * r69;
    r70 = r14 * r19;
    r70 = fmaf(r64, r70, r68);
    r71 = r16 * r17;
    r72 = r15 * r18;
    r72 = r72 * r69;
    r71 = fmaf(r69, r71, r72);
    r70 = r70 + r71;
    r73 = r5 * r31;
    r74 = r69 * r22;
    r75 = fmaf(r64, r25, r74);
    r76 = r14 * r17;
    r76 = r76 * r69;
    r77 = fmaf(r69, r21, r76);
    r75 = r75 + r77;
    r73 = fmaf(r75, r73, r70 * r67);
    r67 = r23 * r5;
    r78 = r13 * r17;
    r79 = r15 * r19;
    r79 = r79 * r64;
    r78 = fmaf(r69, r78, r79);
    r80 = r16 * r20;
    r80 = r80 * r64;
    r81 = r14 * r18;
    r81 = fmaf(r64, r81, r80);
    r78 = r78 + r81;
    r82 = r5 * r30;
    r83 = r16 * r18;
    r84 = r15 * r17;
    r84 = r84 * r69;
    r83 = fmaf(r64, r83, r84);
    r85 = r13 * r19;
    r85 = r85 * r69;
    r86 = r14 * r20;
    r86 = fmaf(r69, r86, r85);
    r83 = r83 + r86;
    r82 = fmaf(r83, r82, r78 * r67);
    r73 = r73 + r82;
    r41 = fmaf(r37, r41, r10 * r73);
    r73 = r13 * r14;
    r73 = r73 * r12;
    r6 = r6 + r73;
    r67 = r27 * r75;
    r87 = -4.00000000000000000e+00;
    r67 = r67 * r87;
    r88 = r23 * r87;
    r89 = r83 * r88;
    r90 = r67 + r89;
    r91 = r12 * r23;
    r91 = fmaf(r83, r32, r70 * r91);
    r92 = r5 * r27;
    r93 = r5 * r30;
    r93 = fmaf(r75, r93, r78 * r92);
    r91 = r91 + r93;
    r41 = fmaf(r38, r6, r41);
    r41 = fmaf(r8, r90, r41);
    r41 = fmaf(r9, r91, r41);
    r66 = r66 * r41;
    r91 = r26 * r26;
    r90 = r5 * r26;
    r6 = r5 * r33;
    r92 = r30 * r78;
    r92 = r92 * r87;
    r89 = r92 + r89;
    r94 = r12 * r30;
    r94 = fmaf(r78, r32, r70 * r94);
    r95 = r5 * r27;
    r96 = r23 * r5;
    r96 = fmaf(r75, r96, r83 * r95);
    r94 = r94 + r96;
    r94 = fmaf(r10, r94, r9 * r89);
    r89 = r15 * r15;
    r95 = r16 * r16;
    r95 = r95 * r4;
    r97 = r89 + r95;
    r98 = r13 * r13;
    r99 = r4 * r46;
    r100 = r98 + r99;
    r101 = r97 + r100;
    r102 = r23 * r5;
    r103 = r5 * r31;
    r103 = fmaf(r83, r103, r70 * r102);
    r103 = r103 + r93;
    r94 = fmaf(r38, r101, r94);
    r94 = fmaf(r37, r51, r94);
    r94 = fmaf(r8, r103, r94);
    r6 = fmaf(r94, r6, r41 * r90);
    r90 = r5 * r34;
    r103 = r5 * r30;
    r51 = r5 * r31;
    r51 = fmaf(r78, r51, r70 * r103);
    r51 = r51 + r96;
    r96 = r12 * r27;
    r75 = fmaf(r75, r32, r70 * r96);
    r75 = r75 + r82;
    r75 = fmaf(r8, r75, r9 * r51);
    r99 = r89 + r99;
    r89 = r16 * r16;
    r51 = r13 * r13;
    r51 = r51 * r4;
    r82 = r89 + r51;
    r99 = r99 + r82;
    r96 = r14 * r15;
    r96 = r96 * r12;
    r50 = r50 + r96;
    r92 = r67 + r92;
    r75 = fmaf(r37, r99, r75);
    r75 = fmaf(r38, r50, r75);
    r75 = fmaf(r10, r92, r75);
    r6 = fmaf(r75, r90, r6);
    r90 = r4 * r6;
    r92 = r35 * r35;
    r50 = 1.0 / r92;
    r90 = r90 * r50;
    r91 = fmaf(r90, r91, r28 * r66);
    r66 = r33 * r33;
    r91 = fmaf(r90, r66, r91);
    r90 = r5 * r33;
    r90 = r90 * r94;
    r91 = fmaf(r28, r90, r91);
    r54 = r54 * r54;
    r90 = 1.0 / r54;
    r90 = r24 * r90;
    r24 = r4 * r90;
    r66 = r34 * r69;
    r92 = r35 * r92;
    r92 = rsqrtf(r92);
    r66 = r66 * r6;
    r75 = fmaf(r75, r47, r92 * r66);
    r75 = fmaf(r75, r24, r91 * r65);
    r66 = r54 + r48;
    r66 = 1.0 / r66;
    r54 = r66 * r54;
    r66 = r5 * r54;
    r57 = r57 * r75;
    r35 = r0 * r58;
    r60 = r60 * r35;
    r60 = r60 * r66;
    r57 = fmaf(r75, r60, r66 * r57);
    r99 = r0 * r55;
    r99 = r99 * r75;
    r99 = fmaf(r66, r99, r57 * r58);
    r57 = r0 * r45;
    r57 = r57 * r75;
    r57 = fmaf(r66, r57, r99 * r58);
    r99 = r0 * r57;
    r99 = r99 * r62;
    r67 = r91 * r56;
    r70 = r69 * r0;
    r103 = r48 * r48;
    r103 = r48 * r103;
    r103 = rsqrtf(r103);
    r70 = r70 * r11;
    r70 = r70 * r47;
    r70 = r70 * r103;
    r67 = fmaf(r70, r67, r56 * r99);
    r99 = r0 * r11;
    r99 = r99 * r61;
    r99 = r99 * r92;
    r61 = r69 * r99;
    r103 = r56 * r61;
    r75 = r75 * r54;
    r75 = r75 * r63;
    r78 = r52 * r0;
    r78 = r78 * r41;
    r67 = fmaf(r63, r78, r67);
    r67 = fmaf(r6, r103, r67);
    r67 = fmaf(r56, r75, r67);
    r78 = r0 * r57;
    r78 = r78 * r62;
    r78 = fmaf(r1, r78, r1 * r75);
    r75 = r6 * r1;
    r78 = fmaf(r61, r75, r78);
    r41 = r91 * r1;
    r78 = fmaf(r70, r41, r78);
    r101 = r53 * r0;
    r101 = r101 * r94;
    r78 = fmaf(r63, r101, r78);
    r101 = r0 * r59;
    r41 = r5 * r30;
    r75 = r16 * r18;
    r75 = r75 * r69;
    r94 = r15 * r17;
    r94 = fmaf(r64, r94, r75);
    r94 = r94 + r86;
    r86 = r5 * r31;
    r74 = r76 + r74;
    r25 = r69 * r25;
    r74 = fmaf(r64, r21, r74);
    r74 = r74 + r25;
    r86 = fmaf(r74, r86, r94 * r41);
    r41 = r23 * r5;
    r79 = r80 + r79;
    r80 = r13 * r17;
    r80 = r80 * r64;
    r21 = r14 * r18;
    r79 = fmaf(r69, r21, r79);
    r79 = r79 + r80;
    r21 = r5 * r27;
    r76 = r13 * r20;
    r93 = r14 * r19;
    r93 = r93 * r69;
    r76 = fmaf(r64, r76, r93);
    r76 = r76 + r71;
    r21 = fmaf(r76, r21, r79 * r41);
    r86 = r86 + r21;
    r41 = r12 * r27;
    r41 = fmaf(r79, r32, r94 * r41);
    r71 = r23 * r5;
    r102 = r5 * r30;
    r102 = fmaf(r76, r102, r74 * r71);
    r41 = r41 + r102;
    r41 = fmaf(r8, r41, r9 * r86);
    r95 = r98 + r95;
    r98 = r15 * r15;
    r98 = r98 * r4;
    r86 = r46 + r98;
    r95 = r95 + r86;
    r71 = r27 * r87;
    r71 = r71 * r79;
    r83 = r30 * r87;
    r83 = r83 * r74;
    r104 = r71 + r83;
    r41 = fmaf(r38, r39, r41);
    r41 = fmaf(r36, r95, r41);
    r41 = fmaf(r10, r104, r41);
    r104 = r34 * r69;
    r95 = r5 * r34;
    r39 = r5 * r26;
    r105 = r5 * r27;
    r106 = r5 * r31;
    r106 = fmaf(r79, r106, r94 * r105);
    r106 = r106 + r102;
    r102 = r13 * r15;
    r102 = r102 * r12;
    r7 = r7 + r102;
    r7 = fmaf(r36, r7, r10 * r106);
    r98 = r89 + r98;
    r98 = r98 + r100;
    r100 = r76 * r88;
    r71 = r71 + r100;
    r89 = r12 * r23;
    r89 = fmaf(r76, r32, r94 * r89);
    r106 = r5 * r30;
    r105 = r5 * r27;
    r105 = fmaf(r74, r105, r79 * r106);
    r89 = r89 + r105;
    r7 = fmaf(r38, r98, r7);
    r7 = fmaf(r8, r71, r7);
    r7 = fmaf(r9, r89, r7);
    r39 = fmaf(r7, r39, r41 * r95);
    r95 = r5 * r33;
    r89 = r12 * r30;
    r74 = fmaf(r74, r32, r94 * r89);
    r74 = r74 + r21;
    r43 = fmaf(r38, r43, r10 * r74);
    r96 = r29 + r96;
    r29 = r23 * r5;
    r38 = r5 * r31;
    r38 = fmaf(r76, r38, r94 * r29);
    r38 = r38 + r105;
    r100 = r83 + r100;
    r43 = fmaf(r36, r96, r43);
    r43 = fmaf(r8, r38, r43);
    r43 = fmaf(r9, r100, r43);
    r39 = fmaf(r43, r95, r39);
    r104 = r104 * r39;
    r104 = fmaf(r92, r104, r41 * r47);
    r41 = r5 * r26;
    r41 = r41 * r7;
    r95 = r4 * r33;
    r95 = r95 * r33;
    r95 = r95 * r39;
    r95 = fmaf(r50, r95, r28 * r41);
    r41 = r5 * r33;
    r41 = r41 * r43;
    r95 = fmaf(r28, r41, r95);
    r100 = r4 * r26;
    r100 = r100 * r26;
    r100 = r100 * r39;
    r95 = fmaf(r50, r100, r95);
    r104 = fmaf(r95, r65, r104 * r24);
    r101 = r101 * r104;
    r101 = fmaf(r104, r60, r66 * r101);
    r100 = r0 * r55;
    r100 = r100 * r104;
    r100 = fmaf(r66, r100, r101 * r58);
    r101 = r0 * r45;
    r101 = r101 * r104;
    r101 = fmaf(r66, r101, r100 * r58);
    r100 = r0 * r101;
    r100 = r100 * r62;
    r41 = r52 * r0;
    r41 = r41 * r7;
    r41 = fmaf(r63, r41, r56 * r100);
    r100 = r95 * r56;
    r41 = fmaf(r70, r100, r41);
    r7 = r104 * r56;
    r7 = r7 * r54;
    r41 = fmaf(r63, r7, r41);
    r41 = fmaf(r39, r103, r41);
    r7 = r0 * r101;
    r7 = r7 * r62;
    r100 = r53 * r0;
    r100 = r100 * r43;
    r100 = fmaf(r63, r100, r1 * r7);
    r7 = r104 * r1;
    r7 = r7 * r54;
    r100 = fmaf(r63, r7, r100);
    r43 = r39 * r1;
    r100 = fmaf(r61, r43, r100);
    r38 = r95 * r1;
    r100 = fmaf(r70, r38, r100);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r67, r78, r41, r100);
    r38 = r0 * r45;
    r43 = r4 * r26;
    r7 = r5 * r34;
    r96 = r30 * r87;
    r84 = r85 + r84;
    r85 = r14 * r20;
    r84 = fmaf(r64, r85, r84);
    r84 = r84 + r75;
    r96 = r96 * r84;
    r87 = r27 * r87;
    r72 = r68 + r72;
    r68 = r16 * r17;
    r72 = fmaf(r64, r68, r72);
    r72 = r72 + r93;
    r87 = r87 * r72;
    r68 = r96 + r87;
    r93 = r5 * r30;
    r22 = fmaf(r64, r22, r25);
    r22 = r22 + r77;
    r77 = r5 * r31;
    r77 = fmaf(r84, r77, r22 * r93);
    r93 = r5 * r27;
    r64 = r15 * r19;
    r64 = fmaf(r69, r64, r80);
    r64 = r64 + r81;
    r81 = r23 * r5;
    r81 = fmaf(r72, r81, r64 * r93);
    r77 = r77 + r81;
    r77 = fmaf(r9, r77, r10 * r68);
    r102 = r40 + r102;
    r40 = r12 * r27;
    r40 = fmaf(r72, r32, r22 * r40);
    r68 = r5 * r30;
    r93 = r23 * r5;
    r93 = fmaf(r84, r93, r64 * r68);
    r40 = r40 + r93;
    r77 = fmaf(r37, r102, r77);
    r77 = fmaf(r36, r49, r77);
    r77 = fmaf(r8, r40, r77);
    r40 = r5 * r26;
    r49 = r12 * r23;
    r49 = fmaf(r64, r32, r22 * r49);
    r102 = r5 * r27;
    r68 = r5 * r30;
    r68 = fmaf(r72, r68, r84 * r102);
    r49 = r49 + r68;
    r88 = r64 * r88;
    r87 = r87 + r88;
    r87 = fmaf(r8, r87, r9 * r49);
    r51 = r46 + r51;
    r51 = r51 + r97;
    r97 = r5 * r27;
    r46 = r5 * r31;
    r46 = fmaf(r72, r46, r22 * r97);
    r46 = r46 + r93;
    r87 = fmaf(r36, r44, r87);
    r87 = fmaf(r37, r51, r87);
    r87 = fmaf(r10, r46, r87);
    r40 = fmaf(r87, r40, r77 * r7);
    r7 = r5 * r33;
    r88 = r96 + r88;
    r96 = r23 * r5;
    r46 = r5 * r31;
    r46 = fmaf(r64, r46, r22 * r96);
    r46 = r46 + r68;
    r46 = fmaf(r8, r46, r9 * r88);
    r8 = r12 * r30;
    r32 = fmaf(r84, r32, r22 * r8);
    r32 = r32 + r81;
    r73 = r42 + r73;
    r86 = r82 + r86;
    r46 = fmaf(r10, r32, r46);
    r46 = fmaf(r37, r73, r46);
    r46 = fmaf(r36, r86, r46);
    r40 = fmaf(r46, r7, r40);
    r43 = r43 * r26;
    r43 = r43 * r40;
    r7 = r5 * r26;
    r7 = r7 * r87;
    r7 = fmaf(r28, r7, r50 * r43);
    r43 = r4 * r33;
    r43 = r43 * r33;
    r43 = r43 * r40;
    r7 = fmaf(r50, r43, r7);
    r86 = r5 * r33;
    r86 = r86 * r46;
    r7 = fmaf(r28, r86, r7);
    r86 = r34 * r69;
    r86 = r86 * r40;
    r86 = fmaf(r92, r86, r77 * r47);
    r86 = fmaf(r86, r24, r7 * r65);
    r38 = r38 * r86;
    r77 = r0 * r55;
    r77 = r77 * r86;
    r43 = r0 * r59;
    r43 = r43 * r86;
    r43 = fmaf(r66, r43, r86 * r60);
    r43 = fmaf(r43, r58, r66 * r77);
    r43 = fmaf(r43, r58, r66 * r38);
    r38 = r0 * r43;
    r38 = r38 * r62;
    r77 = r52 * r0;
    r77 = r77 * r87;
    r77 = fmaf(r63, r77, r56 * r38);
    r38 = r86 * r56;
    r38 = r38 * r54;
    r77 = fmaf(r63, r38, r77);
    r87 = r7 * r56;
    r77 = fmaf(r70, r87, r77);
    r77 = fmaf(r40, r103, r77);
    r87 = r7 * r1;
    r38 = r86 * r1;
    r38 = r38 * r54;
    r38 = fmaf(r63, r38, r70 * r87);
    r87 = r53 * r0;
    r87 = r87 * r46;
    r38 = fmaf(r63, r87, r38);
    r46 = r40 * r1;
    r38 = fmaf(r61, r46, r38);
    r61 = r0 * r43;
    r61 = r61 * r62;
    r38 = fmaf(r1, r61, r38);
    r61 = r52 * r0;
    r46 = r4 * r99;
    r87 = r26 * r56;
    r46 = fmaf(r87, r46, r63 * r61);
    r61 = r12 * r26;
    r61 = r61 * r33;
    r61 = r61 * r33;
    r103 = r5 * r26;
    r103 = fmaf(r28, r103, r50 * r61);
    r61 = r12 * r26;
    r61 = r61 * r26;
    r61 = r61 * r26;
    r103 = fmaf(r50, r61, r103);
    r61 = r103 * r56;
    r46 = fmaf(r70, r61, r46);
    r36 = r34 * r92;
    r36 = r36 * r90;
    r90 = fmaf(r103, r65, r26 * r36);
    r73 = r90 * r56;
    r73 = r73 * r54;
    r46 = fmaf(r63, r73, r46);
    r37 = r0 * r45;
    r37 = r37 * r90;
    r32 = r0 * r55;
    r32 = r32 * r90;
    r10 = r0 * r59;
    r10 = r10 * r90;
    r10 = fmaf(r90, r60, r66 * r10);
    r10 = fmaf(r10, r58, r66 * r32);
    r10 = fmaf(r10, r58, r66 * r37);
    r37 = r0 * r10;
    r37 = r37 * r62;
    r46 = fmaf(r56, r37, r46);
    r37 = r4 * r26;
    r37 = r37 * r1;
    r73 = r103 * r1;
    r73 = fmaf(r70, r73, r99 * r37);
    r37 = r0 * r10;
    r37 = r37 * r62;
    r73 = fmaf(r1, r37, r73);
    r61 = r90 * r1;
    r61 = r61 * r54;
    r73 = fmaf(r63, r61, r73);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r77, r38, r46, r73);
    r61 = r4 * r33;
    r61 = r61 * r56;
    r37 = r12 * r26;
    r37 = r37 * r26;
    r37 = r37 * r33;
    r32 = r12 * r33;
    r32 = r32 * r33;
    r32 = r32 * r33;
    r32 = fmaf(r50, r32, r50 * r37);
    r37 = r5 * r33;
    r32 = fmaf(r28, r37, r32);
    r37 = r32 * r70;
    r61 = fmaf(r56, r37, r99 * r61);
    r32 = fmaf(r32, r65, r33 * r36);
    r36 = r0 * r59;
    r36 = r36 * r32;
    r36 = fmaf(r66, r36, r32 * r60);
    r82 = r0 * r55;
    r82 = r82 * r32;
    r82 = fmaf(r66, r82, r36 * r58);
    r36 = r0 * r45;
    r36 = r36 * r32;
    r36 = fmaf(r66, r36, r82 * r58);
    r82 = r0 * r36;
    r82 = r82 * r62;
    r61 = fmaf(r56, r82, r61);
    r42 = r32 * r56;
    r42 = r42 * r54;
    r61 = fmaf(r63, r42, r61);
    r42 = r53 * r0;
    r82 = r4 * r99;
    r81 = r33 * r1;
    r82 = fmaf(r81, r82, r63 * r42);
    r42 = r32 * r1;
    r42 = r42 * r54;
    r82 = fmaf(r63, r42, r82);
    r84 = r0 * r36;
    r84 = r84 * r62;
    r82 = fmaf(r1, r84, r82);
    r82 = fmaf(r1, r37, r82);
    r84 = r12 * r33;
    r84 = r84 * r33;
    r84 = r84 * r34;
    r42 = r12 * r26;
    r42 = r42 * r26;
    r42 = r42 * r34;
    r42 = fmaf(r50, r42, r50 * r84);
    r84 = r42 * r56;
    r50 = r4 * r34;
    r50 = r50 * r34;
    r50 = fmaf(r92, r50, r47);
    r24 = fmaf(r50, r24, r42 * r65);
    r50 = r24 * r56;
    r50 = r50 * r54;
    r50 = fmaf(r63, r50, r70 * r84);
    r84 = r4 * r34;
    r84 = r84 * r56;
    r50 = fmaf(r99, r84, r50);
    r65 = r0 * r45;
    r65 = r65 * r24;
    r47 = r0 * r55;
    r47 = r47 * r24;
    r92 = r0 * r59;
    r92 = r92 * r24;
    r92 = fmaf(r66, r92, r24 * r60);
    r92 = fmaf(r92, r58, r66 * r47);
    r92 = fmaf(r92, r58, r66 * r65);
    r65 = r0 * r92;
    r65 = r65 * r62;
    r50 = fmaf(r56, r65, r50);
    r65 = r4 * r34;
    r65 = r65 * r1;
    r84 = r24 * r1;
    r84 = r84 * r54;
    r84 = fmaf(r63, r84, r99 * r65);
    r65 = r0 * r92;
    r65 = r65 * r62;
    r84 = fmaf(r1, r65, r84);
    r54 = r42 * r1;
    r84 = fmaf(r70, r54, r84);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r61, r82, r50, r84);
    r54 = r4 * r2;
    r3 = r4 * r3;
    r54 = fmaf(r78, r3, r67 * r54);
    r65 = r4 * r2;
    r65 = fmaf(r100, r3, r41 * r65);
    r70 = r4 * r2;
    r70 = fmaf(r38, r3, r77 * r70);
    r66 = r4 * r2;
    r66 = fmaf(r73, r3, r46 * r66);
    WriteSum4<float, float>((float *)inout_shared, r54, r65, r70, r66);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r66 = r4 * r2;
    r66 = fmaf(r82, r3, r61 * r66);
    r70 = r4 * r2;
    r70 = fmaf(r84, r3, r50 * r70);
    WriteSum2<float, float>((float *)inout_shared, r66, r70);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r70 = fmaf(r78, r78, r67 * r67);
    r66 = fmaf(r100, r100, r41 * r41);
    r65 = fmaf(r38, r38, r77 * r77);
    r54 = fmaf(r73, r73, r46 * r46);
    WriteSum4<float, float>((float *)inout_shared, r70, r66, r65, r54);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r54 = fmaf(r82, r82, r61 * r61);
    r65 = fmaf(r50, r50, r84 * r84);
    WriteSum2<float, float>((float *)inout_shared, r54, r65);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r65 = fmaf(r78, r100, r67 * r41);
    r54 = fmaf(r67, r77, r78 * r38);
    r66 = fmaf(r78, r73, r67 * r46);
    r70 = fmaf(r78, r82, r67 * r61);
    WriteSum4<float, float>((float *)inout_shared, r65, r54, r66, r70);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r67 = fmaf(r67, r50, r78 * r84);
    r78 = fmaf(r100, r38, r41 * r77);
    r70 = fmaf(r41, r46, r100 * r73);
    r66 = fmaf(r41, r61, r100 * r82);
    WriteSum4<float, float>((float *)inout_shared, r67, r78, r70, r66);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r100 = fmaf(r100, r84, r41 * r50);
    r41 = fmaf(r77, r46, r38 * r73);
    r66 = fmaf(r38, r82, r77 * r61);
    r38 = fmaf(r38, r84, r77 * r50);
    WriteSum4<float, float>((float *)inout_shared, r100, r41, r66, r38);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r38 = fmaf(r46, r61, r73 * r82);
    r73 = fmaf(r73, r84, r46 * r50);
    r84 = fmaf(r82, r84, r61 * r50);
    WriteSum3<float, float>((float *)inout_shared, r38, r73, r84);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r84 = r26 * r0;
    r84 = r84 * r63;
    r73 = r33 * r0;
    r73 = r73 * r63;
    r38 = r35 * r62;
    r38 = r38 * r56;
    r82 = r35 * r62;
    r82 = r82 * r1;
    WriteIdx4<1024, float, float, float4>(
        out_focal_and_extra_jac, 0 * out_focal_and_extra_jac_num_alloc,
        global_thread_idx, r84, r73, r38, r82);
    r82 = r58 * r58;
    r38 = r0 * r82;
    r73 = r62 * r38;
    r73 = r73 * r56;
    r84 = r62 * r38;
    r84 = r84 * r1;
    r50 = r62 * r56;
    r61 = r35 * r35;
    r46 = r0 * r61;
    r50 = r50 * r46;
    r66 = r62 * r1;
    r66 = r66 * r46;
    WriteIdx4<1024, float, float, float4>(
        out_focal_and_extra_jac, 4 * out_focal_and_extra_jac_num_alloc,
        global_thread_idx, r73, r84, r50, r66);
    r66 = r62 * r56;
    r50 = r82 * r82;
    r84 = r0 * r50;
    r66 = r66 * r84;
    r73 = r62 * r1;
    r73 = r73 * r84;
    WriteIdx2<1024, float, float, float2>(out_focal_and_extra_jac,
                                          8 * out_focal_and_extra_jac_num_alloc,
                                          global_thread_idx, r66, r73);
    r73 = r4 * r26;
    r73 = r73 * r0;
    r73 = r73 * r2;
    r73 = r73 * r63;
    r66 = r33 * r0;
    r66 = r66 * r63;
    r66 = r66 * r3;
    r63 = r62 * r1;
    r63 = r63 * r3;
    r3 = r4 * r2;
    r3 = r3 * r35;
    r3 = r3 * r62;
    r3 = fmaf(r56, r3, r35 * r63);
    r35 = r4 * r2;
    r35 = r35 * r62;
    r35 = r35 * r38;
    r35 = fmaf(r56, r35, r38 * r63);
    WriteSum4<float, float>((float *)inout_shared, r73, r66, r3, r35);
  };
  FlushSumShared<4, float>(out_focal_and_extra_njtr,
                           0 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r35 = r4 * r2;
    r35 = r35 * r62;
    r35 = r35 * r56;
    r35 = fmaf(r46, r35, r46 * r63);
    r46 = r4 * r2;
    r46 = r46 * r62;
    r46 = r46 * r56;
    r46 = fmaf(r84, r46, r84 * r63);
    WriteSum2<float, float>((float *)inout_shared, r35, r46);
  };
  FlushSumShared<2, float>(out_focal_and_extra_njtr,
                           4 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r46 = r26 * r26;
    r48 = 1.0 / r48;
    r48 = r28 * r48;
    r46 = r46 * r11;
    r46 = r46 * r11;
    r46 = r46 * r58;
    r46 = r46 * r48;
    r28 = r33 * r33;
    r28 = r28 * r11;
    r28 = r28 * r11;
    r28 = r28 * r58;
    r28 = r28 * r48;
    r58 = r61 * r48;
    r35 = r53 * r81;
    r63 = r61 * r48;
    r84 = r52 * r87;
    r63 = fmaf(r84, r63, r35 * r58);
    r38 = r38 * r38;
    r38 = r48 * r38;
    r58 = fmaf(r38, r84, r38 * r35);
    WriteSum4<float, float>((float *)inout_shared, r46, r28, r63, r58);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_diag,
                           0 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r63 = r0 * r0;
    r28 = r0 * r0;
    r28 = r28 * r38;
    r63 = r63 * r28;
    r46 = fmaf(r84, r63, r35 * r63);
    r62 = r0 * r0;
    r3 = r0 * r0;
    r3 = r3 * r63;
    r62 = r62 * r3;
    r62 = fmaf(r84, r62, r35 * r62);
    WriteSum2<float, float>((float *)inout_shared, r46, r62);
  };
  FlushSumShared<2, float>(out_focal_and_extra_precond_diag,
                           4 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r62 = 0.00000000000000000e+00;
    r63 = r11 * r82;
    r63 = r63 * r48;
    r63 = r63 * r87;
    r66 = r11 * r61;
    r66 = r66 * r48;
    r73 = r87 * r66;
    r41 = r11 * r50;
    r41 = r41 * r48;
    r41 = r41 * r87;
    WriteSum4<float, float>((float *)inout_shared, r62, r63, r73, r41);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           0 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r87 = r11 * r87;
    r87 = r87 * r38;
    r82 = r11 * r82;
    r82 = r82 * r48;
    r82 = r82 * r81;
    r66 = r81 * r66;
    r41 = r11 * r50;
    r41 = r41 * r48;
    r41 = r41 * r81;
    WriteSum4<float, float>((float *)inout_shared, r87, r82, r66, r41);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           4 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r81 = r11 * r81;
    r81 = r81 * r38;
    r38 = r50 * r48;
    r11 = r50 * r48;
    r11 = fmaf(r84, r11, r35 * r38);
    r28 = fmaf(r28, r84, r28 * r35);
    WriteSum4<float, float>((float *)inout_shared, r81, r11, r58, r28);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           8 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r3 = fmaf(r84, r3, r35 * r3);
    WriteSum3<float, float>((float *)inout_shared, r28, r46, r3);
  };
  FlushSumShared<3, float>(out_focal_and_extra_precond_tril,
                           12 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc,
    SharedIndex *focal_and_extra_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
    float *principal_point, unsigned int principal_point_num_alloc,
    float *point, unsigned int point_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr,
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
  OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPointResJacFirstKernel<<<
      n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, sensor_from_rig_indices,
      focal_and_extra, focal_and_extra_num_alloc, focal_and_extra_indices,
      pixel, pixel_num_alloc, pose, pose_num_alloc, principal_point,
      principal_point_num_alloc, point, point_num_alloc, out_res,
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
      out_focal_and_extra_precond_tril_num_alloc, problem_size);
}

} // namespace caspar