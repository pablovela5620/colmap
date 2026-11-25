#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_split_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeSplitFixedPrincipalPointFixedPointResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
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
      r91, r92, r93;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(principal_point,
                                         0 * principal_point_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r2 = fmaf(r2, r4, r0);
    r0 = 9.99999999999999955e-07;
    ReadIdx3<1024, float, float, float4>(sensor_from_rig,
                                         4 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r5, r6, r7);
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r8, r9, r10);
    r11 = 1.00000000000000000e+00;
    r12 = -2.00000000000000000e+00;
  };
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r13, r14, r15,
                       r16);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig,
                                         0 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r17, r18, r19, r20);
    r21 = r15 * r20;
    r22 = r14 * r17;
    r23 = r21 + r22;
    r24 = r16 * r19;
    r25 = r13 * r18;
    r23 = r23 + r24;
    r23 = fmaf(r4, r25, r23);
    r26 = r12 * r23;
    r26 = r26 * r23;
    r27 = r11 + r26;
    r28 = r15 * r17;
    r28 = fmaf(r4, r28, r14 * r20);
    r28 = fmaf(r16, r18, r28);
    r28 = fmaf(r13, r19, r28);
    r29 = r12 * r28;
    r29 = r29 * r28;
    r27 = r27 + r29;
    r27 = fmaf(r8, r27, r5);
    r5 = 2.00000000000000000e+00;
    r30 = r5 * r28;
    r31 = fmaf(r16, r17, r13 * r20);
    r32 = r14 * r19;
    r31 = fmaf(r4, r32, r31);
    r31 = fmaf(r15, r18, r31);
    r30 = r30 * r31;
    r32 = fmaf(r14, r18, r13 * r17);
    r32 = fmaf(r15, r19, r32);
    r32 = fmaf(r4, r32, r16 * r20);
    r33 = r12 * r32;
    r34 = fmaf(r23, r33, r30);
    r35 = r23 * r5;
    r35 = r35 * r31;
    r36 = r5 * r28;
    r36 = fmaf(r32, r36, r35);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r37, r38, r39);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r40 = r17 * r19;
    r40 = r40 * r5;
    r41 = r18 * r20;
    r41 = fmaf(r5, r41, r40);
    r42 = r19 * r20;
    r43 = r17 * r18;
    r43 = r43 * r5;
    r42 = fmaf(r12, r42, r43);
    r44 = r19 * r19;
    r44 = r44 * r12;
    r45 = r18 * r18;
    r45 = fmaf(r12, r45, r11);
    r46 = r44 + r45;
    r27 = fmaf(r9, r34, r27);
    r27 = fmaf(r10, r36, r27);
    r27 = fmaf(r39, r41, r27);
    r27 = fmaf(r38, r42, r27);
    r27 = fmaf(r37, r46, r27);
    r36 = r27 * r27;
    r34 = fmaf(r27, r27, r0);
    r47 = r23 * r5;
    r47 = fmaf(r32, r47, r30);
    r47 = fmaf(r8, r47, r6);
    r6 = r19 * r20;
    r6 = fmaf(r5, r6, r43);
    r44 = r11 + r44;
    r43 = r17 * r17;
    r43 = r43 * r12;
    r44 = r44 + r43;
    r30 = r18 * r19;
    r30 = r30 * r5;
    r48 = r17 * r20;
    r48 = fmaf(r12, r48, r30);
    r49 = r23 * r5;
    r49 = r49 * r28;
    r50 = fmaf(r31, r33, r49);
    r26 = r11 + r26;
    r51 = r12 * r31;
    r51 = r51 * r31;
    r26 = r26 + r51;
    r47 = fmaf(r37, r6, r47);
    r47 = fmaf(r38, r44, r47);
    r47 = fmaf(r39, r48, r47);
    r47 = fmaf(r10, r50, r47);
    r47 = fmaf(r9, r26, r47);
    r35 = fmaf(r28, r33, r35);
    r35 = fmaf(r8, r35, r7);
    r7 = r18 * r20;
    r7 = fmaf(r12, r7, r40);
    r45 = r43 + r45;
    r43 = r17 * r20;
    r43 = fmaf(r5, r43, r30);
    r30 = r5 * r31;
    r30 = fmaf(r32, r30, r49);
    r29 = r11 + r29;
    r29 = r29 + r51;
    r35 = fmaf(r37, r7, r35);
    r35 = fmaf(r39, r45, r35);
    r35 = fmaf(r38, r43, r35);
    r35 = fmaf(r9, r30, r35);
    r35 = fmaf(r10, r29, r35);
    r34 = fmaf(r47, r47, r34);
    r34 = fmaf(r35, r35, r34);
    r29 = 1.0 / r34;
    r36 = fmaf(r29, r36, r0);
    r30 = r47 * r47;
    r36 = fmaf(r29, r30, r36);
    r30 = sqrtf(r36);
    r38 = rsqrtf(r34);
    r39 = r35 * r38;
    r0 = copysignf(r0, r39);
    r39 = r0 + r39;
    r0 = atan2f(r30, r39);
  };
  LoadShared<4, float, float>(focal_and_extra, 0 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r37,
                       r51, r49, r40);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r26 = r37 * r27;
    r50 = r0 * r26;
    r52 = r0 * r0;
  };
  LoadShared<2, float, float>(focal_and_extra, 4 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r53,
                       r54);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r53 = fmaf(r54, r52, r53);
    r40 = fmaf(r53, r52, r40);
    r49 = fmaf(r40, r52, r49);
    r11 = fmaf(r49, r52, r11);
    r55 = rsqrtf(r36);
    r56 = r38 * r55;
    r57 = r11 * r56;
    r2 = fmaf(r57, r50, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r51 * r47;
    r50 = r0 * r1;
    r3 = fmaf(r57, r50, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r50 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r50 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r50 = r37 * r0;
    r58 = r5 * r32;
    r59 = 5.00000000000000000e-01;
    r60 = fmaf(r59, r22, r59 * r21);
    r61 = -5.00000000000000000e-01;
    r60 = fmaf(r61, r25, r60);
    r60 = fmaf(r59, r24, r60);
    r62 = r13 * r20;
    r63 = r16 * r17;
    r63 = fmaf(r61, r63, r61 * r62);
    r62 = r15 * r18;
    r63 = fmaf(r61, r62, r63);
    r64 = r14 * r19;
    r63 = fmaf(r59, r64, r63);
    r64 = r28 * r63;
    r58 = fmaf(r5, r64, r60 * r58);
    r62 = r5 * r31;
    r65 = r14 * r20;
    r66 = r15 * r17;
    r66 = fmaf(r59, r66, r61 * r65);
    r65 = r16 * r18;
    r66 = fmaf(r61, r65, r66);
    r67 = r13 * r19;
    r66 = fmaf(r61, r67, r66);
    r67 = r23 * r5;
    r65 = r16 * r20;
    r68 = r13 * r17;
    r68 = fmaf(r61, r68, r59 * r65);
    r65 = r14 * r18;
    r68 = fmaf(r61, r65, r68);
    r69 = r15 * r19;
    r68 = fmaf(r61, r69, r68);
    r67 = r67 * r68;
    r62 = fmaf(r66, r62, r67);
    r58 = r58 + r62;
    r69 = r5 * r28;
    r69 = r69 * r68;
    r65 = r5 * r31;
    r65 = r65 * r60;
    r70 = r69 + r65;
    r71 = r12 * r23;
    r70 = fmaf(r63, r71, r70);
    r70 = fmaf(r66, r33, r70);
    r70 = fmaf(r9, r70, r10 * r58);
    r58 = r28 * r60;
    r71 = -4.00000000000000000e+00;
    r58 = r58 * r71;
    r72 = r23 * r66;
    r73 = r71 * r72;
    r74 = r58 + r73;
    r70 = fmaf(r8, r74, r70);
    r50 = r50 * r70;
    r74 = r59 * r55;
    r75 = 1.0 / r39;
    r74 = r74 * r75;
    r75 = r27 * r27;
    r76 = r5 * r27;
    r77 = r5 * r47;
    r78 = r12 * r31;
    r79 = r68 * r33;
    r78 = fmaf(r63, r78, r79);
    r80 = r5 * r28;
    r80 = r80 * r66;
    r81 = r23 * r5;
    r81 = fmaf(r60, r81, r80);
    r78 = r78 + r81;
    r82 = r31 * r71;
    r83 = r68 * r82;
    r73 = r73 + r83;
    r73 = fmaf(r9, r73, r10 * r78);
    r78 = r5 * r32;
    r78 = fmaf(r66, r78, r65);
    r65 = r23 * r5;
    r65 = fmaf(r63, r65, r69);
    r78 = r78 + r65;
    r73 = fmaf(r8, r78, r73);
    r77 = fmaf(r73, r77, r70 * r76);
    r76 = r5 * r35;
    r78 = r5 * r31;
    r78 = r78 * r63;
    r69 = r5 * r32;
    r69 = r69 * r68;
    r84 = r78 + r69;
    r81 = r81 + r84;
    r60 = fmaf(r60, r33, r12 * r64);
    r60 = r60 + r62;
    r60 = fmaf(r8, r60, r9 * r81);
    r83 = r58 + r83;
    r60 = fmaf(r10, r83, r60);
    r77 = fmaf(r60, r76, r77);
    r76 = r34 * r34;
    r83 = 1.0 / r76;
    r83 = r4 * r83;
    r58 = r77 * r83;
    r81 = r5 * r47;
    r81 = r81 * r73;
    r81 = fmaf(r29, r81, r58 * r75);
    r75 = r47 * r47;
    r81 = fmaf(r58, r75, r81);
    r58 = r5 * r27;
    r58 = r58 * r70;
    r81 = fmaf(r29, r58, r81);
    r30 = r4 * r30;
    r39 = r39 * r39;
    r58 = 1.0 / r39;
    r30 = r30 * r58;
    r58 = r35 * r77;
    r76 = r34 * r76;
    r76 = rsqrtf(r76);
    r76 = r61 * r76;
    r60 = fmaf(r60, r38, r76 * r58);
    r60 = fmaf(r60, r30, r81 * r74);
    r58 = r60 * r26;
    r34 = r39 + r36;
    r34 = 1.0 / r34;
    r39 = r34 * r39;
    r58 = r58 * r39;
    r58 = fmaf(r57, r58, r57 * r50);
    r50 = r81 * r26;
    r34 = r61 * r0;
    r75 = r36 * r36;
    r75 = r36 * r75;
    r75 = rsqrtf(r75);
    r34 = r34 * r11;
    r34 = r34 * r38;
    r34 = r34 * r75;
    r58 = fmaf(r34, r50, r58);
    r75 = r0 * r52;
    r54 = r54 * r75;
    r70 = r5 * r39;
    r54 = r54 * r70;
    r85 = r0 * r53;
    r85 = r85 * r60;
    r85 = fmaf(r70, r85, r60 * r54);
    r86 = r0 * r40;
    r86 = r86 * r60;
    r86 = fmaf(r70, r86, r85 * r52);
    r85 = r0 * r49;
    r85 = r85 * r60;
    r85 = fmaf(r70, r85, r86 * r52);
    r86 = r0 * r85;
    r86 = r86 * r56;
    r58 = fmaf(r26, r86, r58);
    r87 = r77 * r26;
    r88 = r0 * r11;
    r88 = r88 * r55;
    r88 = r88 * r76;
    r58 = fmaf(r88, r87, r58);
    r87 = r77 * r1;
    r86 = r0 * r85;
    r86 = r86 * r56;
    r86 = fmaf(r1, r86, r88 * r87);
    r87 = r81 * r1;
    r86 = fmaf(r34, r87, r86);
    r50 = r51 * r0;
    r50 = r50 * r73;
    r86 = fmaf(r57, r50, r86);
    r73 = r60 * r1;
    r73 = r73 * r39;
    r86 = fmaf(r57, r73, r86);
    r73 = r37 * r0;
    r69 = r80 + r69;
    r80 = r23 * r5;
    r22 = fmaf(r61, r22, r61 * r21);
    r22 = fmaf(r59, r25, r22);
    r22 = fmaf(r61, r24, r22);
    r80 = r80 * r22;
    r24 = r5 * r31;
    r25 = r13 * r20;
    r21 = r16 * r17;
    r21 = fmaf(r59, r21, r59 * r25);
    r25 = r15 * r18;
    r21 = fmaf(r59, r25, r21);
    r50 = r14 * r19;
    r21 = fmaf(r61, r50, r21);
    r24 = fmaf(r21, r24, r80);
    r69 = r69 + r24;
    r50 = r28 * r68;
    r50 = r50 * r71;
    r25 = r23 * r71;
    r25 = r25 * r21;
    r87 = r50 + r25;
    r87 = fmaf(r8, r87, r10 * r69);
    r69 = fmaf(r21, r33, r12 * r72);
    r55 = r5 * r31;
    r55 = r55 * r68;
    r89 = r5 * r28;
    r89 = fmaf(r22, r89, r55);
    r69 = r69 + r89;
    r87 = fmaf(r9, r69, r87);
    r73 = r73 * r87;
    r69 = r5 * r27;
    r69 = r69 * r87;
    r90 = r47 * r47;
    r91 = r5 * r47;
    r92 = r12 * r31;
    r92 = fmaf(r66, r92, r67);
    r67 = r5 * r28;
    r67 = r67 * r21;
    r92 = r92 + r67;
    r92 = fmaf(r22, r33, r92);
    r93 = r5 * r32;
    r72 = fmaf(r5, r72, r21 * r93);
    r72 = r72 + r89;
    r72 = fmaf(r8, r72, r10 * r92);
    r92 = r22 * r82;
    r25 = r25 + r92;
    r72 = fmaf(r9, r25, r72);
    r25 = r5 * r27;
    r25 = fmaf(r87, r25, r72 * r91);
    r91 = r5 * r35;
    r87 = r12 * r28;
    r87 = fmaf(r66, r87, r79);
    r87 = r87 + r24;
    r24 = r5 * r32;
    r24 = fmaf(r22, r24, r67);
    r24 = r24 + r62;
    r24 = fmaf(r9, r24, r8 * r87);
    r92 = r50 + r92;
    r24 = fmaf(r10, r92, r24);
    r25 = fmaf(r24, r91, r25);
    r90 = r90 * r25;
    r90 = fmaf(r83, r90, r29 * r69);
    r69 = r5 * r47;
    r69 = r69 * r72;
    r90 = fmaf(r29, r69, r90);
    r91 = r27 * r27;
    r91 = r91 * r25;
    r90 = fmaf(r83, r91, r90);
    r91 = r90 * r26;
    r91 = fmaf(r34, r91, r57 * r73);
    r73 = r35 * r25;
    r73 = fmaf(r76, r73, r24 * r38);
    r73 = fmaf(r90, r74, r73 * r30);
    r24 = r73 * r26;
    r24 = r24 * r39;
    r91 = fmaf(r57, r24, r91);
    r69 = r0 * r49;
    r69 = r69 * r73;
    r92 = r0 * r53;
    r92 = r92 * r73;
    r92 = fmaf(r70, r92, r73 * r54);
    r50 = r0 * r40;
    r50 = r50 * r73;
    r50 = fmaf(r70, r50, r92 * r52);
    r50 = fmaf(r50, r52, r70 * r69);
    r69 = r0 * r50;
    r69 = r69 * r56;
    r91 = fmaf(r26, r69, r91);
    r92 = r25 * r26;
    r91 = fmaf(r88, r92, r91);
    r92 = r25 * r1;
    r69 = r73 * r1;
    r69 = r69 * r39;
    r69 = fmaf(r57, r69, r88 * r92);
    r92 = r51 * r0;
    r92 = r92 * r72;
    r69 = fmaf(r57, r92, r69);
    r72 = r90 * r1;
    r69 = fmaf(r34, r72, r69);
    r24 = r0 * r50;
    r24 = r24 * r56;
    r69 = fmaf(r1, r24, r69);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r58, r86,
        r91, r69);
    r24 = r0 * r53;
    r72 = r47 * r47;
    r92 = r5 * r35;
    r87 = r14 * r20;
    r62 = r15 * r17;
    r62 = fmaf(r61, r62, r59 * r87);
    r87 = r16 * r18;
    r62 = fmaf(r59, r87, r62);
    r61 = r13 * r19;
    r62 = fmaf(r59, r61, r62);
    r82 = r62 * r82;
    r64 = r71 * r64;
    r61 = r82 + r64;
    r87 = r23 * r5;
    r87 = r87 * r62;
    r55 = r55 + r87;
    r59 = r12 * r28;
    r55 = fmaf(r22, r59, r55);
    r55 = fmaf(r63, r33, r55);
    r55 = fmaf(r8, r55, r10 * r61);
    r61 = r5 * r31;
    r59 = r5 * r32;
    r59 = fmaf(r62, r59, r22 * r61);
    r59 = r59 + r65;
    r55 = fmaf(r9, r59, r55);
    r59 = r5 * r47;
    r61 = r5 * r28;
    r61 = r61 * r62;
    r80 = r80 + r61;
    r80 = r80 + r84;
    r84 = r12 * r31;
    r33 = fmaf(r62, r33, r22 * r84);
    r33 = r33 + r65;
    r33 = fmaf(r10, r33, r8 * r80);
    r68 = r23 * r68;
    r68 = r68 * r71;
    r82 = r68 + r82;
    r33 = fmaf(r9, r82, r33);
    r59 = fmaf(r33, r59, r55 * r92);
    r92 = r5 * r27;
    r61 = r78 + r61;
    r78 = r12 * r23;
    r61 = fmaf(r22, r78, r61);
    r61 = r61 + r79;
    r64 = r68 + r64;
    r64 = fmaf(r8, r64, r9 * r61);
    r8 = r5 * r32;
    r8 = fmaf(r63, r8, r87);
    r8 = r8 + r89;
    r64 = fmaf(r10, r8, r64);
    r59 = fmaf(r64, r92, r59);
    r72 = r72 * r59;
    r92 = r27 * r27;
    r92 = r92 * r59;
    r92 = fmaf(r83, r92, r83 * r72);
    r72 = r5 * r47;
    r72 = r72 * r33;
    r92 = fmaf(r29, r72, r92);
    r8 = r5 * r27;
    r8 = r8 * r64;
    r92 = fmaf(r29, r8, r92);
    r8 = r35 * r59;
    r55 = fmaf(r55, r38, r76 * r8);
    r55 = fmaf(r55, r30, r92 * r74);
    r24 = r24 * r55;
    r24 = fmaf(r55, r54, r70 * r24);
    r8 = r0 * r40;
    r8 = r8 * r55;
    r8 = fmaf(r70, r8, r24 * r52);
    r24 = r0 * r49;
    r24 = r24 * r55;
    r24 = fmaf(r70, r24, r8 * r52);
    r8 = r0 * r24;
    r8 = r8 * r56;
    r72 = r37 * r0;
    r72 = r72 * r64;
    r72 = fmaf(r57, r72, r26 * r8);
    r55 = r55 * r39;
    r55 = r55 * r57;
    r8 = r92 * r26;
    r72 = fmaf(r34, r8, r72);
    r64 = r59 * r26;
    r72 = fmaf(r88, r64, r72);
    r72 = fmaf(r26, r55, r72);
    r64 = r51 * r0;
    r64 = r64 * r33;
    r33 = r59 * r1;
    r33 = fmaf(r88, r33, r57 * r64);
    r64 = r92 * r1;
    r33 = fmaf(r34, r64, r33);
    r8 = r0 * r24;
    r8 = r8 * r56;
    r33 = fmaf(r1, r8, r33);
    r33 = fmaf(r1, r55, r33);
    r8 = r5 * r46;
    r64 = r5 * r6;
    r64 = fmaf(r47, r64, r27 * r8);
    r8 = r5 * r7;
    r64 = fmaf(r35, r8, r64);
    r8 = r35 * r64;
    r8 = fmaf(r7, r38, r76 * r8);
    r55 = r47 * r47;
    r55 = r55 * r64;
    r10 = r5 * r46;
    r10 = r10 * r27;
    r10 = fmaf(r29, r10, r83 * r55);
    r55 = r27 * r27;
    r55 = r55 * r64;
    r10 = fmaf(r83, r55, r10);
    r89 = r5 * r6;
    r89 = r89 * r47;
    r10 = fmaf(r29, r89, r10);
    r8 = fmaf(r10, r74, r8 * r30);
    r89 = r8 * r26;
    r89 = r89 * r39;
    r55 = r10 * r26;
    r55 = fmaf(r34, r55, r57 * r89);
    r89 = r0 * r40;
    r89 = r89 * r8;
    r87 = r0 * r53;
    r87 = r87 * r8;
    r87 = fmaf(r70, r87, r8 * r54);
    r87 = fmaf(r87, r52, r70 * r89);
    r89 = r0 * r49;
    r89 = r89 * r8;
    r89 = fmaf(r70, r89, r87 * r52);
    r87 = r0 * r89;
    r87 = r87 * r56;
    r55 = fmaf(r26, r87, r55);
    r63 = r64 * r26;
    r55 = fmaf(r88, r63, r55);
    r61 = r37 * r46;
    r61 = r61 * r0;
    r55 = fmaf(r57, r61, r55);
    r61 = r8 * r1;
    r61 = r61 * r39;
    r63 = r10 * r1;
    r63 = fmaf(r34, r63, r57 * r61);
    r61 = r64 * r1;
    r63 = fmaf(r88, r61, r63);
    r87 = r0 * r89;
    r87 = r87 * r56;
    r63 = fmaf(r1, r87, r63);
    r9 = r51 * r6;
    r9 = r9 * r0;
    r63 = fmaf(r57, r9, r63);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r72, r33,
        r55, r63);
    r9 = r47 * r47;
    r87 = r5 * r42;
    r61 = r5 * r44;
    r61 = fmaf(r47, r61, r27 * r87);
    r87 = r5 * r43;
    r61 = fmaf(r35, r87, r61);
    r9 = r9 * r61;
    r87 = r5 * r42;
    r87 = r87 * r27;
    r87 = fmaf(r29, r87, r83 * r9);
    r9 = r5 * r44;
    r9 = r9 * r47;
    r87 = fmaf(r29, r9, r87);
    r68 = r27 * r27;
    r68 = r68 * r61;
    r87 = fmaf(r83, r68, r87);
    r68 = r87 * r34;
    r9 = r35 * r61;
    r9 = fmaf(r43, r38, r76 * r9);
    r9 = fmaf(r9, r30, r87 * r74);
    r87 = r9 * r26;
    r87 = r87 * r39;
    r87 = fmaf(r57, r87, r26 * r68);
    r79 = r61 * r26;
    r87 = fmaf(r88, r79, r87);
    r78 = r37 * r42;
    r78 = r78 * r0;
    r87 = fmaf(r57, r78, r87);
    r22 = r0 * r49;
    r22 = r22 * r9;
    r82 = r0 * r40;
    r82 = r82 * r9;
    r71 = r0 * r53;
    r71 = r71 * r9;
    r71 = fmaf(r9, r54, r70 * r71);
    r71 = fmaf(r71, r52, r70 * r82);
    r71 = fmaf(r71, r52, r70 * r22);
    r22 = r0 * r71;
    r22 = r22 * r56;
    r87 = fmaf(r26, r22, r87);
    r22 = r51 * r44;
    r22 = r22 * r0;
    r78 = r61 * r1;
    r78 = fmaf(r88, r78, r57 * r22);
    r22 = r9 * r1;
    r22 = r22 * r39;
    r78 = fmaf(r57, r22, r78);
    r79 = r0 * r71;
    r79 = r79 * r56;
    r78 = fmaf(r1, r79, r78);
    r78 = fmaf(r1, r68, r78);
    r79 = r37 * r41;
    r79 = r79 * r0;
    r68 = r27 * r27;
    r22 = r5 * r41;
    r82 = r5 * r48;
    r82 = fmaf(r47, r82, r27 * r22);
    r22 = r5 * r45;
    r82 = fmaf(r35, r22, r82);
    r68 = r68 * r82;
    r22 = r47 * r47;
    r22 = r22 * r82;
    r22 = fmaf(r83, r22, r83 * r68);
    r68 = r5 * r41;
    r68 = r68 * r27;
    r22 = fmaf(r29, r68, r22);
    r83 = r5 * r48;
    r83 = r83 * r47;
    r22 = fmaf(r29, r83, r22);
    r83 = r22 * r26;
    r83 = fmaf(r34, r83, r57 * r79);
    r79 = r35 * r82;
    r38 = fmaf(r45, r38, r76 * r79);
    r30 = fmaf(r38, r30, r22 * r74);
    r38 = r30 * r26;
    r38 = r38 * r39;
    r83 = fmaf(r57, r38, r83);
    r74 = r0 * r49;
    r74 = r74 * r30;
    r79 = r0 * r40;
    r79 = r79 * r30;
    r76 = r0 * r53;
    r76 = r76 * r30;
    r76 = fmaf(r70, r76, r30 * r54);
    r76 = fmaf(r76, r52, r70 * r79);
    r76 = fmaf(r76, r52, r70 * r74);
    r74 = r0 * r76;
    r74 = r74 * r56;
    r83 = fmaf(r26, r74, r83);
    r88 = r82 * r88;
    r83 = fmaf(r26, r88, r83);
    r74 = r51 * r48;
    r74 = r74 * r0;
    r38 = r22 * r1;
    r38 = fmaf(r34, r38, r57 * r74);
    r74 = r0 * r76;
    r74 = r74 * r56;
    r38 = fmaf(r1, r74, r38);
    r34 = r30 * r1;
    r34 = r34 * r39;
    r38 = fmaf(r57, r34, r38);
    r38 = fmaf(r1, r88, r38);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r87, r78,
        r83, r38);
    r34 = r4 * r3;
    r74 = r4 * r2;
    r74 = fmaf(r58, r74, r86 * r34);
    r34 = r4 * r3;
    r88 = r4 * r2;
    r88 = fmaf(r91, r88, r69 * r34);
    r34 = r4 * r2;
    r39 = r4 * r3;
    r39 = fmaf(r33, r39, r72 * r34);
    r34 = r4 * r3;
    r70 = r4 * r2;
    r70 = fmaf(r55, r70, r63 * r34);
    WriteSum4<float, float>((float *)inout_shared, r74, r88, r39, r70);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r70 = r4 * r2;
    r39 = r4 * r3;
    r39 = fmaf(r78, r39, r87 * r70);
    r70 = r4 * r3;
    r88 = r4 * r2;
    r88 = fmaf(r83, r88, r38 * r70);
    WriteSum2<float, float>((float *)inout_shared, r39, r88);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r88 = fmaf(r58, r58, r86 * r86);
    r39 = fmaf(r91, r91, r69 * r69);
    r70 = fmaf(r72, r72, r33 * r33);
    r74 = fmaf(r55, r55, r63 * r63);
    WriteSum4<float, float>((float *)inout_shared, r88, r39, r70, r74);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r74 = fmaf(r87, r87, r78 * r78);
    r70 = fmaf(r38, r38, r83 * r83);
    WriteSum2<float, float>((float *)inout_shared, r74, r70);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r70 = fmaf(r58, r91, r86 * r69);
    r74 = fmaf(r86, r33, r58 * r72);
    r39 = fmaf(r58, r55, r86 * r63);
    r88 = fmaf(r86, r78, r58 * r87);
    WriteSum4<float, float>((float *)inout_shared, r70, r74, r39, r88);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r86 = fmaf(r86, r38, r58 * r83);
    r58 = fmaf(r91, r72, r69 * r33);
    r88 = fmaf(r91, r55, r69 * r63);
    r39 = fmaf(r69, r78, r91 * r87);
    WriteSum4<float, float>((float *)inout_shared, r86, r58, r88, r39);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r69 = fmaf(r69, r38, r91 * r83);
    r91 = fmaf(r72, r55, r33 * r63);
    r39 = fmaf(r72, r87, r33 * r78);
    r72 = fmaf(r72, r83, r33 * r38);
    WriteSum4<float, float>((float *)inout_shared, r69, r91, r39, r72);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r72 = fmaf(r63, r78, r55 * r87);
    r55 = fmaf(r55, r83, r63 * r38);
    r83 = fmaf(r87, r83, r78 * r38);
    WriteSum3<float, float>((float *)inout_shared, r72, r55, r83);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r83 = r27 * r0;
    r83 = r83 * r57;
    r55 = r47 * r0;
    r55 = r55 * r57;
    r72 = r75 * r56;
    r72 = r72 * r26;
    r87 = r75 * r56;
    r87 = r87 * r1;
    WriteIdx4<1024, float, float, float4>(
        out_focal_and_extra_jac, 0 * out_focal_and_extra_jac_num_alloc,
        global_thread_idx, r83, r55, r72, r87);
    r87 = r52 * r52;
    r72 = r0 * r87;
    r55 = r56 * r72;
    r55 = r55 * r26;
    r83 = r56 * r72;
    r83 = r83 * r1;
    r38 = r56 * r26;
    r78 = r75 * r75;
    r63 = r0 * r78;
    r38 = r38 * r63;
    r39 = r56 * r1;
    r39 = r39 * r63;
    WriteIdx4<1024, float, float, float4>(
        out_focal_and_extra_jac, 4 * out_focal_and_extra_jac_num_alloc,
        global_thread_idx, r55, r83, r38, r39);
    r39 = r56 * r26;
    r38 = r87 * r87;
    r83 = r0 * r38;
    r39 = r39 * r83;
    r55 = r56 * r1;
    r55 = r55 * r83;
    WriteIdx2<1024, float, float, float2>(out_focal_and_extra_jac,
                                          8 * out_focal_and_extra_jac_num_alloc,
                                          global_thread_idx, r39, r55);
    r55 = r4 * r27;
    r55 = r55 * r0;
    r55 = r55 * r2;
    r55 = r55 * r57;
    r39 = r4 * r47;
    r39 = r39 * r0;
    r39 = r39 * r3;
    r39 = r39 * r57;
    r57 = r4 * r3;
    r57 = r57 * r75;
    r57 = r57 * r56;
    r91 = r4 * r2;
    r91 = r91 * r75;
    r91 = r91 * r56;
    r91 = fmaf(r26, r91, r1 * r57);
    r57 = r4 * r3;
    r57 = r57 * r56;
    r57 = r57 * r72;
    r75 = r4 * r2;
    r75 = r75 * r56;
    r75 = r75 * r72;
    r75 = fmaf(r26, r75, r1 * r57);
    WriteSum4<float, float>((float *)inout_shared, r55, r39, r91, r75);
  };
  FlushSumShared<4, float>(out_focal_and_extra_njtr,
                           0 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r75 = r4 * r3;
    r75 = r75 * r56;
    r75 = r75 * r1;
    r91 = r4 * r2;
    r91 = r91 * r56;
    r91 = r91 * r26;
    r91 = fmaf(r63, r91, r63 * r75);
    r75 = r4 * r3;
    r75 = r75 * r56;
    r75 = r75 * r1;
    r63 = r4 * r2;
    r63 = r63 * r56;
    r63 = r63 * r26;
    r63 = fmaf(r83, r63, r83 * r75);
    WriteSum2<float, float>((float *)inout_shared, r91, r63);
  };
  FlushSumShared<2, float>(out_focal_and_extra_njtr,
                           4 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r63 = r27 * r11;
    r36 = 1.0 / r36;
    r36 = r29 * r36;
    r29 = r27 * r36;
    r63 = r63 * r11;
    r63 = r63 * r52;
    r63 = r63 * r29;
    r91 = r47 * r47;
    r91 = r91 * r11;
    r91 = r91 * r11;
    r91 = r91 * r52;
    r91 = r91 * r36;
    r52 = r47 * r1;
    r52 = r52 * r36;
    r36 = r51 * r52;
    r29 = r26 * r29;
    r75 = r37 * r29;
    r83 = fmaf(r78, r75, r78 * r36);
    r72 = r72 * r72;
    r56 = fmaf(r72, r75, r72 * r36);
    WriteSum4<float, float>((float *)inout_shared, r63, r91, r83, r56);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_diag,
                           0 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r83 = r0 * r0;
    r91 = r0 * r0;
    r91 = r91 * r72;
    r83 = r83 * r91;
    r63 = fmaf(r75, r83, r36 * r83);
    r39 = r0 * r0;
    r55 = r0 * r0;
    r55 = r55 * r83;
    r39 = r39 * r55;
    r39 = fmaf(r75, r39, r36 * r39);
    WriteSum2<float, float>((float *)inout_shared, r63, r39);
  };
  FlushSumShared<2, float>(out_focal_and_extra_precond_diag,
                           4 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r39 = 0.00000000000000000e+00;
    r87 = r11 * r87;
    r83 = r29 * r87;
    r57 = r11 * r78;
    r57 = r57 * r29;
    r69 = r11 * r38;
    r69 = r69 * r29;
    WriteSum4<float, float>((float *)inout_shared, r39, r83, r57, r69);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           0 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r69 = r11 * r72;
    r69 = r69 * r29;
    r87 = r52 * r87;
    r78 = r11 * r78;
    r78 = r78 * r52;
    r29 = r11 * r38;
    r29 = r29 * r52;
    WriteSum4<float, float>((float *)inout_shared, r69, r87, r78, r29);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           4 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r72 = r11 * r72;
    r72 = r72 * r52;
    r38 = fmaf(r38, r75, r38 * r36);
    r91 = fmaf(r91, r75, r91 * r36);
    WriteSum4<float, float>((float *)inout_shared, r72, r38, r56, r91);
  };
  FlushSumShared<4, float>(out_focal_and_extra_precond_tril,
                           8 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r55 = fmaf(r75, r55, r36 * r55);
    WriteSum3<float, float>((float *)inout_shared, r91, r63, r55);
  };
  FlushSumShared<3, float>(out_focal_and_extra_precond_tril,
                           12 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeSplitFixedPrincipalPointFixedPointResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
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
  OpencvFisheyeSplitFixedPrincipalPointFixedPointResJacFirstKernel<<<n_blocks,
                                                                     1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, focal_and_extra, focal_and_extra_num_alloc,
      focal_and_extra_indices, pixel, pixel_num_alloc, principal_point,
      principal_point_num_alloc, point, point_num_alloc, out_res,
      out_res_num_alloc, out_rTr, out_pose_jac, out_pose_jac_num_alloc,
      out_pose_njtr, out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, out_focal_and_extra_jac,
      out_focal_and_extra_jac_num_alloc, out_focal_and_extra_njtr,
      out_focal_and_extra_njtr_num_alloc, out_focal_and_extra_precond_diag,
      out_focal_and_extra_precond_diag_num_alloc,
      out_focal_and_extra_precond_tril,
      out_focal_and_extra_precond_tril_num_alloc, problem_size);
}

} // namespace caspar