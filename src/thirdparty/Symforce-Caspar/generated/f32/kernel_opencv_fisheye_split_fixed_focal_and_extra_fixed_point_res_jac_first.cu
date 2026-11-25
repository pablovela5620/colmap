#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_split_fixed_focal_and_extra_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeSplitFixedFocalAndExtraFixedPointResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *principal_point, unsigned int principal_point_num_alloc,
        SharedIndex *principal_point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc, float *point,
        unsigned int point_num_alloc, float *out_res,
        unsigned int out_res_num_alloc, float *const out_rTr,
        float *out_pose_jac, unsigned int out_pose_jac_num_alloc,
        float *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
        float *const out_pose_precond_diag,
        unsigned int out_pose_precond_diag_num_alloc,
        float *const out_pose_precond_tril,
        unsigned int out_pose_precond_tril_num_alloc,
        float *out_principal_point_jac,
        unsigned int out_principal_point_jac_num_alloc,
        float *const out_principal_point_njtr,
        unsigned int out_principal_point_njtr_num_alloc,
        float *const out_principal_point_precond_diag,
        unsigned int out_principal_point_precond_diag_num_alloc,
        float *const out_principal_point_precond_tril,
        unsigned int out_principal_point_precond_tril_num_alloc,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

  __shared__ SharedIndex pose_indices_loc[1024];
  pose_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? pose_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ SharedIndex principal_point_indices_loc[1024];
  principal_point_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? principal_point_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ float out_rTr_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75,
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90,
      r91, r92, r93, r94, r95, r96, r97, r98;
  LoadShared<2, float, float>(principal_point, 0 * principal_point_num_alloc,
                              principal_point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       principal_point_indices_loc[threadIdx.x].target, r0, r1);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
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
    r37 = r0 * r0;
    ReadIdx4<1024, float, float, float4>(focal_and_extra,
                                         0 * focal_and_extra_num_alloc,
                                         global_thread_idx, r51, r49, r40, r26);
    r50 = r0 * r0;
    r52 = r0 * r0;
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         4 * focal_and_extra_num_alloc,
                                         global_thread_idx, r53, r54);
    r55 = r54 * r0;
    r55 = fmaf(r0, r55, r53);
    r52 = fmaf(r55, r52, r26);
    r50 = fmaf(r52, r50, r40);
    r37 = fmaf(r50, r37, r11);
    r40 = r0 * r37;
    r26 = rsqrtf(r36);
    r53 = r38 * r26;
    r56 = r51 * r27;
    r57 = r53 * r56;
    r2 = fmaf(r40, r57, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r40 * r53;
    r58 = r49 * r47;
    r3 = fmaf(r58, r1, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r1 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r1 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r1 = r5 * r32;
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
    r1 = fmaf(r5, r64, r60 * r1);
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
    r1 = r1 + r62;
    r69 = r5 * r28;
    r69 = r69 * r68;
    r65 = r5 * r31;
    r65 = r65 * r60;
    r70 = r69 + r65;
    r71 = r12 * r23;
    r70 = fmaf(r63, r71, r70);
    r70 = fmaf(r66, r33, r70);
    r70 = fmaf(r9, r70, r10 * r1);
    r1 = r28 * r60;
    r71 = -4.00000000000000000e+00;
    r1 = r1 * r71;
    r72 = r23 * r66;
    r73 = r71 * r72;
    r74 = r1 + r73;
    r70 = fmaf(r8, r74, r70);
    r74 = r51 * r70;
    r74 = r74 * r40;
    r75 = r59 * r26;
    r76 = 1.0 / r39;
    r75 = r75 * r76;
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
    r83 = r1 + r83;
    r60 = fmaf(r10, r83, r60);
    r77 = fmaf(r60, r76, r77);
    r76 = r27 * r27;
    r83 = r34 * r34;
    r1 = 1.0 / r83;
    r1 = r4 * r1;
    r76 = r76 * r1;
    r81 = r5 * r47;
    r81 = r81 * r73;
    r81 = fmaf(r29, r81, r77 * r76);
    r85 = r47 * r47;
    r85 = r85 * r1;
    r1 = r5 * r27;
    r1 = r1 * r70;
    r81 = fmaf(r29, r1, r81);
    r81 = fmaf(r77, r85, r81);
    r30 = r4 * r30;
    r39 = r39 * r39;
    r1 = 1.0 / r39;
    r30 = r30 * r1;
    r1 = r35 * r61;
    r83 = r34 * r83;
    r83 = rsqrtf(r83);
    r1 = r1 * r77;
    r60 = fmaf(r60, r38, r83 * r1);
    r60 = fmaf(r60, r30, r81 * r75);
    r1 = r37 * r60;
    r34 = r39 + r36;
    r34 = 1.0 / r34;
    r39 = r34 * r39;
    r1 = r1 * r39;
    r1 = fmaf(r57, r1, r53 * r74);
    r74 = r36 * r36;
    r74 = r36 * r74;
    r74 = rsqrtf(r74);
    r74 = r38 * r74;
    r36 = r61 * r40;
    r74 = r74 * r36;
    r34 = r56 * r74;
    r86 = r0 * r0;
    r87 = r0 * r0;
    r88 = r54 * r0;
    r89 = r5 * r0;
    r89 = r89 * r39;
    r88 = r88 * r0;
    r88 = r88 * r89;
    r90 = r55 * r60;
    r90 = fmaf(r89, r90, r60 * r88);
    r91 = r52 * r60;
    r91 = fmaf(r89, r91, r90 * r87);
    r87 = r50 * r60;
    r87 = fmaf(r89, r87, r91 * r86);
    r86 = r0 * r87;
    r1 = fmaf(r57, r86, r1);
    r91 = r77 * r56;
    r26 = r26 * r83;
    r26 = r26 * r36;
    r1 = fmaf(r26, r91, r1);
    r1 = fmaf(r81, r34, r1);
    r91 = r77 * r58;
    r86 = r0 * r87;
    r86 = r86 * r53;
    r86 = fmaf(r58, r86, r26 * r91);
    r91 = r81 * r58;
    r86 = fmaf(r74, r91, r86);
    r36 = r49 * r73;
    r36 = r36 * r40;
    r86 = fmaf(r53, r36, r86);
    r90 = r37 * r53;
    r90 = r90 * r39;
    r90 = r90 * r58;
    r86 = fmaf(r60, r90, r86);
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
    r36 = r14 * r19;
    r21 = fmaf(r61, r36, r21);
    r24 = fmaf(r21, r24, r80);
    r69 = r69 + r24;
    r36 = r28 * r68;
    r36 = r36 * r71;
    r25 = r23 * r71;
    r25 = r25 * r21;
    r91 = r36 + r25;
    r91 = fmaf(r8, r91, r10 * r69);
    r69 = fmaf(r21, r33, r12 * r72);
    r92 = r5 * r31;
    r92 = r92 * r68;
    r93 = r5 * r28;
    r93 = fmaf(r22, r93, r92);
    r69 = r69 + r93;
    r91 = fmaf(r9, r69, r91);
    r69 = r51 * r91;
    r69 = r69 * r40;
    r94 = r5 * r27;
    r94 = r94 * r91;
    r95 = r5 * r47;
    r96 = r12 * r31;
    r96 = fmaf(r66, r96, r67);
    r67 = r5 * r28;
    r67 = r67 * r21;
    r96 = r96 + r67;
    r96 = fmaf(r22, r33, r96);
    r97 = r5 * r32;
    r72 = fmaf(r5, r72, r21 * r97);
    r72 = r72 + r93;
    r72 = fmaf(r8, r72, r10 * r96);
    r96 = r22 * r82;
    r25 = r25 + r96;
    r72 = fmaf(r9, r25, r72);
    r25 = r5 * r27;
    r25 = fmaf(r91, r25, r72 * r95);
    r95 = r5 * r35;
    r97 = r12 * r28;
    r97 = fmaf(r66, r97, r79);
    r97 = r97 + r24;
    r24 = r5 * r32;
    r24 = fmaf(r22, r24, r67);
    r24 = r24 + r62;
    r24 = fmaf(r9, r24, r8 * r97);
    r96 = r36 + r96;
    r24 = fmaf(r10, r96, r24);
    r25 = fmaf(r24, r95, r25);
    r94 = fmaf(r25, r85, r29 * r94);
    r95 = r5 * r47;
    r95 = r95 * r72;
    r94 = fmaf(r29, r95, r94);
    r94 = fmaf(r25, r76, r94);
    r69 = fmaf(r94, r34, r53 * r69);
    r95 = r35 * r61;
    r95 = r95 * r25;
    r95 = fmaf(r83, r95, r24 * r38);
    r95 = fmaf(r94, r75, r95 * r30);
    r24 = r37 * r95;
    r24 = r24 * r39;
    r69 = fmaf(r57, r24, r69);
    r96 = r50 * r95;
    r36 = r0 * r0;
    r97 = r0 * r0;
    r62 = r55 * r95;
    r62 = fmaf(r89, r62, r95 * r88);
    r67 = r52 * r95;
    r67 = fmaf(r89, r67, r62 * r97);
    r36 = fmaf(r67, r36, r89 * r96);
    r96 = r0 * r36;
    r69 = fmaf(r57, r96, r69);
    r67 = r25 * r56;
    r69 = fmaf(r26, r67, r69);
    r67 = r25 * r58;
    r67 = fmaf(r95, r90, r26 * r67);
    r96 = r49 * r72;
    r96 = r96 * r40;
    r67 = fmaf(r53, r96, r67);
    r24 = r94 * r58;
    r67 = fmaf(r74, r24, r67);
    r97 = r0 * r36;
    r97 = r97 * r53;
    r67 = fmaf(r58, r97, r67);
    WriteIdx4<1024, float, float, float4>(out_pose_jac,
                                          0 * out_pose_jac_num_alloc,
                                          global_thread_idx, r1, r86, r69, r67);
    r97 = r0 * r0;
    r24 = r0 * r0;
    r96 = r5 * r35;
    r62 = r14 * r20;
    r66 = r15 * r17;
    r66 = fmaf(r61, r66, r59 * r62);
    r62 = r16 * r18;
    r66 = fmaf(r59, r62, r66);
    r21 = r13 * r19;
    r66 = fmaf(r59, r21, r66);
    r82 = r66 * r82;
    r64 = r71 * r64;
    r21 = r82 + r64;
    r62 = r23 * r5;
    r62 = r62 * r66;
    r92 = r92 + r62;
    r59 = r12 * r28;
    r92 = fmaf(r22, r59, r92);
    r92 = fmaf(r63, r33, r92);
    r92 = fmaf(r8, r92, r10 * r21);
    r21 = r5 * r31;
    r59 = r5 * r32;
    r59 = fmaf(r66, r59, r22 * r21);
    r59 = r59 + r65;
    r92 = fmaf(r9, r59, r92);
    r59 = r5 * r47;
    r21 = r5 * r28;
    r21 = r21 * r66;
    r80 = r80 + r21;
    r80 = r80 + r84;
    r84 = r12 * r31;
    r33 = fmaf(r66, r33, r22 * r84);
    r33 = r33 + r65;
    r33 = fmaf(r10, r33, r8 * r80);
    r68 = r23 * r68;
    r68 = r68 * r71;
    r82 = r68 + r82;
    r33 = fmaf(r9, r82, r33);
    r59 = fmaf(r33, r59, r92 * r96);
    r96 = r5 * r27;
    r21 = r78 + r21;
    r78 = r12 * r23;
    r21 = fmaf(r22, r78, r21);
    r21 = r21 + r79;
    r64 = r68 + r64;
    r64 = fmaf(r8, r64, r9 * r21);
    r8 = r5 * r32;
    r8 = fmaf(r63, r8, r62);
    r8 = r8 + r93;
    r64 = fmaf(r10, r8, r64);
    r59 = fmaf(r64, r96, r59);
    r96 = fmaf(r59, r76, r59 * r85);
    r8 = r5 * r47;
    r8 = r8 * r33;
    r96 = fmaf(r29, r8, r96);
    r10 = r5 * r27;
    r10 = r10 * r64;
    r96 = fmaf(r29, r10, r96);
    r10 = r35 * r61;
    r10 = r10 * r59;
    r92 = fmaf(r92, r38, r83 * r10);
    r92 = fmaf(r92, r30, r96 * r75);
    r10 = r55 * r92;
    r10 = fmaf(r92, r88, r89 * r10);
    r8 = r52 * r92;
    r8 = fmaf(r89, r8, r10 * r24);
    r24 = r50 * r92;
    r24 = fmaf(r89, r24, r8 * r97);
    r97 = r0 * r24;
    r8 = r51 * r64;
    r8 = r8 * r40;
    r8 = fmaf(r53, r8, r57 * r97);
    r97 = r37 * r92;
    r97 = r97 * r39;
    r8 = fmaf(r57, r97, r8);
    r10 = r59 * r56;
    r8 = fmaf(r26, r10, r8);
    r8 = fmaf(r96, r34, r8);
    r10 = r49 * r33;
    r10 = r10 * r40;
    r97 = r59 * r58;
    r97 = fmaf(r26, r97, r53 * r10);
    r10 = r96 * r58;
    r97 = fmaf(r74, r10, r97);
    r93 = r0 * r24;
    r93 = r93 * r53;
    r97 = fmaf(r58, r93, r97);
    r97 = fmaf(r92, r90, r97);
    r93 = r35 * r61;
    r10 = r5 * r46;
    r62 = r5 * r6;
    r62 = fmaf(r47, r62, r27 * r10);
    r10 = r5 * r7;
    r62 = fmaf(r35, r10, r62);
    r93 = r93 * r62;
    r93 = fmaf(r7, r38, r83 * r93);
    r10 = r5 * r46;
    r10 = r10 * r27;
    r10 = fmaf(r29, r10, r62 * r85);
    r63 = r5 * r6;
    r63 = r63 * r47;
    r10 = fmaf(r29, r63, r10);
    r10 = fmaf(r62, r76, r10);
    r93 = fmaf(r10, r75, r93 * r30);
    r63 = r37 * r93;
    r63 = r63 * r39;
    r63 = fmaf(r10, r34, r57 * r63);
    r21 = r0 * r0;
    r9 = r52 * r93;
    r68 = r0 * r0;
    r79 = r55 * r93;
    r79 = fmaf(r89, r79, r93 * r88);
    r68 = fmaf(r79, r68, r89 * r9);
    r9 = r50 * r93;
    r9 = fmaf(r89, r9, r68 * r21);
    r21 = r0 * r9;
    r63 = fmaf(r57, r21, r63);
    r68 = r62 * r56;
    r63 = fmaf(r26, r68, r63);
    r79 = r51 * r46;
    r79 = r79 * r40;
    r63 = fmaf(r53, r79, r63);
    r79 = r10 * r58;
    r79 = fmaf(r74, r79, r93 * r90);
    r68 = r62 * r58;
    r79 = fmaf(r26, r68, r79);
    r21 = r0 * r9;
    r21 = r21 * r53;
    r79 = fmaf(r58, r21, r79);
    r78 = r49 * r6;
    r78 = r78 * r40;
    r79 = fmaf(r53, r78, r79);
    WriteIdx4<1024, float, float, float4>(out_pose_jac,
                                          4 * out_pose_jac_num_alloc,
                                          global_thread_idx, r8, r97, r63, r79);
    r78 = r5 * r42;
    r21 = r5 * r44;
    r21 = fmaf(r47, r21, r27 * r78);
    r78 = r5 * r43;
    r21 = fmaf(r35, r78, r21);
    r78 = r5 * r42;
    r78 = r78 * r27;
    r78 = fmaf(r29, r78, r21 * r85);
    r68 = r5 * r44;
    r68 = r68 * r47;
    r78 = fmaf(r29, r68, r78);
    r78 = fmaf(r21, r76, r78);
    r68 = r35 * r61;
    r68 = r68 * r21;
    r68 = fmaf(r43, r38, r83 * r68);
    r68 = fmaf(r68, r30, r78 * r75);
    r22 = r37 * r68;
    r22 = r22 * r39;
    r22 = fmaf(r57, r22, r78 * r34);
    r82 = r21 * r56;
    r22 = fmaf(r26, r82, r22);
    r71 = r51 * r42;
    r71 = r71 * r40;
    r22 = fmaf(r53, r71, r22);
    r80 = r50 * r68;
    r65 = r0 * r0;
    r66 = r52 * r68;
    r84 = r0 * r0;
    r98 = r55 * r68;
    r98 = fmaf(r68, r88, r89 * r98);
    r84 = fmaf(r98, r84, r89 * r66);
    r65 = fmaf(r84, r65, r89 * r80);
    r80 = r0 * r65;
    r22 = fmaf(r57, r80, r22);
    r80 = r49 * r44;
    r80 = r80 * r40;
    r71 = r21 * r58;
    r71 = fmaf(r26, r71, r53 * r80);
    r80 = r78 * r58;
    r71 = fmaf(r74, r80, r71);
    r82 = r0 * r65;
    r82 = r82 * r53;
    r71 = fmaf(r58, r82, r71);
    r71 = fmaf(r68, r90, r71);
    r82 = r51 * r41;
    r82 = r82 * r40;
    r80 = r5 * r41;
    r84 = r5 * r48;
    r84 = fmaf(r47, r84, r27 * r80);
    r80 = r5 * r45;
    r84 = fmaf(r35, r80, r84);
    r85 = fmaf(r84, r85, r84 * r76);
    r76 = r5 * r41;
    r76 = r76 * r27;
    r85 = fmaf(r29, r76, r85);
    r80 = r5 * r48;
    r80 = r80 * r47;
    r85 = fmaf(r29, r80, r85);
    r34 = fmaf(r85, r34, r53 * r82);
    r82 = r35 * r61;
    r82 = r82 * r84;
    r38 = fmaf(r45, r38, r83 * r82);
    r30 = fmaf(r38, r30, r85 * r75);
    r38 = r37 * r30;
    r38 = r38 * r39;
    r34 = fmaf(r57, r38, r34);
    r39 = r50 * r30;
    r75 = r0 * r0;
    r82 = r52 * r30;
    r83 = r0 * r0;
    r80 = r55 * r30;
    r80 = fmaf(r89, r80, r30 * r88);
    r83 = fmaf(r80, r83, r89 * r82);
    r75 = fmaf(r83, r75, r89 * r39);
    r39 = r0 * r75;
    r34 = fmaf(r57, r39, r34);
    r26 = r84 * r26;
    r34 = fmaf(r56, r26, r34);
    r39 = r49 * r48;
    r39 = r39 * r40;
    r38 = r85 * r58;
    r38 = fmaf(r74, r38, r53 * r39);
    r39 = r0 * r75;
    r39 = r39 * r53;
    r38 = fmaf(r58, r39, r38);
    r38 = fmaf(r58, r26, r38);
    r38 = fmaf(r30, r90, r38);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r22, r71,
        r34, r38);
    r90 = r4 * r3;
    r39 = r4 * r2;
    r39 = fmaf(r1, r39, r86 * r90);
    r90 = r4 * r3;
    r26 = r4 * r2;
    r26 = fmaf(r69, r26, r67 * r90);
    r90 = r4 * r2;
    r74 = r4 * r3;
    r74 = fmaf(r97, r74, r8 * r90);
    r90 = r4 * r3;
    r84 = r4 * r2;
    r84 = fmaf(r63, r84, r79 * r90);
    WriteSum4<float, float>((float *)inout_shared, r39, r26, r74, r84);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r84 = r4 * r2;
    r74 = r4 * r3;
    r74 = fmaf(r71, r74, r22 * r84);
    r84 = r4 * r3;
    r26 = r4 * r2;
    r26 = fmaf(r34, r26, r38 * r84);
    WriteSum2<float, float>((float *)inout_shared, r74, r26);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r26 = fmaf(r1, r1, r86 * r86);
    r74 = fmaf(r69, r69, r67 * r67);
    r84 = fmaf(r8, r8, r97 * r97);
    r39 = fmaf(r63, r63, r79 * r79);
    WriteSum4<float, float>((float *)inout_shared, r26, r74, r84, r39);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r39 = fmaf(r22, r22, r71 * r71);
    r84 = fmaf(r38, r38, r34 * r34);
    WriteSum2<float, float>((float *)inout_shared, r39, r84);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r84 = fmaf(r1, r69, r86 * r67);
    r39 = fmaf(r86, r97, r1 * r8);
    r74 = fmaf(r1, r63, r86 * r79);
    r26 = fmaf(r86, r71, r1 * r22);
    WriteSum4<float, float>((float *)inout_shared, r84, r39, r74, r26);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r86 = fmaf(r86, r38, r1 * r34);
    r1 = fmaf(r69, r8, r67 * r97);
    r26 = fmaf(r69, r63, r67 * r79);
    r74 = fmaf(r67, r71, r69 * r22);
    WriteSum4<float, float>((float *)inout_shared, r86, r1, r26, r74);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r67 = fmaf(r67, r38, r69 * r34);
    r69 = fmaf(r8, r63, r97 * r79);
    r74 = fmaf(r8, r22, r97 * r71);
    r8 = fmaf(r8, r34, r97 * r38);
    WriteSum4<float, float>((float *)inout_shared, r67, r69, r74, r8);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r8 = fmaf(r79, r71, r63 * r22);
    r63 = fmaf(r63, r34, r79 * r38);
    r34 = fmaf(r22, r34, r71 * r38);
    WriteSum3<float, float>((float *)inout_shared, r8, r63, r34);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r34 = r4 * r2;
    r63 = r4 * r3;
    WriteSum2<float, float>((float *)inout_shared, r34, r63);
  };
  FlushSumShared<2, float>(out_principal_point_njtr,
                           0 * out_principal_point_njtr_num_alloc,
                           principal_point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum2<float, float>((float *)inout_shared, r11, r11);
  };
  FlushSumShared<2, float>(out_principal_point_precond_diag,
                           0 * out_principal_point_precond_diag_num_alloc,
                           principal_point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeSplitFixedFocalAndExtraFixedPointResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *principal_point, unsigned int principal_point_num_alloc,
    SharedIndex *principal_point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc, float *point,
    unsigned int point_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr, float *out_pose_jac,
    unsigned int out_pose_jac_num_alloc, float *const out_pose_njtr,
    unsigned int out_pose_njtr_num_alloc, float *const out_pose_precond_diag,
    unsigned int out_pose_precond_diag_num_alloc,
    float *const out_pose_precond_tril,
    unsigned int out_pose_precond_tril_num_alloc,
    float *out_principal_point_jac,
    unsigned int out_principal_point_jac_num_alloc,
    float *const out_principal_point_njtr,
    unsigned int out_principal_point_njtr_num_alloc,
    float *const out_principal_point_precond_diag,
    unsigned int out_principal_point_precond_diag_num_alloc,
    float *const out_principal_point_precond_tril,
    unsigned int out_principal_point_precond_tril_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeSplitFixedFocalAndExtraFixedPointResJacFirstKernel<<<n_blocks,
                                                                    1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, principal_point, principal_point_num_alloc,
      principal_point_indices, pixel, pixel_num_alloc, focal_and_extra,
      focal_and_extra_num_alloc, point, point_num_alloc, out_res,
      out_res_num_alloc, out_rTr, out_pose_jac, out_pose_jac_num_alloc,
      out_pose_njtr, out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, out_principal_point_jac,
      out_principal_point_jac_num_alloc, out_principal_point_njtr,
      out_principal_point_njtr_num_alloc, out_principal_point_precond_diag,
      out_principal_point_precond_diag_num_alloc,
      out_principal_point_precond_tril,
      out_principal_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar