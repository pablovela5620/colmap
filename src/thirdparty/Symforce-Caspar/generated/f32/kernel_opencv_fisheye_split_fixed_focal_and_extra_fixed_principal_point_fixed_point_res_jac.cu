#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_res_jac.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointResJacKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *pixel, unsigned int pixel_num_alloc, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc, float *principal_point,
        unsigned int principal_point_num_alloc, float *point,
        unsigned int point_num_alloc, float *out_res,
        unsigned int out_res_num_alloc, float *const out_pose_njtr,
        unsigned int out_pose_njtr_num_alloc,
        float *const out_pose_precond_diag,
        unsigned int out_pose_precond_diag_num_alloc,
        float *const out_pose_precond_tril,
        unsigned int out_pose_precond_tril_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

  __shared__ SharedIndex pose_indices_loc[1024];
  pose_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? pose_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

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
    r11 = r0 * r37;
    r40 = rsqrtf(r36);
    r26 = r38 * r40;
    r53 = r51 * r27;
    r56 = r26 * r53;
    r2 = fmaf(r11, r56, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r11 * r26;
    r57 = r49 * r47;
    r3 = fmaf(r57, r1, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r1 = r4 * r3;
    r58 = r5 * r27;
    r59 = r5 * r32;
    r60 = 5.00000000000000000e-01;
    r61 = fmaf(r60, r22, r60 * r21);
    r62 = -5.00000000000000000e-01;
    r61 = fmaf(r62, r25, r61);
    r61 = fmaf(r60, r24, r61);
    r63 = r13 * r20;
    r64 = r16 * r17;
    r64 = fmaf(r62, r64, r62 * r63);
    r63 = r15 * r18;
    r64 = fmaf(r62, r63, r64);
    r65 = r14 * r19;
    r64 = fmaf(r60, r65, r64);
    r65 = r28 * r64;
    r59 = fmaf(r5, r65, r61 * r59);
    r63 = r5 * r31;
    r66 = r14 * r20;
    r67 = r15 * r17;
    r67 = fmaf(r60, r67, r62 * r66);
    r66 = r16 * r18;
    r67 = fmaf(r62, r66, r67);
    r68 = r13 * r19;
    r67 = fmaf(r62, r68, r67);
    r68 = r23 * r5;
    r66 = r16 * r20;
    r69 = r13 * r17;
    r69 = fmaf(r62, r69, r60 * r66);
    r66 = r14 * r18;
    r69 = fmaf(r62, r66, r69);
    r70 = r15 * r19;
    r69 = fmaf(r62, r70, r69);
    r68 = r68 * r69;
    r63 = fmaf(r67, r63, r68);
    r59 = r59 + r63;
    r70 = r5 * r28;
    r70 = r70 * r69;
    r66 = r5 * r31;
    r66 = r66 * r61;
    r71 = r70 + r66;
    r72 = r12 * r23;
    r71 = fmaf(r64, r72, r71);
    r71 = fmaf(r67, r33, r71);
    r71 = fmaf(r9, r71, r10 * r59);
    r59 = r28 * r61;
    r72 = -4.00000000000000000e+00;
    r59 = r59 * r72;
    r73 = r23 * r67;
    r74 = r72 * r73;
    r75 = r59 + r74;
    r71 = fmaf(r8, r75, r71);
    r75 = r5 * r47;
    r76 = r12 * r31;
    r77 = r69 * r33;
    r76 = fmaf(r64, r76, r77);
    r78 = r5 * r28;
    r78 = r78 * r67;
    r79 = r23 * r5;
    r79 = fmaf(r61, r79, r78);
    r76 = r76 + r79;
    r80 = r31 * r72;
    r81 = r69 * r80;
    r74 = r74 + r81;
    r74 = fmaf(r9, r74, r10 * r76);
    r76 = r5 * r32;
    r76 = fmaf(r67, r76, r66);
    r66 = r23 * r5;
    r66 = fmaf(r64, r66, r70);
    r76 = r76 + r66;
    r74 = fmaf(r8, r76, r74);
    r75 = fmaf(r74, r75, r71 * r58);
    r58 = r5 * r35;
    r76 = r5 * r31;
    r76 = r76 * r64;
    r70 = r5 * r32;
    r70 = r70 * r69;
    r82 = r76 + r70;
    r79 = r79 + r82;
    r61 = fmaf(r61, r33, r12 * r65);
    r61 = r61 + r63;
    r61 = fmaf(r8, r61, r9 * r79);
    r81 = r59 + r81;
    r61 = fmaf(r10, r81, r61);
    r75 = fmaf(r61, r58, r75);
    r58 = r75 * r57;
    r81 = r34 * r34;
    r34 = r34 * r81;
    r34 = rsqrtf(r34);
    r59 = r40 * r34;
    r79 = r62 * r11;
    r59 = r59 * r79;
    r83 = r0 * r0;
    r84 = r0 * r0;
    r85 = r54 * r0;
    r86 = r5 * r0;
    r87 = r39 * r39;
    r88 = r87 + r36;
    r88 = 1.0 / r88;
    r88 = r88 * r87;
    r86 = r86 * r88;
    r85 = r85 * r0;
    r85 = r85 * r86;
    r40 = r60 * r40;
    r39 = 1.0 / r39;
    r40 = r40 * r39;
    r39 = r27 * r27;
    r81 = 1.0 / r81;
    r81 = r4 * r81;
    r39 = r39 * r81;
    r89 = r5 * r47;
    r89 = r89 * r74;
    r89 = fmaf(r29, r89, r75 * r39);
    r90 = r47 * r47;
    r90 = r90 * r81;
    r81 = r5 * r27;
    r81 = r81 * r71;
    r89 = fmaf(r29, r81, r89);
    r89 = fmaf(r75, r90, r89);
    r30 = r4 * r30;
    r87 = 1.0 / r87;
    r30 = r30 * r87;
    r87 = r35 * r62;
    r87 = r87 * r75;
    r61 = fmaf(r61, r38, r34 * r87);
    r61 = fmaf(r61, r30, r89 * r40);
    r87 = r55 * r61;
    r87 = fmaf(r86, r87, r61 * r85);
    r81 = r52 * r61;
    r81 = fmaf(r86, r81, r87 * r84);
    r84 = r50 * r61;
    r84 = fmaf(r86, r84, r81 * r83);
    r83 = r0 * r84;
    r83 = r83 * r26;
    r83 = fmaf(r57, r83, r59 * r58);
    r58 = r89 * r57;
    r81 = r36 * r36;
    r81 = r36 * r81;
    r81 = rsqrtf(r81);
    r81 = r38 * r81;
    r81 = r81 * r79;
    r83 = fmaf(r81, r58, r83);
    r79 = r49 * r74;
    r79 = r79 * r11;
    r83 = fmaf(r26, r79, r83);
    r36 = r37 * r26;
    r36 = r36 * r88;
    r36 = r36 * r57;
    r83 = fmaf(r61, r36, r83);
    r79 = r4 * r2;
    r58 = r51 * r71;
    r58 = r58 * r11;
    r87 = r37 * r61;
    r87 = r87 * r88;
    r87 = fmaf(r56, r87, r26 * r58);
    r58 = r53 * r81;
    r91 = r0 * r84;
    r87 = fmaf(r56, r91, r87);
    r92 = r75 * r53;
    r87 = fmaf(r59, r92, r87);
    r87 = fmaf(r89, r58, r87);
    r79 = fmaf(r87, r79, r83 * r1);
    r1 = r4 * r3;
    r92 = r5 * r47;
    r91 = r12 * r31;
    r91 = fmaf(r67, r91, r68);
    r68 = r5 * r28;
    r93 = r13 * r20;
    r94 = r16 * r17;
    r94 = fmaf(r60, r94, r60 * r93);
    r93 = r15 * r18;
    r94 = fmaf(r60, r93, r94);
    r95 = r14 * r19;
    r94 = fmaf(r62, r95, r94);
    r68 = r68 * r94;
    r22 = fmaf(r62, r22, r62 * r21);
    r22 = fmaf(r60, r25, r22);
    r22 = fmaf(r62, r24, r22);
    r91 = r91 + r68;
    r91 = fmaf(r22, r33, r91);
    r24 = r5 * r32;
    r24 = fmaf(r5, r73, r94 * r24);
    r25 = r5 * r31;
    r25 = r25 * r69;
    r21 = r5 * r28;
    r21 = fmaf(r22, r21, r25);
    r24 = r24 + r21;
    r24 = fmaf(r8, r24, r10 * r91);
    r91 = r23 * r72;
    r91 = r91 * r94;
    r95 = r22 * r80;
    r93 = r91 + r95;
    r24 = fmaf(r9, r93, r24);
    r93 = r5 * r27;
    r70 = r78 + r70;
    r78 = r23 * r5;
    r78 = r78 * r22;
    r96 = r5 * r31;
    r96 = fmaf(r94, r96, r78);
    r70 = r70 + r96;
    r97 = r28 * r69;
    r97 = r97 * r72;
    r91 = r91 + r97;
    r91 = fmaf(r8, r91, r10 * r70);
    r94 = fmaf(r94, r33, r12 * r73);
    r94 = r94 + r21;
    r91 = fmaf(r9, r94, r91);
    r93 = fmaf(r91, r93, r24 * r92);
    r92 = r5 * r35;
    r94 = r12 * r28;
    r94 = fmaf(r67, r94, r77);
    r94 = r94 + r96;
    r96 = r5 * r32;
    r96 = fmaf(r22, r96, r68);
    r96 = r96 + r63;
    r96 = fmaf(r9, r96, r8 * r94);
    r95 = r97 + r95;
    r96 = fmaf(r10, r95, r96);
    r93 = fmaf(r96, r92, r93);
    r92 = r93 * r57;
    r95 = r35 * r62;
    r95 = r95 * r93;
    r95 = fmaf(r34, r95, r96 * r38);
    r96 = r5 * r27;
    r96 = r96 * r91;
    r96 = fmaf(r93, r90, r29 * r96);
    r97 = r5 * r47;
    r97 = r97 * r24;
    r96 = fmaf(r29, r97, r96);
    r96 = fmaf(r93, r39, r96);
    r95 = fmaf(r96, r40, r95 * r30);
    r92 = fmaf(r95, r36, r59 * r92);
    r97 = r49 * r24;
    r97 = r97 * r11;
    r92 = fmaf(r26, r97, r92);
    r94 = r96 * r57;
    r92 = fmaf(r81, r94, r92);
    r63 = r50 * r95;
    r68 = r0 * r0;
    r67 = r0 * r0;
    r73 = r55 * r95;
    r73 = fmaf(r86, r73, r95 * r85);
    r70 = r52 * r95;
    r70 = fmaf(r86, r70, r73 * r67);
    r68 = fmaf(r70, r68, r86 * r63);
    r63 = r0 * r68;
    r63 = r63 * r26;
    r92 = fmaf(r57, r63, r92);
    r63 = r4 * r2;
    r94 = r51 * r91;
    r94 = r94 * r11;
    r94 = fmaf(r96, r58, r26 * r94);
    r97 = r37 * r95;
    r97 = r97 * r88;
    r94 = fmaf(r56, r97, r94);
    r70 = r0 * r68;
    r94 = fmaf(r56, r70, r94);
    r67 = r93 * r53;
    r94 = fmaf(r59, r67, r94);
    r63 = fmaf(r94, r63, r92 * r1);
    r1 = r4 * r2;
    r67 = r0 * r0;
    r70 = r0 * r0;
    r97 = r5 * r35;
    r73 = r14 * r20;
    r98 = r15 * r17;
    r98 = fmaf(r62, r98, r60 * r73);
    r73 = r16 * r18;
    r98 = fmaf(r60, r73, r98);
    r99 = r13 * r19;
    r98 = fmaf(r60, r99, r98);
    r80 = r98 * r80;
    r65 = r72 * r65;
    r99 = r80 + r65;
    r73 = r23 * r5;
    r73 = r73 * r98;
    r25 = r25 + r73;
    r60 = r12 * r28;
    r25 = fmaf(r22, r60, r25);
    r25 = fmaf(r64, r33, r25);
    r25 = fmaf(r8, r25, r10 * r99);
    r99 = r5 * r31;
    r60 = r5 * r32;
    r60 = fmaf(r98, r60, r22 * r99);
    r60 = r60 + r66;
    r25 = fmaf(r9, r60, r25);
    r60 = r5 * r47;
    r99 = r5 * r28;
    r99 = r99 * r98;
    r78 = r78 + r99;
    r78 = r78 + r82;
    r82 = r12 * r31;
    r33 = fmaf(r98, r33, r22 * r82);
    r33 = r33 + r66;
    r33 = fmaf(r10, r33, r8 * r78);
    r69 = r23 * r69;
    r69 = r69 * r72;
    r80 = r69 + r80;
    r33 = fmaf(r9, r80, r33);
    r60 = fmaf(r33, r60, r25 * r97);
    r97 = r5 * r27;
    r99 = r76 + r99;
    r76 = r12 * r23;
    r99 = fmaf(r22, r76, r99);
    r99 = r99 + r77;
    r65 = r69 + r65;
    r65 = fmaf(r8, r65, r9 * r99);
    r8 = r5 * r32;
    r8 = fmaf(r64, r8, r73);
    r8 = r8 + r21;
    r65 = fmaf(r10, r8, r65);
    r60 = fmaf(r65, r97, r60);
    r97 = fmaf(r60, r39, r60 * r90);
    r8 = r5 * r47;
    r8 = r8 * r33;
    r97 = fmaf(r29, r8, r97);
    r10 = r5 * r27;
    r10 = r10 * r65;
    r97 = fmaf(r29, r10, r97);
    r10 = r35 * r62;
    r10 = r10 * r60;
    r25 = fmaf(r25, r38, r34 * r10);
    r25 = fmaf(r25, r30, r97 * r40);
    r10 = r55 * r25;
    r10 = fmaf(r25, r85, r86 * r10);
    r8 = r52 * r25;
    r8 = fmaf(r86, r8, r10 * r70);
    r70 = r50 * r25;
    r70 = fmaf(r86, r70, r8 * r67);
    r67 = r0 * r70;
    r8 = r51 * r65;
    r8 = r8 * r11;
    r8 = fmaf(r26, r8, r56 * r67);
    r67 = r37 * r25;
    r67 = r67 * r88;
    r8 = fmaf(r56, r67, r8);
    r10 = r60 * r53;
    r8 = fmaf(r59, r10, r8);
    r8 = fmaf(r97, r58, r8);
    r10 = r4 * r3;
    r67 = r49 * r33;
    r67 = r67 * r11;
    r21 = r60 * r57;
    r21 = fmaf(r59, r21, r26 * r67);
    r67 = r97 * r57;
    r21 = fmaf(r81, r67, r21);
    r73 = r0 * r70;
    r73 = r73 * r26;
    r21 = fmaf(r57, r73, r21);
    r21 = fmaf(r25, r36, r21);
    r10 = fmaf(r21, r10, r8 * r1);
    r1 = r4 * r3;
    r73 = r35 * r62;
    r67 = r5 * r46;
    r64 = r5 * r6;
    r64 = fmaf(r47, r64, r27 * r67);
    r67 = r5 * r7;
    r64 = fmaf(r35, r67, r64);
    r73 = r73 * r64;
    r73 = fmaf(r7, r38, r34 * r73);
    r67 = r5 * r46;
    r67 = r67 * r27;
    r67 = fmaf(r29, r67, r64 * r90);
    r99 = r5 * r6;
    r99 = r99 * r47;
    r67 = fmaf(r29, r99, r67);
    r67 = fmaf(r64, r39, r67);
    r73 = fmaf(r67, r40, r73 * r30);
    r99 = r67 * r57;
    r99 = fmaf(r81, r99, r73 * r36);
    r9 = r64 * r57;
    r99 = fmaf(r59, r9, r99);
    r69 = r0 * r0;
    r77 = r52 * r73;
    r76 = r0 * r0;
    r22 = r55 * r73;
    r22 = fmaf(r86, r22, r73 * r85);
    r76 = fmaf(r22, r76, r86 * r77);
    r77 = r50 * r73;
    r77 = fmaf(r86, r77, r76 * r69);
    r69 = r0 * r77;
    r69 = r69 * r26;
    r99 = fmaf(r57, r69, r99);
    r76 = r49 * r6;
    r76 = r76 * r11;
    r99 = fmaf(r26, r76, r99);
    r76 = r4 * r2;
    r69 = r37 * r73;
    r69 = r69 * r88;
    r69 = fmaf(r67, r58, r56 * r69);
    r9 = r0 * r77;
    r69 = fmaf(r56, r9, r69);
    r22 = r64 * r53;
    r69 = fmaf(r59, r22, r69);
    r80 = r51 * r46;
    r80 = r80 * r11;
    r69 = fmaf(r26, r80, r69);
    r76 = fmaf(r69, r76, r99 * r1);
    WriteSum4<float, float>((float *)inout_shared, r79, r63, r10, r76);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r76 = r4 * r2;
    r10 = r5 * r42;
    r63 = r5 * r44;
    r63 = fmaf(r47, r63, r27 * r10);
    r10 = r5 * r43;
    r63 = fmaf(r35, r10, r63);
    r10 = r5 * r42;
    r10 = r10 * r27;
    r10 = fmaf(r29, r10, r63 * r90);
    r79 = r5 * r44;
    r79 = r79 * r47;
    r10 = fmaf(r29, r79, r10);
    r10 = fmaf(r63, r39, r10);
    r79 = r35 * r62;
    r79 = r79 * r63;
    r79 = fmaf(r43, r38, r34 * r79);
    r79 = fmaf(r79, r30, r10 * r40);
    r1 = r37 * r79;
    r1 = r1 * r88;
    r1 = fmaf(r56, r1, r10 * r58);
    r63 = r63 * r59;
    r80 = r51 * r42;
    r80 = r80 * r11;
    r1 = fmaf(r26, r80, r1);
    r22 = r50 * r79;
    r9 = r0 * r0;
    r72 = r52 * r79;
    r78 = r0 * r0;
    r66 = r55 * r79;
    r66 = fmaf(r79, r85, r86 * r66);
    r78 = fmaf(r66, r78, r86 * r72);
    r9 = fmaf(r78, r9, r86 * r22);
    r22 = r0 * r9;
    r1 = fmaf(r56, r22, r1);
    r1 = fmaf(r53, r63, r1);
    r22 = r4 * r3;
    r80 = r49 * r44;
    r80 = r80 * r11;
    r63 = fmaf(r57, r63, r26 * r80);
    r80 = r10 * r57;
    r63 = fmaf(r81, r80, r63);
    r78 = r0 * r9;
    r78 = r78 * r26;
    r63 = fmaf(r57, r78, r63);
    r63 = fmaf(r79, r36, r63);
    r22 = fmaf(r63, r22, r1 * r76);
    r76 = r4 * r3;
    r78 = r49 * r48;
    r78 = r78 * r11;
    r80 = r5 * r41;
    r72 = r5 * r48;
    r72 = fmaf(r47, r72, r27 * r80);
    r80 = r5 * r45;
    r72 = fmaf(r35, r80, r72);
    r90 = fmaf(r72, r90, r72 * r39);
    r39 = r5 * r41;
    r39 = r39 * r27;
    r90 = fmaf(r29, r39, r90);
    r80 = r5 * r48;
    r80 = r80 * r47;
    r90 = fmaf(r29, r80, r90);
    r80 = r90 * r57;
    r80 = fmaf(r81, r80, r26 * r78);
    r78 = r72 * r57;
    r80 = fmaf(r59, r78, r80);
    r81 = r35 * r62;
    r81 = r81 * r72;
    r38 = fmaf(r45, r38, r34 * r81);
    r30 = fmaf(r38, r30, r90 * r40);
    r38 = r50 * r30;
    r40 = r0 * r0;
    r81 = r52 * r30;
    r34 = r0 * r0;
    r39 = r55 * r30;
    r39 = fmaf(r86, r39, r30 * r85);
    r34 = fmaf(r39, r34, r86 * r81);
    r40 = fmaf(r34, r40, r86 * r38);
    r38 = r0 * r40;
    r38 = r38 * r26;
    r80 = fmaf(r57, r38, r80);
    r80 = fmaf(r30, r36, r80);
    r36 = r4 * r2;
    r38 = r51 * r41;
    r38 = r38 * r11;
    r58 = fmaf(r90, r58, r26 * r38);
    r38 = r37 * r30;
    r38 = r38 * r88;
    r58 = fmaf(r56, r38, r58);
    r88 = r0 * r40;
    r58 = fmaf(r56, r88, r58);
    r56 = r72 * r53;
    r58 = fmaf(r59, r56, r58);
    r36 = fmaf(r58, r36, r80 * r76);
    WriteSum2<float, float>((float *)inout_shared, r22, r36);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r36 = fmaf(r87, r87, r83 * r83);
    r22 = fmaf(r94, r94, r92 * r92);
    r76 = fmaf(r8, r8, r21 * r21);
    r56 = fmaf(r69, r69, r99 * r99);
    WriteSum4<float, float>((float *)inout_shared, r36, r22, r76, r56);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r56 = fmaf(r1, r1, r63 * r63);
    r76 = fmaf(r80, r80, r58 * r58);
    WriteSum2<float, float>((float *)inout_shared, r56, r76);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r76 = fmaf(r87, r94, r83 * r92);
    r56 = fmaf(r83, r21, r87 * r8);
    r22 = fmaf(r87, r69, r83 * r99);
    r36 = fmaf(r83, r63, r87 * r1);
    WriteSum4<float, float>((float *)inout_shared, r76, r56, r22, r36);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r83 = fmaf(r83, r80, r87 * r58);
    r87 = fmaf(r94, r8, r92 * r21);
    r36 = fmaf(r94, r69, r92 * r99);
    r22 = fmaf(r92, r63, r94 * r1);
    WriteSum4<float, float>((float *)inout_shared, r83, r87, r36, r22);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r92 = fmaf(r92, r80, r94 * r58);
    r94 = fmaf(r8, r69, r21 * r99);
    r22 = fmaf(r8, r1, r21 * r63);
    r8 = fmaf(r8, r58, r21 * r80);
    WriteSum4<float, float>((float *)inout_shared, r92, r94, r22, r8);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r8 = fmaf(r99, r63, r69 * r1);
    r69 = fmaf(r69, r58, r99 * r80);
    r58 = fmaf(r1, r58, r63 * r80);
    WriteSum3<float, float>((float *)inout_shared, r8, r69, r58);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
}

void OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointResJac(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *pixel, unsigned int pixel_num_alloc, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc, float *principal_point,
    unsigned int principal_point_num_alloc, float *point,
    unsigned int point_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_pose_njtr,
    unsigned int out_pose_njtr_num_alloc, float *const out_pose_precond_diag,
    unsigned int out_pose_precond_diag_num_alloc,
    float *const out_pose_precond_tril,
    unsigned int out_pose_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointResJacKernel<<<
      n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, pixel, pixel_num_alloc, focal_and_extra,
      focal_and_extra_num_alloc, principal_point, principal_point_num_alloc,
      point, point_num_alloc, out_res, out_res_num_alloc, out_pose_njtr,
      out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, problem_size);
}

} // namespace caspar