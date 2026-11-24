#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *pixel,
        unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
        float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
        float *principal_point, unsigned int principal_point_num_alloc,
        float *point, unsigned int point_num_alloc, float *out_res,
        unsigned int out_res_num_alloc, float *const out_rTr,
        float *const out_sensor_from_rig_njtr,
        unsigned int out_sensor_from_rig_njtr_num_alloc,
        float *const out_sensor_from_rig_precond_diag,
        unsigned int out_sensor_from_rig_precond_diag_num_alloc,
        float *const out_sensor_from_rig_precond_tril,
        unsigned int out_sensor_from_rig_precond_tril_num_alloc,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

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
      r105, r106, r107, r108, r109, r110, r111, r112;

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
    r52 = r0 * r0;
    ReadIdx4<1024, float, float, float4>(focal_and_extra,
                                         0 * focal_and_extra_num_alloc,
                                         global_thread_idx, r53, r45, r55, r56);
    r57 = r0 * r0;
    r58 = r0 * r0;
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         4 * focal_and_extra_num_alloc,
                                         global_thread_idx, r59, r60);
    r61 = r60 * r0;
    r61 = fmaf(r0, r61, r59);
    r58 = fmaf(r61, r58, r56);
    r57 = fmaf(r58, r57, r55);
    r52 = fmaf(r57, r52, r11);
    r11 = r0 * r52;
    r55 = rsqrtf(r48);
    r56 = r47 * r55;
    r59 = r53 * r26;
    r62 = r56 * r59;
    r2 = fmaf(r11, r62, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r11 * r56;
    r63 = r45 * r33;
    r3 = fmaf(r63, r1, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r1 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r1 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r1 = r4 * r3;
    r64 = r54 * r54;
    r65 = r64 + r48;
    r65 = 1.0 / r65;
    r65 = r65 * r64;
    r66 = r52 * r65;
    r66 = r66 * r56;
    r66 = r66 * r63;
    r67 = 5.00000000000000000e-01;
    r68 = r67 * r55;
    r54 = 1.0 / r54;
    r68 = r68 * r54;
    r54 = r5 * r26;
    r69 = r5 * r27;
    r70 = r13 * r20;
    r71 = -5.00000000000000000e-01;
    r70 = r70 * r71;
    r72 = r14 * r19;
    r72 = fmaf(r67, r72, r70);
    r73 = r16 * r17;
    r74 = r15 * r18;
    r74 = r74 * r71;
    r73 = fmaf(r71, r73, r74);
    r72 = r72 + r73;
    r75 = r5 * r31;
    r76 = r71 * r22;
    r77 = fmaf(r67, r25, r76);
    r78 = r14 * r17;
    r78 = r78 * r71;
    r79 = fmaf(r71, r21, r78);
    r77 = r77 + r79;
    r75 = fmaf(r77, r75, r72 * r69);
    r69 = r23 * r5;
    r80 = r13 * r17;
    r81 = r15 * r19;
    r81 = r81 * r67;
    r80 = fmaf(r71, r80, r81);
    r82 = r16 * r20;
    r82 = r82 * r67;
    r83 = r14 * r18;
    r83 = fmaf(r67, r83, r82);
    r80 = r80 + r83;
    r84 = r5 * r30;
    r85 = r16 * r18;
    r86 = r15 * r17;
    r86 = r86 * r71;
    r85 = fmaf(r67, r85, r86);
    r87 = r13 * r19;
    r87 = r87 * r71;
    r88 = r14 * r20;
    r88 = fmaf(r71, r88, r87);
    r85 = r85 + r88;
    r84 = fmaf(r85, r84, r80 * r69);
    r75 = r75 + r84;
    r41 = fmaf(r37, r41, r10 * r75);
    r75 = r13 * r14;
    r75 = r75 * r12;
    r6 = r6 + r75;
    r69 = r27 * r77;
    r89 = -4.00000000000000000e+00;
    r69 = r69 * r89;
    r90 = r23 * r89;
    r91 = r85 * r90;
    r92 = r69 + r91;
    r93 = r12 * r23;
    r93 = fmaf(r85, r32, r72 * r93);
    r94 = r5 * r27;
    r95 = r5 * r30;
    r95 = fmaf(r77, r95, r80 * r94);
    r93 = r93 + r95;
    r41 = fmaf(r38, r6, r41);
    r41 = fmaf(r8, r92, r41);
    r41 = fmaf(r9, r93, r41);
    r54 = r54 * r41;
    r93 = r26 * r26;
    r92 = r5 * r26;
    r6 = r5 * r33;
    r94 = r30 * r80;
    r94 = r94 * r89;
    r91 = r94 + r91;
    r96 = r12 * r30;
    r96 = fmaf(r80, r32, r72 * r96);
    r97 = r5 * r27;
    r98 = r23 * r5;
    r98 = fmaf(r77, r98, r85 * r97);
    r96 = r96 + r98;
    r96 = fmaf(r10, r96, r9 * r91);
    r91 = r15 * r15;
    r97 = r16 * r16;
    r97 = r97 * r4;
    r99 = r91 + r97;
    r100 = r13 * r13;
    r101 = r4 * r46;
    r102 = r100 + r101;
    r103 = r99 + r102;
    r104 = r23 * r5;
    r105 = r5 * r31;
    r105 = fmaf(r85, r105, r72 * r104);
    r105 = r105 + r95;
    r96 = fmaf(r38, r103, r96);
    r96 = fmaf(r37, r51, r96);
    r96 = fmaf(r8, r105, r96);
    r6 = fmaf(r96, r6, r41 * r92);
    r92 = r5 * r34;
    r105 = r5 * r30;
    r51 = r5 * r31;
    r51 = fmaf(r80, r51, r72 * r105);
    r51 = r51 + r98;
    r98 = r12 * r27;
    r77 = fmaf(r77, r32, r72 * r98);
    r77 = r77 + r84;
    r77 = fmaf(r8, r77, r9 * r51);
    r101 = r91 + r101;
    r91 = r16 * r16;
    r51 = r13 * r13;
    r51 = r51 * r4;
    r84 = r91 + r51;
    r101 = r101 + r84;
    r98 = r14 * r15;
    r98 = r98 * r12;
    r50 = r50 + r98;
    r94 = r69 + r94;
    r77 = fmaf(r37, r101, r77);
    r77 = fmaf(r38, r50, r77);
    r77 = fmaf(r10, r94, r77);
    r6 = fmaf(r77, r92, r6);
    r92 = r4 * r6;
    r94 = r35 * r35;
    r50 = 1.0 / r94;
    r92 = r92 * r50;
    r93 = fmaf(r92, r93, r28 * r54);
    r54 = r33 * r33;
    r93 = fmaf(r92, r54, r93);
    r92 = r5 * r33;
    r92 = r92 * r96;
    r93 = fmaf(r28, r92, r93);
    r64 = 1.0 / r64;
    r64 = r24 * r64;
    r24 = r4 * r64;
    r92 = r34 * r71;
    r94 = r35 * r94;
    r94 = rsqrtf(r94);
    r92 = r92 * r6;
    r77 = fmaf(r77, r47, r94 * r92);
    r77 = fmaf(r77, r24, r93 * r68);
    r92 = r0 * r0;
    r35 = r0 * r0;
    r54 = r61 * r77;
    r101 = r5 * r0;
    r101 = r101 * r65;
    r69 = r60 * r0;
    r69 = r69 * r0;
    r69 = r69 * r101;
    r54 = fmaf(r77, r69, r101 * r54);
    r72 = r58 * r77;
    r72 = fmaf(r101, r72, r54 * r35);
    r35 = r57 * r77;
    r35 = fmaf(r101, r35, r72 * r92);
    r92 = r0 * r35;
    r92 = r92 * r56;
    r92 = fmaf(r63, r92, r77 * r66);
    r72 = r6 * r63;
    r54 = r71 * r11;
    r55 = r55 * r94;
    r72 = r72 * r54;
    r92 = fmaf(r55, r72, r92);
    r105 = r93 * r63;
    r80 = r48 * r48;
    r80 = r48 * r80;
    r80 = rsqrtf(r80);
    r80 = r47 * r80;
    r80 = r80 * r54;
    r92 = fmaf(r80, r105, r92);
    r48 = r45 * r96;
    r48 = r48 * r11;
    r92 = fmaf(r56, r48, r92);
    r48 = r4 * r2;
    r105 = r0 * r35;
    r72 = r59 * r80;
    r105 = fmaf(r93, r72, r62 * r105);
    r103 = r6 * r59;
    r103 = r103 * r54;
    r105 = fmaf(r55, r103, r105);
    r95 = r52 * r77;
    r95 = r95 * r65;
    r105 = fmaf(r62, r95, r105);
    r104 = r53 * r41;
    r104 = r104 * r11;
    r105 = fmaf(r56, r104, r105);
    r48 = fmaf(r105, r48, r92 * r1);
    r1 = r4 * r2;
    r104 = r0 * r0;
    r95 = r0 * r0;
    r103 = r5 * r30;
    r85 = r16 * r18;
    r85 = r85 * r71;
    r106 = r15 * r17;
    r106 = fmaf(r67, r106, r85);
    r106 = r106 + r88;
    r88 = r5 * r31;
    r76 = r78 + r76;
    r25 = r71 * r25;
    r76 = fmaf(r67, r21, r76);
    r76 = r76 + r25;
    r88 = fmaf(r76, r88, r106 * r103);
    r103 = r23 * r5;
    r81 = r82 + r81;
    r82 = r13 * r17;
    r82 = r82 * r67;
    r21 = r14 * r18;
    r81 = fmaf(r71, r21, r81);
    r81 = r81 + r82;
    r21 = r5 * r27;
    r78 = r13 * r20;
    r107 = r14 * r19;
    r107 = r107 * r71;
    r78 = fmaf(r67, r78, r107);
    r78 = r78 + r73;
    r21 = fmaf(r78, r21, r81 * r103);
    r88 = r88 + r21;
    r103 = r12 * r27;
    r103 = fmaf(r81, r32, r106 * r103);
    r73 = r23 * r5;
    r108 = r5 * r30;
    r108 = fmaf(r78, r108, r76 * r73);
    r103 = r103 + r108;
    r103 = fmaf(r8, r103, r9 * r88);
    r97 = r100 + r97;
    r100 = r15 * r15;
    r100 = r100 * r4;
    r88 = r46 + r100;
    r97 = r97 + r88;
    r73 = r27 * r89;
    r73 = r73 * r81;
    r109 = r30 * r89;
    r109 = r109 * r76;
    r110 = r73 + r109;
    r103 = fmaf(r38, r39, r103);
    r103 = fmaf(r36, r97, r103);
    r103 = fmaf(r10, r110, r103);
    r110 = r34 * r71;
    r97 = r5 * r34;
    r39 = r5 * r26;
    r111 = r5 * r27;
    r112 = r5 * r31;
    r112 = fmaf(r81, r112, r106 * r111);
    r112 = r112 + r108;
    r108 = r13 * r15;
    r108 = r108 * r12;
    r7 = r7 + r108;
    r7 = fmaf(r36, r7, r10 * r112);
    r100 = r91 + r100;
    r100 = r100 + r102;
    r102 = r78 * r90;
    r73 = r73 + r102;
    r91 = r12 * r23;
    r91 = fmaf(r78, r32, r106 * r91);
    r112 = r5 * r30;
    r111 = r5 * r27;
    r111 = fmaf(r76, r111, r81 * r112);
    r91 = r91 + r111;
    r7 = fmaf(r38, r100, r7);
    r7 = fmaf(r8, r73, r7);
    r7 = fmaf(r9, r91, r7);
    r39 = fmaf(r7, r39, r103 * r97);
    r97 = r5 * r33;
    r91 = r12 * r30;
    r76 = fmaf(r76, r32, r106 * r91);
    r76 = r76 + r21;
    r43 = fmaf(r38, r43, r10 * r76);
    r98 = r29 + r98;
    r29 = r23 * r5;
    r38 = r5 * r31;
    r38 = fmaf(r78, r38, r106 * r29);
    r38 = r38 + r111;
    r102 = r109 + r102;
    r43 = fmaf(r36, r98, r43);
    r43 = fmaf(r8, r38, r43);
    r43 = fmaf(r9, r102, r43);
    r39 = fmaf(r43, r97, r39);
    r110 = r110 * r39;
    r110 = fmaf(r94, r110, r103 * r47);
    r103 = r5 * r26;
    r103 = r103 * r7;
    r97 = r4 * r33;
    r97 = r97 * r33;
    r97 = r97 * r39;
    r97 = fmaf(r50, r97, r28 * r103);
    r103 = r5 * r33;
    r103 = r103 * r43;
    r97 = fmaf(r28, r103, r97);
    r102 = r4 * r26;
    r102 = r102 * r26;
    r102 = r102 * r39;
    r97 = fmaf(r50, r102, r97);
    r110 = fmaf(r97, r68, r110 * r24);
    r102 = r61 * r110;
    r102 = fmaf(r110, r69, r101 * r102);
    r103 = r58 * r110;
    r103 = fmaf(r101, r103, r102 * r95);
    r95 = r57 * r110;
    r95 = fmaf(r101, r95, r103 * r104);
    r104 = r0 * r95;
    r103 = r53 * r7;
    r103 = r103 * r11;
    r103 = fmaf(r56, r103, r62 * r104);
    r39 = r39 * r54;
    r39 = r39 * r55;
    r104 = r52 * r110;
    r104 = r104 * r65;
    r103 = fmaf(r62, r104, r103);
    r103 = fmaf(r59, r39, r103);
    r103 = fmaf(r97, r72, r103);
    r104 = r4 * r3;
    r102 = r0 * r95;
    r102 = r102 * r56;
    r38 = r45 * r43;
    r38 = r38 * r11;
    r38 = fmaf(r56, r38, r63 * r102);
    r102 = r97 * r63;
    r38 = fmaf(r80, r102, r38);
    r38 = fmaf(r110, r66, r38);
    r38 = fmaf(r63, r39, r38);
    r104 = fmaf(r38, r104, r103 * r1);
    r1 = r4 * r2;
    r102 = r4 * r26;
    r39 = r5 * r34;
    r98 = r30 * r89;
    r86 = r87 + r86;
    r87 = r14 * r20;
    r86 = fmaf(r67, r87, r86);
    r86 = r86 + r85;
    r98 = r98 * r86;
    r89 = r27 * r89;
    r74 = r70 + r74;
    r70 = r16 * r17;
    r74 = fmaf(r67, r70, r74);
    r74 = r74 + r107;
    r89 = r89 * r74;
    r70 = r98 + r89;
    r107 = r5 * r30;
    r22 = fmaf(r67, r22, r25);
    r22 = r22 + r79;
    r79 = r5 * r31;
    r79 = fmaf(r86, r79, r22 * r107);
    r107 = r5 * r27;
    r67 = r15 * r19;
    r67 = fmaf(r71, r67, r82);
    r67 = r67 + r83;
    r83 = r23 * r5;
    r83 = fmaf(r74, r83, r67 * r107);
    r79 = r79 + r83;
    r79 = fmaf(r9, r79, r10 * r70);
    r108 = r40 + r108;
    r40 = r12 * r27;
    r40 = fmaf(r74, r32, r22 * r40);
    r70 = r5 * r30;
    r107 = r23 * r5;
    r107 = fmaf(r86, r107, r67 * r70);
    r40 = r40 + r107;
    r79 = fmaf(r37, r108, r79);
    r79 = fmaf(r36, r49, r79);
    r79 = fmaf(r8, r40, r79);
    r40 = r5 * r26;
    r49 = r12 * r23;
    r49 = fmaf(r67, r32, r22 * r49);
    r108 = r5 * r27;
    r70 = r5 * r30;
    r70 = fmaf(r74, r70, r86 * r108);
    r49 = r49 + r70;
    r90 = r67 * r90;
    r89 = r89 + r90;
    r89 = fmaf(r8, r89, r9 * r49);
    r51 = r46 + r51;
    r51 = r51 + r99;
    r99 = r5 * r27;
    r46 = r5 * r31;
    r46 = fmaf(r74, r46, r22 * r99);
    r46 = r46 + r107;
    r89 = fmaf(r36, r44, r89);
    r89 = fmaf(r37, r51, r89);
    r89 = fmaf(r10, r46, r89);
    r40 = fmaf(r89, r40, r79 * r39);
    r39 = r5 * r33;
    r90 = r98 + r90;
    r98 = r23 * r5;
    r46 = r5 * r31;
    r46 = fmaf(r67, r46, r22 * r98);
    r46 = r46 + r70;
    r46 = fmaf(r8, r46, r9 * r90);
    r8 = r12 * r30;
    r32 = fmaf(r86, r32, r22 * r8);
    r32 = r32 + r83;
    r75 = r42 + r75;
    r88 = r84 + r88;
    r46 = fmaf(r10, r32, r46);
    r46 = fmaf(r37, r75, r46);
    r46 = fmaf(r36, r88, r46);
    r40 = fmaf(r46, r39, r40);
    r102 = r102 * r26;
    r102 = r102 * r40;
    r39 = r5 * r26;
    r39 = r39 * r89;
    r39 = fmaf(r28, r39, r50 * r102);
    r102 = r4 * r33;
    r102 = r102 * r33;
    r102 = r102 * r40;
    r39 = fmaf(r50, r102, r39);
    r88 = r5 * r33;
    r88 = r88 * r46;
    r39 = fmaf(r28, r88, r39);
    r88 = r34 * r71;
    r88 = r88 * r40;
    r88 = fmaf(r94, r88, r79 * r47);
    r88 = fmaf(r88, r24, r39 * r68);
    r79 = r57 * r88;
    r102 = r0 * r0;
    r36 = r58 * r88;
    r75 = r0 * r0;
    r37 = r61 * r88;
    r37 = fmaf(r101, r37, r88 * r69);
    r75 = fmaf(r37, r75, r101 * r36);
    r102 = fmaf(r75, r102, r101 * r79);
    r79 = r0 * r102;
    r75 = r53 * r89;
    r75 = r75 * r11;
    r75 = fmaf(r56, r75, r62 * r79);
    r79 = r40 * r59;
    r79 = r79 * r54;
    r75 = fmaf(r55, r79, r75);
    r36 = r52 * r88;
    r36 = r36 * r65;
    r75 = fmaf(r62, r36, r75);
    r75 = fmaf(r39, r72, r75);
    r36 = r4 * r3;
    r79 = r39 * r63;
    r79 = fmaf(r88, r66, r80 * r79);
    r37 = r45 * r46;
    r37 = r37 * r11;
    r79 = fmaf(r56, r37, r79);
    r32 = r40 * r63;
    r32 = r32 * r54;
    r79 = fmaf(r55, r32, r79);
    r54 = r0 * r102;
    r54 = r54 * r56;
    r79 = fmaf(r63, r54, r79);
    r36 = fmaf(r79, r36, r75 * r1);
    r1 = r4 * r2;
    r54 = r53 * r11;
    r32 = r26 * r59;
    r37 = r4 * r11;
    r37 = r37 * r55;
    r32 = fmaf(r37, r32, r56 * r54);
    r54 = r12 * r26;
    r54 = r54 * r33;
    r54 = r54 * r33;
    r55 = r5 * r26;
    r55 = fmaf(r28, r55, r50 * r54);
    r54 = r12 * r26;
    r54 = r54 * r26;
    r54 = r54 * r26;
    r55 = fmaf(r50, r54, r55);
    r54 = r34 * r94;
    r54 = r54 * r64;
    r64 = fmaf(r55, r68, r26 * r54);
    r10 = r52 * r64;
    r10 = r10 * r65;
    r32 = fmaf(r62, r10, r32);
    r84 = r57 * r64;
    r42 = r0 * r0;
    r83 = r58 * r64;
    r86 = r0 * r0;
    r8 = r61 * r64;
    r8 = fmaf(r64, r69, r101 * r8);
    r86 = fmaf(r8, r86, r101 * r83);
    r42 = fmaf(r86, r42, r101 * r84);
    r84 = r0 * r42;
    r32 = fmaf(r62, r84, r32);
    r32 = fmaf(r55, r72, r32);
    r84 = r4 * r3;
    r10 = r63 * r37;
    r86 = r55 * r63;
    r86 = fmaf(r80, r86, r26 * r10);
    r83 = r0 * r42;
    r83 = r83 * r56;
    r86 = fmaf(r63, r83, r86);
    r86 = fmaf(r64, r66, r86);
    r84 = fmaf(r86, r84, r32 * r1);
    WriteSum4<float, float>((float *)inout_shared, r48, r104, r36, r84);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r84 = r4 * r3;
    r36 = r45 * r11;
    r36 = fmaf(r33, r10, r56 * r36);
    r104 = r12 * r26;
    r104 = r104 * r26;
    r104 = r104 * r33;
    r48 = r12 * r33;
    r48 = r48 * r33;
    r48 = r48 * r33;
    r48 = fmaf(r50, r48, r50 * r104);
    r104 = r5 * r33;
    r48 = fmaf(r28, r104, r48);
    r104 = r48 * r63;
    r36 = fmaf(r80, r104, r36);
    r54 = fmaf(r48, r68, r33 * r54);
    r28 = r0 * r0;
    r1 = r0 * r0;
    r83 = r61 * r54;
    r83 = fmaf(r101, r83, r54 * r69);
    r8 = r58 * r54;
    r8 = fmaf(r101, r8, r83 * r1);
    r1 = r57 * r54;
    r1 = fmaf(r101, r1, r8 * r28);
    r28 = r0 * r1;
    r28 = r28 * r56;
    r36 = fmaf(r63, r28, r36);
    r36 = fmaf(r54, r66, r36);
    r28 = r4 * r2;
    r104 = r33 * r59;
    r104 = fmaf(r48, r72, r37 * r104);
    r8 = r0 * r1;
    r104 = fmaf(r62, r8, r104);
    r83 = r52 * r54;
    r83 = r83 * r65;
    r104 = fmaf(r62, r83, r104);
    r28 = fmaf(r104, r28, r36 * r84);
    r84 = r4 * r3;
    r83 = r12 * r33;
    r83 = r83 * r33;
    r83 = r83 * r34;
    r8 = r12 * r26;
    r8 = r8 * r26;
    r8 = r8 * r34;
    r8 = fmaf(r50, r8, r50 * r83);
    r83 = r4 * r34;
    r83 = r83 * r34;
    r83 = fmaf(r94, r83, r47);
    r24 = fmaf(r83, r24, r8 * r68);
    r66 = fmaf(r24, r66, r34 * r10);
    r10 = r57 * r24;
    r83 = r0 * r0;
    r68 = r58 * r24;
    r47 = r0 * r0;
    r94 = r61 * r24;
    r94 = fmaf(r101, r94, r24 * r69);
    r47 = fmaf(r94, r47, r101 * r68);
    r83 = fmaf(r47, r83, r101 * r10);
    r10 = r0 * r83;
    r10 = r10 * r56;
    r66 = fmaf(r63, r10, r66);
    r47 = r8 * r63;
    r66 = fmaf(r80, r47, r66);
    r47 = r4 * r2;
    r10 = r52 * r24;
    r10 = r10 * r65;
    r10 = fmaf(r62, r10, r8 * r72);
    r72 = r34 * r59;
    r10 = fmaf(r37, r72, r10);
    r37 = r0 * r83;
    r10 = fmaf(r62, r37, r10);
    r47 = fmaf(r10, r47, r66 * r84);
    WriteSum2<float, float>((float *)inout_shared, r28, r47);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r47 = fmaf(r92, r92, r105 * r105);
    r28 = fmaf(r38, r38, r103 * r103);
    r84 = fmaf(r79, r79, r75 * r75);
    r37 = fmaf(r86, r86, r32 * r32);
    WriteSum4<float, float>((float *)inout_shared, r47, r28, r84, r37);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r37 = fmaf(r36, r36, r104 * r104);
    r84 = fmaf(r10, r10, r66 * r66);
    WriteSum2<float, float>((float *)inout_shared, r37, r84);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r84 = fmaf(r92, r38, r105 * r103);
    r37 = fmaf(r105, r75, r92 * r79);
    r28 = fmaf(r92, r86, r105 * r32);
    r47 = fmaf(r92, r36, r105 * r104);
    WriteSum4<float, float>((float *)inout_shared, r84, r37, r28, r47);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r105 = fmaf(r105, r10, r92 * r66);
    r92 = fmaf(r38, r79, r103 * r75);
    r47 = fmaf(r103, r32, r38 * r86);
    r28 = fmaf(r103, r104, r38 * r36);
    WriteSum4<float, float>((float *)inout_shared, r105, r92, r47, r28);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r38 = fmaf(r38, r66, r103 * r10);
    r103 = fmaf(r75, r32, r79 * r86);
    r28 = fmaf(r79, r36, r75 * r104);
    r79 = fmaf(r79, r66, r75 * r10);
    WriteSum4<float, float>((float *)inout_shared, r38, r103, r28, r79);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r79 = fmaf(r32, r104, r86 * r36);
    r86 = fmaf(r86, r66, r32 * r10);
    r66 = fmaf(r36, r66, r104 * r10);
    WriteSum3<float, float>((float *)inout_shared, r79, r86, r66);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
    float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
    float *principal_point, unsigned int principal_point_num_alloc,
    float *point, unsigned int point_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr,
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
  OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirstKernel<<<
      n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, sensor_from_rig_indices,
      pixel, pixel_num_alloc, pose, pose_num_alloc, focal_and_extra,
      focal_and_extra_num_alloc, principal_point, principal_point_num_alloc,
      point, point_num_alloc, out_res, out_res_num_alloc, out_rTr,
      out_sensor_from_rig_njtr, out_sensor_from_rig_njtr_num_alloc,
      out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, problem_size);
}

} // namespace caspar