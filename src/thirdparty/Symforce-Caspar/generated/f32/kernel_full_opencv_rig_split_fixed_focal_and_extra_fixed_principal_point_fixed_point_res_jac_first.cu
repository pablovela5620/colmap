#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirstKernel(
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
      r105, r106, r107, r108, r109, r110, r111, r112, r113, r114, r115, r116,
      r117, r118, r119, r120, r121, r122, r123, r124, r125, r126, r127, r128,
      r129, r130, r131, r132, r133, r134, r135, r136, r137, r138, r139, r140,
      r141, r142, r143, r144, r145, r146, r147, r148, r149, r150, r151, r152,
      r153, r154, r155, r156;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(principal_point,
                                         0 * principal_point_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx4<1024, float, float, float4>(focal_and_extra,
                                         0 * focal_and_extra_num_alloc,
                                         global_thread_idx, r2, r3, r4, r5);
    ReadIdx4<1024, float, float, float4>(focal_and_extra,
                                         4 * focal_and_extra_num_alloc,
                                         global_thread_idx, r6, r7, r8, r9);
  };
  LoadShared<3, float, float>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r10,
                       r11, r12);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r13, r14, r15);
    r16 = 2.00000000000000000e+00;
  };
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r17, r18, r19,
                       r20);
  };
  __syncthreads();
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r21,
                       r22, r23, r24);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r25 = fmaf(r20, r21, r17 * r24);
    r26 = r18 * r23;
    r27 = -1.00000000000000000e+00;
    r25 = fmaf(r27, r26, r25);
    r25 = fmaf(r19, r22, r25);
    r26 = r16 * r25;
    r28 = r19 * r21;
    r28 = fmaf(r27, r28, r18 * r24);
    r29 = r20 * r22;
    r30 = r17 * r23;
    r28 = r28 + r29;
    r28 = r28 + r30;
    r26 = r26 * r28;
    r31 = fmaf(r18, r21, r19 * r24);
    r32 = r17 * r22;
    r31 = fmaf(r27, r32, r31);
    r31 = fmaf(r20, r23, r31);
    r32 = r16 * r31;
    r33 = fmaf(r18, r22, r17 * r21);
    r33 = fmaf(r19, r23, r33);
    r33 = fmaf(r27, r33, r20 * r24);
    r32 = fmaf(r33, r32, r26);
    r32 = fmaf(r13, r32, r11);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r11, r34, r35);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r36 = r21 * r22;
    r36 = r36 * r16;
    r37 = r23 * r24;
    r37 = r37 * r16;
    r38 = r36 + r37;
    r39 = -2.00000000000000000e+00;
    r40 = r21 * r21;
    r41 = r39 * r40;
    r42 = 1.00000000000000000e+00;
    r43 = r23 * r23;
    r43 = fmaf(r39, r43, r42);
    r44 = r41 + r43;
    r45 = r22 * r23;
    r45 = r45 * r16;
    r46 = r21 * r24;
    r46 = r46 * r39;
    r47 = r45 + r46;
    r48 = r16 * r31;
    r48 = r48 * r28;
    r49 = r39 * r33;
    r50 = fmaf(r25, r49, r48);
    r51 = r31 * r31;
    r51 = r51 * r39;
    r52 = r42 + r51;
    r53 = r25 * r25;
    r53 = r53 * r39;
    r52 = r52 + r53;
    r32 = fmaf(r11, r38, r32);
    r32 = fmaf(r34, r44, r32);
    r32 = fmaf(r35, r47, r32);
    r32 = fmaf(r15, r50, r32);
    r32 = fmaf(r14, r52, r32);
    r52 = r32 * r32;
    r50 = 9.99999999999999955e-07;
    r54 = r16 * r31;
    r54 = r54 * r25;
    r55 = fmaf(r28, r49, r54);
    r55 = fmaf(r13, r55, r12);
    r12 = r21 * r23;
    r12 = r12 * r16;
    r56 = r22 * r24;
    r56 = r56 * r39;
    r57 = r12 + r56;
    r58 = r22 * r22;
    r58 = r58 * r39;
    r59 = r42 + r58;
    r59 = r59 + r41;
    r41 = r21 * r24;
    r41 = r41 * r16;
    r45 = r45 + r41;
    r60 = r16 * r25;
    r60 = fmaf(r33, r60, r48);
    r48 = r39 * r28;
    r48 = r48 * r28;
    r61 = r42 + r48;
    r61 = r61 + r53;
    r55 = fmaf(r11, r57, r55);
    r55 = fmaf(r35, r59, r55);
    r55 = fmaf(r34, r45, r55);
    r55 = fmaf(r14, r60, r55);
    r55 = fmaf(r15, r61, r55);
    r61 = copysign(1.0, r55);
    r61 = fmaf(r50, r61, r55);
    r50 = r61 * r61;
    r55 = 1.0 / r50;
    r52 = r52 * r55;
    r48 = r42 + r48;
    r48 = r48 + r51;
    r48 = fmaf(r13, r48, r10);
    r26 = fmaf(r31, r49, r26);
    r10 = r16 * r28;
    r10 = fmaf(r33, r10, r54);
    r54 = r22 * r24;
    r54 = r54 * r16;
    r12 = r12 + r54;
    r51 = r23 * r24;
    r51 = r51 * r39;
    r36 = r51 + r36;
    r43 = r58 + r43;
    r48 = fmaf(r14, r26, r48);
    r48 = fmaf(r15, r10, r48);
    r48 = fmaf(r35, r12, r48);
    r48 = fmaf(r34, r36, r48);
    r48 = fmaf(r11, r43, r48);
    r10 = r48 * r48;
    r26 = 3.00000000000000000e+00;
    r10 = r10 * r26;
    r10 = fmaf(r55, r10, r52);
    r58 = r48 * r48;
    r58 = r58 * r55;
    r52 = r58 + r52;
    r60 = fmaf(r9, r52, r42);
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         8 * focal_and_extra_num_alloc,
                                         global_thread_idx, r53, r62);
    r63 = r52 * r52;
    r64 = r62 * r52;
    r60 = fmaf(r63, r64, r60);
    r60 = fmaf(r53, r63, r60);
    r64 = 1.0 / r60;
    r65 = r48 * r64;
    r42 = fmaf(r4, r52, r42);
    r66 = r8 * r52;
    r42 = fmaf(r63, r66, r42);
    r42 = fmaf(r5, r63, r42);
    r66 = 1.0 / r61;
    r67 = r42 * r66;
    r65 = fmaf(r67, r65, r7 * r10);
    r10 = r6 * r16;
    r10 = r10 * r55;
    r10 = r10 * r48;
    r65 = fmaf(r32, r10, r65);
    r65 = fmaf(r2, r65, r0);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r0, r68);
    r65 = fmaf(r0, r27, r65);
    r0 = r32 * r32;
    r0 = r0 * r26;
    r0 = fmaf(r55, r0, r58);
    r58 = r7 * r32;
    r69 = r16 * r55;
    r70 = r48 * r69;
    r58 = fmaf(r70, r58, r6 * r0);
    r0 = r32 * r64;
    r58 = fmaf(r67, r0, r58);
    r58 = fmaf(r3, r58, r1);
    r58 = fmaf(r68, r27, r58);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r65, r58);
    r68 = fmaf(r65, r65, r58 * r58);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r68 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r68 = 6.00000000000000000e+00;
    r1 = r48 * r68;
    r0 = r16 * r33;
    r71 = r20 * r23;
    r72 = 5.00000000000000000e-01;
    r71 = r71 * r72;
    r73 = r19 * r72;
    r74 = r24 * r73;
    r75 = r71 + r74;
    r76 = r18 * r21;
    r77 = r17 * r22;
    r78 = -5.00000000000000000e-01;
    r77 = r77 * r78;
    r76 = fmaf(r72, r76, r77);
    r75 = r75 + r76;
    r79 = r19 * r22;
    r79 = r79 * r78;
    r80 = r18 * r23;
    r80 = fmaf(r72, r80, r79);
    r81 = r17 * r24;
    r81 = r81 * r78;
    r82 = r20 * r21;
    r82 = r82 * r78;
    r83 = r81 + r82;
    r80 = r80 + r83;
    r84 = r28 * r80;
    r0 = fmaf(r16, r84, r75 * r0);
    r85 = r16 * r25;
    r86 = r78 * r30;
    r87 = fmaf(r21, r73, r86);
    r88 = r18 * r78;
    r89 = r24 * r88;
    r90 = r78 * r29;
    r91 = r89 + r90;
    r87 = r87 + r91;
    r92 = r16 * r31;
    r93 = r19 * r23;
    r93 = r93 * r78;
    r94 = r22 * r88;
    r95 = r93 + r94;
    r96 = r20 * r24;
    r96 = r96 * r72;
    r97 = r17 * r21;
    r97 = fmaf(r78, r97, r96);
    r95 = r95 + r97;
    r92 = r92 * r95;
    r85 = fmaf(r87, r85, r92);
    r0 = r0 + r85;
    r98 = r16 * r28;
    r98 = r98 * r95;
    r99 = r16 * r25;
    r99 = r99 * r75;
    r100 = r98 + r99;
    r101 = r31 * r39;
    r100 = fmaf(r80, r101, r100);
    r100 = fmaf(r87, r49, r100);
    r100 = fmaf(r14, r100, r15 * r0);
    r0 = r28 * r75;
    r101 = -4.00000000000000000e+00;
    r0 = r0 * r101;
    r102 = r31 * r87;
    r103 = r101 * r102;
    r104 = r0 + r103;
    r100 = fmaf(r13, r104, r100);
    r1 = r1 * r100;
    r104 = r48 * r48;
    r105 = r16 * r28;
    r105 = r105 * r87;
    r106 = r16 * r31;
    r106 = fmaf(r75, r106, r105);
    r107 = r16 * r25;
    r107 = r107 * r80;
    r108 = r16 * r33;
    r108 = r108 * r95;
    r109 = r107 + r108;
    r110 = r106 + r109;
    r75 = fmaf(r75, r49, r39 * r84);
    r75 = r75 + r85;
    r75 = fmaf(r13, r75, r14 * r110);
    r110 = r25 * r95;
    r110 = r110 * r101;
    r0 = r110 + r0;
    r75 = fmaf(r15, r0, r75);
    r0 = -6.00000000000000000e+00;
    r50 = r61 * r50;
    r50 = 1.0 / r50;
    r104 = r104 * r75;
    r104 = r104 * r0;
    r104 = fmaf(r50, r104, r55 * r1);
    r1 = r25 * r39;
    r61 = r95 * r49;
    r1 = fmaf(r80, r1, r61);
    r1 = r1 + r106;
    r103 = r110 + r103;
    r103 = fmaf(r14, r103, r15 * r1);
    r1 = r16 * r33;
    r1 = fmaf(r87, r1, r99);
    r99 = r16 * r31;
    r99 = fmaf(r80, r99, r98);
    r1 = r1 + r99;
    r103 = fmaf(r13, r1, r103);
    r1 = r32 * r103;
    r98 = r39 * r32;
    r110 = r32 * r50;
    r98 = r98 * r75;
    r98 = fmaf(r110, r98, r69 * r1);
    r104 = r104 + r98;
    r1 = r100 * r64;
    r1 = fmaf(r67, r1, r7 * r104);
    r104 = r39 * r48;
    r104 = r104 * r48;
    r104 = r104 * r75;
    r104 = fmaf(r50, r104, r100 * r70);
    r98 = r98 + r104;
    r106 = r5 * r16;
    r106 = r106 * r52;
    r106 = fmaf(r98, r106, r4 * r98);
    r26 = r26 * r63;
    r111 = r8 * r26;
    r106 = fmaf(r98, r111, r106);
    r112 = r48 * r106;
    r112 = r112 * r66;
    r1 = fmaf(r64, r112, r1);
    r113 = r53 * r16;
    r113 = r113 * r52;
    r113 = fmaf(r98, r113, r9 * r98);
    r114 = r62 * r98;
    r113 = fmaf(r26, r114, r113);
    r114 = r48 * r113;
    r60 = r60 * r60;
    r60 = 1.0 / r60;
    r60 = r27 * r60;
    r60 = r60 * r67;
    r1 = fmaf(r60, r114, r1);
    r115 = r27 * r42;
    r115 = r115 * r75;
    r115 = r115 * r55;
    r115 = r115 * r64;
    r116 = r6 * r75;
    r117 = r48 * r101;
    r117 = r117 * r110;
    r1 = fmaf(r117, r116, r1);
    r118 = r6 * r32;
    r118 = r118 * r100;
    r1 = fmaf(r69, r118, r1);
    r1 = fmaf(r103, r10, r1);
    r1 = fmaf(r48, r115, r1);
    r118 = r2 * r1;
    r116 = r32 * r103;
    r116 = r116 * r68;
    r114 = r32 * r75;
    r114 = r114 * r0;
    r114 = fmaf(r110, r114, r55 * r116);
    r114 = r114 + r104;
    r104 = r32 * r60;
    r114 = fmaf(r113, r104, r6 * r114);
    r116 = r32 * r106;
    r116 = r116 * r66;
    r114 = fmaf(r64, r116, r114);
    r112 = r7 * r103;
    r114 = fmaf(r70, r112, r114);
    r119 = r103 * r64;
    r114 = fmaf(r67, r119, r114);
    r120 = r7 * r48;
    r120 = r120 * r32;
    r120 = r120 * r101;
    r120 = r120 * r50;
    r121 = r7 * r32;
    r121 = r121 * r100;
    r114 = fmaf(r69, r121, r114);
    r114 = fmaf(r32, r115, r114);
    r114 = fmaf(r75, r120, r114);
    r121 = r3 * r114;
    r119 = r48 * r68;
    r108 = r105 + r108;
    r105 = r16 * r31;
    r112 = r17 * r22;
    r115 = r21 * r88;
    r112 = fmaf(r72, r112, r115);
    r116 = r19 * r24;
    r116 = r116 * r78;
    r122 = r20 * r23;
    r122 = r122 * r78;
    r123 = r116 + r122;
    r112 = r112 + r123;
    r105 = r105 * r112;
    r124 = r16 * r25;
    r20 = r20 * r21;
    r20 = r20 * r72;
    r125 = r22 * r73;
    r126 = r20 + r125;
    r127 = r17 * r24;
    r88 = r23 * r88;
    r127 = fmaf(r72, r127, r88);
    r126 = r126 + r127;
    r124 = fmaf(r126, r124, r105);
    r108 = r108 + r124;
    r128 = r28 * r95;
    r128 = r128 * r101;
    r129 = r31 * r101;
    r129 = r129 * r126;
    r130 = r128 + r129;
    r130 = fmaf(r13, r130, r15 * r108);
    r108 = fmaf(r126, r49, r39 * r102);
    r131 = r16 * r25;
    r131 = r131 * r95;
    r132 = r16 * r28;
    r132 = fmaf(r112, r132, r131);
    r108 = r108 + r132;
    r130 = fmaf(r14, r108, r130);
    r119 = r119 * r130;
    r108 = r48 * r48;
    r133 = r39 * r28;
    r133 = fmaf(r87, r133, r61);
    r133 = r133 + r124;
    r124 = r16 * r28;
    r124 = r124 * r126;
    r134 = r16 * r33;
    r134 = fmaf(r112, r134, r124);
    r134 = r134 + r85;
    r134 = fmaf(r14, r134, r13 * r133);
    r133 = r25 * r112;
    r85 = r101 * r133;
    r128 = r128 + r85;
    r134 = fmaf(r15, r128, r134);
    r128 = r0 * r134;
    r108 = r108 * r50;
    r108 = fmaf(r128, r108, r55 * r119);
    r119 = r39 * r32;
    r119 = r119 * r134;
    r124 = r92 + r124;
    r92 = r25 * r39;
    r124 = fmaf(r87, r92, r124);
    r124 = fmaf(r112, r49, r124);
    r92 = r16 * r33;
    r102 = fmaf(r16, r102, r126 * r92);
    r102 = r102 + r132;
    r102 = fmaf(r13, r102, r15 * r124);
    r85 = r129 + r85;
    r102 = fmaf(r14, r85, r102);
    r85 = r32 * r102;
    r85 = fmaf(r69, r85, r110 * r119);
    r108 = r108 + r85;
    r119 = r5 * r16;
    r129 = r39 * r48;
    r129 = r129 * r48;
    r129 = r129 * r134;
    r129 = fmaf(r50, r129, r130 * r70);
    r85 = r85 + r129;
    r119 = r119 * r52;
    r119 = fmaf(r4, r85, r85 * r119);
    r119 = fmaf(r85, r111, r119);
    r124 = r48 * r119;
    r124 = r124 * r66;
    r124 = fmaf(r64, r124, r7 * r108);
    r108 = r6 * r134;
    r124 = fmaf(r117, r108, r124);
    r92 = r6 * r32;
    r92 = r92 * r130;
    r124 = fmaf(r69, r92, r124);
    r126 = r27 * r48;
    r126 = r126 * r42;
    r126 = r126 * r134;
    r126 = r126 * r55;
    r124 = fmaf(r64, r126, r124);
    r87 = r53 * r16;
    r87 = r87 * r52;
    r87 = fmaf(r9, r85, r85 * r87);
    r135 = r62 * r85;
    r87 = fmaf(r26, r135, r87);
    r135 = r48 * r87;
    r124 = fmaf(r60, r135, r124);
    r136 = r130 * r64;
    r124 = fmaf(r67, r136, r124);
    r124 = fmaf(r102, r10, r124);
    r136 = r2 * r124;
    r135 = r32 * r110;
    r126 = r32 * r68;
    r126 = r126 * r102;
    r126 = fmaf(r55, r126, r128 * r135);
    r126 = r126 + r129;
    r126 = fmaf(r87, r104, r6 * r126);
    r129 = r32 * r119;
    r129 = r129 * r66;
    r126 = fmaf(r64, r129, r126);
    r135 = r7 * r32;
    r135 = r135 * r130;
    r126 = fmaf(r69, r135, r126);
    r128 = r7 * r102;
    r126 = fmaf(r70, r128, r126);
    r92 = r102 * r64;
    r126 = fmaf(r67, r92, r126);
    r108 = r27 * r32;
    r108 = r108 * r42;
    r108 = r108 * r134;
    r108 = r108 * r55;
    r126 = fmaf(r64, r108, r126);
    r126 = fmaf(r134, r120, r126);
    r108 = r3 * r126;
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r118, r121,
        r136, r108);
    r108 = r48 * r48;
    r136 = r25 * r101;
    r29 = r72 * r29;
    r30 = r72 * r30;
    r121 = r29 + r30;
    r118 = r18 * r24;
    r92 = r19 * r21;
    r92 = r92 * r78;
    r118 = fmaf(r72, r118, r92);
    r121 = r121 + r118;
    r136 = r136 * r121;
    r84 = r101 * r84;
    r78 = r136 + r84;
    r128 = r16 * r31;
    r128 = r128 * r121;
    r131 = r131 + r128;
    r135 = r39 * r28;
    r131 = fmaf(r112, r135, r131);
    r131 = fmaf(r80, r49, r131);
    r131 = fmaf(r13, r131, r15 * r78);
    r78 = r16 * r33;
    r78 = fmaf(r16, r133, r121 * r78);
    r78 = r78 + r99;
    r131 = fmaf(r14, r78, r131);
    r108 = r108 * r0;
    r108 = r108 * r131;
    r78 = r48 * r68;
    r135 = r16 * r28;
    r135 = r135 * r121;
    r107 = r107 + r135;
    r129 = r31 * r39;
    r107 = fmaf(r112, r129, r107);
    r107 = r107 + r61;
    r95 = r31 * r95;
    r95 = r95 * r101;
    r84 = r95 + r84;
    r84 = fmaf(r13, r84, r14 * r107);
    r107 = r16 * r33;
    r107 = fmaf(r80, r107, r128);
    r107 = r107 + r132;
    r84 = fmaf(r15, r107, r84);
    r78 = r78 * r84;
    r78 = fmaf(r55, r78, r50 * r108);
    r108 = r39 * r32;
    r108 = r108 * r131;
    r135 = r105 + r135;
    r135 = r135 + r109;
    r121 = fmaf(r121, r49, r39 * r133);
    r121 = r121 + r99;
    r121 = fmaf(r15, r121, r13 * r135);
    r136 = r95 + r136;
    r121 = fmaf(r14, r136, r121);
    r136 = r32 * r121;
    r136 = fmaf(r69, r136, r110 * r108);
    r78 = r78 + r136;
    r108 = r6 * r32;
    r108 = r108 * r84;
    r108 = fmaf(r69, r108, r7 * r78);
    r78 = r6 * r131;
    r108 = fmaf(r117, r78, r108);
    r95 = r53 * r16;
    r135 = r39 * r48;
    r135 = r135 * r48;
    r135 = r135 * r131;
    r135 = fmaf(r84, r70, r50 * r135);
    r136 = r136 + r135;
    r95 = r95 * r52;
    r95 = fmaf(r9, r136, r136 * r95);
    r99 = r62 * r136;
    r95 = fmaf(r26, r99, r95);
    r99 = r48 * r95;
    r108 = fmaf(r60, r99, r108);
    r133 = r5 * r16;
    r133 = r133 * r52;
    r133 = fmaf(r4, r136, r136 * r133);
    r133 = fmaf(r136, r111, r133);
    r109 = r48 * r133;
    r109 = r109 * r66;
    r108 = fmaf(r64, r109, r108);
    r105 = r27 * r48;
    r105 = r105 * r42;
    r105 = r105 * r131;
    r105 = r105 * r55;
    r108 = fmaf(r64, r105, r108);
    r107 = r84 * r64;
    r108 = fmaf(r67, r107, r108);
    r108 = fmaf(r121, r10, r108);
    r107 = r2 * r108;
    r105 = r32 * r0;
    r105 = r105 * r131;
    r109 = r32 * r68;
    r109 = r109 * r121;
    r109 = fmaf(r55, r109, r110 * r105);
    r109 = r109 + r135;
    r135 = r7 * r32;
    r135 = r135 * r84;
    r135 = fmaf(r69, r135, r6 * r109);
    r109 = r27 * r32;
    r109 = r109 * r42;
    r109 = r109 * r131;
    r109 = r109 * r55;
    r135 = fmaf(r64, r109, r135);
    r105 = r7 * r121;
    r135 = fmaf(r70, r105, r135);
    r99 = r32 * r133;
    r99 = r99 * r66;
    r135 = fmaf(r64, r99, r135);
    r78 = r121 * r64;
    r135 = fmaf(r67, r78, r135);
    r135 = fmaf(r95, r104, r135);
    r135 = fmaf(r131, r120, r135);
    r78 = r3 * r135;
    r99 = r57 * r48;
    r99 = r99 * r48;
    r99 = r99 * r0;
    r105 = r43 * r48;
    r105 = r105 * r68;
    r105 = fmaf(r55, r105, r50 * r99);
    r99 = r39 * r57;
    r99 = r99 * r32;
    r109 = r38 * r32;
    r109 = fmaf(r69, r109, r110 * r99);
    r105 = r105 + r109;
    r99 = r27 * r57;
    r99 = r99 * r48;
    r99 = r99 * r42;
    r99 = r99 * r55;
    r99 = fmaf(r64, r99, r7 * r105);
    r105 = r6 * r43;
    r105 = r105 * r32;
    r99 = fmaf(r69, r105, r99);
    r132 = r6 * r57;
    r99 = fmaf(r117, r132, r99);
    r128 = r39 * r57;
    r128 = r128 * r48;
    r128 = r128 * r48;
    r128 = fmaf(r43, r70, r50 * r128);
    r109 = r109 + r128;
    r80 = r5 * r16;
    r80 = r80 * r52;
    r80 = fmaf(r109, r80, r4 * r109);
    r80 = fmaf(r109, r111, r80);
    r61 = r48 * r80;
    r61 = r61 * r66;
    r99 = fmaf(r64, r61, r99);
    r129 = r43 * r64;
    r99 = fmaf(r67, r129, r99);
    r112 = r53 * r16;
    r112 = r112 * r52;
    r112 = fmaf(r109, r112, r9 * r109);
    r137 = r62 * r109;
    r112 = fmaf(r26, r137, r112);
    r137 = r48 * r112;
    r99 = fmaf(r60, r137, r99);
    r99 = fmaf(r38, r10, r99);
    r137 = r2 * r99;
    r129 = r57 * r32;
    r129 = r129 * r0;
    r61 = r38 * r32;
    r61 = r61 * r68;
    r61 = fmaf(r55, r61, r110 * r129);
    r61 = r61 + r128;
    r128 = r32 * r80;
    r128 = r128 * r66;
    r128 = fmaf(r64, r128, r6 * r61);
    r61 = r7 * r43;
    r61 = r61 * r32;
    r128 = fmaf(r69, r61, r128);
    r129 = r27 * r57;
    r129 = r129 * r32;
    r129 = r129 * r42;
    r129 = r129 * r55;
    r128 = fmaf(r64, r129, r128);
    r132 = r7 * r38;
    r128 = fmaf(r70, r132, r128);
    r105 = r38 * r64;
    r128 = fmaf(r67, r105, r128);
    r128 = fmaf(r112, r104, r128);
    r128 = fmaf(r57, r120, r128);
    r105 = r3 * r128;
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r107, r78,
        r137, r105);
    r105 = r45 * r48;
    r105 = r105 * r48;
    r105 = r105 * r0;
    r137 = r36 * r48;
    r137 = r137 * r68;
    r137 = fmaf(r55, r137, r50 * r105);
    r105 = r39 * r45;
    r105 = r105 * r32;
    r78 = r44 * r32;
    r78 = fmaf(r69, r78, r110 * r105);
    r137 = r137 + r78;
    r105 = r6 * r36;
    r105 = r105 * r32;
    r105 = fmaf(r69, r105, r7 * r137);
    r137 = r6 * r45;
    r105 = fmaf(r117, r137, r105);
    r107 = r27 * r45;
    r107 = r107 * r48;
    r107 = r107 * r42;
    r107 = r107 * r55;
    r105 = fmaf(r64, r107, r105);
    r132 = r5 * r16;
    r129 = r39 * r45;
    r129 = r129 * r48;
    r129 = r129 * r48;
    r129 = fmaf(r36, r70, r50 * r129);
    r78 = r78 + r129;
    r132 = r132 * r52;
    r132 = fmaf(r4, r78, r78 * r132);
    r132 = fmaf(r78, r111, r132);
    r61 = r48 * r132;
    r61 = r61 * r66;
    r105 = fmaf(r64, r61, r105);
    r138 = r53 * r16;
    r138 = r138 * r52;
    r138 = fmaf(r9, r78, r78 * r138);
    r139 = r62 * r78;
    r138 = fmaf(r26, r139, r138);
    r139 = r48 * r138;
    r105 = fmaf(r60, r139, r105);
    r140 = r36 * r64;
    r105 = fmaf(r67, r140, r105);
    r105 = fmaf(r44, r10, r105);
    r140 = r2 * r105;
    r139 = r45 * r32;
    r139 = r139 * r0;
    r61 = r44 * r32;
    r61 = r61 * r68;
    r61 = fmaf(r55, r61, r110 * r139);
    r61 = r61 + r129;
    r129 = r7 * r36;
    r129 = r129 * r32;
    r129 = fmaf(r69, r129, r6 * r61);
    r61 = r7 * r44;
    r129 = fmaf(r70, r61, r129);
    r139 = r44 * r64;
    r129 = fmaf(r67, r139, r129);
    r107 = r32 * r132;
    r107 = r107 * r66;
    r129 = fmaf(r64, r107, r129);
    r137 = r27 * r45;
    r137 = r137 * r32;
    r137 = r137 * r42;
    r137 = r137 * r55;
    r129 = fmaf(r64, r137, r129);
    r129 = fmaf(r45, r120, r129);
    r129 = fmaf(r138, r104, r129);
    r137 = r3 * r129;
    r107 = r12 * r48;
    r107 = r107 * r68;
    r139 = r59 * r48;
    r139 = r139 * r48;
    r139 = r139 * r0;
    r139 = fmaf(r50, r139, r55 * r107);
    r107 = r47 * r32;
    r61 = r39 * r59;
    r61 = r61 * r32;
    r61 = fmaf(r110, r61, r69 * r107);
    r139 = r139 + r61;
    r107 = r6 * r59;
    r107 = fmaf(r117, r107, r7 * r139);
    r139 = r12 * r64;
    r107 = fmaf(r67, r139, r107);
    r141 = r39 * r59;
    r141 = r141 * r48;
    r141 = r141 * r48;
    r141 = fmaf(r50, r141, r12 * r70);
    r61 = r61 + r141;
    r142 = r53 * r16;
    r142 = r142 * r52;
    r142 = fmaf(r61, r142, r9 * r61);
    r143 = r62 * r61;
    r142 = fmaf(r26, r143, r142);
    r143 = r48 * r142;
    r107 = fmaf(r60, r143, r107);
    r144 = r27 * r59;
    r144 = r144 * r48;
    r144 = r144 * r42;
    r144 = r144 * r55;
    r107 = fmaf(r64, r144, r107);
    r145 = r5 * r16;
    r145 = r145 * r52;
    r145 = fmaf(r61, r145, r4 * r61);
    r145 = fmaf(r61, r111, r145);
    r146 = r48 * r145;
    r146 = r146 * r66;
    r107 = fmaf(r64, r146, r107);
    r147 = r6 * r12;
    r147 = r147 * r32;
    r107 = fmaf(r69, r147, r107);
    r107 = fmaf(r47, r10, r107);
    r147 = r2 * r107;
    r146 = r47 * r32;
    r146 = r146 * r68;
    r144 = r59 * r32;
    r144 = r144 * r0;
    r144 = fmaf(r110, r144, r55 * r146);
    r144 = r144 + r141;
    r144 = fmaf(r59, r120, r6 * r144);
    r141 = r7 * r47;
    r144 = fmaf(r70, r141, r144);
    r146 = r27 * r59;
    r146 = r146 * r32;
    r146 = r146 * r42;
    r146 = r146 * r55;
    r144 = fmaf(r64, r146, r144);
    r143 = r47 * r64;
    r144 = fmaf(r67, r143, r144);
    r139 = r32 * r145;
    r139 = r139 * r66;
    r144 = fmaf(r64, r139, r144);
    r148 = r7 * r12;
    r148 = r148 * r32;
    r144 = fmaf(r69, r148, r144);
    r144 = fmaf(r142, r104, r144);
    r148 = r3 * r144;
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r140, r137,
        r147, r148);
    r148 = r2 * r27;
    r148 = r148 * r65;
    r147 = r3 * r27;
    r147 = r147 * r58;
    r147 = fmaf(r114, r147, r1 * r148);
    r148 = r2 * r27;
    r148 = r148 * r65;
    r137 = r3 * r27;
    r137 = r137 * r58;
    r137 = fmaf(r126, r137, r124 * r148);
    r148 = r3 * r27;
    r148 = r148 * r58;
    r140 = r2 * r27;
    r140 = r140 * r65;
    r140 = fmaf(r108, r140, r135 * r148);
    r148 = r3 * r27;
    r148 = r148 * r58;
    r139 = r2 * r27;
    r139 = r139 * r65;
    r139 = fmaf(r99, r139, r128 * r148);
    WriteSum4<float, float>((float *)inout_shared, r147, r137, r140, r139);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r139 = r3 * r27;
    r139 = r139 * r58;
    r140 = r2 * r27;
    r140 = r140 * r65;
    r140 = fmaf(r105, r140, r129 * r139);
    r139 = r3 * r27;
    r139 = r139 * r58;
    r137 = r2 * r27;
    r137 = r137 * r65;
    r137 = fmaf(r107, r137, r144 * r139);
    WriteSum2<float, float>((float *)inout_shared, r140, r137);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r137 = r1 * r1;
    r140 = r2 * r2;
    r139 = r3 * r3;
    r147 = r114 * r114;
    r147 = fmaf(r139, r147, r140 * r137);
    r137 = r126 * r126;
    r148 = r124 * r124;
    r148 = fmaf(r140, r148, r139 * r137);
    r137 = r135 * r135;
    r143 = r108 * r108;
    r143 = fmaf(r140, r143, r139 * r137);
    r137 = r128 * r128;
    r146 = r99 * r99;
    r146 = fmaf(r140, r146, r139 * r137);
    WriteSum4<float, float>((float *)inout_shared, r147, r148, r143, r146);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r146 = r129 * r129;
    r143 = r105 * r105;
    r143 = fmaf(r140, r143, r139 * r146);
    r146 = r107 * r107;
    r148 = r144 * r144;
    r148 = fmaf(r139, r148, r140 * r146);
    WriteSum2<float, float>((float *)inout_shared, r143, r148);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r148 = r1 * r124;
    r143 = r114 * r126;
    r143 = fmaf(r139, r143, r140 * r148);
    r148 = r1 * r108;
    r146 = r114 * r135;
    r146 = fmaf(r139, r146, r140 * r148);
    r148 = r114 * r128;
    r147 = r1 * r99;
    r147 = fmaf(r140, r147, r139 * r148);
    r148 = r1 * r105;
    r137 = r114 * r129;
    r137 = fmaf(r139, r137, r140 * r148);
    WriteSum4<float, float>((float *)inout_shared, r143, r146, r147, r137);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r137 = r114 * r144;
    r147 = r1 * r107;
    r147 = fmaf(r140, r147, r139 * r137);
    r137 = r126 * r135;
    r146 = r124 * r108;
    r146 = fmaf(r140, r146, r139 * r137);
    r137 = r124 * r99;
    r143 = r126 * r128;
    r143 = fmaf(r139, r143, r140 * r137);
    r137 = r126 * r129;
    r148 = r124 * r105;
    r148 = fmaf(r140, r148, r139 * r137);
    WriteSum4<float, float>((float *)inout_shared, r147, r146, r143, r148);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r148 = r124 * r107;
    r143 = r126 * r144;
    r143 = fmaf(r139, r143, r140 * r148);
    r148 = r135 * r128;
    r146 = r108 * r99;
    r146 = fmaf(r140, r146, r139 * r148);
    r148 = r135 * r129;
    r147 = r108 * r105;
    r147 = fmaf(r140, r147, r139 * r148);
    r148 = r135 * r144;
    r137 = r108 * r107;
    r137 = fmaf(r140, r137, r139 * r148);
    WriteSum4<float, float>((float *)inout_shared, r143, r146, r147, r137);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r137 = r99 * r105;
    r147 = r128 * r129;
    r147 = fmaf(r139, r147, r140 * r137);
    r137 = r99 * r107;
    r146 = r128 * r144;
    r146 = fmaf(r139, r146, r140 * r137);
    r137 = r105 * r107;
    r143 = r129 * r144;
    r143 = fmaf(r139, r143, r140 * r137);
    WriteSum3<float, float>((float *)inout_shared, r147, r146, r143);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r143 = r48 * r68;
    r146 = r16 * r28;
    r125 = r125 + r88;
    r125 = r125 + r83;
    r83 = r16 * r33;
    r71 = r77 + r71;
    r71 = r71 + r116;
    r71 = r71 + r115;
    r83 = fmaf(r71, r83, r125 * r146);
    r146 = r16 * r31;
    r116 = r18 * r22;
    r116 = r116 * r72;
    r73 = r23 * r73;
    r147 = r116 + r73;
    r147 = r147 + r97;
    r97 = r16 * r25;
    r90 = r90 + r86;
    r90 = r90 + r118;
    r97 = fmaf(r90, r97, r147 * r146);
    r83 = r83 + r97;
    r83 = fmaf(r34, r12, r15 * r83);
    r146 = r21 * r22;
    r146 = r146 * r39;
    r37 = r37 + r146;
    r118 = r31 * r101;
    r118 = r118 * r90;
    r137 = r28 * r101;
    r137 = r137 * r71;
    r148 = r118 + r137;
    r141 = r31 * r39;
    r141 = fmaf(r90, r49, r125 * r141);
    r149 = r16 * r28;
    r150 = r16 * r25;
    r150 = fmaf(r71, r150, r147 * r149);
    r141 = r141 + r150;
    r83 = fmaf(r35, r37, r83);
    r83 = fmaf(r13, r148, r83);
    r83 = fmaf(r14, r141, r83);
    r143 = r143 * r83;
    r141 = r48 * r48;
    r148 = r16 * r25;
    r37 = r16 * r33;
    r37 = fmaf(r147, r37, r125 * r148);
    r148 = r16 * r28;
    r149 = r16 * r31;
    r149 = fmaf(r71, r149, r90 * r148);
    r37 = r37 + r149;
    r148 = r39 * r28;
    r71 = fmaf(r71, r49, r125 * r148);
    r71 = r71 + r97;
    r71 = fmaf(r13, r71, r14 * r37);
    r37 = r23 * r23;
    r97 = r27 * r40;
    r148 = r37 + r97;
    r151 = r24 * r24;
    r152 = r22 * r22;
    r152 = r152 * r27;
    r153 = r151 + r152;
    r154 = r148 + r153;
    r155 = r22 * r23;
    r155 = r155 * r39;
    r46 = r46 + r155;
    r156 = r25 * r101;
    r156 = r156 * r147;
    r137 = r137 + r156;
    r71 = fmaf(r34, r154, r71);
    r71 = fmaf(r35, r46, r71);
    r71 = fmaf(r15, r137, r71);
    r141 = r141 * r0;
    r141 = r141 * r71;
    r141 = fmaf(r50, r141, r55 * r143);
    r143 = r39 * r32;
    r143 = r143 * r71;
    r156 = r118 + r156;
    r118 = r25 * r39;
    r147 = fmaf(r147, r49, r125 * r118);
    r147 = r147 + r149;
    r147 = fmaf(r15, r147, r14 * r156);
    r152 = r37 + r152;
    r37 = r27 * r151;
    r156 = r40 + r37;
    r152 = r152 + r156;
    r149 = r16 * r31;
    r118 = r16 * r33;
    r118 = fmaf(r90, r118, r125 * r149);
    r118 = r118 + r150;
    r147 = fmaf(r35, r152, r147);
    r147 = fmaf(r34, r47, r147);
    r147 = fmaf(r13, r118, r147);
    r118 = r32 * r147;
    r118 = fmaf(r69, r118, r110 * r143);
    r141 = r141 + r118;
    r143 = r83 * r64;
    r143 = fmaf(r67, r143, r7 * r141);
    r141 = r6 * r71;
    r143 = fmaf(r117, r141, r143);
    r152 = r27 * r48;
    r152 = r152 * r42;
    r152 = r152 * r71;
    r152 = r152 * r55;
    r143 = fmaf(r64, r152, r143);
    r150 = r39 * r48;
    r150 = r150 * r48;
    r150 = r150 * r71;
    r150 = fmaf(r50, r150, r83 * r70);
    r118 = r118 + r150;
    r149 = r5 * r16;
    r149 = r149 * r52;
    r149 = fmaf(r118, r149, r4 * r118);
    r149 = fmaf(r118, r111, r149);
    r90 = r48 * r149;
    r90 = r90 * r66;
    r143 = fmaf(r64, r90, r143);
    r125 = r6 * r32;
    r125 = r125 * r83;
    r143 = fmaf(r69, r125, r143);
    r137 = r53 * r16;
    r137 = r137 * r52;
    r137 = fmaf(r118, r137, r9 * r118);
    r46 = r62 * r118;
    r137 = fmaf(r26, r46, r137);
    r46 = r48 * r137;
    r143 = fmaf(r60, r46, r143);
    r143 = fmaf(r147, r10, r143);
    r46 = r2 * r143;
    r125 = r32 * r0;
    r125 = r125 * r71;
    r90 = r32 * r68;
    r90 = r90 * r147;
    r90 = fmaf(r55, r90, r110 * r125);
    r90 = r90 + r150;
    r150 = r27 * r32;
    r150 = r150 * r42;
    r150 = r150 * r71;
    r150 = r150 * r55;
    r150 = fmaf(r64, r150, r6 * r90);
    r90 = r7 * r147;
    r150 = fmaf(r70, r90, r150);
    r125 = r147 * r64;
    r150 = fmaf(r67, r125, r150);
    r152 = r7 * r32;
    r152 = r152 * r83;
    r150 = fmaf(r69, r152, r150);
    r141 = r32 * r149;
    r141 = r141 * r66;
    r150 = fmaf(r64, r141, r150);
    r150 = fmaf(r71, r120, r150);
    r150 = fmaf(r137, r104, r150);
    r141 = r3 * r150;
    r152 = r48 * r68;
    r125 = r16 * r28;
    r30 = r92 + r30;
    r30 = r30 + r91;
    r91 = r16 * r33;
    r90 = r17 * r21;
    r90 = r90 * r72;
    r72 = r96 + r90;
    r72 = r72 + r94;
    r72 = r72 + r73;
    r91 = fmaf(r72, r91, r30 * r125);
    r125 = r16 * r31;
    r122 = r77 + r122;
    r122 = r122 + r74;
    r122 = r122 + r115;
    r115 = r16 * r25;
    r81 = r81 + r79;
    r81 = r81 + r20;
    r81 = r81 + r88;
    r115 = fmaf(r81, r115, r122 * r125);
    r91 = r91 + r115;
    r125 = r21 * r23;
    r125 = r125 * r39;
    r56 = r56 + r125;
    r56 = fmaf(r11, r56, r15 * r91);
    r91 = r23 * r23;
    r91 = r91 * r27;
    r40 = r40 + r91;
    r40 = r40 + r153;
    r153 = r31 * r101;
    r153 = r153 * r81;
    r88 = r28 * r101;
    r88 = r88 * r72;
    r20 = r153 + r88;
    r74 = r31 * r39;
    r74 = fmaf(r81, r49, r30 * r74);
    r77 = r16 * r25;
    r73 = r16 * r28;
    r73 = fmaf(r122, r73, r72 * r77);
    r74 = r74 + r73;
    r56 = fmaf(r35, r40, r56);
    r56 = fmaf(r13, r20, r56);
    r56 = fmaf(r14, r74, r56);
    r152 = r152 * r56;
    r74 = r48 * r48;
    r20 = r16 * r25;
    r40 = r16 * r33;
    r40 = fmaf(r122, r40, r30 * r20);
    r20 = r16 * r31;
    r77 = r16 * r28;
    r77 = fmaf(r81, r77, r72 * r20);
    r40 = r40 + r77;
    r20 = r39 * r28;
    r72 = fmaf(r72, r49, r30 * r20);
    r72 = r72 + r115;
    r72 = fmaf(r13, r72, r14 * r40);
    r40 = r22 * r22;
    r91 = r40 + r91;
    r156 = r156 + r91;
    r115 = r25 * r101;
    r115 = r115 * r122;
    r88 = r115 + r88;
    r72 = fmaf(r35, r57, r72);
    r72 = fmaf(r11, r156, r72);
    r72 = fmaf(r15, r88, r72);
    r74 = r74 * r0;
    r74 = r74 * r72;
    r74 = fmaf(r50, r74, r55 * r152);
    r152 = r39 * r32;
    r152 = r152 * r72;
    r88 = r25 * r39;
    r122 = fmaf(r122, r49, r30 * r88);
    r122 = r122 + r77;
    r35 = fmaf(r35, r38, r15 * r122);
    r155 = r41 + r155;
    r41 = r16 * r31;
    r122 = r16 * r33;
    r122 = fmaf(r81, r122, r30 * r41);
    r122 = r122 + r73;
    r153 = r115 + r153;
    r35 = fmaf(r11, r155, r35);
    r35 = fmaf(r13, r122, r35);
    r35 = fmaf(r14, r153, r35);
    r153 = r32 * r35;
    r153 = fmaf(r69, r153, r110 * r152);
    r74 = r74 + r153;
    r74 = fmaf(r35, r10, r7 * r74);
    r152 = r39 * r48;
    r152 = r152 * r48;
    r152 = r152 * r72;
    r152 = fmaf(r50, r152, r56 * r70);
    r153 = r153 + r152;
    r122 = r5 * r16;
    r122 = r122 * r52;
    r122 = fmaf(r153, r122, r4 * r153);
    r122 = fmaf(r153, r111, r122);
    r155 = r48 * r122;
    r155 = r155 * r66;
    r74 = fmaf(r64, r155, r74);
    r115 = r56 * r64;
    r74 = fmaf(r67, r115, r74);
    r73 = r6 * r32;
    r73 = r73 * r56;
    r74 = fmaf(r69, r73, r74);
    r41 = r6 * r72;
    r74 = fmaf(r117, r41, r74);
    r81 = r27 * r48;
    r81 = r81 * r42;
    r81 = r81 * r72;
    r81 = r81 * r55;
    r74 = fmaf(r64, r81, r74);
    r30 = r53 * r16;
    r30 = r30 * r52;
    r30 = fmaf(r153, r30, r9 * r153);
    r77 = r62 * r153;
    r30 = fmaf(r26, r77, r30);
    r77 = r48 * r30;
    r74 = fmaf(r60, r77, r74);
    r77 = r2 * r74;
    r81 = r32 * r0;
    r81 = r81 * r72;
    r41 = r32 * r68;
    r41 = r41 * r35;
    r41 = fmaf(r55, r41, r110 * r81);
    r41 = r41 + r152;
    r152 = r7 * r35;
    r152 = fmaf(r70, r152, r6 * r41);
    r41 = r35 * r64;
    r152 = fmaf(r67, r41, r152);
    r81 = r7 * r32;
    r81 = r81 * r56;
    r152 = fmaf(r69, r81, r152);
    r73 = r27 * r32;
    r73 = r73 * r42;
    r73 = r73 * r72;
    r73 = r73 * r55;
    r152 = fmaf(r64, r73, r152);
    r115 = r32 * r122;
    r115 = r115 * r66;
    r152 = fmaf(r64, r115, r152);
    r152 = fmaf(r72, r120, r152);
    r152 = fmaf(r30, r104, r152);
    r115 = r3 * r152;
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r46, r141, r77, r115);
    r115 = r48 * r48;
    r77 = r25 * r101;
    r89 = r92 + r89;
    r89 = r89 + r86;
    r89 = r89 + r29;
    r77 = r77 * r89;
    r29 = r28 * r101;
    r79 = r82 + r79;
    r79 = r79 + r127;
    r29 = r29 * r79;
    r127 = r77 + r29;
    r82 = r16 * r25;
    r123 = r76 + r123;
    r76 = r16 * r33;
    r76 = fmaf(r89, r76, r123 * r82);
    r82 = r16 * r28;
    r93 = r96 + r93;
    r93 = r93 + r116;
    r93 = r93 + r90;
    r90 = r16 * r31;
    r90 = fmaf(r79, r90, r93 * r82);
    r76 = r76 + r90;
    r76 = fmaf(r14, r76, r15 * r127);
    r125 = r54 + r125;
    r54 = r39 * r28;
    r54 = fmaf(r79, r49, r123 * r54);
    r127 = r16 * r25;
    r82 = r16 * r31;
    r82 = fmaf(r89, r82, r93 * r127);
    r54 = r54 + r82;
    r76 = fmaf(r34, r125, r76);
    r76 = fmaf(r11, r45, r76);
    r76 = fmaf(r13, r54, r76);
    r115 = r115 * r0;
    r115 = r115 * r76;
    r54 = r48 * r68;
    r125 = r31 * r39;
    r125 = fmaf(r93, r49, r123 * r125);
    r127 = r16 * r28;
    r116 = r16 * r25;
    r116 = fmaf(r79, r116, r89 * r127);
    r125 = r125 + r116;
    r101 = r31 * r101;
    r101 = r101 * r93;
    r29 = r29 + r101;
    r29 = fmaf(r13, r29, r14 * r125);
    r37 = r40 + r37;
    r37 = r37 + r148;
    r148 = r16 * r28;
    r40 = r16 * r33;
    r40 = fmaf(r79, r40, r123 * r148);
    r40 = r40 + r82;
    r29 = fmaf(r11, r36, r29);
    r29 = fmaf(r34, r37, r29);
    r29 = fmaf(r15, r40, r29);
    r54 = r54 * r29;
    r54 = fmaf(r55, r54, r50 * r115);
    r115 = r39 * r32;
    r115 = r115 * r76;
    r101 = r77 + r101;
    r77 = r16 * r31;
    r40 = r16 * r33;
    r40 = fmaf(r93, r40, r123 * r77);
    r40 = r40 + r116;
    r40 = fmaf(r13, r40, r14 * r101);
    r13 = r25 * r39;
    r49 = fmaf(r89, r49, r123 * r13);
    r49 = r49 + r90;
    r146 = r51 + r146;
    r97 = r151 + r97;
    r97 = r97 + r91;
    r40 = fmaf(r15, r49, r40);
    r40 = fmaf(r34, r146, r40);
    r40 = fmaf(r11, r97, r40);
    r97 = r32 * r40;
    r97 = fmaf(r69, r97, r110 * r115);
    r54 = r54 + r97;
    r115 = r27 * r48;
    r115 = r115 * r42;
    r115 = r115 * r76;
    r115 = r115 * r55;
    r115 = fmaf(r64, r115, r7 * r54);
    r54 = r29 * r64;
    r115 = fmaf(r67, r54, r115);
    r11 = r6 * r32;
    r11 = r11 * r29;
    r115 = fmaf(r69, r11, r115);
    r146 = r6 * r76;
    r115 = fmaf(r117, r146, r115);
    r34 = r53 * r16;
    r49 = r39 * r48;
    r49 = r49 * r48;
    r49 = r49 * r76;
    r49 = fmaf(r29, r70, r50 * r49);
    r97 = r97 + r49;
    r34 = r34 * r52;
    r34 = fmaf(r9, r97, r97 * r34);
    r15 = r62 * r97;
    r34 = fmaf(r26, r15, r34);
    r15 = r48 * r34;
    r115 = fmaf(r60, r15, r115);
    r91 = r5 * r16;
    r91 = r91 * r52;
    r91 = fmaf(r4, r97, r97 * r91);
    r91 = fmaf(r97, r111, r91);
    r151 = r48 * r91;
    r151 = r151 * r66;
    r115 = fmaf(r64, r151, r115);
    r115 = fmaf(r40, r10, r115);
    r151 = r2 * r115;
    r15 = r32 * r0;
    r15 = r15 * r76;
    r146 = r32 * r68;
    r146 = r146 * r40;
    r146 = fmaf(r55, r146, r110 * r15);
    r146 = r146 + r49;
    r49 = r40 * r64;
    r49 = fmaf(r67, r49, r6 * r146);
    r146 = r32 * r91;
    r146 = r146 * r66;
    r49 = fmaf(r64, r146, r49);
    r15 = r7 * r32;
    r15 = r15 * r29;
    r49 = fmaf(r69, r15, r49);
    r11 = r27 * r32;
    r11 = r11 * r42;
    r11 = r11 * r76;
    r11 = r11 * r55;
    r49 = fmaf(r64, r11, r49);
    r54 = r7 * r40;
    r49 = fmaf(r70, r54, r49);
    r49 = fmaf(r34, r104, r49);
    r49 = fmaf(r76, r120, r49);
    r54 = r3 * r49;
    r11 = r6 * r32;
    r15 = r62 * r48;
    r146 = r68 * r55;
    r146 = r146 * r63;
    r15 = fmaf(r146, r15, r9 * r70);
    r63 = r53 * r52;
    r51 = 4.00000000000000000e+00;
    r63 = r63 * r51;
    r63 = r63 * r55;
    r15 = fmaf(r48, r63, r15);
    r90 = r48 * r15;
    r90 = fmaf(r60, r90, r69 * r11);
    r11 = r7 * r48;
    r11 = r11 * r68;
    r90 = fmaf(r55, r11, r90);
    r89 = r5 * r48;
    r89 = r89 * r52;
    r89 = r89 * r51;
    r89 = fmaf(r55, r89, r4 * r70);
    r13 = r8 * r146;
    r89 = fmaf(r48, r13, r89);
    r123 = r48 * r89;
    r123 = r123 * r66;
    r90 = fmaf(r64, r123, r90);
    r67 = r64 * r67;
    r90 = r90 + r67;
    r123 = r2 * r90;
    r11 = r32 * r89;
    r11 = r11 * r66;
    r11 = fmaf(r64, r11, r15 * r104);
    r101 = r7 * r32;
    r101 = fmaf(r69, r101, r10);
    r11 = r11 + r101;
    r10 = r3 * r11;
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r151, r54, r123, r10);
    r10 = r9 * r32;
    r123 = r62 * r32;
    r123 = fmaf(r146, r123, r69 * r10);
    r123 = fmaf(r32, r63, r123);
    r63 = r48 * r123;
    r10 = r4 * r32;
    r13 = fmaf(r32, r13, r69 * r10);
    r10 = r5 * r32;
    r10 = r10 * r52;
    r10 = r10 * r51;
    r13 = fmaf(r55, r10, r13);
    r10 = r48 * r13;
    r10 = r10 * r66;
    r10 = fmaf(r64, r10, r60 * r63);
    r10 = r10 + r101;
    r101 = r2 * r10;
    r63 = r32 * r13;
    r63 = r63 * r66;
    r63 = fmaf(r64, r63, r67);
    r67 = r6 * r32;
    r67 = r67 * r68;
    r63 = fmaf(r55, r67, r63);
    r63 = fmaf(r123, r104, r63);
    r63 = fmaf(r7, r70, r63);
    r70 = r3 * r63;
    r67 = r39 * r32;
    r67 = r67 * r110;
    r51 = r48 * r48;
    r51 = r51 * r0;
    r51 = fmaf(r50, r51, r67);
    r69 = r27 * r48;
    r69 = r69 * r42;
    r69 = r69 * r55;
    r69 = fmaf(r64, r69, r7 * r51);
    r51 = r53 * r16;
    r146 = r39 * r48;
    r146 = r146 * r48;
    r146 = r146 * r50;
    r67 = r146 + r67;
    r51 = r51 * r52;
    r51 = fmaf(r9, r67, r67 * r51);
    r50 = r62 * r67;
    r51 = fmaf(r26, r50, r51);
    r50 = r48 * r51;
    r69 = fmaf(r60, r50, r69);
    r60 = r5 * r16;
    r60 = r60 * r52;
    r60 = fmaf(r4, r67, r67 * r60);
    r60 = fmaf(r67, r111, r60);
    r111 = r48 * r60;
    r111 = r111 * r66;
    r69 = fmaf(r64, r111, r69);
    r69 = fmaf(r6, r117, r69);
    r111 = r2 * r69;
    r117 = r32 * r0;
    r117 = fmaf(r110, r117, r146);
    r117 = fmaf(r6, r117, r120);
    r120 = r32 * r60;
    r120 = r120 * r66;
    r117 = fmaf(r64, r120, r117);
    r66 = r27 * r32;
    r66 = r66 * r42;
    r66 = r66 * r55;
    r117 = fmaf(r64, r66, r117);
    r117 = fmaf(r51, r104, r117);
    r66 = r3 * r117;
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r101, r70, r111, r66);
    r66 = r2 * r27;
    r66 = r66 * r65;
    r111 = r3 * r27;
    r111 = r111 * r58;
    r111 = fmaf(r150, r111, r143 * r66);
    r66 = r2 * r27;
    r66 = r66 * r65;
    r70 = r3 * r27;
    r70 = r70 * r58;
    r70 = fmaf(r152, r70, r74 * r66);
    r66 = r3 * r27;
    r66 = r66 * r58;
    r101 = r2 * r27;
    r101 = r101 * r65;
    r101 = fmaf(r115, r101, r49 * r66);
    r66 = r2 * r27;
    r66 = r66 * r65;
    r104 = r3 * r27;
    r104 = r104 * r58;
    r104 = fmaf(r11, r104, r90 * r66);
    WriteSum4<float, float>((float *)inout_shared, r111, r70, r101, r104);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r104 = r3 * r27;
    r104 = r104 * r58;
    r101 = r2 * r27;
    r101 = r101 * r65;
    r101 = fmaf(r10, r101, r63 * r104);
    r104 = r3 * r27;
    r104 = r104 * r58;
    r58 = r2 * r27;
    r58 = r58 * r65;
    r58 = fmaf(r69, r58, r117 * r104);
    WriteSum2<float, float>((float *)inout_shared, r101, r58);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r58 = r150 * r139;
    r101 = r143 * r140;
    r143 = fmaf(r143, r101, r150 * r58);
    r150 = r152 * r152;
    r104 = r74 * r74;
    r104 = fmaf(r140, r104, r139 * r150);
    r150 = r115 * r115;
    r65 = r49 * r49;
    r65 = fmaf(r139, r65, r140 * r150);
    r150 = r11 * r11;
    r70 = r90 * r90;
    r70 = fmaf(r140, r70, r139 * r150);
    WriteSum4<float, float>((float *)inout_shared, r143, r104, r65, r70);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r70 = r63 * r63;
    r65 = r10 * r10;
    r65 = fmaf(r140, r65, r139 * r70);
    r70 = r117 * r117;
    r104 = r69 * r69;
    r104 = fmaf(r140, r104, r139 * r70);
    WriteSum2<float, float>((float *)inout_shared, r65, r104);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r104 = fmaf(r152, r58, r74 * r101);
    r65 = fmaf(r115, r101, r49 * r58);
    r70 = fmaf(r90, r101, r11 * r58);
    r143 = fmaf(r63, r58, r10 * r101);
    WriteSum4<float, float>((float *)inout_shared, r104, r65, r70, r143);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r101 = fmaf(r69, r101, r117 * r58);
    r58 = r74 * r115;
    r143 = r152 * r49;
    r143 = fmaf(r139, r143, r140 * r58);
    r58 = r152 * r11;
    r70 = r74 * r90;
    r70 = fmaf(r140, r70, r139 * r58);
    r58 = r152 * r63;
    r65 = r74 * r10;
    r65 = fmaf(r140, r65, r139 * r58);
    WriteSum4<float, float>((float *)inout_shared, r101, r143, r70, r65);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r65 = r74 * r69;
    r70 = r152 * r117;
    r70 = fmaf(r139, r70, r140 * r65);
    r65 = r49 * r11;
    r143 = r115 * r90;
    r143 = fmaf(r140, r143, r139 * r65);
    r65 = r115 * r10;
    r101 = r49 * r63;
    r101 = fmaf(r139, r101, r140 * r65);
    r65 = r49 * r117;
    r58 = r115 * r69;
    r58 = fmaf(r140, r58, r139 * r65);
    WriteSum4<float, float>((float *)inout_shared, r70, r143, r101, r58);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r58 = r11 * r63;
    r101 = r90 * r10;
    r101 = fmaf(r140, r101, r139 * r58);
    r58 = r11 * r117;
    r143 = r90 * r69;
    r143 = fmaf(r140, r143, r139 * r58);
    r58 = r63 * r117;
    r70 = r10 * r69;
    r70 = fmaf(r140, r70, r139 * r58);
    WriteSum3<float, float>((float *)inout_shared, r101, r143, r70);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirst(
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
  FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirstKernel<<<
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