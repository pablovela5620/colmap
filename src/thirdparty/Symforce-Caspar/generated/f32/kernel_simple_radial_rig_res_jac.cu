#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_rig_res_jac.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) SimpleRadialRigResJacKernel(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *calib,
    unsigned int calib_num_alloc, SharedIndex *calib_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *out_pose_jac,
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
    float *out_calib_jac, unsigned int out_calib_jac_num_alloc,
    float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
    float *const out_calib_precond_diag,
    unsigned int out_calib_precond_diag_num_alloc,
    float *const out_calib_precond_tril,
    unsigned int out_calib_precond_tril_num_alloc, float *out_point_jac,
    unsigned int out_point_jac_num_alloc, float *const out_point_njtr,
    unsigned int out_point_njtr_num_alloc, float *const out_point_precond_diag,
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
  __shared__ SharedIndex calib_indices_loc[1024];
  calib_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? calib_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});
  __shared__ SharedIndex point_indices_loc[1024];
  point_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? point_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75,
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90,
      r91, r92, r93, r94, r95, r96, r97, r98, r99, r100, r101, r102, r103, r104,
      r105, r106, r107, r108, r109, r110, r111, r112, r113, r114, r115, r116,
      r117, r118, r119, r120, r121, r122, r123, r124, r125, r126;
  LoadShared<4, float, float>(calib, 0 * calib_num_alloc, calib_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       calib_indices_loc[threadIdx.x].target, r0, r1, r2, r3);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r4, r5);
    r6 = -1.00000000000000000e+00;
    r4 = fmaf(r4, r6, r2);
  };
  LoadShared<3, float, float>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r2, r7,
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
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r12, r13, r14,
                       r15);
  };
  __syncthreads();
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r16,
                       r17, r18, r19);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r20 = fmaf(r13, r16, r14 * r19);
    r21 = r12 * r17;
    r20 = fmaf(r6, r21, r20);
    r20 = fmaf(r15, r18, r20);
    r21 = r20 * r20;
    r22 = -2.00000000000000000e+00;
    r21 = r21 * r22;
    r23 = 1.00000000000000000e+00;
    r24 = r14 * r16;
    r24 = fmaf(r6, r24, r13 * r19);
    r25 = r15 * r17;
    r26 = r12 * r18;
    r24 = r24 + r25;
    r24 = r24 + r26;
    r27 = r22 * r24;
    r27 = fmaf(r24, r27, r23);
    r28 = r21 + r27;
    r2 = fmaf(r9, r28, r2);
    r29 = 2.00000000000000000e+00;
    r30 = fmaf(r15, r16, r12 * r19);
    r31 = r13 * r18;
    r30 = fmaf(r6, r31, r30);
    r30 = fmaf(r14, r17, r30);
    r31 = r29 * r30;
    r31 = r31 * r24;
    r32 = r20 * r22;
    r33 = fmaf(r13, r17, r12 * r16);
    r33 = fmaf(r14, r18, r33);
    r33 = fmaf(r6, r33, r15 * r19);
    r32 = fmaf(r33, r32, r31);
    r34 = r29 * r20;
    r34 = r34 * r30;
    r35 = r29 * r24;
    r35 = fmaf(r33, r35, r34);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r36, r37, r38);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r39 = r16 * r18;
    r39 = r39 * r29;
    r40 = r17 * r19;
    r40 = r40 * r29;
    r41 = r39 + r40;
    r42 = r18 * r19;
    r42 = r42 * r22;
    r43 = r16 * r17;
    r43 = r43 * r29;
    r44 = r42 + r43;
    r45 = r17 * r17;
    r45 = r45 * r22;
    r46 = r23 + r45;
    r47 = r18 * r18;
    r47 = r47 * r22;
    r46 = r46 + r47;
    r2 = fmaf(r10, r32, r2);
    r2 = fmaf(r11, r35, r2);
    r2 = fmaf(r38, r41, r2);
    r2 = fmaf(r37, r44, r2);
    r2 = fmaf(r36, r46, r2);
    r48 = r2 * r2;
    r49 = 9.99999999999999955e-07;
    r50 = r22 * r24;
    r50 = fmaf(r33, r50, r34);
    r8 = fmaf(r9, r50, r8);
    r34 = r17 * r19;
    r34 = r34 * r22;
    r39 = r39 + r34;
    r45 = r23 + r45;
    r51 = r16 * r16;
    r52 = r22 * r51;
    r45 = r45 + r52;
    r53 = r17 * r18;
    r53 = r53 * r29;
    r54 = r16 * r19;
    r54 = r54 * r29;
    r55 = r53 + r54;
    r56 = r29 * r20;
    r56 = r56 * r24;
    r57 = r29 * r30;
    r57 = fmaf(r33, r57, r56);
    r58 = r30 * r30;
    r58 = r58 * r22;
    r27 = r58 + r27;
    r8 = fmaf(r36, r39, r8);
    r8 = fmaf(r38, r45, r8);
    r8 = fmaf(r37, r55, r8);
    r8 = fmaf(r10, r57, r8);
    r8 = fmaf(r11, r27, r8);
    r59 = copysign(1.0, r8);
    r59 = fmaf(r49, r59, r8);
    r49 = r59 * r59;
    r8 = 1.0 / r49;
    r60 = r29 * r20;
    r60 = fmaf(r33, r60, r31);
    r7 = fmaf(r9, r60, r7);
    r31 = r18 * r19;
    r31 = r31 * r29;
    r43 = r43 + r31;
    r47 = r23 + r47;
    r47 = r47 + r52;
    r52 = r16 * r19;
    r52 = r52 * r22;
    r53 = r53 + r52;
    r61 = r30 * r22;
    r61 = fmaf(r33, r61, r56);
    r21 = r23 + r21;
    r21 = r21 + r58;
    r7 = fmaf(r36, r43, r7);
    r7 = fmaf(r37, r47, r7);
    r7 = fmaf(r38, r53, r7);
    r7 = fmaf(r11, r61, r7);
    r7 = fmaf(r10, r21, r7);
    r58 = r7 * r7;
    r58 = fmaf(r8, r58, r8 * r48);
    r48 = fmaf(r1, r58, r23);
    r56 = r2 * r48;
    r62 = 1.0 / r59;
    r63 = r0 * r62;
    r4 = fmaf(r63, r56, r4);
    r5 = fmaf(r5, r6, r3);
    r3 = r7 * r48;
    r5 = fmaf(r63, r3, r5);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r4, r5);
    r3 = r1 * r2;
    r56 = r63 * r3;
    r64 = r30 * r22;
    r65 = r14 * r17;
    r66 = -5.00000000000000000e-01;
    r65 = r65 * r66;
    r67 = r13 * r18;
    r68 = 5.00000000000000000e-01;
    r67 = fmaf(r68, r67, r65);
    r69 = r12 * r19;
    r69 = r69 * r66;
    r70 = r15 * r16;
    r70 = r70 * r66;
    r71 = r69 + r70;
    r67 = r67 + r71;
    r72 = r14 * r18;
    r72 = r72 * r66;
    r73 = r13 * r66;
    r74 = r17 * r73;
    r75 = r72 + r74;
    r76 = r15 * r19;
    r76 = r76 * r68;
    r77 = r12 * r16;
    r77 = fmaf(r66, r77, r76);
    r75 = r75 + r77;
    r78 = r33 * r75;
    r79 = r22 * r78;
    r64 = fmaf(r67, r64, r79);
    r80 = r29 * r24;
    r81 = r14 * r68;
    r82 = r66 * r26;
    r83 = fmaf(r16, r81, r82);
    r84 = r19 * r73;
    r85 = r66 * r25;
    r86 = r84 + r85;
    r83 = r83 + r86;
    r80 = r80 * r83;
    r87 = r29 * r20;
    r88 = r15 * r18;
    r88 = r88 * r68;
    r89 = r19 * r81;
    r90 = r88 + r89;
    r91 = r13 * r16;
    r92 = r12 * r17;
    r92 = r92 * r66;
    r91 = fmaf(r68, r91, r92);
    r90 = r90 + r91;
    r87 = fmaf(r90, r87, r80);
    r64 = r64 + r87;
    r93 = -4.00000000000000000e+00;
    r94 = r30 * r93;
    r95 = r75 * r94;
    r96 = r20 * r83;
    r97 = r93 * r96;
    r98 = r95 + r97;
    r98 = fmaf(r10, r98, r11 * r64);
    r64 = r29 * r30;
    r64 = r64 * r90;
    r99 = r29 * r33;
    r99 = fmaf(r83, r99, r64);
    r100 = r29 * r24;
    r100 = r100 * r75;
    r101 = r29 * r20;
    r101 = fmaf(r67, r101, r100);
    r99 = r99 + r101;
    r98 = fmaf(r9, r99, r98);
    r99 = r98 * r8;
    r102 = r29 * r7;
    r103 = r29 * r2;
    r104 = r29 * r33;
    r105 = r24 * r67;
    r104 = fmaf(r29, r105, r90 * r104);
    r106 = r29 * r30;
    r107 = r29 * r20;
    r107 = r107 * r75;
    r106 = fmaf(r83, r106, r107);
    r104 = r104 + r106;
    r64 = r100 + r64;
    r100 = r20 * r22;
    r64 = fmaf(r67, r100, r64);
    r108 = r22 * r33;
    r64 = fmaf(r83, r108, r64);
    r64 = fmaf(r10, r64, r11 * r104);
    r104 = r24 * r90;
    r104 = r104 * r93;
    r97 = r104 + r97;
    r64 = fmaf(r9, r97, r64);
    r103 = r103 * r64;
    r103 = fmaf(r8, r103, r102 * r99);
    r99 = r7 * r7;
    r97 = r29 * r30;
    r97 = r97 * r67;
    r78 = r29 * r78;
    r108 = r97 + r78;
    r87 = r87 + r108;
    r100 = r22 * r33;
    r100 = fmaf(r22, r105, r90 * r100);
    r100 = r100 + r106;
    r100 = fmaf(r9, r100, r10 * r87);
    r95 = r104 + r95;
    r100 = fmaf(r11, r95, r100);
    r49 = r59 * r49;
    r59 = 1.0 / r49;
    r95 = r22 * r59;
    r99 = r99 * r100;
    r103 = fmaf(r95, r99, r103);
    r104 = r2 * r2;
    r104 = r104 * r100;
    r103 = fmaf(r95, r104, r103);
    r104 = r0 * r6;
    r104 = r104 * r2;
    r104 = r104 * r8;
    r104 = r104 * r48;
    r99 = fmaf(r100, r104, r103 * r56);
    r87 = r48 * r64;
    r99 = fmaf(r63, r87, r99);
    r87 = r48 * r98;
    r90 = r7 * r100;
    r109 = r48 * r8;
    r110 = r0 * r109;
    r111 = r6 * r110;
    r90 = fmaf(r111, r90, r63 * r87);
    r87 = r1 * r7;
    r87 = r87 * r103;
    r90 = fmaf(r63, r87, r90);
    r87 = r29 * r2;
    r78 = r80 + r78;
    r80 = r29 * r20;
    r103 = r12 * r17;
    r112 = r16 * r73;
    r103 = fmaf(r68, r103, r112);
    r113 = r14 * r19;
    r113 = r113 * r66;
    r114 = r15 * r18;
    r114 = r114 * r66;
    r115 = r113 + r114;
    r103 = r103 + r115;
    r80 = r80 * r103;
    r116 = r29 * r30;
    r15 = r15 * r16;
    r15 = r15 * r68;
    r117 = r17 * r81;
    r118 = r15 + r117;
    r119 = r12 * r19;
    r73 = r18 * r73;
    r119 = fmaf(r68, r119, r73);
    r118 = r118 + r119;
    r116 = fmaf(r118, r116, r80);
    r78 = r78 + r116;
    r120 = r24 * r75;
    r120 = r120 * r93;
    r121 = r20 * r93;
    r121 = r121 * r118;
    r122 = r120 + r121;
    r122 = fmaf(r9, r122, r11 * r78);
    r78 = r22 * r33;
    r78 = fmaf(r22, r96, r118 * r78);
    r123 = r29 * r30;
    r123 = r123 * r75;
    r124 = r29 * r24;
    r124 = fmaf(r103, r124, r123);
    r78 = r78 + r124;
    r122 = fmaf(r10, r78, r122);
    r87 = r87 * r122;
    r78 = r2 * r2;
    r125 = r22 * r24;
    r125 = fmaf(r83, r125, r79);
    r125 = r125 + r116;
    r116 = r29 * r24;
    r116 = r116 * r118;
    r126 = r29 * r33;
    r126 = fmaf(r103, r126, r116);
    r126 = r126 + r106;
    r126 = fmaf(r10, r126, r9 * r125);
    r125 = r103 * r94;
    r120 = r120 + r125;
    r126 = fmaf(r11, r120, r126);
    r78 = r78 * r126;
    r78 = fmaf(r95, r78, r8 * r87);
    r87 = r7 * r7;
    r87 = r87 * r126;
    r78 = fmaf(r95, r87, r78);
    r116 = r107 + r116;
    r107 = r30 * r22;
    r116 = fmaf(r83, r107, r116);
    r83 = r22 * r33;
    r116 = fmaf(r103, r83, r116);
    r83 = r29 * r33;
    r96 = fmaf(r29, r96, r118 * r83);
    r96 = r96 + r124;
    r96 = fmaf(r9, r96, r11 * r116);
    r125 = r121 + r125;
    r96 = fmaf(r10, r125, r96);
    r125 = r96 * r8;
    r78 = fmaf(r102, r125, r78);
    r125 = fmaf(r126, r104, r78 * r56);
    r87 = r48 * r122;
    r125 = fmaf(r63, r87, r125);
    r87 = r48 * r96;
    r121 = r1 * r7;
    r121 = r121 * r78;
    r121 = fmaf(r63, r121, r63 * r87);
    r87 = r7 * r126;
    r121 = fmaf(r111, r87, r121);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r99, r90,
        r125, r121);
    r25 = r68 * r25;
    r26 = r68 * r26;
    r87 = r25 + r26;
    r78 = r13 * r19;
    r116 = r14 * r16;
    r116 = r116 * r66;
    r78 = fmaf(r68, r78, r116);
    r87 = r87 + r78;
    r66 = r87 * r94;
    r105 = r93 * r105;
    r83 = r66 + r105;
    r118 = r29 * r20;
    r118 = r118 * r87;
    r123 = r123 + r118;
    r107 = r22 * r24;
    r123 = fmaf(r103, r107, r123);
    r120 = r22 * r33;
    r123 = fmaf(r67, r120, r123);
    r123 = fmaf(r9, r123, r11 * r83);
    r83 = r29 * r30;
    r120 = r29 * r33;
    r120 = fmaf(r87, r120, r103 * r83);
    r120 = r120 + r101;
    r123 = fmaf(r10, r120, r123);
    r120 = r2 * r2;
    r120 = r120 * r123;
    r83 = r29 * r2;
    r107 = r29 * r24;
    r107 = r107 * r87;
    r97 = r97 + r107;
    r106 = r20 * r22;
    r97 = fmaf(r103, r106, r97);
    r97 = r97 + r79;
    r75 = r20 * r75;
    r75 = r75 * r93;
    r105 = r75 + r105;
    r105 = fmaf(r9, r105, r10 * r97);
    r97 = r29 * r33;
    r97 = fmaf(r67, r97, r118);
    r97 = r97 + r124;
    r105 = fmaf(r11, r97, r105);
    r83 = r83 * r105;
    r83 = fmaf(r8, r83, r95 * r120);
    r120 = r7 * r7;
    r120 = r120 * r123;
    r83 = fmaf(r95, r120, r83);
    r107 = r80 + r107;
    r107 = r107 + r108;
    r108 = r30 * r22;
    r80 = r22 * r33;
    r80 = fmaf(r87, r80, r103 * r108);
    r80 = r80 + r101;
    r80 = fmaf(r11, r80, r9 * r107);
    r66 = r75 + r66;
    r80 = fmaf(r10, r66, r80);
    r66 = r80 * r8;
    r83 = fmaf(r102, r66, r83);
    r66 = fmaf(r83, r56, r123 * r104);
    r120 = r48 * r105;
    r66 = fmaf(r63, r120, r66);
    r120 = r7 * r123;
    r75 = r48 * r80;
    r75 = fmaf(r63, r75, r111 * r120);
    r120 = r1 * r7;
    r120 = r120 * r83;
    r75 = fmaf(r63, r120, r75);
    r120 = r39 * r7;
    r120 = r120 * r7;
    r83 = r43 * r8;
    r83 = fmaf(r102, r83, r95 * r120);
    r120 = r39 * r2;
    r120 = r120 * r2;
    r83 = fmaf(r95, r120, r83);
    r107 = r29 * r46;
    r107 = r107 * r2;
    r83 = fmaf(r8, r107, r83);
    r107 = fmaf(r39, r104, r83 * r56);
    r120 = r46 * r48;
    r107 = fmaf(r63, r120, r107);
    r120 = r1 * r7;
    r120 = r120 * r83;
    r83 = r43 * r48;
    r83 = fmaf(r63, r83, r63 * r120);
    r120 = r39 * r7;
    r83 = fmaf(r111, r120, r83);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r66, r75,
        r107, r83);
    r120 = r44 * r48;
    r101 = r55 * r7;
    r101 = r101 * r7;
    r108 = r47 * r8;
    r108 = fmaf(r102, r108, r95 * r101);
    r101 = r55 * r2;
    r101 = r101 * r2;
    r108 = fmaf(r95, r101, r108);
    r87 = r29 * r44;
    r87 = r87 * r2;
    r108 = fmaf(r8, r87, r108);
    r120 = fmaf(r108, r56, r63 * r120);
    r120 = fmaf(r55, r104, r120);
    r87 = r55 * r7;
    r101 = r47 * r48;
    r101 = fmaf(r63, r101, r111 * r87);
    r87 = r1 * r7;
    r87 = r87 * r108;
    r101 = fmaf(r63, r87, r101);
    r87 = r41 * r48;
    r87 = fmaf(r45, r104, r63 * r87);
    r108 = r53 * r8;
    r103 = r45 * r7;
    r103 = r103 * r7;
    r103 = fmaf(r95, r103, r102 * r108);
    r108 = r29 * r41;
    r108 = r108 * r2;
    r103 = fmaf(r8, r108, r103);
    r97 = r45 * r2;
    r97 = r97 * r2;
    r103 = fmaf(r95, r97, r103);
    r87 = fmaf(r103, r56, r87);
    r97 = r53 * r48;
    r108 = r45 * r7;
    r108 = fmaf(r111, r108, r63 * r97);
    r97 = r1 * r7;
    r97 = r97 * r103;
    r108 = fmaf(r63, r97, r108);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r120, r101,
        r87, r108);
    r97 = r6 * r4;
    r103 = r6 * r5;
    r103 = fmaf(r90, r103, r99 * r97);
    r97 = r6 * r5;
    r124 = r6 * r4;
    r124 = fmaf(r125, r124, r121 * r97);
    r97 = r6 * r5;
    r118 = r6 * r4;
    r118 = fmaf(r66, r118, r75 * r97);
    r97 = r6 * r4;
    r67 = r6 * r5;
    r67 = fmaf(r83, r67, r107 * r97);
    WriteSum4<float, float>((float *)inout_shared, r103, r124, r118, r67);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r67 = r6 * r4;
    r118 = r6 * r5;
    r118 = fmaf(r101, r118, r120 * r67);
    r67 = r6 * r5;
    r124 = r6 * r4;
    r124 = fmaf(r87, r124, r108 * r67);
    WriteSum2<float, float>((float *)inout_shared, r118, r124);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r124 = fmaf(r99, r99, r90 * r90);
    r118 = fmaf(r125, r125, r121 * r121);
    r67 = fmaf(r75, r75, r66 * r66);
    r103 = fmaf(r83, r83, r107 * r107);
    WriteSum4<float, float>((float *)inout_shared, r124, r118, r67, r103);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r103 = fmaf(r120, r120, r101 * r101);
    r67 = fmaf(r108, r108, r87 * r87);
    WriteSum2<float, float>((float *)inout_shared, r103, r67);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r67 = fmaf(r99, r125, r90 * r121);
    r103 = fmaf(r99, r66, r90 * r75);
    r118 = fmaf(r99, r107, r90 * r83);
    r124 = fmaf(r99, r120, r90 * r101);
    WriteSum4<float, float>((float *)inout_shared, r67, r103, r118, r124);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r99 = fmaf(r99, r87, r90 * r108);
    r90 = fmaf(r125, r66, r121 * r75);
    r124 = fmaf(r125, r107, r121 * r83);
    r118 = fmaf(r125, r120, r121 * r101);
    WriteSum4<float, float>((float *)inout_shared, r99, r90, r124, r118);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r125 = fmaf(r125, r87, r121 * r108);
    r121 = fmaf(r75, r83, r66 * r107);
    r118 = fmaf(r75, r101, r66 * r120);
    r66 = fmaf(r66, r87, r75 * r108);
    WriteSum4<float, float>((float *)inout_shared, r125, r121, r118, r66);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r66 = fmaf(r107, r120, r83 * r101);
    r83 = fmaf(r83, r108, r107 * r87);
    r87 = fmaf(r120, r87, r101 * r108);
    WriteSum3<float, float>((float *)inout_shared, r66, r83, r87);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r87 = r29 * r24;
    r117 = r117 + r73;
    r117 = r117 + r71;
    r71 = r29 * r33;
    r88 = r92 + r88;
    r88 = r88 + r113;
    r88 = r88 + r112;
    r71 = fmaf(r88, r71, r117 * r87);
    r87 = r29 * r20;
    r113 = r13 * r17;
    r113 = r113 * r68;
    r81 = r18 * r81;
    r83 = r113 + r81;
    r83 = r83 + r77;
    r77 = r29 * r30;
    r85 = r85 + r82;
    r85 = r85 + r78;
    r77 = fmaf(r85, r77, r83 * r87);
    r71 = r71 + r77;
    r71 = fmaf(r37, r41, r11 * r71);
    r87 = r16 * r17;
    r87 = r87 * r22;
    r31 = r31 + r87;
    r78 = r20 * r93;
    r78 = r78 * r85;
    r66 = r24 * r93;
    r66 = r66 * r88;
    r120 = r78 + r66;
    r108 = r20 * r22;
    r101 = r22 * r33;
    r101 = fmaf(r85, r101, r117 * r108);
    r108 = r29 * r24;
    r107 = r29 * r30;
    r107 = fmaf(r88, r107, r83 * r108);
    r101 = r101 + r107;
    r71 = fmaf(r38, r31, r71);
    r71 = fmaf(r9, r120, r71);
    r71 = fmaf(r10, r101, r71);
    r101 = r48 * r71;
    r120 = r7 * r7;
    r31 = r29 * r30;
    r108 = r29 * r33;
    r108 = fmaf(r83, r108, r117 * r31);
    r31 = r29 * r24;
    r118 = r29 * r20;
    r118 = fmaf(r88, r118, r85 * r31);
    r108 = r108 + r118;
    r31 = r22 * r24;
    r121 = r22 * r33;
    r121 = fmaf(r88, r121, r117 * r31);
    r121 = r121 + r77;
    r121 = fmaf(r9, r121, r10 * r108);
    r108 = r18 * r18;
    r77 = r6 * r51;
    r31 = r108 + r77;
    r88 = r19 * r19;
    r125 = r17 * r17;
    r125 = r125 * r6;
    r75 = r88 + r125;
    r124 = r31 + r75;
    r90 = r17 * r18;
    r90 = r90 * r22;
    r52 = r52 + r90;
    r99 = r83 * r94;
    r66 = r66 + r99;
    r121 = fmaf(r37, r124, r121);
    r121 = fmaf(r38, r52, r121);
    r121 = fmaf(r11, r66, r121);
    r120 = r120 * r121;
    r66 = r29 * r2;
    r66 = r66 * r71;
    r66 = fmaf(r8, r66, r95 * r120);
    r99 = r78 + r99;
    r78 = r30 * r22;
    r120 = r22 * r33;
    r120 = fmaf(r83, r120, r117 * r78);
    r120 = r120 + r118;
    r120 = fmaf(r11, r120, r10 * r99);
    r125 = r108 + r125;
    r108 = r6 * r88;
    r99 = r51 + r108;
    r125 = r125 + r99;
    r118 = r29 * r20;
    r78 = r29 * r33;
    r78 = fmaf(r85, r78, r117 * r118);
    r78 = r78 + r107;
    r120 = fmaf(r38, r125, r120);
    r120 = fmaf(r37, r53, r120);
    r120 = fmaf(r9, r78, r120);
    r78 = r120 * r8;
    r66 = fmaf(r102, r78, r66);
    r125 = r2 * r2;
    r125 = r125 * r121;
    r66 = fmaf(r95, r125, r66);
    r101 = fmaf(r66, r56, r63 * r101);
    r101 = fmaf(r121, r104, r101);
    r125 = r48 * r120;
    r78 = r1 * r7;
    r78 = r78 * r66;
    r78 = fmaf(r63, r78, r63 * r125);
    r125 = r7 * r121;
    r78 = fmaf(r111, r125, r78);
    r125 = r29 * r24;
    r26 = r116 + r26;
    r26 = r26 + r86;
    r86 = r29 * r33;
    r66 = r12 * r16;
    r66 = r66 * r68;
    r68 = r76 + r66;
    r68 = r68 + r74;
    r68 = r68 + r81;
    r86 = fmaf(r68, r86, r26 * r125);
    r125 = r29 * r20;
    r114 = r92 + r114;
    r114 = r114 + r89;
    r114 = r114 + r112;
    r112 = r29 * r30;
    r69 = r69 + r65;
    r69 = r69 + r15;
    r69 = r69 + r73;
    r112 = fmaf(r69, r112, r114 * r125);
    r86 = r86 + r112;
    r125 = r16 * r18;
    r125 = r125 * r22;
    r34 = r34 + r125;
    r34 = fmaf(r36, r34, r11 * r86);
    r86 = r18 * r18;
    r86 = r86 * r6;
    r51 = r51 + r86;
    r51 = r51 + r75;
    r75 = r24 * r93;
    r75 = r75 * r68;
    r73 = r20 * r93;
    r73 = r73 * r69;
    r15 = r75 + r73;
    r89 = r20 * r22;
    r92 = r22 * r33;
    r92 = fmaf(r69, r92, r26 * r89);
    r89 = r29 * r30;
    r81 = r29 * r24;
    r81 = fmaf(r114, r81, r68 * r89);
    r92 = r92 + r81;
    r34 = fmaf(r38, r51, r34);
    r34 = fmaf(r9, r15, r34);
    r34 = fmaf(r10, r92, r34);
    r92 = r48 * r34;
    r15 = r29 * r30;
    r51 = r29 * r33;
    r51 = fmaf(r114, r51, r26 * r15);
    r15 = r29 * r20;
    r89 = r29 * r24;
    r89 = fmaf(r69, r89, r68 * r15);
    r51 = r51 + r89;
    r15 = r22 * r24;
    r74 = r22 * r33;
    r74 = fmaf(r68, r74, r26 * r15);
    r74 = r74 + r112;
    r74 = fmaf(r9, r74, r10 * r51);
    r51 = r17 * r17;
    r86 = r51 + r86;
    r99 = r99 + r86;
    r112 = r114 * r94;
    r75 = r75 + r112;
    r74 = fmaf(r38, r39, r74);
    r74 = fmaf(r36, r99, r74);
    r74 = fmaf(r11, r75, r74);
    r92 = fmaf(r74, r104, r63 * r92);
    r75 = r7 * r7;
    r99 = r74 * r95;
    r15 = r30 * r22;
    r68 = r22 * r33;
    r68 = fmaf(r114, r68, r26 * r15);
    r68 = r68 + r89;
    r38 = fmaf(r38, r43, r11 * r68);
    r90 = r54 + r90;
    r54 = r29 * r20;
    r68 = r29 * r33;
    r68 = fmaf(r69, r68, r26 * r54);
    r68 = r68 + r81;
    r112 = r73 + r112;
    r38 = fmaf(r36, r90, r38);
    r38 = fmaf(r9, r68, r38);
    r38 = fmaf(r10, r112, r38);
    r112 = r38 * r8;
    r112 = fmaf(r102, r112, r99 * r75);
    r68 = r29 * r2;
    r68 = r68 * r34;
    r112 = fmaf(r8, r68, r112);
    r90 = r2 * r2;
    r112 = fmaf(r99, r90, r112);
    r92 = fmaf(r112, r56, r92);
    r99 = r1 * r7;
    r99 = r99 * r112;
    r112 = r7 * r74;
    r112 = fmaf(r111, r112, r63 * r99);
    r99 = r48 * r38;
    r112 = fmaf(r63, r99, r112);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r101, r78, r92, r112);
    r99 = r0 * r1;
    r99 = r99 * r29;
    r99 = r99 * r2;
    r99 = r99 * r7;
    r99 = r99 * r59;
    r68 = r24 * r93;
    r65 = r70 + r65;
    r65 = r65 + r119;
    r68 = r68 * r65;
    r84 = r116 + r84;
    r84 = r84 + r82;
    r84 = r84 + r25;
    r94 = r84 * r94;
    r25 = r68 + r94;
    r82 = r29 * r30;
    r115 = r91 + r115;
    r91 = r29 * r33;
    r91 = fmaf(r84, r91, r115 * r82);
    r82 = r29 * r24;
    r72 = r76 + r72;
    r72 = r72 + r113;
    r72 = r72 + r66;
    r66 = r29 * r20;
    r66 = fmaf(r65, r66, r72 * r82);
    r91 = r91 + r66;
    r91 = fmaf(r10, r91, r11 * r25);
    r125 = r40 + r125;
    r40 = r22 * r24;
    r25 = r22 * r33;
    r25 = fmaf(r65, r25, r115 * r40);
    r40 = r29 * r30;
    r82 = r29 * r20;
    r82 = fmaf(r84, r82, r72 * r40);
    r25 = r25 + r82;
    r91 = fmaf(r37, r125, r91);
    r91 = fmaf(r36, r55, r91);
    r91 = fmaf(r9, r25, r91);
    r25 = r7 * r7;
    r25 = r25 * r91;
    r125 = r2 * r2;
    r125 = r125 * r91;
    r125 = fmaf(r95, r125, r95 * r25);
    r93 = r20 * r93;
    r93 = r93 * r72;
    r94 = r93 + r94;
    r25 = r29 * r20;
    r40 = r29 * r33;
    r40 = fmaf(r72, r40, r115 * r25);
    r25 = r29 * r24;
    r113 = r29 * r30;
    r113 = fmaf(r65, r113, r84 * r25);
    r40 = r40 + r113;
    r40 = fmaf(r9, r40, r10 * r94);
    r94 = r30 * r22;
    r25 = r22 * r33;
    r25 = fmaf(r84, r25, r115 * r94);
    r25 = r25 + r66;
    r87 = r42 + r87;
    r77 = r88 + r77;
    r77 = r77 + r86;
    r40 = fmaf(r11, r25, r40);
    r40 = fmaf(r37, r87, r40);
    r40 = fmaf(r36, r77, r40);
    r77 = r40 * r8;
    r125 = fmaf(r102, r77, r125);
    r87 = r29 * r2;
    r25 = r20 * r22;
    r86 = r22 * r33;
    r86 = fmaf(r72, r86, r115 * r25);
    r86 = r86 + r113;
    r93 = r68 + r93;
    r93 = fmaf(r9, r93, r10 * r86);
    r108 = r51 + r108;
    r108 = r108 + r31;
    r31 = r29 * r24;
    r51 = r29 * r33;
    r51 = fmaf(r65, r51, r115 * r31);
    r51 = r51 + r82;
    r93 = fmaf(r36, r44, r93);
    r93 = fmaf(r37, r108, r93);
    r93 = fmaf(r11, r51, r93);
    r87 = r87 * r93;
    r125 = fmaf(r8, r87, r125);
    r87 = fmaf(r125, r56, r91 * r104);
    r77 = r48 * r93;
    r87 = fmaf(r63, r77, r87);
    r77 = r48 * r40;
    r51 = r7 * r91;
    r51 = fmaf(r111, r51, r63 * r77);
    r77 = r1 * r7;
    r77 = r77 * r125;
    r51 = fmaf(r63, r77, r51);
    r77 = r48 * r63;
    r125 = r0 * r29;
    r125 = r125 * r2;
    r125 = r125 * r59;
    r125 = fmaf(r3, r125, r77);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r87, r51, r125, r99);
    r11 = r1 * r7;
    r59 = r0 * r59;
    r59 = r59 * r102;
    r11 = fmaf(r59, r11, r77);
    r77 = r2 * r2;
    r59 = r7 * r7;
    r59 = fmaf(r95, r59, r95 * r77);
    r77 = fmaf(r59, r56, r104);
    r108 = r1 * r7;
    r108 = r108 * r59;
    r108 = fmaf(r7, r111, r63 * r108);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r99, r11, r77, r108);
    r59 = r6 * r5;
    r37 = r6 * r4;
    r37 = fmaf(r101, r37, r78 * r59);
    r59 = r6 * r4;
    r36 = r6 * r5;
    r36 = fmaf(r112, r36, r92 * r59);
    r59 = r6 * r5;
    r82 = r6 * r4;
    r82 = fmaf(r87, r82, r51 * r59);
    r59 = r6 * r4;
    r31 = r0 * r7;
    r31 = r31 * r5;
    r31 = r31 * r95;
    r31 = fmaf(r3, r31, r125 * r59);
    WriteSum4<float, float>((float *)inout_shared, r37, r36, r82, r31);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r31 = r6 * r4;
    r82 = r6 * r5;
    r82 = fmaf(r108, r82, r77 * r31);
    r31 = r6 * r5;
    r36 = r0 * r7;
    r36 = r36 * r4;
    r36 = r36 * r95;
    r36 = fmaf(r3, r36, r11 * r31);
    WriteSum2<float, float>((float *)inout_shared, r36, r82);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r82 = fmaf(r101, r101, r78 * r78);
    r36 = fmaf(r92, r92, r112 * r112);
    r31 = fmaf(r51, r51, r87 * r87);
    r37 = r0 * r0;
    r59 = 4.00000000000000000e+00;
    r49 = r49 * r49;
    r49 = 1.0 / r49;
    r37 = r37 * r1;
    r37 = r37 * r2;
    r37 = r37 * r7;
    r37 = r37 * r7;
    r37 = r37 * r59;
    r37 = r37 * r49;
    r37 = r37 * r3;
    r3 = fmaf(r125, r125, r37);
    WriteSum4<float, float>((float *)inout_shared, r82, r36, r31, r3);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r37 = fmaf(r11, r11, r37);
    r3 = fmaf(r77, r77, r108 * r108);
    WriteSum2<float, float>((float *)inout_shared, r37, r3);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r3 = fmaf(r78, r112, r101 * r92);
    r37 = fmaf(r101, r87, r78 * r51);
    r31 = fmaf(r78, r99, r101 * r125);
    r36 = fmaf(r101, r99, r78 * r11);
    WriteSum4<float, float>((float *)inout_shared, r3, r37, r31, r36);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r78 = fmaf(r78, r108, r101 * r77);
    r101 = fmaf(r112, r51, r92 * r87);
    r36 = fmaf(r112, r99, r92 * r125);
    r31 = fmaf(r92, r99, r112 * r11);
    WriteSum4<float, float>((float *)inout_shared, r78, r101, r36, r31);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r112 = fmaf(r112, r108, r92 * r77);
    r92 = fmaf(r87, r77, r51 * r108);
    r31 = fmaf(r51, r99, r87 * r125);
    r87 = fmaf(r87, r99, r51 * r11);
    WriteSum4<float, float>((float *)inout_shared, r112, r31, r87, r92);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r92 = fmaf(r125, r99, r11 * r99);
    r125 = fmaf(r108, r99, r125 * r77);
    r99 = fmaf(r77, r99, r11 * r108);
    WriteSum3<float, float>((float *)inout_shared, r92, r125, r99);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r99 = r2 * r48;
    r99 = r99 * r62;
    r125 = r7 * r48;
    r125 = r125 * r62;
    r92 = r2 * r58;
    r92 = r92 * r63;
    r77 = r7 * r58;
    r77 = r77 * r63;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 0 * out_calib_jac_num_alloc, global_thread_idx, r99,
        r125, r92, r77);
    r108 = r6 * r4;
    r11 = r6 * r5;
    r87 = r6 * r2;
    r87 = r87 * r48;
    r87 = r87 * r4;
    r31 = r6 * r7;
    r31 = r31 * r48;
    r31 = r31 * r5;
    r31 = fmaf(r62, r31, r62 * r87);
    r87 = r6 * r2;
    r87 = r87 * r58;
    r87 = r87 * r4;
    r62 = r6 * r7;
    r62 = r62 * r58;
    r62 = r62 * r5;
    r62 = fmaf(r63, r62, r63 * r87);
    WriteSum4<float, float>((float *)inout_shared, r31, r62, r108, r11);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r11 = r2 * r2;
    r11 = r11 * r48;
    r108 = r7 * r7;
    r108 = r108 * r48;
    r108 = fmaf(r109, r108, r109 * r11);
    r11 = r0 * r0;
    r109 = r58 * r58;
    r11 = r11 * r8;
    r11 = r11 * r109;
    r90 = fmaf(r11, r90, r11 * r75);
    WriteSum4<float, float>((float *)inout_shared, r108, r90, r23, r23);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r23 = r2 * r2;
    r23 = r23 * r58;
    r90 = r7 * r7;
    r90 = r90 * r58;
    r90 = fmaf(r110, r90, r110 * r23);
    WriteSum4<float, float>((float *)inout_shared, r90, r99, r125, r92);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r92 = 0.00000000000000000e+00;
    WriteSum2<float, float>((float *)inout_shared, r77, r92);
  };
  FlushSumShared<2, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r92 = r60 * r8;
    r77 = r29 * r28;
    r77 = r77 * r2;
    r77 = fmaf(r8, r77, r102 * r92);
    r92 = r50 * r2;
    r92 = r92 * r2;
    r77 = fmaf(r95, r92, r77);
    r125 = r50 * r7;
    r125 = r125 * r7;
    r77 = fmaf(r95, r125, r77);
    r125 = fmaf(r50, r104, r77 * r56);
    r92 = r28 * r48;
    r125 = fmaf(r63, r92, r125);
    r92 = r50 * r7;
    r99 = r60 * r48;
    r99 = fmaf(r63, r99, r111 * r92);
    r92 = r1 * r7;
    r92 = r92 * r77;
    r99 = fmaf(r63, r92, r99);
    r92 = r32 * r48;
    r77 = r57 * r7;
    r77 = r77 * r7;
    r90 = r29 * r32;
    r90 = r90 * r2;
    r90 = fmaf(r8, r90, r95 * r77);
    r77 = r21 * r8;
    r90 = fmaf(r102, r77, r90);
    r23 = r57 * r2;
    r23 = r23 * r2;
    r90 = fmaf(r95, r23, r90);
    r92 = fmaf(r90, r56, r63 * r92);
    r92 = fmaf(r57, r104, r92);
    r23 = r21 * r48;
    r77 = r57 * r7;
    r77 = fmaf(r111, r77, r63 * r23);
    r23 = r1 * r7;
    r23 = r23 * r90;
    r77 = fmaf(r63, r23, r77);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r125,
        r99, r92, r77);
    r23 = r35 * r48;
    r23 = fmaf(r63, r23, r27 * r104);
    r104 = r61 * r8;
    r90 = r27 * r7;
    r90 = r90 * r7;
    r90 = fmaf(r95, r90, r102 * r104);
    r104 = r27 * r2;
    r104 = r104 * r2;
    r90 = fmaf(r95, r104, r90);
    r95 = r29 * r35;
    r95 = r95 * r2;
    r90 = fmaf(r8, r95, r90);
    r23 = fmaf(r90, r56, r23);
    r56 = r61 * r48;
    r95 = r1 * r7;
    r95 = r95 * r90;
    r95 = fmaf(r63, r95, r63 * r56);
    r56 = r27 * r7;
    r95 = fmaf(r111, r56, r95);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r23, r95);
    r56 = r6 * r4;
    r111 = r6 * r5;
    r111 = fmaf(r99, r111, r125 * r56);
    r56 = r6 * r5;
    r63 = r6 * r4;
    r63 = fmaf(r92, r63, r77 * r56);
    r56 = r6 * r4;
    r90 = r6 * r5;
    r90 = fmaf(r95, r90, r23 * r56);
    WriteSum3<float, float>((float *)inout_shared, r111, r63, r90);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r90 = fmaf(r99, r99, r125 * r125);
    r63 = fmaf(r77, r77, r92 * r92);
    r111 = fmaf(r23, r23, r95 * r95);
    WriteSum3<float, float>((float *)inout_shared, r90, r63, r111);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r111 = fmaf(r99, r77, r125 * r92);
    r99 = fmaf(r99, r95, r125 * r23);
    r95 = fmaf(r77, r95, r92 * r23);
    WriteSum3<float, float>((float *)inout_shared, r111, r99, r95);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
}

void SimpleRadialRigResJac(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *calib,
    unsigned int calib_num_alloc, SharedIndex *calib_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *out_pose_jac,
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
    float *out_calib_jac, unsigned int out_calib_jac_num_alloc,
    float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
    float *const out_calib_precond_diag,
    unsigned int out_calib_precond_diag_num_alloc,
    float *const out_calib_precond_tril,
    unsigned int out_calib_precond_tril_num_alloc, float *out_point_jac,
    unsigned int out_point_jac_num_alloc, float *const out_point_njtr,
    unsigned int out_point_njtr_num_alloc, float *const out_point_precond_diag,
    unsigned int out_point_precond_diag_num_alloc,
    float *const out_point_precond_tril,
    unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  SimpleRadialRigResJacKernel<<<n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, sensor_from_rig_indices, calib,
      calib_num_alloc, calib_indices, point, point_num_alloc, point_indices,
      pixel, pixel_num_alloc, out_res, out_res_num_alloc, out_pose_jac,
      out_pose_jac_num_alloc, out_pose_njtr, out_pose_njtr_num_alloc,
      out_pose_precond_diag, out_pose_precond_diag_num_alloc,
      out_pose_precond_tril, out_pose_precond_tril_num_alloc,
      out_sensor_from_rig_jac, out_sensor_from_rig_jac_num_alloc,
      out_sensor_from_rig_njtr, out_sensor_from_rig_njtr_num_alloc,
      out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, out_calib_jac,
      out_calib_jac_num_alloc, out_calib_njtr, out_calib_njtr_num_alloc,
      out_calib_precond_diag, out_calib_precond_diag_num_alloc,
      out_calib_precond_tril, out_calib_precond_tril_num_alloc, out_point_jac,
      out_point_jac_num_alloc, out_point_njtr, out_point_njtr_num_alloc,
      out_point_precond_diag, out_point_precond_diag_num_alloc,
      out_point_precond_tril, out_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar