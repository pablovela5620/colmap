#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_pinhole_rig_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeRigFixedPointResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *calib,
        unsigned int calib_num_alloc, SharedIndex *calib_indices, float *pixel,
        unsigned int pixel_num_alloc, float *point,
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
        float *out_calib_jac, unsigned int out_calib_jac_num_alloc,
        float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
        float *const out_calib_precond_diag,
        unsigned int out_calib_precond_diag_num_alloc,
        float *const out_calib_precond_tril,
        unsigned int out_calib_precond_tril_num_alloc, size_t problem_size) {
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

  __shared__ float out_rTr_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75,
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90,
      r91, r92, r93, r94, r95, r96, r97, r98, r99, r100, r101, r102, r103, r104,
      r105, r106, r107, r108, r109, r110;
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
    r2 = 9.99999999999999955e-07;
  };
  LoadShared<3, float, float>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r7, r8,
                       r9);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r10, r11, r12);
  };
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r13, r14, r15,
                       r16);
  };
  __syncthreads();
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r17,
                       r18, r19, r20);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r21 = fmaf(r14, r17, r15 * r20);
    r22 = r13 * r18;
    r21 = fmaf(r6, r22, r21);
    r21 = fmaf(r16, r19, r21);
    r22 = 2.00000000000000000e+00;
    r23 = fmaf(r16, r17, r13 * r20);
    r24 = r14 * r19;
    r23 = fmaf(r6, r24, r23);
    r23 = fmaf(r15, r18, r23);
    r24 = r22 * r23;
    r25 = r21 * r24;
    r26 = r15 * r17;
    r26 = fmaf(r6, r26, r14 * r20);
    r27 = r16 * r18;
    r28 = r13 * r19;
    r26 = r26 + r27;
    r26 = r26 + r28;
    r29 = -2.00000000000000000e+00;
    r30 = fmaf(r14, r18, r13 * r17);
    r30 = fmaf(r15, r19, r30);
    r30 = fmaf(r6, r30, r16 * r20);
    r31 = r29 * r30;
    r32 = fmaf(r26, r31, r25);
    r32 = fmaf(r10, r32, r9);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r9, r33, r34);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r35 = r17 * r19;
    r35 = r35 * r22;
    r36 = r18 * r20;
    r36 = r36 * r29;
    r37 = r35 + r36;
    r38 = r17 * r17;
    r39 = r29 * r38;
    r40 = 1.00000000000000000e+00;
    r41 = r18 * r18;
    r41 = fmaf(r29, r41, r40);
    r42 = r39 + r41;
    r43 = r18 * r19;
    r43 = r43 * r22;
    r44 = r17 * r20;
    r44 = r44 * r22;
    r45 = r43 + r44;
    r46 = r22 * r21;
    r46 = r46 * r26;
    r47 = fmaf(r30, r24, r46);
    r48 = r29 * r26;
    r48 = r48 * r26;
    r49 = r40 + r48;
    r50 = r23 * r23;
    r50 = r50 * r29;
    r49 = r49 + r50;
    r32 = fmaf(r9, r37, r32);
    r32 = fmaf(r34, r42, r32);
    r32 = fmaf(r33, r45, r32);
    r32 = fmaf(r11, r47, r32);
    r32 = fmaf(r12, r49, r32);
    r49 = copysign(1.0, r32);
    r49 = fmaf(r2, r49, r32);
    r2 = 1.0 / r49;
    r48 = r40 + r48;
    r32 = r21 * r21;
    r32 = r32 * r29;
    r48 = r48 + r32;
    r48 = fmaf(r10, r48, r7);
    r7 = r26 * r24;
    r47 = fmaf(r21, r31, r7);
    r51 = r22 * r26;
    r51 = fmaf(r30, r51, r25);
    r25 = r18 * r20;
    r25 = r25 * r22;
    r35 = r35 + r25;
    r52 = r19 * r20;
    r52 = r52 * r29;
    r53 = r17 * r18;
    r53 = r53 * r22;
    r54 = r52 + r53;
    r55 = r19 * r19;
    r55 = r55 * r29;
    r41 = r55 + r41;
    r48 = fmaf(r11, r47, r48);
    r48 = fmaf(r12, r51, r48);
    r48 = fmaf(r34, r35, r48);
    r48 = fmaf(r33, r54, r48);
    r48 = fmaf(r9, r41, r48);
    r51 = r0 * r48;
    r4 = fmaf(r2, r51, r4);
    r5 = fmaf(r5, r6, r3);
    r3 = r22 * r21;
    r3 = fmaf(r30, r3, r7);
    r3 = fmaf(r10, r3, r8);
    r8 = r19 * r20;
    r8 = r8 * r22;
    r53 = r53 + r8;
    r55 = r40 + r55;
    r55 = r55 + r39;
    r39 = r17 * r20;
    r39 = r39 * r29;
    r43 = r43 + r39;
    r46 = fmaf(r23, r31, r46);
    r32 = r40 + r32;
    r32 = r32 + r50;
    r3 = fmaf(r9, r53, r3);
    r3 = fmaf(r33, r55, r3);
    r3 = fmaf(r34, r43, r3);
    r3 = fmaf(r12, r46, r3);
    r3 = fmaf(r11, r32, r3);
    r32 = r1 * r3;
    r5 = fmaf(r2, r32, r5);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r4, r5);
    r46 = fmaf(r5, r5, r4 * r4);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r46 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r46 = r22 * r26;
    r50 = 5.00000000000000000e-01;
    r7 = r15 * r50;
    r47 = -5.00000000000000000e-01;
    r56 = r47 * r28;
    r57 = fmaf(r17, r7, r56);
    r58 = r14 * r47;
    r59 = r20 * r58;
    r60 = r47 * r27;
    r61 = r59 + r60;
    r57 = r57 + r61;
    r46 = r46 * r57;
    r62 = r22 * r21;
    r63 = r16 * r19;
    r63 = r63 * r50;
    r64 = r20 * r7;
    r65 = r63 + r64;
    r66 = r14 * r17;
    r67 = r13 * r18;
    r67 = r67 * r47;
    r66 = fmaf(r50, r66, r67);
    r65 = r65 + r66;
    r62 = fmaf(r65, r62, r46);
    r68 = r22 * r30;
    r69 = r15 * r19;
    r69 = r69 * r47;
    r70 = r18 * r58;
    r71 = r69 + r70;
    r72 = r16 * r20;
    r72 = r72 * r50;
    r73 = r13 * r17;
    r73 = fmaf(r47, r73, r72);
    r71 = r71 + r73;
    r68 = r68 * r71;
    r74 = r15 * r18;
    r74 = r74 * r47;
    r75 = r14 * r19;
    r75 = fmaf(r50, r75, r74);
    r76 = r13 * r20;
    r76 = r76 * r47;
    r77 = r16 * r17;
    r77 = r77 * r47;
    r78 = r76 + r77;
    r75 = r75 + r78;
    r79 = r75 * r24;
    r80 = r68 + r79;
    r81 = r62 + r80;
    r82 = r29 * r26;
    r82 = fmaf(r65, r31, r75 * r82);
    r83 = r22 * r21;
    r83 = r83 * r71;
    r84 = fmaf(r57, r24, r83);
    r82 = r82 + r84;
    r82 = fmaf(r10, r82, r11 * r81);
    r81 = r23 * r71;
    r85 = -4.00000000000000000e+00;
    r81 = r81 * r85;
    r86 = r26 * r85;
    r87 = r65 * r86;
    r88 = r81 + r87;
    r82 = fmaf(r12, r88, r82);
    r88 = r0 * r6;
    r89 = r49 * r49;
    r90 = 1.0 / r89;
    r88 = r88 * r48;
    r88 = r88 * r90;
    r91 = r22 * r26;
    r92 = r22 * r30;
    r92 = fmaf(r65, r92, r75 * r91);
    r92 = r92 + r84;
    r91 = r22 * r26;
    r91 = r91 * r71;
    r93 = r21 * r29;
    r93 = fmaf(r75, r93, r91);
    r65 = r65 * r24;
    r93 = r93 + r65;
    r93 = fmaf(r57, r31, r93);
    r93 = fmaf(r11, r93, r12 * r92);
    r92 = r21 * r57;
    r94 = r85 * r92;
    r87 = r87 + r94;
    r93 = fmaf(r10, r87, r93);
    r87 = r0 * r93;
    r87 = fmaf(r2, r87, r82 * r88);
    r95 = r23 * r29;
    r96 = r71 * r31;
    r95 = fmaf(r75, r95, r96);
    r95 = r95 + r62;
    r94 = r81 + r94;
    r94 = fmaf(r11, r94, r12 * r95);
    r95 = r22 * r30;
    r95 = fmaf(r57, r95, r65);
    r65 = r22 * r21;
    r65 = fmaf(r75, r65, r91);
    r95 = r95 + r65;
    r94 = fmaf(r10, r95, r94);
    r95 = r1 * r94;
    r91 = r6 * r90;
    r81 = r82 * r91;
    r81 = fmaf(r32, r81, r2 * r95);
    r68 = r46 + r68;
    r46 = r22 * r21;
    r95 = r13 * r18;
    r62 = r17 * r58;
    r95 = fmaf(r50, r95, r62);
    r97 = r15 * r20;
    r97 = r97 * r47;
    r98 = r16 * r19;
    r98 = r98 * r47;
    r99 = r97 + r98;
    r95 = r95 + r99;
    r46 = r46 * r95;
    r16 = r16 * r17;
    r16 = r16 * r50;
    r100 = r18 * r7;
    r101 = r16 + r100;
    r102 = r13 * r20;
    r58 = r19 * r58;
    r102 = fmaf(r50, r102, r58);
    r101 = r101 + r102;
    r103 = fmaf(r101, r24, r46);
    r68 = r68 + r103;
    r104 = r21 * r85;
    r104 = r104 * r101;
    r105 = r71 * r86;
    r106 = r104 + r105;
    r106 = fmaf(r10, r106, r12 * r68);
    r68 = fmaf(r101, r31, r29 * r92);
    r107 = r22 * r26;
    r108 = r71 * r24;
    r107 = fmaf(r95, r107, r108);
    r68 = r68 + r107;
    r106 = fmaf(r11, r68, r106);
    r68 = r0 * r106;
    r109 = r29 * r26;
    r109 = fmaf(r57, r109, r96);
    r109 = r109 + r103;
    r103 = r22 * r26;
    r103 = r103 * r101;
    r110 = r22 * r30;
    r110 = fmaf(r95, r110, r103);
    r110 = r110 + r84;
    r110 = fmaf(r11, r110, r10 * r109);
    r109 = r23 * r85;
    r109 = r109 * r95;
    r105 = r109 + r105;
    r110 = fmaf(r12, r105, r110);
    r68 = fmaf(r110, r88, r2 * r68);
    r105 = r110 * r91;
    r103 = r83 + r103;
    r83 = r23 * r29;
    r103 = fmaf(r57, r83, r103);
    r103 = fmaf(r95, r31, r103);
    r83 = r22 * r30;
    r92 = fmaf(r22, r92, r101 * r83);
    r92 = r92 + r107;
    r92 = fmaf(r10, r92, r12 * r103);
    r109 = r104 + r109;
    r92 = fmaf(r11, r109, r92);
    r109 = r1 * r92;
    r109 = fmaf(r2, r109, r32 * r105);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r87, r81,
        r68, r109);
    r105 = r23 * r85;
    r27 = r50 * r27;
    r28 = r50 * r28;
    r104 = r27 + r28;
    r103 = r14 * r20;
    r83 = r15 * r17;
    r83 = r83 * r47;
    r103 = fmaf(r50, r103, r83);
    r104 = r104 + r103;
    r105 = r105 * r104;
    r47 = r75 * r86;
    r101 = r105 + r47;
    r57 = r22 * r21;
    r57 = r57 * r104;
    r84 = r29 * r26;
    r84 = fmaf(r95, r84, r57);
    r84 = r84 + r108;
    r84 = fmaf(r75, r31, r84);
    r84 = fmaf(r10, r84, r12 * r101);
    r101 = r22 * r30;
    r101 = fmaf(r95, r24, r104 * r101);
    r101 = r101 + r65;
    r84 = fmaf(r11, r101, r84);
    r101 = r22 * r26;
    r101 = r101 * r104;
    r108 = r21 * r29;
    r108 = fmaf(r95, r108, r101);
    r108 = r108 + r79;
    r108 = r108 + r96;
    r71 = r21 * r71;
    r71 = r71 * r85;
    r47 = r71 + r47;
    r47 = fmaf(r10, r47, r11 * r108);
    r108 = r22 * r30;
    r108 = fmaf(r75, r108, r57);
    r108 = r108 + r107;
    r47 = fmaf(r12, r108, r47);
    r108 = r0 * r47;
    r108 = fmaf(r2, r108, r84 * r88);
    r107 = r84 * r91;
    r101 = r46 + r101;
    r101 = r101 + r80;
    r80 = r23 * r29;
    r104 = fmaf(r104, r31, r95 * r80);
    r104 = r104 + r65;
    r104 = fmaf(r12, r104, r10 * r101);
    r71 = r105 + r71;
    r104 = fmaf(r11, r71, r104);
    r71 = r1 * r104;
    r71 = fmaf(r2, r71, r32 * r107);
    r107 = r0 * r41;
    r107 = fmaf(r37, r88, r2 * r107);
    r105 = r1 * r53;
    r101 = r37 * r91;
    r101 = fmaf(r32, r101, r2 * r105);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r108, r71,
        r107, r101);
    r105 = r0 * r54;
    r105 = fmaf(r45, r88, r2 * r105);
    r65 = r1 * r55;
    r80 = r45 * r91;
    r80 = fmaf(r32, r80, r2 * r65);
    r65 = r0 * r35;
    r65 = fmaf(r42, r88, r2 * r65);
    r95 = r42 * r91;
    r46 = r1 * r43;
    r46 = fmaf(r2, r46, r32 * r95);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r105, r80,
        r65, r46);
    r95 = r6 * r5;
    r57 = r6 * r4;
    r57 = fmaf(r87, r57, r81 * r95);
    r95 = r6 * r5;
    r75 = r6 * r4;
    r75 = fmaf(r68, r75, r109 * r95);
    r95 = r6 * r4;
    r96 = r6 * r5;
    r96 = fmaf(r71, r96, r108 * r95);
    r95 = r6 * r4;
    r79 = r6 * r5;
    r79 = fmaf(r101, r79, r107 * r95);
    WriteSum4<float, float>((float *)inout_shared, r57, r75, r96, r79);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r79 = r6 * r5;
    r96 = r6 * r4;
    r96 = fmaf(r105, r96, r80 * r79);
    r79 = r6 * r4;
    r75 = r6 * r5;
    r75 = fmaf(r46, r75, r65 * r79);
    WriteSum2<float, float>((float *)inout_shared, r96, r75);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r75 = fmaf(r87, r87, r81 * r81);
    r96 = fmaf(r68, r68, r109 * r109);
    r79 = fmaf(r108, r108, r71 * r71);
    r57 = fmaf(r107, r107, r101 * r101);
    WriteSum4<float, float>((float *)inout_shared, r75, r96, r79, r57);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r57 = fmaf(r105, r105, r80 * r80);
    r79 = fmaf(r46, r46, r65 * r65);
    WriteSum2<float, float>((float *)inout_shared, r57, r79);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r79 = fmaf(r81, r109, r87 * r68);
    r57 = fmaf(r87, r108, r81 * r71);
    r96 = fmaf(r81, r101, r87 * r107);
    r75 = fmaf(r87, r105, r81 * r80);
    WriteSum4<float, float>((float *)inout_shared, r79, r57, r96, r75);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r81 = fmaf(r81, r46, r87 * r65);
    r87 = fmaf(r109, r71, r68 * r108);
    r75 = fmaf(r68, r107, r109 * r101);
    r96 = fmaf(r68, r105, r109 * r80);
    WriteSum4<float, float>((float *)inout_shared, r81, r87, r75, r96);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r68 = fmaf(r68, r65, r109 * r46);
    r109 = fmaf(r71, r101, r108 * r107);
    r96 = fmaf(r71, r80, r108 * r105);
    r108 = fmaf(r108, r65, r71 * r46);
    WriteSum4<float, float>((float *)inout_shared, r68, r109, r96, r108);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r108 = fmaf(r101, r80, r107 * r105);
    r101 = fmaf(r101, r46, r107 * r65);
    r65 = fmaf(r105, r65, r80 * r46);
    WriteSum3<float, float>((float *)inout_shared, r108, r101, r65);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r65 = r22 * r30;
    r101 = r14 * r18;
    r101 = r101 * r50;
    r7 = r19 * r7;
    r108 = r101 + r7;
    r108 = r108 + r73;
    r100 = r100 + r58;
    r100 = r100 + r78;
    r65 = fmaf(r100, r24, r108 * r65);
    r78 = r22 * r26;
    r60 = r60 + r56;
    r60 = r60 + r103;
    r103 = r22 * r21;
    r63 = r67 + r63;
    r63 = r63 + r97;
    r63 = r63 + r62;
    r103 = fmaf(r63, r103, r60 * r78);
    r65 = r65 + r103;
    r78 = r29 * r26;
    r78 = fmaf(r63, r31, r100 * r78);
    r97 = r22 * r21;
    r97 = fmaf(r60, r24, r108 * r97);
    r78 = r78 + r97;
    r78 = fmaf(r10, r78, r11 * r65);
    r65 = r19 * r19;
    r73 = r6 * r38;
    r105 = r65 + r73;
    r46 = r20 * r20;
    r80 = r18 * r18;
    r80 = r80 * r6;
    r107 = r46 + r80;
    r96 = r105 + r107;
    r109 = r18 * r19;
    r109 = r109 * r29;
    r39 = r39 + r109;
    r68 = r23 * r85;
    r68 = r68 * r108;
    r71 = r63 * r86;
    r75 = r68 + r71;
    r78 = fmaf(r33, r96, r78);
    r78 = fmaf(r34, r39, r78);
    r78 = fmaf(r12, r75, r78);
    r75 = r22 * r26;
    r39 = r22 * r30;
    r39 = fmaf(r63, r39, r100 * r75);
    r39 = r39 + r97;
    r39 = fmaf(r33, r35, r12 * r39);
    r97 = r17 * r18;
    r97 = r97 * r29;
    r8 = r8 + r97;
    r75 = r21 * r85;
    r75 = r75 * r60;
    r71 = r75 + r71;
    r96 = r21 * r29;
    r96 = fmaf(r60, r31, r100 * r96);
    r87 = r22 * r26;
    r63 = fmaf(r63, r24, r108 * r87);
    r96 = r96 + r63;
    r39 = fmaf(r34, r8, r39);
    r39 = fmaf(r10, r71, r39);
    r39 = fmaf(r11, r96, r39);
    r96 = r0 * r39;
    r96 = fmaf(r2, r96, r78 * r88);
    r75 = r68 + r75;
    r68 = r23 * r29;
    r108 = fmaf(r108, r31, r100 * r68);
    r108 = r108 + r103;
    r108 = fmaf(r12, r108, r11 * r75);
    r80 = r65 + r80;
    r65 = r6 * r46;
    r75 = r38 + r65;
    r80 = r80 + r75;
    r103 = r22 * r21;
    r68 = r22 * r30;
    r68 = fmaf(r60, r68, r100 * r103);
    r68 = r68 + r63;
    r108 = fmaf(r34, r80, r108);
    r108 = fmaf(r33, r43, r108);
    r108 = fmaf(r10, r68, r108);
    r68 = r1 * r108;
    r80 = r78 * r91;
    r80 = fmaf(r32, r80, r2 * r68);
    r68 = r22 * r26;
    r28 = r83 + r28;
    r28 = r28 + r61;
    r61 = r22 * r30;
    r63 = r13 * r17;
    r63 = r63 * r50;
    r50 = r72 + r63;
    r50 = r50 + r70;
    r50 = r50 + r7;
    r61 = fmaf(r50, r61, r28 * r68);
    r68 = r22 * r21;
    r98 = r67 + r98;
    r98 = r98 + r64;
    r98 = r98 + r62;
    r76 = r76 + r74;
    r76 = r76 + r16;
    r76 = r76 + r58;
    r68 = fmaf(r76, r24, r98 * r68);
    r61 = r61 + r68;
    r58 = r17 * r19;
    r58 = r58 * r29;
    r36 = r36 + r58;
    r36 = fmaf(r9, r36, r12 * r61);
    r61 = r19 * r19;
    r61 = r61 * r6;
    r38 = r38 + r61;
    r38 = r38 + r107;
    r107 = r21 * r85;
    r107 = r107 * r76;
    r16 = r50 * r86;
    r62 = r107 + r16;
    r64 = r21 * r29;
    r64 = fmaf(r76, r31, r28 * r64);
    r67 = r22 * r26;
    r67 = fmaf(r50, r24, r98 * r67);
    r64 = r64 + r67;
    r36 = fmaf(r34, r38, r36);
    r36 = fmaf(r10, r62, r36);
    r36 = fmaf(r11, r64, r36);
    r64 = r0 * r36;
    r62 = r22 * r30;
    r62 = fmaf(r28, r24, r98 * r62);
    r38 = r22 * r21;
    r7 = r22 * r26;
    r7 = fmaf(r76, r7, r50 * r38);
    r62 = r62 + r7;
    r38 = r29 * r26;
    r50 = fmaf(r50, r31, r28 * r38);
    r50 = r50 + r68;
    r50 = fmaf(r10, r50, r11 * r62);
    r62 = r18 * r18;
    r61 = r62 + r61;
    r75 = r75 + r61;
    r68 = r23 * r85;
    r68 = r68 * r98;
    r16 = r68 + r16;
    r50 = fmaf(r34, r37, r50);
    r50 = fmaf(r9, r75, r50);
    r50 = fmaf(r12, r16, r50);
    r64 = fmaf(r50, r88, r2 * r64);
    r16 = r50 * r91;
    r75 = r23 * r29;
    r98 = fmaf(r98, r31, r28 * r75);
    r98 = r98 + r7;
    r34 = fmaf(r34, r53, r12 * r98);
    r109 = r44 + r109;
    r44 = r22 * r21;
    r98 = r22 * r30;
    r98 = fmaf(r76, r98, r28 * r44);
    r98 = r98 + r67;
    r68 = r107 + r68;
    r34 = fmaf(r9, r109, r34);
    r34 = fmaf(r10, r98, r34);
    r34 = fmaf(r11, r68, r34);
    r68 = r1 * r34;
    r68 = fmaf(r2, r68, r32 * r16);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r96, r80, r64, r68);
    r16 = r0 * r2;
    r98 = r1 * r2;
    r109 = r23 * r85;
    r59 = r83 + r59;
    r59 = r59 + r56;
    r59 = r59 + r27;
    r109 = r109 * r59;
    r74 = r77 + r74;
    r74 = r74 + r102;
    r86 = r74 * r86;
    r102 = r109 + r86;
    r77 = r22 * r30;
    r99 = r66 + r99;
    r77 = fmaf(r99, r24, r59 * r77);
    r66 = r22 * r26;
    r69 = r72 + r69;
    r69 = r69 + r101;
    r69 = r69 + r63;
    r63 = r22 * r21;
    r63 = fmaf(r74, r63, r69 * r66);
    r77 = r77 + r63;
    r77 = fmaf(r11, r77, r12 * r102);
    r58 = r25 + r58;
    r25 = r29 * r26;
    r25 = fmaf(r74, r31, r99 * r25);
    r102 = r22 * r21;
    r102 = fmaf(r69, r24, r59 * r102);
    r25 = r25 + r102;
    r77 = fmaf(r33, r58, r77);
    r77 = fmaf(r9, r45, r77);
    r77 = fmaf(r10, r25, r77);
    r25 = r21 * r29;
    r25 = fmaf(r69, r31, r99 * r25);
    r58 = r22 * r26;
    r24 = fmaf(r74, r24, r59 * r58);
    r25 = r25 + r24;
    r85 = r21 * r85;
    r85 = r85 * r69;
    r86 = r85 + r86;
    r86 = fmaf(r10, r86, r11 * r25);
    r65 = r62 + r65;
    r65 = r65 + r105;
    r105 = r22 * r26;
    r62 = r22 * r30;
    r62 = fmaf(r74, r62, r99 * r105);
    r62 = r62 + r102;
    r86 = fmaf(r9, r54, r86);
    r86 = fmaf(r33, r65, r86);
    r86 = fmaf(r12, r62, r86);
    r62 = r0 * r86;
    r62 = fmaf(r2, r62, r77 * r88);
    r65 = r77 * r91;
    r85 = r109 + r85;
    r109 = r22 * r21;
    r102 = r22 * r30;
    r102 = fmaf(r69, r102, r99 * r109);
    r102 = r102 + r24;
    r102 = fmaf(r10, r102, r11 * r85);
    r10 = r23 * r29;
    r31 = fmaf(r59, r31, r99 * r10);
    r31 = r31 + r63;
    r97 = r52 + r97;
    r73 = r46 + r73;
    r73 = r73 + r61;
    r102 = fmaf(r12, r31, r102);
    r102 = fmaf(r33, r97, r102);
    r102 = fmaf(r9, r73, r102);
    r73 = r1 * r102;
    r73 = fmaf(r2, r73, r32 * r65);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r62, r73, r16, r98);
    r98 = r91 * r32;
    WriteIdx2<1024, float, float, float2>(out_sensor_from_rig_jac,
                                          8 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r88, r98);
    r98 = r6 * r4;
    r16 = r6 * r5;
    r16 = fmaf(r80, r16, r96 * r98);
    r98 = r6 * r5;
    r65 = r6 * r4;
    r65 = fmaf(r64, r65, r68 * r98);
    r98 = r6 * r4;
    r9 = r6 * r5;
    r9 = fmaf(r73, r9, r62 * r98);
    r98 = r6 * r4;
    r98 = r98 * r2;
    r97 = r0 * r98;
    WriteSum4<float, float>((float *)inout_shared, r16, r65, r9, r97);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r97 = r1 * r6;
    r97 = r97 * r5;
    r97 = r97 * r2;
    r9 = r5 * r90;
    r65 = r4 * r90;
    r65 = fmaf(r51, r65, r32 * r9);
    WriteSum2<float, float>((float *)inout_shared, r97, r65);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r65 = r0 * r0;
    r65 = r65 * r90;
    r97 = fmaf(r80, r80, r96 * r96);
    r9 = fmaf(r64, r64, r68 * r68);
    r16 = fmaf(r73, r73, r62 * r62);
    WriteSum4<float, float>((float *)inout_shared, r97, r9, r16, r65);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r65 = r1 * r1;
    r65 = r65 * r90;
    r89 = r49 * r89;
    r49 = r49 * r89;
    r49 = 1.0 / r49;
    r16 = r3 * r49;
    r9 = r1 * r32;
    r97 = r0 * r48;
    r97 = r97 * r49;
    r97 = fmaf(r51, r97, r9 * r16);
    WriteSum2<float, float>((float *)inout_shared, r65, r97);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r97 = fmaf(r96, r64, r80 * r68);
    r65 = fmaf(r96, r62, r80 * r73);
    r16 = r0 * r96;
    r16 = r16 * r2;
    r33 = r1 * r80;
    r33 = r33 * r2;
    WriteSum4<float, float>((float *)inout_shared, r97, r65, r16, r33);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r33 = fmaf(r68, r73, r64 * r62);
    r16 = r0 * r64;
    r16 = r16 * r2;
    r65 = r1 * r68;
    r65 = r65 * r2;
    r97 = r80 * r91;
    r97 = fmaf(r32, r97, r96 * r88);
    WriteSum4<float, float>((float *)inout_shared, r97, r33, r16, r65);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r65 = r0 * r62;
    r65 = r65 * r2;
    r16 = r1 * r73;
    r16 = r16 * r2;
    r33 = r68 * r91;
    r64 = fmaf(r64, r88, r32 * r33);
    r33 = r73 * r91;
    r88 = fmaf(r62, r88, r32 * r33);
    WriteSum4<float, float>((float *)inout_shared, r64, r65, r16, r88);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r88 = 0.00000000000000000e+00;
    r16 = r0 * r6;
    r89 = 1.0 / r89;
    r16 = r16 * r89;
    r16 = r16 * r51;
    r89 = r6 * r89;
    r89 = r89 * r9;
    WriteSum3<float, float>((float *)inout_shared, r88, r16, r89);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r89 = r48 * r2;
    r16 = r3 * r2;
    WriteIdx2<1024, float, float, float2>(out_calib_jac,
                                          0 * out_calib_jac_num_alloc,
                                          global_thread_idx, r89, r16);
    r9 = r6 * r4;
    r51 = r6 * r5;
    r98 = r48 * r98;
    r65 = r6 * r3;
    r65 = r65 * r5;
    r65 = r65 * r2;
    WriteSum4<float, float>((float *)inout_shared, r98, r65, r9, r51);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r51 = r48 * r48;
    r51 = r51 * r90;
    r9 = r3 * r3;
    r9 = r9 * r90;
    WriteSum4<float, float>((float *)inout_shared, r51, r9, r40, r40);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r88, r89, r88, r88);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum2<float, float>((float *)inout_shared, r16, r88);
  };
  FlushSumShared<2, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void PinholeRigFixedPointResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *calib,
    unsigned int calib_num_alloc, SharedIndex *calib_indices, float *pixel,
    unsigned int pixel_num_alloc, float *point, unsigned int point_num_alloc,
    float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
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
    float *out_calib_jac, unsigned int out_calib_jac_num_alloc,
    float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
    float *const out_calib_precond_diag,
    unsigned int out_calib_precond_diag_num_alloc,
    float *const out_calib_precond_tril,
    unsigned int out_calib_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  PinholeRigFixedPointResJacFirstKernel<<<n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, sensor_from_rig_indices, calib,
      calib_num_alloc, calib_indices, pixel, pixel_num_alloc, point,
      point_num_alloc, out_res, out_res_num_alloc, out_rTr, out_pose_jac,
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
      out_calib_precond_tril, out_calib_precond_tril_num_alloc, problem_size);
}

} // namespace caspar