#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_pinhole_rig_fixed_pose_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) PinholeRigFixedPoseResJacFirstKernel(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *calib,
    unsigned int calib_num_alloc, SharedIndex *calib_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
    float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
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

  __shared__ float out_rTr_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75,
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90,
      r91, r92, r93, r94, r95, r96;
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
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r10, r11, r12);
  };
  __syncthreads();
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
    r21 = fmaf(r13, r18, r16 * r19);
    r22 = r14 * r17;
    r21 = fmaf(r6, r22, r21);
    r21 = fmaf(r15, r20, r21);
    r22 = 2.00000000000000000e+00;
    r23 = fmaf(r13, r20, r16 * r17);
    r24 = r15 * r18;
    r23 = fmaf(r6, r24, r23);
    r23 = fmaf(r14, r19, r23);
    r24 = r22 * r23;
    r25 = r21 * r24;
    r26 = r13 * r19;
    r26 = fmaf(r6, r26, r16 * r18);
    r27 = r14 * r20;
    r28 = r15 * r17;
    r26 = r26 + r27;
    r26 = r26 + r28;
    r29 = -2.00000000000000000e+00;
    r30 = fmaf(r14, r18, r13 * r17);
    r30 = fmaf(r15, r19, r30);
    r30 = fmaf(r6, r30, r16 * r20);
    r31 = r29 * r30;
    r32 = fmaf(r26, r31, r25);
    r9 = fmaf(r10, r32, r9);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r33, r34, r35);
    r36 = r13 * r15;
    r36 = r36 * r22;
    r37 = r14 * r16;
    r37 = r37 * r29;
    r38 = r36 + r37;
    r39 = r13 * r13;
    r39 = r39 * r29;
    r40 = 1.00000000000000000e+00;
    r41 = r14 * r14;
    r41 = fmaf(r29, r41, r40);
    r42 = r39 + r41;
    r43 = r14 * r15;
    r43 = r43 * r22;
    r44 = r13 * r16;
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
    r9 = fmaf(r33, r38, r9);
    r9 = fmaf(r35, r42, r9);
    r9 = fmaf(r34, r45, r9);
    r9 = fmaf(r11, r47, r9);
    r9 = fmaf(r12, r49, r9);
    r42 = copysign(1.0, r9);
    r42 = fmaf(r2, r42, r9);
    r2 = 1.0 / r42;
    r48 = r40 + r48;
    r9 = r21 * r21;
    r9 = r29 * r9;
    r48 = r48 + r9;
    r7 = fmaf(r10, r48, r7);
    r51 = r26 * r24;
    r52 = fmaf(r21, r31, r51);
    r53 = r22 * r26;
    r53 = fmaf(r30, r53, r25);
    r25 = r14 * r16;
    r25 = r25 * r22;
    r36 = r36 + r25;
    r54 = r15 * r16;
    r54 = r54 * r29;
    r55 = r13 * r14;
    r55 = r55 * r22;
    r56 = r54 + r55;
    r57 = r15 * r15;
    r57 = r57 * r29;
    r41 = r57 + r41;
    r7 = fmaf(r11, r52, r7);
    r7 = fmaf(r12, r53, r7);
    r7 = fmaf(r35, r36, r7);
    r7 = fmaf(r34, r56, r7);
    r7 = fmaf(r33, r41, r7);
    r41 = r0 * r7;
    r4 = fmaf(r2, r41, r4);
    r5 = fmaf(r5, r6, r3);
    r3 = r22 * r21;
    r3 = fmaf(r30, r3, r51);
    r8 = fmaf(r10, r3, r8);
    r51 = r15 * r16;
    r51 = r51 * r22;
    r55 = r55 + r51;
    r57 = r40 + r57;
    r57 = r57 + r39;
    r39 = r13 * r16;
    r39 = r39 * r29;
    r43 = r43 + r39;
    r46 = fmaf(r23, r31, r46);
    r9 = r40 + r9;
    r9 = r9 + r50;
    r8 = fmaf(r33, r55, r8);
    r8 = fmaf(r34, r57, r8);
    r8 = fmaf(r35, r43, r8);
    r8 = fmaf(r12, r46, r8);
    r8 = fmaf(r11, r9, r8);
    r57 = r1 * r8;
    r5 = fmaf(r2, r57, r5);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r4, r5);
    r50 = fmaf(r5, r5, r4 * r4);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r50 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r50 = r22 * r30;
    r58 = r15 * r19;
    r59 = 5.00000000000000000e-01;
    r58 = r58 * r59;
    r60 = -5.00000000000000000e-01;
    r61 = r13 * r60;
    r62 = fmaf(r17, r61, r58);
    r63 = r14 * r18;
    r64 = r16 * r59;
    r65 = r20 * r64;
    r63 = fmaf(r59, r63, r65);
    r62 = r62 + r63;
    r66 = r14 * r19;
    r67 = r20 * r61;
    r66 = fmaf(r59, r66, r67);
    r68 = r16 * r17;
    r69 = r15 * r18;
    r69 = r69 * r60;
    r68 = fmaf(r60, r68, r69);
    r66 = r66 + r68;
    r50 = fmaf(r66, r24, r62 * r50);
    r70 = r22 * r26;
    r71 = r60 * r28;
    r72 = fmaf(r18, r64, r71);
    r73 = r19 * r61;
    r74 = fmaf(r60, r27, r73);
    r72 = r72 + r74;
    r75 = r22 * r21;
    r76 = r15 * r20;
    r61 = r18 * r61;
    r76 = fmaf(r59, r76, r61);
    r77 = r16 * r19;
    r78 = r14 * r17;
    r78 = r78 * r60;
    r77 = fmaf(r60, r77, r78);
    r76 = r76 + r77;
    r75 = fmaf(r76, r75, r72 * r70);
    r50 = r50 + r75;
    r70 = r29 * r26;
    r70 = fmaf(r76, r31, r66 * r70);
    r79 = r22 * r21;
    r79 = fmaf(r72, r24, r62 * r79);
    r70 = r70 + r79;
    r70 = fmaf(r10, r70, r11 * r50);
    r50 = r15 * r15;
    r80 = r13 * r13;
    r80 = r80 * r6;
    r81 = r50 + r80;
    r82 = r16 * r16;
    r83 = r14 * r14;
    r83 = r83 * r6;
    r84 = r82 + r83;
    r85 = r81 + r84;
    r86 = r14 * r15;
    r86 = r86 * r29;
    r39 = r39 + r86;
    r87 = r23 * r62;
    r88 = -4.00000000000000000e+00;
    r87 = r87 * r88;
    r89 = r26 * r88;
    r90 = r76 * r89;
    r91 = r87 + r90;
    r70 = fmaf(r34, r85, r70);
    r70 = fmaf(r35, r39, r70);
    r70 = fmaf(r12, r91, r70);
    r91 = r0 * r6;
    r39 = r42 * r42;
    r85 = 1.0 / r39;
    r91 = r91 * r7;
    r91 = r91 * r85;
    r92 = r22 * r26;
    r93 = r22 * r30;
    r93 = fmaf(r76, r93, r66 * r92);
    r93 = r93 + r79;
    r36 = fmaf(r34, r36, r12 * r93);
    r93 = r13 * r14;
    r93 = r93 * r29;
    r51 = r51 + r93;
    r79 = r21 * r72;
    r79 = r79 * r88;
    r90 = r79 + r90;
    r92 = r21 * r29;
    r92 = fmaf(r72, r31, r66 * r92);
    r94 = r22 * r26;
    r76 = fmaf(r76, r24, r62 * r94);
    r92 = r92 + r76;
    r36 = fmaf(r35, r51, r36);
    r36 = fmaf(r10, r90, r36);
    r36 = fmaf(r11, r92, r36);
    r92 = r0 * r36;
    r92 = fmaf(r2, r92, r70 * r91);
    r79 = r87 + r79;
    r87 = r23 * r29;
    r62 = fmaf(r62, r31, r66 * r87);
    r62 = r62 + r75;
    r62 = fmaf(r12, r62, r11 * r79);
    r83 = r50 + r83;
    r50 = r13 * r13;
    r79 = r16 * r16;
    r79 = r79 * r6;
    r75 = r50 + r79;
    r83 = r83 + r75;
    r87 = r22 * r21;
    r90 = r22 * r30;
    r90 = fmaf(r72, r90, r66 * r87);
    r90 = r90 + r76;
    r62 = fmaf(r35, r83, r62);
    r62 = fmaf(r34, r43, r62);
    r62 = fmaf(r10, r90, r62);
    r90 = r1 * r62;
    r43 = r6 * r85;
    r83 = r70 * r43;
    r83 = fmaf(r57, r83, r2 * r90);
    r90 = r22 * r26;
    r76 = r16 * r18;
    r76 = r76 * r60;
    r28 = fmaf(r59, r28, r76);
    r28 = r28 + r74;
    r74 = r22 * r30;
    r87 = r13 * r17;
    r87 = r87 * r59;
    r58 = r58 + r87;
    r72 = r14 * r18;
    r58 = fmaf(r60, r72, r58);
    r58 = r58 + r65;
    r74 = fmaf(r58, r74, r28 * r90);
    r90 = r22 * r21;
    r65 = r15 * r20;
    r65 = r65 * r60;
    r78 = r78 + r65;
    r78 = r78 + r61;
    r78 = fmaf(r19, r64, r78);
    r61 = r13 * r20;
    r72 = r14 * r19;
    r72 = r72 * r60;
    r61 = fmaf(r59, r61, r72);
    r61 = r61 + r68;
    r90 = fmaf(r61, r24, r78 * r90);
    r74 = r74 + r90;
    r68 = r13 * r15;
    r68 = r68 * r29;
    r37 = r37 + r68;
    r37 = fmaf(r33, r37, r12 * r74);
    r74 = r15 * r15;
    r74 = r74 * r6;
    r50 = r50 + r74;
    r50 = r50 + r84;
    r84 = r21 * r88;
    r84 = r84 * r61;
    r66 = r58 * r89;
    r51 = r84 + r66;
    r94 = r21 * r29;
    r94 = fmaf(r61, r31, r28 * r94);
    r95 = r22 * r26;
    r95 = fmaf(r58, r24, r78 * r95);
    r94 = r94 + r95;
    r37 = fmaf(r35, r50, r37);
    r37 = fmaf(r10, r51, r37);
    r37 = fmaf(r11, r94, r37);
    r94 = r0 * r37;
    r51 = r22 * r30;
    r51 = fmaf(r28, r24, r78 * r51);
    r50 = r22 * r21;
    r96 = r22 * r26;
    r96 = fmaf(r61, r96, r58 * r50);
    r51 = r51 + r96;
    r50 = r29 * r26;
    r58 = fmaf(r58, r31, r28 * r50);
    r58 = r58 + r90;
    r58 = fmaf(r10, r58, r11 * r51);
    r51 = r14 * r14;
    r74 = r51 + r74;
    r75 = r75 + r74;
    r90 = r23 * r88;
    r90 = r90 * r78;
    r66 = r90 + r66;
    r58 = fmaf(r35, r38, r58);
    r58 = fmaf(r33, r75, r58);
    r58 = fmaf(r12, r66, r58);
    r94 = fmaf(r58, r91, r2 * r94);
    r66 = r58 * r43;
    r75 = r23 * r29;
    r78 = fmaf(r78, r31, r28 * r75);
    r78 = r78 + r96;
    r55 = fmaf(r35, r55, r12 * r78);
    r86 = r44 + r86;
    r44 = r22 * r21;
    r35 = r22 * r30;
    r35 = fmaf(r61, r35, r28 * r44);
    r35 = r35 + r95;
    r90 = r84 + r90;
    r55 = fmaf(r33, r86, r55);
    r55 = fmaf(r10, r35, r55);
    r55 = fmaf(r11, r90, r55);
    r90 = r1 * r55;
    r90 = fmaf(r2, r90, r57 * r66);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r92, r83, r94, r90);
    r66 = r0 * r2;
    r35 = r1 * r2;
    r86 = r23 * r88;
    r73 = r76 + r73;
    r73 = r73 + r71;
    r73 = fmaf(r59, r27, r73);
    r86 = r86 * r73;
    r72 = r69 + r72;
    r72 = r72 + r67;
    r72 = fmaf(r17, r64, r72);
    r89 = r72 * r89;
    r64 = r86 + r89;
    r67 = r22 * r30;
    r69 = r13 * r18;
    r69 = fmaf(r59, r69, r65);
    r69 = r69 + r77;
    r67 = fmaf(r69, r24, r73 * r67);
    r77 = r22 * r26;
    r65 = r15 * r19;
    r65 = fmaf(r60, r65, r87);
    r65 = r65 + r63;
    r63 = r22 * r21;
    r63 = fmaf(r72, r63, r65 * r77);
    r67 = r67 + r63;
    r67 = fmaf(r11, r67, r12 * r64);
    r68 = r25 + r68;
    r25 = r29 * r26;
    r25 = fmaf(r72, r31, r69 * r25);
    r64 = r22 * r21;
    r64 = fmaf(r65, r24, r73 * r64);
    r25 = r25 + r64;
    r67 = fmaf(r34, r68, r67);
    r67 = fmaf(r33, r45, r67);
    r67 = fmaf(r10, r25, r67);
    r25 = r21 * r29;
    r25 = fmaf(r65, r31, r69 * r25);
    r45 = r22 * r26;
    r24 = fmaf(r72, r24, r73 * r45);
    r25 = r25 + r24;
    r88 = r21 * r88;
    r88 = r88 * r65;
    r89 = r88 + r89;
    r89 = fmaf(r10, r89, r11 * r25);
    r79 = r51 + r79;
    r79 = r79 + r81;
    r81 = r22 * r26;
    r51 = r22 * r30;
    r51 = fmaf(r72, r51, r69 * r81);
    r51 = r51 + r64;
    r89 = fmaf(r33, r56, r89);
    r89 = fmaf(r34, r79, r89);
    r89 = fmaf(r12, r51, r89);
    r51 = r0 * r89;
    r51 = fmaf(r2, r51, r67 * r91);
    r79 = r67 * r43;
    r88 = r86 + r88;
    r86 = r22 * r21;
    r56 = r22 * r30;
    r56 = fmaf(r65, r56, r69 * r86);
    r56 = r56 + r24;
    r56 = fmaf(r10, r56, r11 * r88);
    r10 = r23 * r29;
    r31 = fmaf(r73, r31, r69 * r10);
    r31 = r31 + r63;
    r93 = r54 + r93;
    r80 = r82 + r80;
    r80 = r80 + r74;
    r56 = fmaf(r12, r31, r56);
    r56 = fmaf(r34, r93, r56);
    r56 = fmaf(r33, r80, r56);
    r80 = r1 * r56;
    r80 = fmaf(r2, r80, r57 * r79);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r51, r80, r66, r35);
    r35 = r43 * r57;
    WriteIdx2<1024, float, float, float2>(out_sensor_from_rig_jac,
                                          8 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r91, r35);
    r35 = r6 * r4;
    r66 = r6 * r5;
    r66 = fmaf(r83, r66, r92 * r35);
    r35 = r6 * r5;
    r79 = r6 * r4;
    r79 = fmaf(r94, r79, r90 * r35);
    r35 = r6 * r4;
    r33 = r6 * r5;
    r33 = fmaf(r80, r33, r51 * r35);
    r35 = r6 * r4;
    r35 = r35 * r2;
    r93 = r0 * r35;
    WriteSum4<float, float>((float *)inout_shared, r66, r79, r33, r93);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r93 = r1 * r6;
    r93 = r93 * r5;
    r93 = r93 * r2;
    r33 = r5 * r85;
    r79 = r4 * r85;
    r79 = fmaf(r41, r79, r57 * r33);
    WriteSum2<float, float>((float *)inout_shared, r93, r79);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r79 = r0 * r0;
    r79 = r79 * r85;
    r93 = fmaf(r83, r83, r92 * r92);
    r33 = fmaf(r94, r94, r90 * r90);
    r66 = fmaf(r80, r80, r51 * r51);
    WriteSum4<float, float>((float *)inout_shared, r93, r33, r66, r79);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r79 = r1 * r1;
    r79 = r79 * r85;
    r39 = r42 * r39;
    r42 = r42 * r39;
    r42 = 1.0 / r42;
    r66 = r8 * r42;
    r33 = r1 * r57;
    r93 = r0 * r7;
    r93 = r93 * r42;
    r93 = fmaf(r41, r93, r33 * r66);
    WriteSum2<float, float>((float *)inout_shared, r79, r93);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r93 = fmaf(r92, r94, r83 * r90);
    r79 = fmaf(r92, r51, r83 * r80);
    r66 = r0 * r92;
    r66 = r66 * r2;
    r34 = r1 * r83;
    r34 = r34 * r2;
    WriteSum4<float, float>((float *)inout_shared, r93, r79, r66, r34);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r34 = fmaf(r90, r80, r94 * r51);
    r66 = r0 * r94;
    r66 = r66 * r2;
    r79 = r1 * r90;
    r79 = r79 * r2;
    r93 = r83 * r43;
    r93 = fmaf(r57, r93, r92 * r91);
    WriteSum4<float, float>((float *)inout_shared, r93, r34, r66, r79);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r79 = r0 * r51;
    r79 = r79 * r2;
    r66 = r1 * r80;
    r66 = r66 * r2;
    r34 = r90 * r43;
    r94 = fmaf(r94, r91, r57 * r34);
    r34 = r80 * r43;
    r51 = fmaf(r51, r91, r57 * r34);
    WriteSum4<float, float>((float *)inout_shared, r94, r79, r66, r51);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r51 = 0.00000000000000000e+00;
    r66 = r0 * r6;
    r39 = 1.0 / r39;
    r66 = r66 * r39;
    r66 = r66 * r41;
    r39 = r6 * r39;
    r39 = r39 * r33;
    WriteSum3<float, float>((float *)inout_shared, r51, r66, r39);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r39 = r7 * r2;
    r66 = r8 * r2;
    WriteIdx2<1024, float, float, float2>(out_calib_jac,
                                          0 * out_calib_jac_num_alloc,
                                          global_thread_idx, r39, r66);
    r33 = r6 * r4;
    r41 = r6 * r5;
    r35 = r7 * r35;
    r79 = r6 * r8;
    r79 = r79 * r5;
    r79 = r79 * r2;
    WriteSum4<float, float>((float *)inout_shared, r35, r79, r33, r41);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r41 = r7 * r7;
    r41 = r41 * r85;
    r33 = r8 * r8;
    r33 = r33 * r85;
    WriteSum4<float, float>((float *)inout_shared, r41, r33, r40, r40);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r51, r39, r51, r51);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum2<float, float>((float *)inout_shared, r66, r51);
  };
  FlushSumShared<2, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r51 = r0 * r48;
    r51 = fmaf(r2, r51, r32 * r91);
    r66 = r1 * r3;
    r39 = r32 * r43;
    r39 = fmaf(r57, r39, r2 * r66);
    r66 = r0 * r52;
    r66 = fmaf(r2, r66, r47 * r91);
    r40 = r1 * r9;
    r33 = r47 * r43;
    r33 = fmaf(r57, r33, r2 * r40);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r51, r39,
        r66, r33);
    r40 = r0 * r53;
    r91 = fmaf(r49, r91, r2 * r40);
    r40 = r1 * r46;
    r41 = r49 * r43;
    r41 = fmaf(r57, r41, r2 * r40);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r91, r41);
    r40 = r6 * r5;
    r57 = r6 * r4;
    r57 = fmaf(r51, r57, r39 * r40);
    r40 = r6 * r5;
    r2 = r6 * r4;
    r2 = fmaf(r66, r2, r33 * r40);
    r40 = r6 * r5;
    r79 = r6 * r4;
    r79 = fmaf(r91, r79, r41 * r40);
    WriteSum3<float, float>((float *)inout_shared, r57, r2, r79);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r79 = fmaf(r51, r51, r39 * r39);
    r2 = fmaf(r33, r33, r66 * r66);
    r57 = fmaf(r91, r91, r41 * r41);
    WriteSum3<float, float>((float *)inout_shared, r79, r2, r57);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r57 = fmaf(r51, r66, r39 * r33);
    r39 = fmaf(r39, r41, r51 * r91);
    r41 = fmaf(r33, r41, r66 * r91);
    WriteSum3<float, float>((float *)inout_shared, r57, r39, r41);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void PinholeRigFixedPoseResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *calib,
    unsigned int calib_num_alloc, SharedIndex *calib_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
    float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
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
  PinholeRigFixedPoseResJacFirstKernel<<<n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, sensor_from_rig_indices,
      calib, calib_num_alloc, calib_indices, point, point_num_alloc,
      point_indices, pixel, pixel_num_alloc, pose, pose_num_alloc, out_res,
      out_res_num_alloc, out_rTr, out_sensor_from_rig_jac,
      out_sensor_from_rig_jac_num_alloc, out_sensor_from_rig_njtr,
      out_sensor_from_rig_njtr_num_alloc, out_sensor_from_rig_precond_diag,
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