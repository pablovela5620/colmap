#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_pinhole_rig_fixed_pose_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeRigFixedPoseFixedPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *calib,
        unsigned int calib_num_alloc, SharedIndex *calib_indices, float *pixel,
        unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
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
        float *out_calib_jac, unsigned int out_calib_jac_num_alloc,
        float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
        float *const out_calib_precond_diag,
        unsigned int out_calib_precond_diag_num_alloc,
        float *const out_calib_precond_tril,
        unsigned int out_calib_precond_tril_num_alloc, size_t problem_size) {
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

  __shared__ float out_rTr_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75,
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87;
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
    r32 = fmaf(r10, r32, r9);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r9, r33, r34);
    r35 = r13 * r15;
    r35 = r35 * r22;
    r36 = r14 * r16;
    r36 = r36 * r29;
    r37 = r35 + r36;
    r38 = r13 * r13;
    r38 = r38 * r29;
    r39 = 1.00000000000000000e+00;
    r40 = r14 * r14;
    r40 = fmaf(r29, r40, r39);
    r41 = r38 + r40;
    r42 = r14 * r15;
    r42 = r42 * r22;
    r43 = r13 * r16;
    r43 = r43 * r22;
    r44 = r42 + r43;
    r45 = r22 * r21;
    r45 = r45 * r26;
    r46 = fmaf(r30, r24, r45);
    r47 = r29 * r26;
    r47 = r47 * r26;
    r48 = r39 + r47;
    r49 = r23 * r23;
    r49 = r49 * r29;
    r48 = r48 + r49;
    r32 = fmaf(r9, r37, r32);
    r32 = fmaf(r34, r41, r32);
    r32 = fmaf(r33, r44, r32);
    r32 = fmaf(r11, r46, r32);
    r32 = fmaf(r12, r48, r32);
    r48 = copysign(1.0, r32);
    r48 = fmaf(r2, r48, r32);
    r2 = 1.0 / r48;
    r47 = r39 + r47;
    r32 = r21 * r21;
    r32 = r29 * r32;
    r47 = r47 + r32;
    r47 = fmaf(r10, r47, r7);
    r7 = r26 * r24;
    r46 = fmaf(r21, r31, r7);
    r41 = r22 * r26;
    r41 = fmaf(r30, r41, r25);
    r25 = r14 * r16;
    r25 = r25 * r22;
    r35 = r35 + r25;
    r50 = r15 * r16;
    r50 = r50 * r29;
    r51 = r13 * r14;
    r51 = r51 * r22;
    r52 = r50 + r51;
    r53 = r15 * r15;
    r53 = r53 * r29;
    r40 = r53 + r40;
    r47 = fmaf(r11, r46, r47);
    r47 = fmaf(r12, r41, r47);
    r47 = fmaf(r34, r35, r47);
    r47 = fmaf(r33, r52, r47);
    r47 = fmaf(r9, r40, r47);
    r40 = r0 * r47;
    r4 = fmaf(r2, r40, r4);
    r5 = fmaf(r5, r6, r3);
    r3 = r22 * r21;
    r3 = fmaf(r30, r3, r7);
    r3 = fmaf(r10, r3, r8);
    r8 = r15 * r16;
    r8 = r8 * r22;
    r51 = r51 + r8;
    r53 = r39 + r53;
    r53 = r53 + r38;
    r38 = r13 * r16;
    r38 = r38 * r29;
    r42 = r42 + r38;
    r45 = fmaf(r23, r31, r45);
    r32 = r39 + r32;
    r32 = r32 + r49;
    r3 = fmaf(r9, r51, r3);
    r3 = fmaf(r33, r53, r3);
    r3 = fmaf(r34, r42, r3);
    r3 = fmaf(r12, r45, r3);
    r3 = fmaf(r11, r32, r3);
    r32 = r1 * r3;
    r5 = fmaf(r2, r32, r5);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r4, r5);
    r45 = fmaf(r5, r5, r4 * r4);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r45 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r45 = r22 * r30;
    r53 = r15 * r19;
    r49 = 5.00000000000000000e-01;
    r53 = r53 * r49;
    r7 = -5.00000000000000000e-01;
    r41 = r13 * r7;
    r46 = fmaf(r17, r41, r53);
    r54 = r14 * r18;
    r55 = r16 * r49;
    r56 = r20 * r55;
    r54 = fmaf(r49, r54, r56);
    r46 = r46 + r54;
    r57 = r14 * r19;
    r58 = r20 * r41;
    r57 = fmaf(r49, r57, r58);
    r59 = r16 * r17;
    r60 = r15 * r18;
    r60 = r60 * r7;
    r59 = fmaf(r7, r59, r60);
    r57 = r57 + r59;
    r45 = fmaf(r57, r24, r46 * r45);
    r61 = r22 * r26;
    r62 = r7 * r28;
    r63 = fmaf(r18, r55, r62);
    r64 = r19 * r41;
    r65 = fmaf(r7, r27, r64);
    r63 = r63 + r65;
    r66 = r22 * r21;
    r67 = r15 * r20;
    r41 = r18 * r41;
    r67 = fmaf(r49, r67, r41);
    r68 = r16 * r19;
    r69 = r14 * r17;
    r69 = r69 * r7;
    r68 = fmaf(r7, r68, r69);
    r67 = r67 + r68;
    r66 = fmaf(r67, r66, r63 * r61);
    r45 = r45 + r66;
    r61 = r29 * r26;
    r61 = fmaf(r67, r31, r57 * r61);
    r70 = r22 * r21;
    r70 = fmaf(r63, r24, r46 * r70);
    r61 = r61 + r70;
    r61 = fmaf(r10, r61, r11 * r45);
    r45 = r15 * r15;
    r71 = r13 * r13;
    r71 = r71 * r6;
    r72 = r45 + r71;
    r73 = r16 * r16;
    r74 = r14 * r14;
    r74 = r74 * r6;
    r75 = r73 + r74;
    r76 = r72 + r75;
    r77 = r14 * r15;
    r77 = r77 * r29;
    r38 = r38 + r77;
    r78 = r23 * r46;
    r79 = -4.00000000000000000e+00;
    r78 = r78 * r79;
    r80 = r26 * r79;
    r81 = r67 * r80;
    r82 = r78 + r81;
    r61 = fmaf(r33, r76, r61);
    r61 = fmaf(r34, r38, r61);
    r61 = fmaf(r12, r82, r61);
    r82 = r0 * r6;
    r38 = r48 * r48;
    r76 = 1.0 / r38;
    r82 = r82 * r47;
    r82 = r82 * r76;
    r83 = r22 * r26;
    r84 = r22 * r30;
    r84 = fmaf(r67, r84, r57 * r83);
    r84 = r84 + r70;
    r35 = fmaf(r33, r35, r12 * r84);
    r84 = r13 * r14;
    r84 = r84 * r29;
    r8 = r8 + r84;
    r70 = r21 * r63;
    r70 = r70 * r79;
    r81 = r70 + r81;
    r83 = r21 * r29;
    r83 = fmaf(r63, r31, r57 * r83);
    r85 = r22 * r26;
    r67 = fmaf(r67, r24, r46 * r85);
    r83 = r83 + r67;
    r35 = fmaf(r34, r8, r35);
    r35 = fmaf(r10, r81, r35);
    r35 = fmaf(r11, r83, r35);
    r83 = r0 * r35;
    r83 = fmaf(r2, r83, r61 * r82);
    r70 = r78 + r70;
    r78 = r23 * r29;
    r46 = fmaf(r46, r31, r57 * r78);
    r46 = r46 + r66;
    r46 = fmaf(r12, r46, r11 * r70);
    r74 = r45 + r74;
    r45 = r13 * r13;
    r70 = r16 * r16;
    r70 = r70 * r6;
    r66 = r45 + r70;
    r74 = r74 + r66;
    r78 = r22 * r21;
    r81 = r22 * r30;
    r81 = fmaf(r63, r81, r57 * r78);
    r81 = r81 + r67;
    r46 = fmaf(r34, r74, r46);
    r46 = fmaf(r33, r42, r46);
    r46 = fmaf(r10, r81, r46);
    r81 = r1 * r46;
    r42 = r6 * r76;
    r74 = r61 * r42;
    r74 = fmaf(r32, r74, r2 * r81);
    r81 = r22 * r26;
    r67 = r16 * r18;
    r67 = r67 * r7;
    r28 = fmaf(r49, r28, r67);
    r28 = r28 + r65;
    r65 = r22 * r30;
    r78 = r13 * r17;
    r78 = r78 * r49;
    r53 = r53 + r78;
    r63 = r14 * r18;
    r53 = fmaf(r7, r63, r53);
    r53 = r53 + r56;
    r65 = fmaf(r53, r65, r28 * r81);
    r81 = r22 * r21;
    r56 = r15 * r20;
    r56 = r56 * r7;
    r69 = r69 + r56;
    r69 = r69 + r41;
    r69 = fmaf(r19, r55, r69);
    r41 = r13 * r20;
    r63 = r14 * r19;
    r63 = r63 * r7;
    r41 = fmaf(r49, r41, r63);
    r41 = r41 + r59;
    r81 = fmaf(r41, r24, r69 * r81);
    r65 = r65 + r81;
    r59 = r13 * r15;
    r59 = r59 * r29;
    r36 = r36 + r59;
    r36 = fmaf(r9, r36, r12 * r65);
    r65 = r15 * r15;
    r65 = r65 * r6;
    r45 = r45 + r65;
    r45 = r45 + r75;
    r75 = r21 * r79;
    r75 = r75 * r41;
    r57 = r53 * r80;
    r8 = r75 + r57;
    r85 = r21 * r29;
    r85 = fmaf(r41, r31, r28 * r85);
    r86 = r22 * r26;
    r86 = fmaf(r53, r24, r69 * r86);
    r85 = r85 + r86;
    r36 = fmaf(r34, r45, r36);
    r36 = fmaf(r10, r8, r36);
    r36 = fmaf(r11, r85, r36);
    r85 = r0 * r36;
    r8 = r22 * r30;
    r8 = fmaf(r28, r24, r69 * r8);
    r45 = r22 * r21;
    r87 = r22 * r26;
    r87 = fmaf(r41, r87, r53 * r45);
    r8 = r8 + r87;
    r45 = r29 * r26;
    r53 = fmaf(r53, r31, r28 * r45);
    r53 = r53 + r81;
    r53 = fmaf(r10, r53, r11 * r8);
    r8 = r14 * r14;
    r65 = r8 + r65;
    r66 = r66 + r65;
    r81 = r23 * r79;
    r81 = r81 * r69;
    r57 = r81 + r57;
    r53 = fmaf(r34, r37, r53);
    r53 = fmaf(r9, r66, r53);
    r53 = fmaf(r12, r57, r53);
    r85 = fmaf(r53, r82, r2 * r85);
    r57 = r53 * r42;
    r66 = r23 * r29;
    r69 = fmaf(r69, r31, r28 * r66);
    r69 = r69 + r87;
    r51 = fmaf(r34, r51, r12 * r69);
    r77 = r43 + r77;
    r43 = r22 * r21;
    r34 = r22 * r30;
    r34 = fmaf(r41, r34, r28 * r43);
    r34 = r34 + r86;
    r81 = r75 + r81;
    r51 = fmaf(r9, r77, r51);
    r51 = fmaf(r10, r34, r51);
    r51 = fmaf(r11, r81, r51);
    r81 = r1 * r51;
    r81 = fmaf(r2, r81, r32 * r57);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r83, r74, r85, r81);
    r57 = r0 * r2;
    r34 = r1 * r2;
    r77 = r23 * r79;
    r64 = r67 + r64;
    r64 = r64 + r62;
    r64 = fmaf(r49, r27, r64);
    r77 = r77 * r64;
    r63 = r60 + r63;
    r63 = r63 + r58;
    r63 = fmaf(r17, r55, r63);
    r80 = r63 * r80;
    r55 = r77 + r80;
    r58 = r22 * r30;
    r60 = r13 * r18;
    r60 = fmaf(r49, r60, r56);
    r60 = r60 + r68;
    r58 = fmaf(r60, r24, r64 * r58);
    r68 = r22 * r26;
    r56 = r15 * r19;
    r56 = fmaf(r7, r56, r78);
    r56 = r56 + r54;
    r54 = r22 * r21;
    r54 = fmaf(r63, r54, r56 * r68);
    r58 = r58 + r54;
    r58 = fmaf(r11, r58, r12 * r55);
    r59 = r25 + r59;
    r25 = r29 * r26;
    r25 = fmaf(r63, r31, r60 * r25);
    r55 = r22 * r21;
    r55 = fmaf(r56, r24, r64 * r55);
    r25 = r25 + r55;
    r58 = fmaf(r33, r59, r58);
    r58 = fmaf(r9, r44, r58);
    r58 = fmaf(r10, r25, r58);
    r25 = r21 * r29;
    r25 = fmaf(r56, r31, r60 * r25);
    r44 = r22 * r26;
    r24 = fmaf(r63, r24, r64 * r44);
    r25 = r25 + r24;
    r79 = r21 * r79;
    r79 = r79 * r56;
    r80 = r79 + r80;
    r80 = fmaf(r10, r80, r11 * r25);
    r70 = r8 + r70;
    r70 = r70 + r72;
    r72 = r22 * r26;
    r8 = r22 * r30;
    r8 = fmaf(r63, r8, r60 * r72);
    r8 = r8 + r55;
    r80 = fmaf(r9, r52, r80);
    r80 = fmaf(r33, r70, r80);
    r80 = fmaf(r12, r8, r80);
    r8 = r0 * r80;
    r8 = fmaf(r2, r8, r58 * r82);
    r70 = r58 * r42;
    r79 = r77 + r79;
    r77 = r22 * r21;
    r52 = r22 * r30;
    r52 = fmaf(r56, r52, r60 * r77);
    r52 = r52 + r24;
    r52 = fmaf(r10, r52, r11 * r79);
    r10 = r23 * r29;
    r31 = fmaf(r64, r31, r60 * r10);
    r31 = r31 + r54;
    r84 = r50 + r84;
    r71 = r73 + r71;
    r71 = r71 + r65;
    r52 = fmaf(r12, r31, r52);
    r52 = fmaf(r33, r84, r52);
    r52 = fmaf(r9, r71, r52);
    r71 = r1 * r52;
    r71 = fmaf(r2, r71, r32 * r70);
    WriteIdx4<1024, float, float, float4>(out_sensor_from_rig_jac,
                                          4 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r8, r71, r57, r34);
    r34 = r42 * r32;
    WriteIdx2<1024, float, float, float2>(out_sensor_from_rig_jac,
                                          8 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r82, r34);
    r34 = r6 * r4;
    r57 = r6 * r5;
    r57 = fmaf(r74, r57, r83 * r34);
    r34 = r6 * r5;
    r70 = r6 * r4;
    r70 = fmaf(r85, r70, r81 * r34);
    r34 = r6 * r4;
    r9 = r6 * r5;
    r9 = fmaf(r71, r9, r8 * r34);
    r34 = r6 * r4;
    r34 = r34 * r2;
    r84 = r0 * r34;
    WriteSum4<float, float>((float *)inout_shared, r57, r70, r9, r84);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r84 = r1 * r6;
    r84 = r84 * r5;
    r84 = r84 * r2;
    r9 = r5 * r76;
    r70 = r4 * r76;
    r70 = fmaf(r40, r70, r32 * r9);
    WriteSum2<float, float>((float *)inout_shared, r84, r70);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r70 = r0 * r0;
    r70 = r70 * r76;
    r84 = fmaf(r74, r74, r83 * r83);
    r9 = fmaf(r85, r85, r81 * r81);
    r57 = fmaf(r71, r71, r8 * r8);
    WriteSum4<float, float>((float *)inout_shared, r84, r9, r57, r70);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r70 = r1 * r1;
    r70 = r70 * r76;
    r38 = r48 * r38;
    r48 = r48 * r38;
    r48 = 1.0 / r48;
    r57 = r3 * r48;
    r9 = r1 * r32;
    r84 = r0 * r47;
    r84 = r84 * r48;
    r84 = fmaf(r40, r84, r9 * r57);
    WriteSum2<float, float>((float *)inout_shared, r70, r84);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r84 = fmaf(r83, r85, r74 * r81);
    r70 = fmaf(r83, r8, r74 * r71);
    r57 = r0 * r83;
    r57 = r57 * r2;
    r33 = r1 * r74;
    r33 = r33 * r2;
    WriteSum4<float, float>((float *)inout_shared, r84, r70, r57, r33);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r33 = fmaf(r81, r71, r85 * r8);
    r57 = r0 * r85;
    r57 = r57 * r2;
    r70 = r1 * r81;
    r70 = r70 * r2;
    r84 = r74 * r42;
    r84 = fmaf(r32, r84, r83 * r82);
    WriteSum4<float, float>((float *)inout_shared, r84, r33, r57, r70);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r70 = r0 * r8;
    r70 = r70 * r2;
    r57 = r1 * r71;
    r57 = r57 * r2;
    r33 = r81 * r42;
    r85 = fmaf(r85, r82, r32 * r33);
    r33 = r71 * r42;
    r82 = fmaf(r8, r82, r32 * r33);
    WriteSum4<float, float>((float *)inout_shared, r85, r70, r57, r82);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r82 = 0.00000000000000000e+00;
    r57 = r0 * r6;
    r38 = 1.0 / r38;
    r57 = r57 * r38;
    r57 = r57 * r40;
    r38 = r6 * r38;
    r38 = r38 * r9;
    WriteSum3<float, float>((float *)inout_shared, r82, r57, r38);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r38 = r47 * r2;
    r57 = r3 * r2;
    WriteIdx2<1024, float, float, float2>(out_calib_jac,
                                          0 * out_calib_jac_num_alloc,
                                          global_thread_idx, r38, r57);
    r9 = r6 * r4;
    r40 = r6 * r5;
    r34 = r47 * r34;
    r70 = r6 * r3;
    r70 = r70 * r5;
    r70 = r70 * r2;
    WriteSum4<float, float>((float *)inout_shared, r34, r70, r9, r40);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r40 = r47 * r47;
    r40 = r40 * r76;
    r9 = r3 * r3;
    r9 = r9 * r76;
    WriteSum4<float, float>((float *)inout_shared, r40, r9, r39, r39);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r82, r38, r82, r82);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum2<float, float>((float *)inout_shared, r57, r82);
  };
  FlushSumShared<2, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void PinholeRigFixedPoseFixedPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *calib,
    unsigned int calib_num_alloc, SharedIndex *calib_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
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
  PinholeRigFixedPoseFixedPointResJacFirstKernel<<<n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, sensor_from_rig_indices,
      calib, calib_num_alloc, calib_indices, pixel, pixel_num_alloc, pose,
      pose_num_alloc, point, point_num_alloc, out_res, out_res_num_alloc,
      out_rTr, out_sensor_from_rig_jac, out_sensor_from_rig_jac_num_alloc,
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