#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_rig_fixed_pose_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialRigFixedPoseFixedPointResJacFirstKernel(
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
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89;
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
  if (global_thread_idx < problem_size) {
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r9, r10, r11);
  };
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r12,
                       r13, r14, r15);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(pose, 0 * pose_num_alloc,
                                         global_thread_idx, r16, r17, r18, r19);
    r20 = fmaf(r12, r17, r15 * r18);
    r21 = r13 * r16;
    r20 = fmaf(r6, r21, r20);
    r20 = fmaf(r14, r19, r20);
    r21 = r20 * r20;
    r22 = -2.00000000000000000e+00;
    r21 = r21 * r22;
    r23 = 1.00000000000000000e+00;
    r24 = r12 * r18;
    r24 = fmaf(r6, r24, r15 * r17);
    r25 = r13 * r19;
    r26 = r14 * r16;
    r24 = r24 + r25;
    r24 = r24 + r26;
    r27 = r24 * r24;
    r27 = fmaf(r22, r27, r23);
    r28 = r21 + r27;
    r28 = fmaf(r9, r28, r2);
    r2 = 2.00000000000000000e+00;
    r29 = fmaf(r12, r19, r15 * r16);
    r30 = r14 * r17;
    r29 = fmaf(r6, r30, r29);
    r29 = fmaf(r13, r18, r29);
    r30 = r2 * r29;
    r31 = r24 * r30;
    r32 = fmaf(r13, r17, r12 * r16);
    r32 = fmaf(r14, r18, r32);
    r32 = fmaf(r6, r32, r15 * r19);
    r33 = r22 * r32;
    r34 = fmaf(r20, r33, r31);
    r35 = r2 * r24;
    r36 = r20 * r30;
    r35 = fmaf(r32, r35, r36);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r37, r38, r39);
    r40 = r12 * r14;
    r40 = r40 * r2;
    r41 = r13 * r15;
    r41 = r41 * r2;
    r42 = r40 + r41;
    r43 = r14 * r15;
    r43 = r43 * r22;
    r44 = r12 * r13;
    r44 = r44 * r2;
    r45 = r43 + r44;
    r46 = r13 * r13;
    r46 = r46 * r22;
    r47 = r23 + r46;
    r48 = r14 * r14;
    r48 = r48 * r22;
    r47 = r47 + r48;
    r28 = fmaf(r10, r34, r28);
    r28 = fmaf(r11, r35, r28);
    r28 = fmaf(r39, r42, r28);
    r28 = fmaf(r38, r45, r28);
    r28 = fmaf(r37, r47, r28);
    r47 = r0 * r28;
    r35 = r28 * r28;
    r34 = 9.99999999999999955e-07;
    r36 = fmaf(r24, r33, r36);
    r36 = fmaf(r9, r36, r8);
    r8 = r13 * r15;
    r8 = r8 * r22;
    r40 = r40 + r8;
    r46 = r23 + r46;
    r49 = r12 * r12;
    r49 = r49 * r22;
    r46 = r46 + r49;
    r50 = r13 * r14;
    r50 = r50 * r2;
    r51 = r12 * r15;
    r51 = r51 * r2;
    r52 = r50 + r51;
    r53 = r2 * r20;
    r53 = r53 * r24;
    r54 = fmaf(r32, r30, r53);
    r55 = r29 * r29;
    r55 = r55 * r22;
    r27 = r55 + r27;
    r36 = fmaf(r37, r40, r36);
    r36 = fmaf(r39, r46, r36);
    r36 = fmaf(r38, r52, r36);
    r36 = fmaf(r10, r54, r36);
    r36 = fmaf(r11, r27, r36);
    r27 = copysign(1.0, r36);
    r27 = fmaf(r34, r27, r36);
    r34 = r27 * r27;
    r36 = 1.0 / r34;
    r54 = r2 * r20;
    r54 = fmaf(r32, r54, r31);
    r54 = fmaf(r9, r54, r7);
    r7 = r14 * r15;
    r7 = r7 * r2;
    r44 = r44 + r7;
    r48 = r23 + r48;
    r48 = r48 + r49;
    r49 = r12 * r15;
    r49 = r49 * r22;
    r50 = r50 + r49;
    r53 = fmaf(r29, r33, r53);
    r21 = r23 + r21;
    r21 = r21 + r55;
    r54 = fmaf(r37, r44, r54);
    r54 = fmaf(r38, r48, r54);
    r54 = fmaf(r39, r50, r54);
    r54 = fmaf(r11, r53, r54);
    r54 = fmaf(r10, r21, r54);
    r21 = r54 * r54;
    r21 = fmaf(r36, r21, r36 * r35);
    r35 = fmaf(r1, r21, r23);
    r53 = 1.0 / r27;
    r48 = r35 * r53;
    r4 = fmaf(r47, r48, r4);
    r5 = fmaf(r5, r6, r3);
    r3 = r0 * r53;
    r3 = r3 * r35;
    r5 = fmaf(r54, r3, r5);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r4, r5);
    r55 = fmaf(r5, r5, r4 * r4);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r55 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r55 = r2 * r24;
    r31 = r13 * r18;
    r46 = 5.00000000000000000e-01;
    r56 = -5.00000000000000000e-01;
    r57 = r12 * r56;
    r58 = r19 * r57;
    r31 = fmaf(r46, r31, r58);
    r59 = r15 * r16;
    r60 = r14 * r17;
    r60 = r60 * r56;
    r59 = fmaf(r56, r59, r60);
    r31 = r31 + r59;
    r61 = r2 * r32;
    r62 = r14 * r19;
    r63 = r17 * r57;
    r62 = fmaf(r46, r62, r63);
    r64 = r15 * r18;
    r65 = r13 * r16;
    r65 = r65 * r56;
    r64 = fmaf(r56, r64, r65);
    r62 = r62 + r64;
    r61 = fmaf(r62, r61, r31 * r55);
    r55 = r2 * r20;
    r66 = r14 * r18;
    r66 = r66 * r46;
    r67 = fmaf(r16, r57, r66);
    r68 = r13 * r17;
    r69 = r15 * r46;
    r70 = r19 * r69;
    r68 = fmaf(r46, r68, r70);
    r67 = r67 + r68;
    r71 = r56 * r26;
    r72 = fmaf(r17, r69, r71);
    r57 = r18 * r57;
    r73 = fmaf(r56, r25, r57);
    r72 = r72 + r73;
    r55 = fmaf(r72, r30, r67 * r55);
    r61 = r61 + r55;
    r42 = fmaf(r38, r42, r11 * r61);
    r61 = r12 * r13;
    r61 = r61 * r22;
    r7 = r7 + r61;
    r74 = r24 * r62;
    r75 = -4.00000000000000000e+00;
    r74 = r74 * r75;
    r76 = r20 * r75;
    r77 = r72 * r76;
    r78 = r74 + r77;
    r79 = r20 * r22;
    r79 = fmaf(r72, r33, r31 * r79);
    r80 = r2 * r24;
    r80 = fmaf(r62, r30, r67 * r80);
    r79 = r79 + r80;
    r42 = fmaf(r39, r7, r42);
    r42 = fmaf(r9, r78, r42);
    r42 = fmaf(r10, r79, r42);
    r79 = r22 * r54;
    r78 = r2 * r32;
    r78 = fmaf(r31, r30, r67 * r78);
    r7 = r2 * r24;
    r81 = r2 * r20;
    r81 = fmaf(r62, r81, r72 * r7);
    r78 = r78 + r81;
    r7 = r22 * r24;
    r62 = fmaf(r62, r33, r31 * r7);
    r62 = r62 + r55;
    r62 = fmaf(r9, r62, r10 * r78);
    r78 = r14 * r14;
    r55 = r12 * r12;
    r55 = r55 * r6;
    r7 = r78 + r55;
    r82 = r15 * r15;
    r83 = r13 * r13;
    r83 = r83 * r6;
    r84 = r82 + r83;
    r85 = r7 + r84;
    r86 = r13 * r14;
    r86 = r86 * r22;
    r49 = r49 + r86;
    r87 = r29 * r67;
    r87 = r87 * r75;
    r74 = r74 + r87;
    r62 = fmaf(r38, r85, r62);
    r62 = fmaf(r39, r49, r62);
    r62 = fmaf(r11, r74, r62);
    r34 = r27 * r34;
    r27 = 1.0 / r34;
    r79 = r79 * r54;
    r79 = r79 * r62;
    r74 = r2 * r28;
    r74 = r74 * r42;
    r74 = fmaf(r36, r74, r27 * r79);
    r79 = r2 * r54;
    r77 = r87 + r77;
    r87 = r29 * r22;
    r67 = fmaf(r67, r33, r31 * r87);
    r67 = r67 + r81;
    r67 = fmaf(r11, r67, r10 * r77);
    r83 = r78 + r83;
    r78 = r12 * r12;
    r77 = r15 * r15;
    r77 = r77 * r6;
    r81 = r78 + r77;
    r83 = r83 + r81;
    r87 = r2 * r20;
    r49 = r2 * r32;
    r49 = fmaf(r72, r49, r31 * r87);
    r49 = r49 + r80;
    r67 = fmaf(r39, r83, r67);
    r67 = fmaf(r38, r50, r67);
    r67 = fmaf(r9, r49, r67);
    r79 = r79 * r67;
    r74 = fmaf(r36, r79, r74);
    r49 = r22 * r28;
    r49 = r49 * r28;
    r49 = r49 * r62;
    r74 = fmaf(r27, r49, r74);
    r49 = r1 * r74;
    r49 = r49 * r53;
    r49 = fmaf(r47, r49, r42 * r3);
    r42 = r62 * r47;
    r79 = r6 * r35;
    r79 = r79 * r36;
    r49 = fmaf(r79, r42, r49);
    r42 = r0 * r74;
    r50 = r1 * r54;
    r42 = r42 * r53;
    r42 = fmaf(r50, r42, r67 * r3);
    r67 = r0 * r6;
    r67 = r67 * r36;
    r67 = r67 * r54;
    r67 = r67 * r35;
    r42 = fmaf(r62, r67, r42);
    r83 = r2 * r24;
    r80 = r15 * r17;
    r80 = r80 * r56;
    r26 = fmaf(r46, r26, r80);
    r26 = r26 + r73;
    r73 = r2 * r32;
    r87 = r12 * r16;
    r87 = r87 * r46;
    r66 = r66 + r87;
    r72 = r13 * r17;
    r66 = fmaf(r56, r72, r66);
    r66 = r66 + r70;
    r73 = fmaf(r66, r73, r26 * r83);
    r83 = r2 * r20;
    r70 = r14 * r19;
    r70 = r70 * r56;
    r65 = r65 + r70;
    r65 = r65 + r63;
    r65 = fmaf(r18, r69, r65);
    r63 = r12 * r19;
    r72 = r13 * r18;
    r72 = r72 * r56;
    r63 = fmaf(r46, r63, r72);
    r63 = r63 + r59;
    r83 = fmaf(r63, r30, r65 * r83);
    r73 = r73 + r83;
    r59 = r12 * r14;
    r59 = r59 * r22;
    r8 = r8 + r59;
    r8 = fmaf(r37, r8, r11 * r73);
    r73 = r14 * r14;
    r73 = r73 * r6;
    r78 = r78 + r73;
    r78 = r78 + r84;
    r84 = r24 * r75;
    r84 = r84 * r66;
    r31 = r63 * r76;
    r85 = r84 + r31;
    r88 = r20 * r22;
    r88 = fmaf(r63, r33, r26 * r88);
    r89 = r2 * r24;
    r89 = fmaf(r66, r30, r65 * r89);
    r88 = r88 + r89;
    r8 = fmaf(r39, r78, r8);
    r8 = fmaf(r9, r85, r8);
    r8 = fmaf(r10, r88, r8);
    r88 = r2 * r32;
    r88 = fmaf(r26, r30, r65 * r88);
    r85 = r2 * r20;
    r78 = r2 * r24;
    r78 = fmaf(r63, r78, r66 * r85);
    r88 = r88 + r78;
    r85 = r22 * r24;
    r66 = fmaf(r66, r33, r26 * r85);
    r66 = r66 + r83;
    r66 = fmaf(r9, r66, r10 * r88);
    r88 = r13 * r13;
    r73 = r88 + r73;
    r81 = r81 + r73;
    r83 = r29 * r75;
    r83 = r83 * r65;
    r84 = r84 + r83;
    r66 = fmaf(r39, r40, r66);
    r66 = fmaf(r37, r81, r66);
    r66 = fmaf(r11, r84, r66);
    r84 = r66 * r47;
    r84 = fmaf(r79, r84, r8 * r3);
    r81 = r22 * r54;
    r81 = r81 * r54;
    r81 = r81 * r66;
    r40 = r2 * r54;
    r85 = r29 * r22;
    r65 = fmaf(r65, r33, r26 * r85);
    r65 = r65 + r78;
    r44 = fmaf(r39, r44, r11 * r65);
    r86 = r51 + r86;
    r51 = r2 * r20;
    r39 = r2 * r32;
    r39 = fmaf(r63, r39, r26 * r51);
    r39 = r39 + r89;
    r31 = r83 + r31;
    r44 = fmaf(r37, r86, r44);
    r44 = fmaf(r9, r39, r44);
    r44 = fmaf(r10, r31, r44);
    r40 = r40 * r44;
    r40 = fmaf(r36, r40, r27 * r81);
    r81 = r2 * r28;
    r81 = r81 * r8;
    r40 = fmaf(r36, r81, r40);
    r8 = r22 * r28;
    r8 = r8 * r28;
    r8 = r8 * r66;
    r40 = fmaf(r27, r8, r40);
    r8 = r1 * r40;
    r8 = r8 * r53;
    r84 = fmaf(r47, r8, r84);
    r8 = r0 * r40;
    r8 = r8 * r53;
    r8 = fmaf(r66, r67, r50 * r8);
    r8 = fmaf(r44, r3, r8);
    WriteIdx4<1024, float, float, float4>(out_sensor_from_rig_jac,
                                          0 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r49, r42, r84, r8);
    r44 = r27 * r47;
    r81 = r50 * r44;
    r31 = r2 * r81;
    r39 = r29 * r75;
    r57 = r80 + r57;
    r57 = r57 + r71;
    r57 = fmaf(r46, r25, r57);
    r39 = r39 * r57;
    r75 = r24 * r75;
    r72 = r60 + r72;
    r72 = r72 + r58;
    r72 = fmaf(r16, r69, r72);
    r75 = r75 * r72;
    r69 = r39 + r75;
    r58 = r2 * r32;
    r60 = r12 * r17;
    r60 = fmaf(r46, r60, r70);
    r60 = r60 + r64;
    r58 = fmaf(r60, r30, r57 * r58);
    r64 = r2 * r24;
    r70 = r14 * r18;
    r70 = fmaf(r56, r70, r87);
    r70 = r70 + r68;
    r68 = r2 * r20;
    r68 = fmaf(r72, r68, r70 * r64);
    r58 = r58 + r68;
    r58 = fmaf(r10, r58, r11 * r69);
    r59 = r41 + r59;
    r41 = r22 * r24;
    r41 = fmaf(r72, r33, r60 * r41);
    r69 = r2 * r20;
    r69 = fmaf(r70, r30, r57 * r69);
    r41 = r41 + r69;
    r58 = fmaf(r38, r59, r58);
    r58 = fmaf(r37, r52, r58);
    r58 = fmaf(r9, r41, r58);
    r41 = r58 * r47;
    r52 = r22 * r54;
    r52 = r52 * r54;
    r52 = r52 * r58;
    r59 = r22 * r28;
    r59 = r59 * r28;
    r59 = r59 * r58;
    r59 = fmaf(r27, r59, r27 * r52);
    r52 = r2 * r54;
    r76 = r70 * r76;
    r39 = r39 + r76;
    r64 = r2 * r20;
    r87 = r2 * r32;
    r87 = fmaf(r70, r87, r60 * r64);
    r64 = r2 * r24;
    r30 = fmaf(r72, r30, r57 * r64);
    r87 = r87 + r30;
    r87 = fmaf(r9, r87, r10 * r39);
    r39 = r29 * r22;
    r57 = fmaf(r57, r33, r60 * r39);
    r57 = r57 + r68;
    r61 = r43 + r61;
    r55 = r82 + r55;
    r55 = r55 + r73;
    r87 = fmaf(r11, r57, r87);
    r87 = fmaf(r38, r61, r87);
    r87 = fmaf(r37, r55, r87);
    r52 = r52 * r87;
    r59 = fmaf(r36, r52, r59);
    r55 = r2 * r28;
    r61 = r20 * r22;
    r33 = fmaf(r70, r33, r60 * r61);
    r33 = r33 + r30;
    r76 = r75 + r76;
    r76 = fmaf(r9, r76, r10 * r33);
    r77 = r88 + r77;
    r77 = r77 + r7;
    r7 = r2 * r24;
    r88 = r2 * r32;
    r88 = fmaf(r72, r88, r60 * r7);
    r88 = r88 + r69;
    r76 = fmaf(r37, r45, r76);
    r76 = fmaf(r38, r77, r76);
    r76 = fmaf(r11, r88, r76);
    r55 = r55 * r76;
    r59 = fmaf(r36, r55, r59);
    r55 = r1 * r59;
    r55 = r55 * r53;
    r55 = fmaf(r47, r55, r79 * r41);
    r55 = fmaf(r76, r3, r55);
    r87 = fmaf(r58, r67, r87 * r3);
    r76 = r0 * r59;
    r76 = r76 * r53;
    r87 = fmaf(r50, r76, r87);
    r76 = r2 * r44;
    r41 = r1 * r28;
    r76 = fmaf(r41, r76, r3);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r55, r87, r76, r31);
    r52 = r0 * r2;
    r52 = r52 * r54;
    r52 = r52 * r27;
    r52 = fmaf(r50, r52, r3);
    r3 = r22 * r28;
    r3 = r3 * r28;
    r88 = r22 * r54;
    r88 = r88 * r54;
    r88 = fmaf(r27, r88, r27 * r3);
    r3 = r1 * r88;
    r3 = r3 * r53;
    r79 = fmaf(r47, r79, r47 * r3);
    r3 = r0 * r88;
    r3 = r3 * r53;
    r3 = fmaf(r50, r3, r67);
    WriteIdx4<1024, float, float, float4>(out_sensor_from_rig_jac,
                                          8 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r31, r52, r79, r3);
    r31 = r6 * r5;
    r67 = r6 * r4;
    r67 = fmaf(r49, r67, r42 * r31);
    r31 = r6 * r4;
    r27 = r6 * r5;
    r27 = fmaf(r8, r27, r84 * r31);
    r31 = r6 * r5;
    r11 = r6 * r4;
    r11 = fmaf(r55, r11, r87 * r31);
    r31 = r6 * r4;
    r77 = r22 * r5;
    r77 = fmaf(r81, r77, r76 * r31);
    WriteSum4<float, float>((float *)inout_shared, r67, r27, r11, r77);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r77 = r6 * r4;
    r11 = r6 * r5;
    r11 = fmaf(r3, r11, r79 * r77);
    r77 = r6 * r5;
    r27 = r22 * r4;
    r27 = fmaf(r81, r27, r52 * r77);
    WriteSum2<float, float>((float *)inout_shared, r27, r11);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r11 = fmaf(r49, r49, r42 * r42);
    r27 = fmaf(r84, r84, r8 * r8);
    r77 = fmaf(r87, r87, r55 * r55);
    r67 = 4.00000000000000000e+00;
    r34 = r34 * r34;
    r34 = 1.0 / r34;
    r34 = r67 * r34;
    r67 = r0 * r54;
    r34 = r34 * r47;
    r34 = r34 * r50;
    r34 = r34 * r41;
    r34 = r34 * r67;
    r41 = fmaf(r76, r76, r34);
    WriteSum4<float, float>((float *)inout_shared, r11, r27, r77, r41);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r34 = fmaf(r52, r52, r34);
    r41 = fmaf(r79, r79, r3 * r3);
    WriteSum2<float, float>((float *)inout_shared, r34, r41);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r41 = fmaf(r42, r8, r49 * r84);
    r34 = fmaf(r49, r55, r42 * r87);
    r77 = r2 * r42;
    r77 = fmaf(r81, r77, r49 * r76);
    r27 = r2 * r49;
    r27 = fmaf(r81, r27, r42 * r52);
    WriteSum4<float, float>((float *)inout_shared, r41, r34, r77, r27);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r27 = fmaf(r42, r3, r49 * r79);
    r77 = fmaf(r8, r87, r84 * r55);
    r34 = r2 * r8;
    r34 = fmaf(r81, r34, r84 * r76);
    r41 = r2 * r84;
    r41 = fmaf(r81, r41, r8 * r52);
    WriteSum4<float, float>((float *)inout_shared, r27, r77, r34, r41);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r41 = fmaf(r8, r3, r84 * r79);
    r34 = fmaf(r55, r79, r87 * r3);
    r77 = r2 * r87;
    r77 = fmaf(r81, r77, r55 * r76);
    r27 = r2 * r55;
    r27 = fmaf(r81, r27, r87 * r52);
    WriteSum4<float, float>((float *)inout_shared, r41, r77, r27, r34);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r34 = r2 * r52;
    r27 = r2 * r76;
    r27 = fmaf(r81, r27, r81 * r34);
    r34 = r2 * r3;
    r34 = fmaf(r81, r34, r76 * r79);
    r77 = r2 * r79;
    r77 = fmaf(r81, r77, r52 * r3);
    WriteSum3<float, float>((float *)inout_shared, r27, r34, r77);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r77 = r28 * r48;
    r34 = r54 * r48;
    r27 = r21 * r53;
    r27 = r27 * r47;
    r81 = r0 * r54;
    r81 = r81 * r21;
    r81 = r81 * r53;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 0 * out_calib_jac_num_alloc, global_thread_idx, r77, r34,
        r27, r81);
    r41 = r6 * r4;
    r11 = r6 * r5;
    r50 = r6 * r28;
    r50 = r50 * r4;
    r31 = r6 * r54;
    r31 = r31 * r5;
    r31 = fmaf(r48, r31, r48 * r50);
    r50 = r6 * r21;
    r50 = r50 * r4;
    r50 = r50 * r53;
    r48 = r0 * r6;
    r48 = r48 * r54;
    r48 = r48 * r21;
    r48 = r48 * r5;
    r48 = fmaf(r53, r48, r47 * r50);
    WriteSum4<float, float>((float *)inout_shared, r31, r48, r41, r11);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r11 = r28 * r28;
    r11 = r11 * r35;
    r11 = r11 * r35;
    r41 = r54 * r54;
    r41 = r41 * r35;
    r41 = r41 * r35;
    r41 = fmaf(r36, r41, r36 * r11);
    r11 = r0 * r36;
    r48 = r21 * r21;
    r11 = r11 * r48;
    r48 = r54 * r11;
    r31 = r28 * r47;
    r31 = fmaf(r11, r31, r67 * r48);
    WriteSum4<float, float>((float *)inout_shared, r41, r31, r23, r23);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r23 = r28 * r21;
    r23 = r23 * r35;
    r23 = r23 * r36;
    r31 = r0 * r54;
    r31 = r31 * r54;
    r31 = r31 * r21;
    r31 = r31 * r35;
    r31 = fmaf(r36, r31, r47 * r23);
    WriteSum4<float, float>((float *)inout_shared, r31, r77, r34, r27);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r27 = 0.00000000000000000e+00;
    WriteSum2<float, float>((float *)inout_shared, r81, r27);
  };
  FlushSumShared<2, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialRigFixedPoseFixedPointResJacFirst(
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
  SimpleRadialRigFixedPoseFixedPointResJacFirstKernel<<<n_blocks, 1024>>>(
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