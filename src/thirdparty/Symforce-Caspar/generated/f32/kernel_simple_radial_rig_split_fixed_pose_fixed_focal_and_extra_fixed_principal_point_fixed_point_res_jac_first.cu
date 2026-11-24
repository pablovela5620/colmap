#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirstKernel(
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
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(principal_point,
                                         0 * principal_point_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r2 = fmaf(r2, r4, r0);
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         0 * focal_and_extra_num_alloc,
                                         global_thread_idx, r0, r5);
  };
  LoadShared<3, float, float>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r6, r7,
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
    r20 = fmaf(r4, r21, r20);
    r20 = fmaf(r14, r19, r20);
    r21 = r20 * r20;
    r22 = -2.00000000000000000e+00;
    r21 = r21 * r22;
    r23 = 1.00000000000000000e+00;
    r24 = r12 * r18;
    r24 = fmaf(r4, r24, r15 * r17);
    r25 = r13 * r19;
    r26 = r14 * r16;
    r24 = r24 + r25;
    r24 = r24 + r26;
    r27 = r24 * r24;
    r27 = fmaf(r22, r27, r23);
    r28 = r21 + r27;
    r28 = fmaf(r9, r28, r6);
    r6 = 2.00000000000000000e+00;
    r29 = fmaf(r12, r19, r15 * r16);
    r30 = r14 * r17;
    r29 = fmaf(r4, r30, r29);
    r29 = fmaf(r13, r18, r29);
    r30 = r6 * r29;
    r31 = r24 * r30;
    r32 = fmaf(r13, r17, r12 * r16);
    r32 = fmaf(r14, r18, r32);
    r32 = fmaf(r4, r32, r15 * r19);
    r33 = r22 * r32;
    r34 = fmaf(r20, r33, r31);
    r35 = r6 * r24;
    r36 = r20 * r30;
    r35 = fmaf(r32, r35, r36);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r37, r38, r39);
    r40 = r12 * r14;
    r40 = r40 * r6;
    r41 = r13 * r15;
    r41 = r41 * r6;
    r42 = r40 + r41;
    r43 = r14 * r15;
    r43 = r43 * r22;
    r44 = r12 * r13;
    r44 = r44 * r6;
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
    r50 = r50 * r6;
    r51 = r12 * r15;
    r51 = r51 * r6;
    r52 = r50 + r51;
    r53 = r6 * r20;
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
    r54 = r6 * r20;
    r54 = fmaf(r32, r54, r31);
    r54 = fmaf(r9, r54, r7);
    r7 = r14 * r15;
    r7 = r7 * r6;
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
    r21 = fmaf(r5, r21, r23);
    r23 = 1.0 / r27;
    r35 = r21 * r23;
    r2 = fmaf(r47, r35, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r0 * r23;
    r1 = r1 * r21;
    r3 = fmaf(r54, r1, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r35 = fmaf(r3, r3, r2 * r2);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r35 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r35 = r4 * r2;
    r53 = r6 * r24;
    r48 = r13 * r18;
    r55 = 5.00000000000000000e-01;
    r31 = -5.00000000000000000e-01;
    r46 = r12 * r31;
    r56 = r19 * r46;
    r48 = fmaf(r55, r48, r56);
    r57 = r15 * r16;
    r58 = r14 * r17;
    r58 = r58 * r31;
    r57 = fmaf(r31, r57, r58);
    r48 = r48 + r57;
    r59 = r6 * r32;
    r60 = r14 * r19;
    r61 = r17 * r46;
    r60 = fmaf(r55, r60, r61);
    r62 = r15 * r18;
    r63 = r13 * r16;
    r63 = r63 * r31;
    r62 = fmaf(r31, r62, r63);
    r60 = r60 + r62;
    r59 = fmaf(r60, r59, r48 * r53);
    r53 = r6 * r20;
    r64 = r14 * r18;
    r64 = r64 * r55;
    r65 = fmaf(r16, r46, r64);
    r66 = r13 * r17;
    r67 = r15 * r55;
    r68 = r19 * r67;
    r66 = fmaf(r55, r66, r68);
    r65 = r65 + r66;
    r69 = r31 * r26;
    r70 = fmaf(r17, r67, r69);
    r46 = r18 * r46;
    r71 = fmaf(r31, r25, r46);
    r70 = r70 + r71;
    r53 = fmaf(r70, r30, r65 * r53);
    r59 = r59 + r53;
    r42 = fmaf(r38, r42, r11 * r59);
    r59 = r12 * r13;
    r59 = r59 * r22;
    r7 = r7 + r59;
    r72 = r24 * r60;
    r73 = -4.00000000000000000e+00;
    r72 = r72 * r73;
    r74 = r20 * r73;
    r75 = r70 * r74;
    r76 = r72 + r75;
    r77 = r20 * r22;
    r77 = fmaf(r70, r33, r48 * r77);
    r78 = r6 * r24;
    r78 = fmaf(r60, r30, r65 * r78);
    r77 = r77 + r78;
    r42 = fmaf(r39, r7, r42);
    r42 = fmaf(r9, r76, r42);
    r42 = fmaf(r10, r77, r42);
    r77 = r6 * r32;
    r77 = fmaf(r48, r30, r65 * r77);
    r76 = r6 * r24;
    r7 = r6 * r20;
    r7 = fmaf(r60, r7, r70 * r76);
    r77 = r77 + r7;
    r76 = r22 * r24;
    r60 = fmaf(r60, r33, r48 * r76);
    r60 = r60 + r53;
    r60 = fmaf(r9, r60, r10 * r77);
    r77 = r14 * r14;
    r53 = r12 * r12;
    r53 = r53 * r4;
    r76 = r77 + r53;
    r79 = r15 * r15;
    r80 = r13 * r13;
    r80 = r80 * r4;
    r81 = r79 + r80;
    r82 = r76 + r81;
    r83 = r13 * r14;
    r83 = r83 * r22;
    r49 = r49 + r83;
    r84 = r29 * r65;
    r84 = r84 * r73;
    r72 = r72 + r84;
    r60 = fmaf(r38, r82, r60);
    r60 = fmaf(r39, r49, r60);
    r60 = fmaf(r11, r72, r60);
    r72 = r60 * r47;
    r49 = r4 * r21;
    r49 = r49 * r36;
    r72 = fmaf(r49, r72, r42 * r1);
    r82 = r22 * r54;
    r34 = r27 * r34;
    r27 = 1.0 / r34;
    r82 = r82 * r54;
    r82 = r82 * r60;
    r85 = r6 * r28;
    r85 = r85 * r42;
    r85 = fmaf(r36, r85, r27 * r82);
    r82 = r6 * r54;
    r75 = r84 + r75;
    r84 = r29 * r22;
    r65 = fmaf(r65, r33, r48 * r84);
    r65 = r65 + r7;
    r65 = fmaf(r11, r65, r10 * r75);
    r80 = r77 + r80;
    r77 = r12 * r12;
    r75 = r15 * r15;
    r75 = r75 * r4;
    r7 = r77 + r75;
    r80 = r80 + r7;
    r84 = r6 * r20;
    r42 = r6 * r32;
    r42 = fmaf(r70, r42, r48 * r84);
    r42 = r42 + r78;
    r65 = fmaf(r39, r80, r65);
    r65 = fmaf(r38, r50, r65);
    r65 = fmaf(r9, r42, r65);
    r82 = r82 * r65;
    r85 = fmaf(r36, r82, r85);
    r42 = r22 * r28;
    r42 = r42 * r28;
    r42 = r42 * r60;
    r85 = fmaf(r27, r42, r85);
    r42 = r5 * r85;
    r42 = r42 * r23;
    r72 = fmaf(r47, r42, r72);
    r42 = r4 * r3;
    r82 = r0 * r4;
    r82 = r82 * r36;
    r82 = r82 * r54;
    r82 = r82 * r21;
    r21 = r0 * r85;
    r50 = r5 * r54;
    r21 = r21 * r23;
    r21 = fmaf(r50, r21, r60 * r82);
    r21 = fmaf(r65, r1, r21);
    r42 = fmaf(r21, r42, r72 * r35);
    r35 = r4 * r2;
    r65 = r6 * r32;
    r80 = r14 * r19;
    r80 = r80 * r31;
    r63 = r63 + r80;
    r63 = r63 + r61;
    r63 = fmaf(r18, r67, r63);
    r61 = r15 * r17;
    r61 = r61 * r31;
    r26 = fmaf(r55, r26, r61);
    r26 = r26 + r71;
    r65 = fmaf(r26, r30, r63 * r65);
    r71 = r6 * r20;
    r78 = r12 * r16;
    r78 = r78 * r55;
    r64 = r64 + r78;
    r84 = r13 * r17;
    r64 = fmaf(r31, r84, r64);
    r64 = r64 + r68;
    r68 = r6 * r24;
    r84 = r12 * r19;
    r70 = r13 * r18;
    r70 = r70 * r31;
    r84 = fmaf(r55, r84, r70);
    r84 = r84 + r57;
    r68 = fmaf(r84, r68, r64 * r71);
    r65 = r65 + r68;
    r71 = r22 * r24;
    r71 = fmaf(r64, r33, r26 * r71);
    r57 = r6 * r20;
    r57 = fmaf(r84, r30, r63 * r57);
    r71 = r71 + r57;
    r71 = fmaf(r9, r71, r10 * r65);
    r65 = r13 * r13;
    r48 = r14 * r14;
    r48 = r48 * r4;
    r86 = r65 + r48;
    r7 = r7 + r86;
    r87 = r24 * r73;
    r87 = r87 * r64;
    r88 = r29 * r73;
    r88 = r88 * r63;
    r89 = r87 + r88;
    r71 = fmaf(r39, r40, r71);
    r71 = fmaf(r37, r7, r71);
    r71 = fmaf(r11, r89, r71);
    r89 = r71 * r47;
    r7 = r6 * r24;
    r40 = r6 * r32;
    r40 = fmaf(r64, r40, r26 * r7);
    r40 = r40 + r57;
    r57 = r12 * r14;
    r57 = r57 * r22;
    r8 = r8 + r57;
    r8 = fmaf(r37, r8, r11 * r40);
    r48 = r77 + r48;
    r48 = r48 + r81;
    r81 = r84 * r74;
    r87 = r87 + r81;
    r77 = r20 * r22;
    r77 = fmaf(r84, r33, r26 * r77);
    r40 = r6 * r24;
    r64 = fmaf(r64, r30, r63 * r40);
    r77 = r77 + r64;
    r8 = fmaf(r39, r48, r8);
    r8 = fmaf(r9, r87, r8);
    r8 = fmaf(r10, r77, r8);
    r89 = fmaf(r8, r1, r49 * r89);
    r77 = r22 * r54;
    r77 = r77 * r54;
    r77 = r77 * r71;
    r87 = r6 * r54;
    r48 = r29 * r22;
    r63 = fmaf(r63, r33, r26 * r48);
    r63 = r63 + r68;
    r44 = fmaf(r39, r44, r11 * r63);
    r83 = r51 + r83;
    r51 = r6 * r20;
    r39 = r6 * r32;
    r39 = fmaf(r84, r39, r26 * r51);
    r39 = r39 + r64;
    r81 = r88 + r81;
    r44 = fmaf(r37, r83, r44);
    r44 = fmaf(r9, r39, r44);
    r44 = fmaf(r10, r81, r44);
    r87 = r87 * r44;
    r87 = fmaf(r36, r87, r27 * r77);
    r77 = r6 * r28;
    r77 = r77 * r8;
    r87 = fmaf(r36, r77, r87);
    r8 = r22 * r28;
    r8 = r8 * r28;
    r8 = r8 * r71;
    r87 = fmaf(r27, r8, r87);
    r8 = r5 * r87;
    r8 = r8 * r23;
    r89 = fmaf(r47, r8, r89);
    r8 = r4 * r3;
    r77 = r0 * r87;
    r77 = r77 * r23;
    r44 = fmaf(r44, r1, r50 * r77);
    r44 = fmaf(r71, r82, r44);
    r8 = fmaf(r44, r8, r89 * r35);
    r35 = r4 * r3;
    r77 = r22 * r54;
    r81 = r29 * r73;
    r46 = r61 + r46;
    r46 = r46 + r69;
    r46 = fmaf(r55, r25, r46);
    r81 = r81 * r46;
    r73 = r24 * r73;
    r70 = r58 + r70;
    r70 = r70 + r56;
    r70 = fmaf(r16, r67, r70);
    r73 = r73 * r70;
    r67 = r81 + r73;
    r56 = r6 * r32;
    r58 = r12 * r17;
    r58 = fmaf(r55, r58, r80);
    r58 = r58 + r62;
    r56 = fmaf(r58, r30, r46 * r56);
    r62 = r6 * r24;
    r80 = r14 * r18;
    r80 = fmaf(r31, r80, r78);
    r80 = r80 + r66;
    r66 = r6 * r20;
    r66 = fmaf(r70, r66, r80 * r62);
    r56 = r56 + r66;
    r56 = fmaf(r10, r56, r11 * r67);
    r57 = r41 + r57;
    r41 = r22 * r24;
    r41 = fmaf(r70, r33, r58 * r41);
    r67 = r6 * r20;
    r67 = fmaf(r80, r30, r46 * r67);
    r41 = r41 + r67;
    r56 = fmaf(r38, r57, r56);
    r56 = fmaf(r37, r52, r56);
    r56 = fmaf(r9, r41, r56);
    r77 = r77 * r54;
    r77 = r77 * r56;
    r41 = r22 * r28;
    r41 = r41 * r28;
    r41 = r41 * r56;
    r41 = fmaf(r27, r41, r27 * r77);
    r77 = r6 * r54;
    r74 = r80 * r74;
    r81 = r81 + r74;
    r52 = r6 * r20;
    r57 = r6 * r32;
    r57 = fmaf(r80, r57, r58 * r52);
    r52 = r6 * r24;
    r30 = fmaf(r70, r30, r46 * r52);
    r57 = r57 + r30;
    r57 = fmaf(r9, r57, r10 * r81);
    r81 = r29 * r22;
    r46 = fmaf(r46, r33, r58 * r81);
    r46 = r46 + r66;
    r59 = r43 + r59;
    r53 = r79 + r53;
    r53 = r53 + r86;
    r57 = fmaf(r11, r46, r57);
    r57 = fmaf(r38, r59, r57);
    r57 = fmaf(r37, r53, r57);
    r77 = r77 * r57;
    r41 = fmaf(r36, r77, r41);
    r53 = r6 * r28;
    r59 = r20 * r22;
    r33 = fmaf(r80, r33, r58 * r59);
    r33 = r33 + r30;
    r74 = r73 + r74;
    r74 = fmaf(r9, r74, r10 * r33);
    r75 = r65 + r75;
    r75 = r75 + r76;
    r76 = r6 * r24;
    r65 = r6 * r32;
    r65 = fmaf(r70, r65, r58 * r76);
    r65 = r65 + r67;
    r74 = fmaf(r37, r45, r74);
    r74 = fmaf(r38, r75, r74);
    r74 = fmaf(r11, r65, r74);
    r53 = r53 * r74;
    r41 = fmaf(r36, r53, r41);
    r53 = r0 * r41;
    r53 = r53 * r23;
    r53 = fmaf(r56, r82, r50 * r53);
    r53 = fmaf(r57, r1, r53);
    r57 = r4 * r2;
    r77 = r56 * r47;
    r77 = fmaf(r49, r77, r74 * r1);
    r74 = r5 * r41;
    r74 = r74 * r23;
    r77 = fmaf(r47, r74, r77);
    r57 = fmaf(r77, r57, r53 * r35);
    r35 = r4 * r2;
    r74 = r27 * r47;
    r36 = r6 * r74;
    r65 = r5 * r28;
    r36 = fmaf(r65, r36, r1);
    r11 = r22 * r3;
    r75 = r50 * r74;
    r11 = fmaf(r75, r11, r36 * r35);
    WriteSum4<float, float>((float *)inout_shared, r42, r8, r57, r11);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r11 = r4 * r2;
    r57 = r22 * r28;
    r57 = r57 * r28;
    r8 = r22 * r54;
    r8 = r8 * r54;
    r8 = fmaf(r27, r8, r27 * r57);
    r57 = r5 * r8;
    r57 = r57 * r23;
    r57 = fmaf(r47, r57, r47 * r49);
    r49 = r4 * r3;
    r42 = r0 * r8;
    r42 = r42 * r23;
    r42 = fmaf(r50, r42, r82);
    r49 = fmaf(r42, r49, r57 * r11);
    r11 = r4 * r3;
    r82 = r0 * r6;
    r82 = r82 * r54;
    r82 = r82 * r27;
    r82 = fmaf(r50, r82, r1);
    r1 = r22 * r2;
    r1 = fmaf(r75, r1, r82 * r11);
    WriteSum2<float, float>((float *)inout_shared, r1, r49);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r49 = fmaf(r21, r21, r72 * r72);
    r1 = fmaf(r89, r89, r44 * r44);
    r11 = fmaf(r77, r77, r53 * r53);
    r27 = r0 * r54;
    r23 = 4.00000000000000000e+00;
    r34 = r34 * r34;
    r34 = 1.0 / r34;
    r27 = r27 * r23;
    r27 = r27 * r34;
    r27 = r27 * r47;
    r27 = r27 * r50;
    r27 = r27 * r65;
    r65 = fmaf(r36, r36, r27);
    WriteSum4<float, float>((float *)inout_shared, r49, r1, r11, r65);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r27 = fmaf(r82, r82, r27);
    r65 = fmaf(r57, r57, r42 * r42);
    WriteSum2<float, float>((float *)inout_shared, r27, r65);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r65 = fmaf(r72, r89, r21 * r44);
    r27 = fmaf(r21, r53, r72 * r77);
    r75 = r6 * r75;
    r11 = fmaf(r21, r75, r72 * r36);
    r1 = fmaf(r72, r75, r21 * r82);
    WriteSum4<float, float>((float *)inout_shared, r65, r27, r11, r1);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r72 = fmaf(r72, r57, r21 * r42);
    r21 = fmaf(r89, r77, r44 * r53);
    r1 = fmaf(r44, r75, r89 * r36);
    r11 = fmaf(r89, r75, r44 * r82);
    WriteSum4<float, float>((float *)inout_shared, r72, r21, r1, r11);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r44 = fmaf(r44, r42, r89 * r57);
    r89 = fmaf(r77, r57, r53 * r42);
    r11 = fmaf(r53, r75, r77 * r36);
    r77 = fmaf(r77, r75, r53 * r82);
    WriteSum4<float, float>((float *)inout_shared, r44, r11, r77, r89);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r89 = fmaf(r36, r75, r82 * r75);
    r36 = fmaf(r42, r75, r36 * r57);
    r75 = fmaf(r57, r75, r82 * r42);
    WriteSum3<float, float>((float *)inout_shared, r89, r36, r75);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirst(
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
  SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirstKernel<<<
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