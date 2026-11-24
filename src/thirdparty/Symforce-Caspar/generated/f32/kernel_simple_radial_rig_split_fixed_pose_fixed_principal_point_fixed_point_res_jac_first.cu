#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_rig_split_fixed_pose_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc,
        SharedIndex *focal_and_extra_indices, float *pixel,
        unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
        float *principal_point, unsigned int principal_point_num_alloc,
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
        float *out_focal_and_extra_jac,
        unsigned int out_focal_and_extra_jac_num_alloc,
        float *const out_focal_and_extra_njtr,
        unsigned int out_focal_and_extra_njtr_num_alloc,
        float *const out_focal_and_extra_precond_diag,
        unsigned int out_focal_and_extra_precond_diag_num_alloc,
        float *const out_focal_and_extra_precond_tril,
        unsigned int out_focal_and_extra_precond_tril_num_alloc,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

  __shared__ SharedIndex sensor_from_rig_indices_loc[1024];
  sensor_from_rig_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? sensor_from_rig_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});
  __shared__ SharedIndex focal_and_extra_indices_loc[1024];
  focal_and_extra_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? focal_and_extra_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ float out_rTr_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75,
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(principal_point,
                                         0 * principal_point_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r2 = fmaf(r2, r4, r0);
  };
  LoadShared<2, float, float>(focal_and_extra, 0 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r0, r5);
  };
  __syncthreads();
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
    r23 = fmaf(r5, r21, r23);
    r35 = 1.0 / r27;
    r53 = r23 * r35;
    r2 = fmaf(r47, r53, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r0 * r35;
    r1 = r1 * r23;
    r3 = fmaf(r54, r1, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r48 = fmaf(r3, r3, r2 * r2);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r48 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r48 = r6 * r24;
    r55 = r13 * r18;
    r31 = 5.00000000000000000e-01;
    r46 = -5.00000000000000000e-01;
    r56 = r12 * r46;
    r57 = r19 * r56;
    r55 = fmaf(r31, r55, r57);
    r58 = r15 * r16;
    r59 = r14 * r17;
    r59 = r59 * r46;
    r58 = fmaf(r46, r58, r59);
    r55 = r55 + r58;
    r60 = r6 * r32;
    r61 = r14 * r19;
    r62 = r17 * r56;
    r61 = fmaf(r31, r61, r62);
    r63 = r15 * r18;
    r64 = r13 * r16;
    r64 = r64 * r46;
    r63 = fmaf(r46, r63, r64);
    r61 = r61 + r63;
    r60 = fmaf(r61, r60, r55 * r48);
    r48 = r6 * r20;
    r65 = r14 * r18;
    r65 = r65 * r31;
    r66 = fmaf(r16, r56, r65);
    r67 = r13 * r17;
    r68 = r15 * r31;
    r69 = r19 * r68;
    r67 = fmaf(r31, r67, r69);
    r66 = r66 + r67;
    r70 = r46 * r26;
    r71 = fmaf(r17, r68, r70);
    r56 = r18 * r56;
    r72 = fmaf(r46, r25, r56);
    r71 = r71 + r72;
    r48 = fmaf(r71, r30, r66 * r48);
    r60 = r60 + r48;
    r42 = fmaf(r38, r42, r11 * r60);
    r60 = r12 * r13;
    r60 = r60 * r22;
    r7 = r7 + r60;
    r73 = r24 * r61;
    r74 = -4.00000000000000000e+00;
    r73 = r73 * r74;
    r75 = r20 * r74;
    r76 = r71 * r75;
    r77 = r73 + r76;
    r78 = r20 * r22;
    r78 = fmaf(r71, r33, r55 * r78);
    r79 = r6 * r24;
    r79 = fmaf(r61, r30, r66 * r79);
    r78 = r78 + r79;
    r42 = fmaf(r39, r7, r42);
    r42 = fmaf(r9, r77, r42);
    r42 = fmaf(r10, r78, r42);
    r78 = r6 * r32;
    r78 = fmaf(r55, r30, r66 * r78);
    r77 = r6 * r24;
    r7 = r6 * r20;
    r7 = fmaf(r61, r7, r71 * r77);
    r78 = r78 + r7;
    r77 = r22 * r24;
    r61 = fmaf(r61, r33, r55 * r77);
    r61 = r61 + r48;
    r61 = fmaf(r9, r61, r10 * r78);
    r78 = r14 * r14;
    r48 = r12 * r12;
    r48 = r48 * r4;
    r77 = r78 + r48;
    r80 = r15 * r15;
    r81 = r13 * r13;
    r81 = r81 * r4;
    r82 = r80 + r81;
    r83 = r77 + r82;
    r84 = r13 * r14;
    r84 = r84 * r22;
    r49 = r49 + r84;
    r85 = r29 * r66;
    r85 = r85 * r74;
    r73 = r73 + r85;
    r61 = fmaf(r38, r83, r61);
    r61 = fmaf(r39, r49, r61);
    r61 = fmaf(r11, r73, r61);
    r73 = r61 * r47;
    r49 = r4 * r23;
    r49 = r49 * r36;
    r73 = fmaf(r49, r73, r42 * r1);
    r83 = r22 * r54;
    r34 = r27 * r34;
    r27 = 1.0 / r34;
    r83 = r83 * r54;
    r83 = r83 * r61;
    r86 = r6 * r28;
    r86 = r86 * r42;
    r86 = fmaf(r36, r86, r27 * r83);
    r83 = r6 * r54;
    r76 = r85 + r76;
    r85 = r29 * r22;
    r66 = fmaf(r66, r33, r55 * r85);
    r66 = r66 + r7;
    r66 = fmaf(r11, r66, r10 * r76);
    r81 = r78 + r81;
    r78 = r12 * r12;
    r76 = r15 * r15;
    r76 = r76 * r4;
    r7 = r78 + r76;
    r81 = r81 + r7;
    r85 = r6 * r20;
    r42 = r6 * r32;
    r42 = fmaf(r71, r42, r55 * r85);
    r42 = r42 + r79;
    r66 = fmaf(r39, r81, r66);
    r66 = fmaf(r38, r50, r66);
    r66 = fmaf(r9, r42, r66);
    r83 = r83 * r66;
    r86 = fmaf(r36, r83, r86);
    r42 = r22 * r28;
    r42 = r42 * r28;
    r42 = r42 * r61;
    r86 = fmaf(r27, r42, r86);
    r42 = r5 * r86;
    r42 = r42 * r35;
    r73 = fmaf(r47, r42, r73);
    r42 = r0 * r4;
    r42 = r42 * r36;
    r42 = r42 * r54;
    r42 = r42 * r23;
    r83 = r0 * r86;
    r50 = r5 * r54;
    r83 = r83 * r35;
    r83 = fmaf(r50, r83, r61 * r42);
    r83 = fmaf(r66, r1, r83);
    r66 = r6 * r32;
    r81 = r14 * r19;
    r81 = r81 * r46;
    r64 = r64 + r81;
    r64 = r64 + r62;
    r64 = fmaf(r18, r68, r64);
    r62 = r15 * r17;
    r62 = r62 * r46;
    r26 = fmaf(r31, r26, r62);
    r26 = r26 + r72;
    r66 = fmaf(r26, r30, r64 * r66);
    r72 = r6 * r20;
    r79 = r12 * r16;
    r79 = r79 * r31;
    r65 = r65 + r79;
    r85 = r13 * r17;
    r65 = fmaf(r46, r85, r65);
    r65 = r65 + r69;
    r69 = r6 * r24;
    r85 = r12 * r19;
    r71 = r13 * r18;
    r71 = r71 * r46;
    r85 = fmaf(r31, r85, r71);
    r85 = r85 + r58;
    r69 = fmaf(r85, r69, r65 * r72);
    r66 = r66 + r69;
    r72 = r22 * r24;
    r72 = fmaf(r65, r33, r26 * r72);
    r58 = r6 * r20;
    r58 = fmaf(r85, r30, r64 * r58);
    r72 = r72 + r58;
    r72 = fmaf(r9, r72, r10 * r66);
    r66 = r13 * r13;
    r55 = r14 * r14;
    r55 = r55 * r4;
    r87 = r66 + r55;
    r7 = r7 + r87;
    r88 = r24 * r74;
    r88 = r88 * r65;
    r89 = r29 * r74;
    r89 = r89 * r64;
    r90 = r88 + r89;
    r72 = fmaf(r39, r40, r72);
    r72 = fmaf(r37, r7, r72);
    r72 = fmaf(r11, r90, r72);
    r90 = r72 * r47;
    r7 = r6 * r24;
    r40 = r6 * r32;
    r40 = fmaf(r65, r40, r26 * r7);
    r40 = r40 + r58;
    r58 = r12 * r14;
    r58 = r58 * r22;
    r8 = r8 + r58;
    r8 = fmaf(r37, r8, r11 * r40);
    r55 = r78 + r55;
    r55 = r55 + r82;
    r82 = r85 * r75;
    r88 = r88 + r82;
    r78 = r20 * r22;
    r78 = fmaf(r85, r33, r26 * r78);
    r40 = r6 * r24;
    r65 = fmaf(r65, r30, r64 * r40);
    r78 = r78 + r65;
    r8 = fmaf(r39, r55, r8);
    r8 = fmaf(r9, r88, r8);
    r8 = fmaf(r10, r78, r8);
    r90 = fmaf(r8, r1, r49 * r90);
    r78 = r22 * r54;
    r78 = r78 * r54;
    r78 = r78 * r72;
    r88 = r6 * r54;
    r55 = r29 * r22;
    r64 = fmaf(r64, r33, r26 * r55);
    r64 = r64 + r69;
    r44 = fmaf(r39, r44, r11 * r64);
    r84 = r51 + r84;
    r51 = r6 * r20;
    r39 = r6 * r32;
    r39 = fmaf(r85, r39, r26 * r51);
    r39 = r39 + r65;
    r82 = r89 + r82;
    r44 = fmaf(r37, r84, r44);
    r44 = fmaf(r9, r39, r44);
    r44 = fmaf(r10, r82, r44);
    r88 = r88 * r44;
    r88 = fmaf(r36, r88, r27 * r78);
    r78 = r6 * r28;
    r78 = r78 * r8;
    r88 = fmaf(r36, r78, r88);
    r8 = r22 * r28;
    r8 = r8 * r28;
    r8 = r8 * r72;
    r88 = fmaf(r27, r8, r88);
    r8 = r5 * r88;
    r8 = r8 * r35;
    r90 = fmaf(r47, r8, r90);
    r8 = r0 * r88;
    r8 = r8 * r35;
    r44 = fmaf(r44, r1, r50 * r8);
    r44 = fmaf(r72, r42, r44);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r73, r83, r90, r44);
    r8 = r27 * r47;
    r78 = r50 * r8;
    r82 = r6 * r78;
    r39 = r20 * r22;
    r84 = r12 * r17;
    r84 = fmaf(r31, r84, r81);
    r84 = r84 + r63;
    r63 = r14 * r18;
    r63 = fmaf(r46, r63, r79);
    r63 = r63 + r67;
    r39 = fmaf(r63, r33, r84 * r39);
    r67 = r6 * r24;
    r56 = r62 + r56;
    r56 = r56 + r70;
    r56 = fmaf(r31, r25, r56);
    r71 = r59 + r71;
    r71 = r71 + r57;
    r71 = fmaf(r16, r68, r71);
    r67 = fmaf(r71, r30, r56 * r67);
    r39 = r39 + r67;
    r68 = r24 * r74;
    r68 = r68 * r71;
    r75 = r63 * r75;
    r57 = r68 + r75;
    r57 = fmaf(r9, r57, r10 * r39);
    r76 = r66 + r76;
    r76 = r76 + r77;
    r77 = r6 * r24;
    r66 = r6 * r32;
    r66 = fmaf(r71, r66, r84 * r77);
    r77 = r6 * r20;
    r77 = fmaf(r63, r30, r56 * r77);
    r66 = r66 + r77;
    r57 = fmaf(r37, r45, r57);
    r57 = fmaf(r38, r76, r57);
    r57 = fmaf(r11, r66, r57);
    r74 = r29 * r74;
    r74 = r74 * r56;
    r68 = r68 + r74;
    r66 = r6 * r32;
    r30 = fmaf(r84, r30, r56 * r66);
    r66 = r6 * r24;
    r76 = r6 * r20;
    r76 = fmaf(r71, r76, r63 * r66);
    r30 = r30 + r76;
    r30 = fmaf(r10, r30, r11 * r68);
    r58 = r41 + r58;
    r41 = r22 * r24;
    r71 = fmaf(r71, r33, r84 * r41);
    r71 = r71 + r77;
    r30 = fmaf(r38, r58, r30);
    r30 = fmaf(r37, r52, r30);
    r30 = fmaf(r9, r71, r30);
    r71 = r30 * r47;
    r71 = fmaf(r49, r71, r57 * r1);
    r52 = r22 * r54;
    r52 = r52 * r54;
    r52 = r52 * r30;
    r58 = r22 * r28;
    r58 = r58 * r28;
    r58 = r58 * r30;
    r58 = fmaf(r27, r58, r27 * r52);
    r52 = r6 * r54;
    r75 = r74 + r75;
    r74 = r6 * r20;
    r77 = r6 * r32;
    r77 = fmaf(r63, r77, r84 * r74);
    r77 = r77 + r67;
    r77 = fmaf(r9, r77, r10 * r75);
    r9 = r29 * r22;
    r33 = fmaf(r56, r33, r84 * r9);
    r33 = r33 + r76;
    r60 = r43 + r60;
    r48 = r80 + r48;
    r48 = r48 + r87;
    r77 = fmaf(r11, r33, r77);
    r77 = fmaf(r38, r60, r77);
    r77 = fmaf(r37, r48, r77);
    r52 = r52 * r77;
    r58 = fmaf(r36, r52, r58);
    r48 = r6 * r28;
    r48 = r48 * r57;
    r58 = fmaf(r36, r48, r58);
    r48 = r5 * r58;
    r48 = r48 * r35;
    r71 = fmaf(r47, r48, r71);
    r48 = r0 * r58;
    r48 = r48 * r35;
    r48 = fmaf(r30, r42, r50 * r48);
    r48 = fmaf(r77, r1, r48);
    r77 = r6 * r8;
    r52 = r5 * r28;
    r77 = fmaf(r52, r77, r1);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r71, r48, r77, r82);
    r57 = r0 * r6;
    r57 = r57 * r54;
    r57 = r57 * r27;
    r57 = fmaf(r50, r57, r1);
    r1 = r22 * r28;
    r1 = r1 * r28;
    r37 = r22 * r54;
    r37 = r37 * r54;
    r37 = fmaf(r27, r37, r27 * r1);
    r1 = r5 * r37;
    r1 = r1 * r35;
    r1 = fmaf(r47, r1, r47 * r49);
    r49 = r0 * r37;
    r49 = r49 * r35;
    r49 = fmaf(r50, r49, r42);
    WriteIdx4<1024, float, float, float4>(out_sensor_from_rig_jac,
                                          8 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r82, r57, r1, r49);
    r82 = r4 * r2;
    r42 = r4 * r3;
    r42 = fmaf(r83, r42, r73 * r82);
    r82 = r4 * r2;
    r27 = r4 * r3;
    r27 = fmaf(r44, r27, r90 * r82);
    r82 = r4 * r3;
    r60 = r4 * r2;
    r60 = fmaf(r71, r60, r48 * r82);
    r82 = r4 * r2;
    r38 = r22 * r3;
    r38 = fmaf(r78, r38, r77 * r82);
    WriteSum4<float, float>((float *)inout_shared, r42, r27, r60, r38);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r38 = r4 * r2;
    r60 = r4 * r3;
    r60 = fmaf(r49, r60, r1 * r38);
    r38 = r4 * r3;
    r27 = r22 * r2;
    r27 = fmaf(r78, r27, r57 * r38);
    WriteSum2<float, float>((float *)inout_shared, r27, r60);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r60 = fmaf(r83, r83, r73 * r73);
    r27 = fmaf(r90, r90, r44 * r44);
    r38 = fmaf(r71, r71, r48 * r48);
    r42 = 4.00000000000000000e+00;
    r34 = r34 * r34;
    r34 = 1.0 / r34;
    r34 = r42 * r34;
    r42 = r0 * r54;
    r34 = r34 * r47;
    r34 = r34 * r50;
    r34 = r34 * r52;
    r34 = r34 * r42;
    r52 = fmaf(r77, r77, r34);
    WriteSum4<float, float>((float *)inout_shared, r60, r27, r38, r52);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r34 = fmaf(r57, r57, r34);
    r52 = fmaf(r1, r1, r49 * r49);
    WriteSum2<float, float>((float *)inout_shared, r34, r52);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r52 = fmaf(r73, r90, r83 * r44);
    r34 = fmaf(r83, r48, r73 * r71);
    r38 = r6 * r83;
    r38 = fmaf(r78, r38, r73 * r77);
    r27 = r6 * r73;
    r27 = fmaf(r78, r27, r83 * r57);
    WriteSum4<float, float>((float *)inout_shared, r52, r34, r38, r27);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r27 = fmaf(r73, r1, r83 * r49);
    r38 = fmaf(r90, r71, r44 * r48);
    r34 = r6 * r44;
    r34 = fmaf(r78, r34, r90 * r77);
    r52 = r6 * r90;
    r52 = fmaf(r78, r52, r44 * r57);
    WriteSum4<float, float>((float *)inout_shared, r27, r38, r34, r52);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r52 = fmaf(r44, r49, r90 * r1);
    r34 = fmaf(r71, r1, r48 * r49);
    r38 = r6 * r48;
    r38 = fmaf(r78, r38, r71 * r77);
    r27 = r6 * r71;
    r27 = fmaf(r78, r27, r48 * r57);
    WriteSum4<float, float>((float *)inout_shared, r52, r38, r27, r34);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r34 = r6 * r57;
    r27 = r6 * r77;
    r27 = fmaf(r78, r27, r78 * r34);
    r34 = r6 * r49;
    r34 = fmaf(r78, r34, r77 * r1);
    r38 = r6 * r1;
    r38 = fmaf(r78, r38, r57 * r49);
    WriteSum3<float, float>((float *)inout_shared, r27, r34, r38);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r38 = r28 * r53;
    r34 = r54 * r53;
    r27 = r21 * r35;
    r27 = r27 * r47;
    r78 = r0 * r54;
    r78 = r78 * r21;
    r78 = r78 * r35;
    WriteIdx4<1024, float, float, float4>(
        out_focal_and_extra_jac, 0 * out_focal_and_extra_jac_num_alloc,
        global_thread_idx, r38, r34, r27, r78);
    r78 = r4 * r28;
    r78 = r78 * r2;
    r27 = r4 * r54;
    r27 = r27 * r3;
    r27 = fmaf(r53, r27, r53 * r78);
    r78 = r4 * r21;
    r78 = r78 * r2;
    r78 = r78 * r35;
    r53 = r0 * r4;
    r53 = r53 * r54;
    r53 = r53 * r21;
    r53 = r53 * r3;
    r53 = fmaf(r35, r53, r47 * r78);
    WriteSum2<float, float>((float *)inout_shared, r27, r53);
  };
  FlushSumShared<2, float>(out_focal_and_extra_njtr,
                           0 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r53 = r28 * r28;
    r53 = r53 * r23;
    r53 = r53 * r23;
    r27 = r54 * r54;
    r27 = r27 * r23;
    r27 = r27 * r23;
    r27 = fmaf(r36, r27, r36 * r53);
    r53 = r0 * r36;
    r78 = r21 * r21;
    r53 = r53 * r78;
    r78 = r54 * r53;
    r35 = r28 * r47;
    r35 = fmaf(r53, r35, r42 * r78);
    WriteSum2<float, float>((float *)inout_shared, r27, r35);
  };
  FlushSumShared<2, float>(out_focal_and_extra_precond_diag,
                           0 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r35 = r28 * r21;
    r35 = r35 * r23;
    r35 = r35 * r36;
    r27 = r0 * r54;
    r27 = r27 * r54;
    r27 = r27 * r21;
    r27 = r27 * r23;
    r27 = fmaf(r36, r27, r47 * r35);
    WriteSum1<float, float>((float *)inout_shared, r27);
  };
  FlushSumShared<1, float>(out_focal_and_extra_precond_tril,
                           0 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc,
    SharedIndex *focal_and_extra_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
    float *principal_point, unsigned int principal_point_num_alloc,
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
    float *out_focal_and_extra_jac,
    unsigned int out_focal_and_extra_jac_num_alloc,
    float *const out_focal_and_extra_njtr,
    unsigned int out_focal_and_extra_njtr_num_alloc,
    float *const out_focal_and_extra_precond_diag,
    unsigned int out_focal_and_extra_precond_diag_num_alloc,
    float *const out_focal_and_extra_precond_tril,
    unsigned int out_focal_and_extra_precond_tril_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointResJacFirstKernel<<<
      n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, sensor_from_rig_indices,
      focal_and_extra, focal_and_extra_num_alloc, focal_and_extra_indices,
      pixel, pixel_num_alloc, pose, pose_num_alloc, principal_point,
      principal_point_num_alloc, point, point_num_alloc, out_res,
      out_res_num_alloc, out_rTr, out_sensor_from_rig_jac,
      out_sensor_from_rig_jac_num_alloc, out_sensor_from_rig_njtr,
      out_sensor_from_rig_njtr_num_alloc, out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, out_focal_and_extra_jac,
      out_focal_and_extra_jac_num_alloc, out_focal_and_extra_njtr,
      out_focal_and_extra_njtr_num_alloc, out_focal_and_extra_precond_diag,
      out_focal_and_extra_precond_diag_num_alloc,
      out_focal_and_extra_precond_tril,
      out_focal_and_extra_precond_tril_num_alloc, problem_size);
}

} // namespace caspar