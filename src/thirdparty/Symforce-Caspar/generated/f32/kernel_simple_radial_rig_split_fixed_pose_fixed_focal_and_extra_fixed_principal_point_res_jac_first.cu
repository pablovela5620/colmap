#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
        float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
        float *principal_point, unsigned int principal_point_num_alloc,
        float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
        float *out_sensor_from_rig_jac,
        unsigned int out_sensor_from_rig_jac_num_alloc,
        float *const out_sensor_from_rig_njtr,
        unsigned int out_sensor_from_rig_njtr_num_alloc,
        float *const out_sensor_from_rig_precond_diag,
        unsigned int out_sensor_from_rig_precond_diag_num_alloc,
        float *const out_sensor_from_rig_precond_tril,
        unsigned int out_sensor_from_rig_precond_tril_num_alloc,
        float *out_point_jac, unsigned int out_point_jac_num_alloc,
        float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
        float *const out_point_precond_diag,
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
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r9, r10, r11);
  };
  __syncthreads();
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
    r6 = fmaf(r9, r28, r6);
    r29 = r20 * r22;
    r30 = fmaf(r13, r17, r12 * r16);
    r30 = fmaf(r14, r18, r30);
    r30 = fmaf(r4, r30, r15 * r19);
    r31 = 2.00000000000000000e+00;
    r32 = fmaf(r12, r19, r15 * r16);
    r33 = r14 * r17;
    r32 = fmaf(r4, r33, r32);
    r32 = fmaf(r13, r18, r32);
    r33 = r31 * r32;
    r34 = r24 * r33;
    r29 = fmaf(r30, r29, r34);
    r35 = r31 * r24;
    r36 = r20 * r33;
    r35 = fmaf(r30, r35, r36);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r37, r38, r39);
    r40 = r12 * r14;
    r40 = r40 * r31;
    r41 = r13 * r15;
    r41 = r41 * r31;
    r42 = r40 + r41;
    r43 = r14 * r15;
    r43 = r43 * r22;
    r44 = r12 * r13;
    r44 = r44 * r31;
    r45 = r43 + r44;
    r46 = r13 * r13;
    r46 = r46 * r22;
    r47 = r23 + r46;
    r48 = r14 * r14;
    r48 = r48 * r22;
    r47 = r47 + r48;
    r6 = fmaf(r10, r29, r6);
    r6 = fmaf(r11, r35, r6);
    r6 = fmaf(r39, r42, r6);
    r6 = fmaf(r38, r45, r6);
    r6 = fmaf(r37, r47, r6);
    r47 = r0 * r6;
    r49 = r6 * r6;
    r50 = 9.99999999999999955e-07;
    r51 = r22 * r24;
    r51 = fmaf(r30, r51, r36);
    r8 = fmaf(r9, r51, r8);
    r36 = r13 * r15;
    r36 = r36 * r22;
    r40 = r40 + r36;
    r46 = r23 + r46;
    r52 = r12 * r12;
    r52 = r52 * r22;
    r46 = r46 + r52;
    r53 = r13 * r14;
    r53 = r53 * r31;
    r54 = r12 * r15;
    r54 = r54 * r31;
    r55 = r53 + r54;
    r56 = r31 * r20;
    r56 = r56 * r24;
    r57 = fmaf(r30, r33, r56);
    r58 = r32 * r32;
    r58 = r58 * r22;
    r27 = r58 + r27;
    r8 = fmaf(r37, r40, r8);
    r8 = fmaf(r39, r46, r8);
    r8 = fmaf(r38, r55, r8);
    r8 = fmaf(r10, r57, r8);
    r8 = fmaf(r11, r27, r8);
    r46 = copysign(1.0, r8);
    r46 = fmaf(r50, r46, r8);
    r50 = r46 * r46;
    r8 = 1.0 / r50;
    r59 = r31 * r20;
    r59 = fmaf(r30, r59, r34);
    r7 = fmaf(r9, r59, r7);
    r34 = r14 * r15;
    r34 = r34 * r31;
    r44 = r44 + r34;
    r48 = r23 + r48;
    r48 = r48 + r52;
    r52 = r12 * r15;
    r52 = r52 * r22;
    r53 = r53 + r52;
    r60 = r32 * r22;
    r60 = fmaf(r30, r60, r56);
    r21 = r23 + r21;
    r21 = r21 + r58;
    r7 = fmaf(r37, r44, r7);
    r7 = fmaf(r38, r48, r7);
    r7 = fmaf(r39, r53, r7);
    r7 = fmaf(r11, r60, r7);
    r7 = fmaf(r10, r21, r7);
    r48 = r7 * r7;
    r48 = fmaf(r8, r48, r8 * r49);
    r48 = fmaf(r5, r48, r23);
    r23 = 1.0 / r46;
    r49 = r48 * r23;
    r2 = fmaf(r47, r49, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r0 * r23;
    r1 = r1 * r48;
    r3 = fmaf(r7, r1, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r49 = fmaf(r3, r3, r2 * r2);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r49 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r49 = r31 * r24;
    r58 = r13 * r18;
    r56 = 5.00000000000000000e-01;
    r61 = -5.00000000000000000e-01;
    r62 = r12 * r61;
    r63 = r19 * r62;
    r58 = fmaf(r56, r58, r63);
    r64 = r15 * r16;
    r65 = r14 * r17;
    r65 = r65 * r61;
    r64 = fmaf(r61, r64, r65);
    r58 = r58 + r64;
    r66 = r14 * r19;
    r67 = r17 * r62;
    r66 = fmaf(r56, r66, r67);
    r68 = r15 * r18;
    r69 = r13 * r16;
    r69 = r69 * r61;
    r68 = fmaf(r61, r68, r69);
    r66 = r66 + r68;
    r70 = r30 * r66;
    r49 = fmaf(r31, r70, r58 * r49);
    r71 = r31 * r20;
    r72 = r14 * r18;
    r72 = r72 * r56;
    r73 = fmaf(r16, r62, r72);
    r74 = r13 * r17;
    r75 = r15 * r56;
    r76 = r19 * r75;
    r74 = fmaf(r56, r74, r76);
    r73 = r73 + r74;
    r77 = r61 * r26;
    r78 = fmaf(r17, r75, r77);
    r62 = r18 * r62;
    r79 = fmaf(r61, r25, r62);
    r78 = r78 + r79;
    r71 = fmaf(r78, r33, r73 * r71);
    r49 = r49 + r71;
    r42 = fmaf(r38, r42, r11 * r49);
    r49 = r12 * r13;
    r49 = r49 * r22;
    r34 = r34 + r49;
    r80 = r24 * r66;
    r81 = -4.00000000000000000e+00;
    r80 = r80 * r81;
    r82 = r20 * r81;
    r83 = r78 * r82;
    r84 = r80 + r83;
    r85 = r20 * r22;
    r86 = r22 * r30;
    r86 = fmaf(r78, r86, r58 * r85);
    r85 = r31 * r24;
    r85 = fmaf(r66, r33, r73 * r85);
    r86 = r86 + r85;
    r42 = fmaf(r39, r34, r42);
    r42 = fmaf(r9, r84, r42);
    r42 = fmaf(r10, r86, r42);
    r86 = r31 * r30;
    r86 = fmaf(r58, r33, r73 * r86);
    r84 = r31 * r24;
    r34 = r31 * r20;
    r34 = fmaf(r66, r34, r78 * r84);
    r86 = r86 + r34;
    r84 = r22 * r24;
    r70 = fmaf(r22, r70, r58 * r84);
    r70 = r70 + r71;
    r70 = fmaf(r9, r70, r10 * r86);
    r86 = r14 * r14;
    r71 = r12 * r12;
    r71 = r71 * r4;
    r84 = r86 + r71;
    r66 = r15 * r15;
    r87 = r13 * r13;
    r87 = r87 * r4;
    r88 = r66 + r87;
    r89 = r84 + r88;
    r90 = r13 * r14;
    r90 = r90 * r22;
    r52 = r52 + r90;
    r91 = r32 * r73;
    r91 = r91 * r81;
    r80 = r80 + r91;
    r70 = fmaf(r38, r89, r70);
    r70 = fmaf(r39, r52, r70);
    r70 = fmaf(r11, r80, r70);
    r80 = r70 * r47;
    r48 = r4 * r48;
    r48 = r48 * r8;
    r80 = fmaf(r48, r80, r42 * r1);
    r52 = r7 * r7;
    r52 = r22 * r52;
    r50 = r46 * r50;
    r46 = 1.0 / r50;
    r52 = r52 * r46;
    r89 = r31 * r6;
    r89 = r89 * r42;
    r89 = fmaf(r8, r89, r70 * r52);
    r42 = r31 * r7;
    r83 = r91 + r83;
    r91 = r32 * r22;
    r92 = r22 * r30;
    r92 = fmaf(r73, r92, r58 * r91);
    r92 = r92 + r34;
    r92 = fmaf(r11, r92, r10 * r83);
    r87 = r86 + r87;
    r86 = r12 * r12;
    r83 = r15 * r15;
    r83 = r83 * r4;
    r34 = r86 + r83;
    r87 = r87 + r34;
    r91 = r31 * r20;
    r73 = r31 * r30;
    r73 = fmaf(r78, r73, r58 * r91);
    r73 = r73 + r85;
    r92 = fmaf(r39, r87, r92);
    r92 = fmaf(r38, r53, r92);
    r92 = fmaf(r9, r73, r92);
    r42 = r42 * r92;
    r89 = fmaf(r8, r42, r89);
    r73 = r6 * r6;
    r73 = r22 * r73;
    r73 = r73 * r46;
    r89 = fmaf(r70, r73, r89);
    r42 = r5 * r89;
    r42 = r42 * r23;
    r80 = fmaf(r47, r42, r80);
    r42 = r0 * r7;
    r42 = r42 * r70;
    r53 = r0 * r89;
    r87 = r5 * r7;
    r53 = r53 * r23;
    r53 = fmaf(r87, r53, r48 * r42);
    r53 = fmaf(r92, r1, r53);
    r92 = r31 * r30;
    r42 = r14 * r19;
    r42 = r42 * r61;
    r69 = r69 + r42;
    r69 = r69 + r67;
    r69 = fmaf(r18, r75, r69);
    r67 = r15 * r17;
    r67 = r67 * r61;
    r26 = fmaf(r56, r26, r67);
    r26 = r26 + r79;
    r92 = fmaf(r26, r33, r69 * r92);
    r79 = r31 * r20;
    r85 = r12 * r16;
    r85 = r85 * r56;
    r72 = r72 + r85;
    r91 = r13 * r17;
    r72 = fmaf(r61, r91, r72);
    r72 = r72 + r76;
    r76 = r31 * r24;
    r91 = r12 * r19;
    r78 = r13 * r18;
    r78 = r78 * r61;
    r91 = fmaf(r56, r91, r78);
    r91 = r91 + r64;
    r76 = fmaf(r91, r76, r72 * r79);
    r92 = r92 + r76;
    r79 = r22 * r24;
    r64 = r22 * r30;
    r64 = fmaf(r72, r64, r26 * r79);
    r79 = r31 * r20;
    r79 = fmaf(r91, r33, r69 * r79);
    r64 = r64 + r79;
    r64 = fmaf(r9, r64, r10 * r92);
    r92 = r13 * r13;
    r58 = r14 * r14;
    r58 = r58 * r4;
    r93 = r92 + r58;
    r34 = r34 + r93;
    r94 = r24 * r81;
    r94 = r94 * r72;
    r95 = r32 * r81;
    r95 = r95 * r69;
    r96 = r94 + r95;
    r64 = fmaf(r39, r40, r64);
    r64 = fmaf(r37, r34, r64);
    r64 = fmaf(r11, r96, r64);
    r96 = r64 * r47;
    r34 = r31 * r24;
    r40 = r31 * r30;
    r40 = fmaf(r72, r40, r26 * r34);
    r40 = r40 + r79;
    r79 = r12 * r14;
    r79 = r79 * r22;
    r36 = r36 + r79;
    r36 = fmaf(r37, r36, r11 * r40);
    r58 = r86 + r58;
    r58 = r58 + r88;
    r88 = r91 * r82;
    r94 = r94 + r88;
    r86 = r20 * r22;
    r40 = r22 * r30;
    r40 = fmaf(r91, r40, r26 * r86);
    r86 = r31 * r24;
    r72 = fmaf(r72, r33, r69 * r86);
    r40 = r40 + r72;
    r36 = fmaf(r39, r58, r36);
    r36 = fmaf(r9, r94, r36);
    r36 = fmaf(r10, r40, r36);
    r96 = fmaf(r36, r1, r48 * r96);
    r40 = r31 * r7;
    r94 = r32 * r22;
    r58 = r22 * r30;
    r58 = fmaf(r69, r58, r26 * r94);
    r58 = r58 + r76;
    r44 = fmaf(r39, r44, r11 * r58);
    r90 = r54 + r90;
    r54 = r31 * r20;
    r39 = r31 * r30;
    r39 = fmaf(r91, r39, r26 * r54);
    r39 = r39 + r72;
    r88 = r95 + r88;
    r44 = fmaf(r37, r90, r44);
    r44 = fmaf(r9, r39, r44);
    r44 = fmaf(r10, r88, r44);
    r40 = r40 * r44;
    r40 = fmaf(r8, r40, r64 * r52);
    r88 = r31 * r6;
    r88 = r88 * r36;
    r40 = fmaf(r8, r88, r40);
    r40 = fmaf(r64, r73, r40);
    r88 = r5 * r40;
    r88 = r88 * r23;
    r96 = fmaf(r47, r88, r96);
    r88 = r0 * r40;
    r88 = r88 * r23;
    r44 = fmaf(r44, r1, r87 * r88);
    r88 = r0 * r7;
    r88 = r88 * r64;
    r44 = fmaf(r48, r88, r44);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r80, r53, r96, r44);
    r88 = r0 * r5;
    r88 = r88 * r31;
    r88 = r88 * r6;
    r88 = r88 * r7;
    r88 = r88 * r46;
    r36 = r20 * r22;
    r39 = r12 * r17;
    r39 = fmaf(r56, r39, r42);
    r39 = r39 + r68;
    r68 = r22 * r30;
    r42 = r14 * r18;
    r42 = fmaf(r61, r42, r85);
    r42 = r42 + r74;
    r68 = fmaf(r42, r68, r39 * r36);
    r36 = r31 * r24;
    r62 = r67 + r62;
    r62 = r62 + r77;
    r62 = fmaf(r56, r25, r62);
    r78 = r65 + r78;
    r78 = r78 + r63;
    r78 = fmaf(r16, r75, r78);
    r36 = fmaf(r78, r33, r62 * r36);
    r68 = r68 + r36;
    r75 = r24 * r81;
    r75 = r75 * r78;
    r82 = r42 * r82;
    r63 = r75 + r82;
    r63 = fmaf(r9, r63, r10 * r68);
    r83 = r92 + r83;
    r83 = r83 + r84;
    r84 = r31 * r24;
    r92 = r31 * r30;
    r92 = fmaf(r78, r92, r39 * r84);
    r84 = r31 * r20;
    r84 = fmaf(r42, r33, r62 * r84);
    r92 = r92 + r84;
    r63 = fmaf(r37, r45, r63);
    r63 = fmaf(r38, r83, r63);
    r63 = fmaf(r11, r92, r63);
    r81 = r32 * r81;
    r81 = r81 * r62;
    r75 = r75 + r81;
    r92 = r31 * r30;
    r33 = fmaf(r39, r33, r62 * r92);
    r92 = r31 * r24;
    r83 = r31 * r20;
    r83 = fmaf(r78, r83, r42 * r92);
    r33 = r33 + r83;
    r33 = fmaf(r10, r33, r11 * r75);
    r79 = r41 + r79;
    r41 = r22 * r24;
    r75 = r22 * r30;
    r75 = fmaf(r78, r75, r39 * r41);
    r75 = r75 + r84;
    r33 = fmaf(r38, r79, r33);
    r33 = fmaf(r37, r55, r33);
    r33 = fmaf(r9, r75, r33);
    r75 = r33 * r47;
    r75 = fmaf(r48, r75, r63 * r1);
    r55 = fmaf(r33, r73, r33 * r52);
    r79 = r31 * r7;
    r82 = r81 + r82;
    r81 = r31 * r20;
    r84 = r31 * r30;
    r84 = fmaf(r42, r84, r39 * r81);
    r84 = r84 + r36;
    r84 = fmaf(r9, r84, r10 * r82);
    r9 = r32 * r22;
    r82 = r22 * r30;
    r82 = fmaf(r62, r82, r39 * r9);
    r82 = r82 + r83;
    r49 = r43 + r49;
    r71 = r66 + r71;
    r71 = r71 + r93;
    r84 = fmaf(r11, r82, r84);
    r84 = fmaf(r38, r49, r84);
    r84 = fmaf(r37, r71, r84);
    r79 = r79 * r84;
    r55 = fmaf(r8, r79, r55);
    r71 = r31 * r6;
    r71 = r71 * r63;
    r55 = fmaf(r8, r71, r55);
    r71 = r5 * r55;
    r71 = r71 * r23;
    r75 = fmaf(r47, r71, r75);
    r71 = r0 * r55;
    r71 = r71 * r23;
    r79 = r0 * r7;
    r79 = r79 * r33;
    r79 = fmaf(r48, r79, r87 * r71);
    r79 = fmaf(r84, r1, r79);
    r84 = r5 * r31;
    r84 = r84 * r6;
    r84 = r84 * r46;
    r84 = fmaf(r47, r84, r1);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r75, r79, r84, r88);
    r71 = r0 * r31;
    r71 = r71 * r7;
    r71 = r71 * r46;
    r71 = fmaf(r87, r71, r1);
    r63 = r73 + r52;
    r37 = r5 * r63;
    r37 = r37 * r23;
    r37 = fmaf(r47, r37, r47 * r48);
    r49 = r0 * r7;
    r38 = r0 * r63;
    r38 = r38 * r23;
    r38 = fmaf(r87, r38, r48 * r49);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r88, r71, r37, r38);
    r49 = r4 * r2;
    r82 = r4 * r3;
    r82 = fmaf(r53, r82, r80 * r49);
    r49 = r4 * r2;
    r11 = r4 * r3;
    r11 = fmaf(r44, r11, r96 * r49);
    r49 = r4 * r3;
    r93 = r4 * r2;
    r93 = fmaf(r75, r93, r79 * r49);
    r49 = r4 * r2;
    r46 = r22 * r46;
    r66 = r3 * r46;
    r43 = r47 * r87;
    r66 = fmaf(r43, r66, r84 * r49);
    WriteSum4<float, float>((float *)inout_shared, r82, r11, r93, r66);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r66 = r4 * r2;
    r93 = r4 * r3;
    r93 = fmaf(r38, r93, r37 * r66);
    r66 = r4 * r3;
    r11 = r2 * r46;
    r11 = fmaf(r43, r11, r71 * r66);
    WriteSum2<float, float>((float *)inout_shared, r11, r93);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r93 = fmaf(r53, r53, r80 * r80);
    r11 = fmaf(r96, r96, r44 * r44);
    r66 = fmaf(r75, r75, r79 * r79);
    r82 = r0 * r5;
    r49 = 4.00000000000000000e+00;
    r50 = r50 * r50;
    r50 = 1.0 / r50;
    r82 = r82 * r6;
    r82 = r82 * r7;
    r82 = r82 * r49;
    r82 = r82 * r50;
    r82 = r82 * r43;
    r43 = fmaf(r84, r84, r82);
    WriteSum4<float, float>((float *)inout_shared, r93, r11, r66, r43);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r82 = fmaf(r71, r71, r82);
    r43 = fmaf(r37, r37, r38 * r38);
    WriteSum2<float, float>((float *)inout_shared, r82, r43);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r43 = fmaf(r80, r96, r53 * r44);
    r82 = fmaf(r53, r79, r80 * r75);
    r66 = fmaf(r53, r88, r80 * r84);
    r11 = fmaf(r80, r88, r53 * r71);
    WriteSum4<float, float>((float *)inout_shared, r43, r82, r66, r11);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r80 = fmaf(r80, r37, r53 * r38);
    r53 = fmaf(r96, r75, r44 * r79);
    r11 = fmaf(r44, r88, r96 * r84);
    r66 = fmaf(r96, r88, r44 * r71);
    WriteSum4<float, float>((float *)inout_shared, r80, r53, r11, r66);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r44 = fmaf(r44, r38, r96 * r37);
    r96 = fmaf(r75, r37, r79 * r38);
    r66 = fmaf(r79, r88, r75 * r84);
    r75 = fmaf(r75, r88, r79 * r71);
    WriteSum4<float, float>((float *)inout_shared, r44, r66, r75, r96);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r96 = fmaf(r84, r88, r71 * r88);
    r84 = fmaf(r38, r88, r84 * r37);
    r88 = fmaf(r37, r88, r71 * r38);
    WriteSum3<float, float>((float *)inout_shared, r96, r84, r88);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r88 = r31 * r59;
    r88 = r88 * r7;
    r84 = r31 * r28;
    r84 = r84 * r6;
    r84 = fmaf(r8, r84, r8 * r88);
    r84 = fmaf(r51, r73, r84);
    r84 = fmaf(r51, r52, r84);
    r88 = r5 * r84;
    r88 = r88 * r23;
    r88 = fmaf(r28, r1, r47 * r88);
    r51 = r51 * r48;
    r88 = fmaf(r47, r51, r88);
    r96 = r0 * r84;
    r96 = r96 * r23;
    r96 = fmaf(r87, r96, r59 * r1);
    r37 = r0 * r7;
    r96 = fmaf(r51, r37, r96);
    r37 = r57 * r47;
    r37 = fmaf(r48, r37, r29 * r1);
    r51 = r31 * r29;
    r51 = r51 * r6;
    r51 = fmaf(r8, r51, r57 * r52);
    r38 = r31 * r21;
    r38 = r38 * r7;
    r51 = fmaf(r8, r38, r51);
    r51 = fmaf(r57, r73, r51);
    r38 = r5 * r51;
    r38 = r38 * r23;
    r37 = fmaf(r47, r38, r37);
    r38 = r0 * r57;
    r38 = r38 * r7;
    r71 = r0 * r51;
    r71 = r71 * r23;
    r71 = fmaf(r87, r71, r48 * r38);
    r71 = fmaf(r21, r1, r71);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r88, r96,
        r37, r71);
    r38 = r27 * r47;
    r38 = fmaf(r35, r1, r48 * r38);
    r75 = r31 * r60;
    r75 = r75 * r7;
    r52 = fmaf(r27, r52, r8 * r75);
    r75 = r31 * r35;
    r75 = r75 * r6;
    r52 = fmaf(r8, r75, r52);
    r52 = fmaf(r27, r73, r52);
    r75 = r5 * r52;
    r75 = r75 * r23;
    r38 = fmaf(r47, r75, r38);
    r75 = r0 * r52;
    r75 = r75 * r23;
    r23 = r0 * r27;
    r23 = r23 * r7;
    r23 = fmaf(r48, r23, r87 * r75);
    r23 = fmaf(r60, r1, r23);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r38, r23);
    r1 = r4 * r3;
    r75 = r4 * r2;
    r75 = fmaf(r88, r75, r96 * r1);
    r1 = r4 * r3;
    r48 = r4 * r2;
    r48 = fmaf(r37, r48, r71 * r1);
    r1 = r4 * r2;
    r87 = r4 * r3;
    r87 = fmaf(r23, r87, r38 * r1);
    WriteSum3<float, float>((float *)inout_shared, r75, r48, r87);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r87 = fmaf(r88, r88, r96 * r96);
    r48 = fmaf(r71, r71, r37 * r37);
    r75 = fmaf(r38, r38, r23 * r23);
    WriteSum3<float, float>((float *)inout_shared, r87, r48, r75);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r75 = fmaf(r96, r71, r88 * r37);
    r88 = fmaf(r88, r38, r96 * r23);
    r38 = fmaf(r37, r38, r71 * r23);
    WriteSum3<float, float>((float *)inout_shared, r75, r88, r38);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
    float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
    float *principal_point, unsigned int principal_point_num_alloc,
    float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
    float *out_sensor_from_rig_jac,
    unsigned int out_sensor_from_rig_jac_num_alloc,
    float *const out_sensor_from_rig_njtr,
    unsigned int out_sensor_from_rig_njtr_num_alloc,
    float *const out_sensor_from_rig_precond_diag,
    unsigned int out_sensor_from_rig_precond_diag_num_alloc,
    float *const out_sensor_from_rig_precond_tril,
    unsigned int out_sensor_from_rig_precond_tril_num_alloc,
    float *out_point_jac, unsigned int out_point_jac_num_alloc,
    float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
    float *const out_point_precond_diag,
    unsigned int out_point_precond_diag_num_alloc,
    float *const out_point_precond_tril,
    unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel<<<
      n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, sensor_from_rig_indices,
      point, point_num_alloc, point_indices, pixel, pixel_num_alloc, pose,
      pose_num_alloc, focal_and_extra, focal_and_extra_num_alloc,
      principal_point, principal_point_num_alloc, out_res, out_res_num_alloc,
      out_rTr, out_sensor_from_rig_jac, out_sensor_from_rig_jac_num_alloc,
      out_sensor_from_rig_njtr, out_sensor_from_rig_njtr_num_alloc,
      out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, out_point_jac,
      out_point_jac_num_alloc, out_point_njtr, out_point_njtr_num_alloc,
      out_point_precond_diag, out_point_precond_diag_num_alloc,
      out_point_precond_tril, out_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar