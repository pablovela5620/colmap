#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_pinhole_rig_split_fixed_pose_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeRigSplitFixedPoseFixedPrincipalPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *focal,
        unsigned int focal_num_alloc, SharedIndex *focal_indices, float *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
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
        float *out_focal_jac, unsigned int out_focal_jac_num_alloc,
        float *const out_focal_njtr, unsigned int out_focal_njtr_num_alloc,
        float *const out_focal_precond_diag,
        unsigned int out_focal_precond_diag_num_alloc,
        float *const out_focal_precond_tril,
        unsigned int out_focal_precond_tril_num_alloc, float *out_point_jac,
        unsigned int out_point_jac_num_alloc, float *const out_point_njtr,
        unsigned int out_point_njtr_num_alloc,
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
  __shared__ SharedIndex focal_indices_loc[1024];
  focal_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? focal_indices[global_thread_idx]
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
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r8, r9, r10);
  };
  __syncthreads();
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r11,
                       r12, r13, r14);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(pose, 0 * pose_num_alloc,
                                         global_thread_idx, r15, r16, r17, r18);
    r19 = fmaf(r11, r16, r14 * r17);
    r20 = r12 * r15;
    r19 = fmaf(r4, r20, r19);
    r19 = fmaf(r13, r18, r19);
    r20 = 2.00000000000000000e+00;
    r21 = fmaf(r11, r18, r14 * r15);
    r22 = r13 * r16;
    r21 = fmaf(r4, r22, r21);
    r21 = fmaf(r12, r17, r21);
    r22 = r20 * r21;
    r23 = r19 * r22;
    r24 = r11 * r17;
    r24 = fmaf(r4, r24, r14 * r16);
    r25 = r12 * r18;
    r26 = r13 * r15;
    r24 = r24 + r25;
    r24 = r24 + r26;
    r27 = -2.00000000000000000e+00;
    r28 = fmaf(r12, r16, r11 * r15);
    r28 = fmaf(r13, r17, r28);
    r28 = fmaf(r4, r28, r14 * r18);
    r29 = r27 * r28;
    r30 = fmaf(r24, r29, r23);
    r7 = fmaf(r8, r30, r7);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r31, r32, r33);
    r34 = r11 * r13;
    r34 = r34 * r20;
    r35 = r12 * r14;
    r35 = r35 * r27;
    r36 = r34 + r35;
    r37 = r11 * r11;
    r37 = r37 * r27;
    r38 = 1.00000000000000000e+00;
    r39 = r12 * r12;
    r39 = fmaf(r27, r39, r38);
    r40 = r37 + r39;
    r41 = r12 * r13;
    r41 = r41 * r20;
    r42 = r11 * r14;
    r42 = r42 * r20;
    r43 = r41 + r42;
    r44 = r20 * r19;
    r44 = r44 * r24;
    r45 = fmaf(r28, r22, r44);
    r46 = r24 * r24;
    r46 = r27 * r46;
    r47 = r38 + r46;
    r48 = r21 * r21;
    r48 = r48 * r27;
    r47 = r47 + r48;
    r7 = fmaf(r31, r36, r7);
    r7 = fmaf(r33, r40, r7);
    r7 = fmaf(r32, r43, r7);
    r7 = fmaf(r9, r45, r7);
    r7 = fmaf(r10, r47, r7);
    r40 = copysign(1.0, r7);
    r40 = fmaf(r0, r40, r7);
    r0 = 1.0 / r40;
  };
  LoadShared<2, float, float>(focal, 0 * focal_num_alloc, focal_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_indices_loc[threadIdx.x].target, r7, r49);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r46 = r38 + r46;
    r50 = r19 * r19;
    r50 = r50 * r27;
    r46 = r46 + r50;
    r5 = fmaf(r8, r46, r5);
    r51 = r24 * r22;
    r52 = fmaf(r19, r29, r51);
    r53 = r20 * r24;
    r53 = fmaf(r28, r53, r23);
    r23 = r12 * r14;
    r23 = r23 * r20;
    r34 = r34 + r23;
    r54 = r13 * r14;
    r54 = r54 * r27;
    r55 = r11 * r12;
    r55 = r55 * r20;
    r56 = r54 + r55;
    r57 = r13 * r13;
    r57 = r57 * r27;
    r39 = r57 + r39;
    r5 = fmaf(r9, r52, r5);
    r5 = fmaf(r10, r53, r5);
    r5 = fmaf(r33, r34, r5);
    r5 = fmaf(r32, r56, r5);
    r5 = fmaf(r31, r39, r5);
    r39 = r7 * r5;
    r2 = fmaf(r0, r39, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r20 * r19;
    r1 = fmaf(r28, r1, r51);
    r6 = fmaf(r8, r1, r6);
    r51 = r13 * r14;
    r51 = r51 * r20;
    r55 = r55 + r51;
    r57 = r38 + r57;
    r57 = r57 + r37;
    r37 = r11 * r14;
    r37 = r37 * r27;
    r41 = r41 + r37;
    r44 = fmaf(r21, r29, r44);
    r50 = r38 + r50;
    r50 = r50 + r48;
    r6 = fmaf(r31, r55, r6);
    r6 = fmaf(r32, r57, r6);
    r6 = fmaf(r33, r41, r6);
    r6 = fmaf(r10, r44, r6);
    r6 = fmaf(r9, r50, r6);
    r57 = r49 * r6;
    r3 = fmaf(r0, r57, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r48 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r48 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r48 = r20 * r24;
    r38 = r12 * r17;
    r58 = 5.00000000000000000e-01;
    r59 = -5.00000000000000000e-01;
    r60 = r11 * r59;
    r61 = r18 * r60;
    r38 = fmaf(r58, r38, r61);
    r62 = r14 * r15;
    r63 = r13 * r16;
    r63 = r63 * r59;
    r62 = fmaf(r59, r62, r63);
    r38 = r38 + r62;
    r64 = r20 * r28;
    r65 = r13 * r18;
    r66 = r16 * r60;
    r65 = fmaf(r58, r65, r66);
    r67 = r14 * r17;
    r68 = r12 * r15;
    r68 = r68 * r59;
    r67 = fmaf(r59, r67, r68);
    r65 = r65 + r67;
    r64 = fmaf(r65, r64, r38 * r48);
    r48 = r20 * r19;
    r69 = r13 * r17;
    r69 = r69 * r58;
    r70 = fmaf(r15, r60, r69);
    r71 = r12 * r16;
    r72 = r14 * r58;
    r73 = r18 * r72;
    r71 = fmaf(r58, r71, r73);
    r70 = r70 + r71;
    r74 = r59 * r26;
    r75 = fmaf(r16, r72, r74);
    r60 = r17 * r60;
    r76 = fmaf(r59, r25, r60);
    r75 = r75 + r76;
    r48 = fmaf(r75, r22, r70 * r48);
    r64 = r64 + r48;
    r34 = fmaf(r32, r34, r10 * r64);
    r64 = r11 * r12;
    r64 = r64 * r27;
    r51 = r51 + r64;
    r77 = r24 * r65;
    r78 = -4.00000000000000000e+00;
    r77 = r77 * r78;
    r79 = r19 * r78;
    r80 = r75 * r79;
    r81 = r77 + r80;
    r82 = r19 * r27;
    r82 = fmaf(r75, r29, r38 * r82);
    r83 = r20 * r24;
    r83 = fmaf(r65, r22, r70 * r83);
    r82 = r82 + r83;
    r34 = fmaf(r33, r51, r34);
    r34 = fmaf(r8, r81, r34);
    r34 = fmaf(r9, r82, r34);
    r82 = r7 * r34;
    r81 = r20 * r28;
    r81 = fmaf(r38, r22, r70 * r81);
    r51 = r20 * r24;
    r84 = r20 * r19;
    r84 = fmaf(r65, r84, r75 * r51);
    r81 = r81 + r84;
    r51 = r27 * r24;
    r65 = fmaf(r65, r29, r38 * r51);
    r65 = r65 + r48;
    r65 = fmaf(r8, r65, r9 * r81);
    r81 = r13 * r13;
    r48 = r11 * r11;
    r48 = r48 * r4;
    r51 = r81 + r48;
    r85 = r14 * r14;
    r86 = r12 * r12;
    r86 = r86 * r4;
    r87 = r85 + r86;
    r88 = r51 + r87;
    r89 = r12 * r13;
    r89 = r89 * r27;
    r37 = r37 + r89;
    r90 = r21 * r70;
    r90 = r90 * r78;
    r77 = r77 + r90;
    r65 = fmaf(r32, r88, r65);
    r65 = fmaf(r33, r37, r65);
    r65 = fmaf(r10, r77, r65);
    r77 = r7 * r4;
    r37 = r40 * r40;
    r88 = 1.0 / r37;
    r77 = r77 * r5;
    r77 = r77 * r88;
    r82 = fmaf(r65, r77, r0 * r82);
    r80 = r90 + r80;
    r90 = r21 * r27;
    r70 = fmaf(r70, r29, r38 * r90);
    r70 = r70 + r84;
    r70 = fmaf(r10, r70, r9 * r80);
    r86 = r81 + r86;
    r81 = r11 * r11;
    r80 = r14 * r14;
    r80 = r80 * r4;
    r84 = r81 + r80;
    r86 = r86 + r84;
    r90 = r20 * r19;
    r91 = r20 * r28;
    r91 = fmaf(r75, r91, r38 * r90);
    r91 = r91 + r83;
    r70 = fmaf(r33, r86, r70);
    r70 = fmaf(r32, r41, r70);
    r70 = fmaf(r8, r91, r70);
    r91 = r49 * r70;
    r41 = r4 * r88;
    r86 = r65 * r41;
    r86 = fmaf(r57, r86, r0 * r91);
    r91 = r20 * r28;
    r83 = r13 * r18;
    r83 = r83 * r59;
    r68 = r68 + r83;
    r68 = r68 + r66;
    r68 = fmaf(r17, r72, r68);
    r66 = r14 * r16;
    r66 = r66 * r59;
    r26 = fmaf(r58, r26, r66);
    r26 = r26 + r76;
    r91 = fmaf(r26, r22, r68 * r91);
    r76 = r20 * r19;
    r90 = r11 * r15;
    r90 = r90 * r58;
    r69 = r69 + r90;
    r75 = r12 * r16;
    r69 = fmaf(r59, r75, r69);
    r69 = r69 + r73;
    r73 = r20 * r24;
    r75 = r11 * r18;
    r38 = r12 * r17;
    r38 = r38 * r59;
    r75 = fmaf(r58, r75, r38);
    r75 = r75 + r62;
    r73 = fmaf(r75, r73, r69 * r76);
    r91 = r91 + r73;
    r76 = r27 * r24;
    r76 = fmaf(r69, r29, r26 * r76);
    r62 = r20 * r19;
    r62 = fmaf(r75, r22, r68 * r62);
    r76 = r76 + r62;
    r76 = fmaf(r8, r76, r9 * r91);
    r91 = r12 * r12;
    r92 = r13 * r13;
    r92 = r92 * r4;
    r93 = r91 + r92;
    r84 = r84 + r93;
    r94 = r24 * r78;
    r94 = r94 * r69;
    r95 = r21 * r78;
    r95 = r95 * r68;
    r96 = r94 + r95;
    r76 = fmaf(r33, r36, r76);
    r76 = fmaf(r31, r84, r76);
    r76 = fmaf(r10, r96, r76);
    r96 = r20 * r24;
    r84 = r20 * r28;
    r84 = fmaf(r69, r84, r26 * r96);
    r84 = r84 + r62;
    r62 = r11 * r13;
    r62 = r62 * r27;
    r35 = r35 + r62;
    r35 = fmaf(r31, r35, r10 * r84);
    r92 = r81 + r92;
    r92 = r92 + r87;
    r87 = r75 * r79;
    r94 = r94 + r87;
    r81 = r19 * r27;
    r81 = fmaf(r75, r29, r26 * r81);
    r84 = r20 * r24;
    r69 = fmaf(r69, r22, r68 * r84);
    r81 = r81 + r69;
    r35 = fmaf(r33, r92, r35);
    r35 = fmaf(r8, r94, r35);
    r35 = fmaf(r9, r81, r35);
    r81 = r7 * r35;
    r81 = fmaf(r0, r81, r76 * r77);
    r94 = r76 * r41;
    r92 = r21 * r27;
    r68 = fmaf(r68, r29, r26 * r92);
    r68 = r68 + r73;
    r55 = fmaf(r33, r55, r10 * r68);
    r89 = r42 + r89;
    r42 = r20 * r19;
    r33 = r20 * r28;
    r33 = fmaf(r75, r33, r26 * r42);
    r33 = r33 + r69;
    r87 = r95 + r87;
    r55 = fmaf(r31, r89, r55);
    r55 = fmaf(r8, r33, r55);
    r55 = fmaf(r9, r87, r55);
    r87 = r49 * r55;
    r87 = fmaf(r0, r87, r57 * r94);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r82, r86, r81, r87);
    r94 = r7 * r0;
    r33 = r49 * r0;
    r89 = r19 * r27;
    r95 = r11 * r16;
    r95 = fmaf(r58, r95, r83);
    r95 = r95 + r67;
    r67 = r13 * r17;
    r67 = fmaf(r59, r67, r90);
    r67 = r67 + r71;
    r89 = fmaf(r67, r29, r95 * r89);
    r71 = r20 * r24;
    r60 = r66 + r60;
    r60 = r60 + r74;
    r60 = fmaf(r58, r25, r60);
    r38 = r63 + r38;
    r38 = r38 + r61;
    r38 = fmaf(r15, r72, r38);
    r71 = fmaf(r38, r22, r60 * r71);
    r89 = r89 + r71;
    r72 = r24 * r78;
    r72 = r72 * r38;
    r79 = r67 * r79;
    r61 = r72 + r79;
    r61 = fmaf(r8, r61, r9 * r89);
    r80 = r91 + r80;
    r80 = r80 + r51;
    r51 = r20 * r24;
    r91 = r20 * r28;
    r91 = fmaf(r38, r91, r95 * r51);
    r51 = r20 * r19;
    r51 = fmaf(r67, r22, r60 * r51);
    r91 = r91 + r51;
    r61 = fmaf(r31, r56, r61);
    r61 = fmaf(r32, r80, r61);
    r61 = fmaf(r10, r91, r61);
    r91 = r7 * r61;
    r78 = r21 * r78;
    r78 = r78 * r60;
    r72 = r72 + r78;
    r80 = r20 * r28;
    r22 = fmaf(r95, r22, r60 * r80);
    r80 = r20 * r24;
    r56 = r20 * r19;
    r56 = fmaf(r38, r56, r67 * r80);
    r22 = r22 + r56;
    r22 = fmaf(r9, r22, r10 * r72);
    r62 = r23 + r62;
    r23 = r27 * r24;
    r38 = fmaf(r38, r29, r95 * r23);
    r38 = r38 + r51;
    r22 = fmaf(r32, r62, r22);
    r22 = fmaf(r31, r43, r22);
    r22 = fmaf(r8, r38, r22);
    r91 = fmaf(r22, r77, r0 * r91);
    r79 = r78 + r79;
    r78 = r20 * r19;
    r38 = r20 * r28;
    r38 = fmaf(r67, r38, r95 * r78);
    r38 = r38 + r71;
    r38 = fmaf(r8, r38, r9 * r79);
    r8 = r21 * r27;
    r29 = fmaf(r60, r29, r95 * r8);
    r29 = r29 + r56;
    r64 = r54 + r64;
    r48 = r85 + r48;
    r48 = r48 + r93;
    r38 = fmaf(r10, r29, r38);
    r38 = fmaf(r32, r64, r38);
    r38 = fmaf(r31, r48, r38);
    r48 = r49 * r38;
    r31 = r22 * r41;
    r31 = fmaf(r57, r31, r0 * r48);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r91, r31, r94, r33);
    r33 = r41 * r57;
    WriteIdx2<1024, float, float, float2>(out_sensor_from_rig_jac,
                                          8 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r77, r33);
    r33 = r4 * r3;
    r94 = r4 * r2;
    r94 = fmaf(r82, r94, r86 * r33);
    r33 = r4 * r2;
    r48 = r4 * r3;
    r48 = fmaf(r87, r48, r81 * r33);
    r33 = r4 * r3;
    r64 = r4 * r2;
    r64 = fmaf(r91, r64, r31 * r33);
    r33 = r4 * r2;
    r33 = r33 * r0;
    r32 = r7 * r33;
    WriteSum4<float, float>((float *)inout_shared, r94, r48, r64, r32);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r32 = r49 * r4;
    r32 = r32 * r3;
    r32 = r32 * r0;
    r64 = r3 * r88;
    r48 = r2 * r88;
    r48 = fmaf(r39, r48, r57 * r64);
    WriteSum2<float, float>((float *)inout_shared, r32, r48);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r48 = r7 * r7;
    r48 = r48 * r88;
    r32 = fmaf(r86, r86, r82 * r82);
    r64 = fmaf(r81, r81, r87 * r87);
    r94 = fmaf(r31, r31, r91 * r91);
    WriteSum4<float, float>((float *)inout_shared, r32, r64, r94, r48);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r48 = r49 * r49;
    r48 = r48 * r88;
    r94 = r7 * r5;
    r37 = r40 * r37;
    r40 = r40 * r37;
    r40 = 1.0 / r40;
    r94 = r94 * r40;
    r64 = r6 * r40;
    r32 = r49 * r57;
    r64 = fmaf(r32, r64, r39 * r94);
    WriteSum2<float, float>((float *)inout_shared, r48, r64);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r64 = fmaf(r86, r87, r82 * r81);
    r48 = fmaf(r86, r31, r82 * r91);
    r94 = r7 * r82;
    r94 = r94 * r0;
    r29 = r49 * r86;
    r29 = r29 * r0;
    WriteSum4<float, float>((float *)inout_shared, r64, r48, r94, r29);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r29 = fmaf(r87, r31, r81 * r91);
    r94 = r7 * r81;
    r94 = r94 * r0;
    r48 = r49 * r87;
    r48 = r48 * r0;
    r64 = r86 * r41;
    r82 = fmaf(r82, r77, r57 * r64);
    WriteSum4<float, float>((float *)inout_shared, r82, r29, r94, r48);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r48 = r7 * r91;
    r48 = r48 * r0;
    r94 = r49 * r31;
    r94 = r94 * r0;
    r29 = r87 * r41;
    r81 = fmaf(r81, r77, r57 * r29);
    r29 = r31 * r41;
    r91 = fmaf(r91, r77, r57 * r29);
    WriteSum4<float, float>((float *)inout_shared, r81, r48, r94, r91);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r91 = 0.00000000000000000e+00;
    r94 = r7 * r4;
    r37 = 1.0 / r37;
    r94 = r94 * r37;
    r94 = r94 * r39;
    r37 = r4 * r37;
    r37 = r37 * r32;
    WriteSum3<float, float>((float *)inout_shared, r91, r94, r37);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r37 = r5 * r0;
    r94 = r6 * r0;
    WriteIdx2<1024, float, float, float2>(out_focal_jac,
                                          0 * out_focal_jac_num_alloc,
                                          global_thread_idx, r37, r94);
    r33 = r5 * r33;
    r94 = r4 * r6;
    r94 = r94 * r3;
    r94 = r94 * r0;
    WriteSum2<float, float>((float *)inout_shared, r33, r94);
  };
  FlushSumShared<2, float>(out_focal_njtr, 0 * out_focal_njtr_num_alloc,
                           focal_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r94 = r5 * r5;
    r94 = r94 * r88;
    r33 = r6 * r6;
    r33 = r33 * r88;
    WriteSum2<float, float>((float *)inout_shared, r94, r33);
  };
  FlushSumShared<2, float>(out_focal_precond_diag,
                           0 * out_focal_precond_diag_num_alloc,
                           focal_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r33 = r7 * r46;
    r33 = fmaf(r0, r33, r30 * r77);
    r94 = r49 * r1;
    r37 = r30 * r41;
    r37 = fmaf(r57, r37, r0 * r94);
    r94 = r7 * r52;
    r94 = fmaf(r0, r94, r45 * r77);
    r91 = r49 * r50;
    r32 = r45 * r41;
    r32 = fmaf(r57, r32, r0 * r91);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r33, r37,
        r94, r32);
    r91 = r7 * r53;
    r77 = fmaf(r47, r77, r0 * r91);
    r91 = r49 * r44;
    r39 = r47 * r41;
    r39 = fmaf(r57, r39, r0 * r91);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r77, r39);
    r91 = r4 * r2;
    r57 = r4 * r3;
    r57 = fmaf(r37, r57, r33 * r91);
    r91 = r4 * r3;
    r0 = r4 * r2;
    r0 = fmaf(r94, r0, r32 * r91);
    r91 = r4 * r3;
    r48 = r4 * r2;
    r48 = fmaf(r77, r48, r39 * r91);
    WriteSum3<float, float>((float *)inout_shared, r57, r0, r48);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r48 = fmaf(r37, r37, r33 * r33);
    r0 = fmaf(r32, r32, r94 * r94);
    r57 = fmaf(r39, r39, r77 * r77);
    WriteSum3<float, float>((float *)inout_shared, r48, r0, r57);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r57 = fmaf(r33, r94, r37 * r32);
    r37 = fmaf(r37, r39, r33 * r77);
    r77 = fmaf(r94, r77, r32 * r39);
    WriteSum3<float, float>((float *)inout_shared, r57, r37, r77);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void PinholeRigSplitFixedPoseFixedPrincipalPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *focal,
    unsigned int focal_num_alloc, SharedIndex *focal_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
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
    float *out_focal_jac, unsigned int out_focal_jac_num_alloc,
    float *const out_focal_njtr, unsigned int out_focal_njtr_num_alloc,
    float *const out_focal_precond_diag,
    unsigned int out_focal_precond_diag_num_alloc,
    float *const out_focal_precond_tril,
    unsigned int out_focal_precond_tril_num_alloc, float *out_point_jac,
    unsigned int out_point_jac_num_alloc, float *const out_point_njtr,
    unsigned int out_point_njtr_num_alloc, float *const out_point_precond_diag,
    unsigned int out_point_precond_diag_num_alloc,
    float *const out_point_precond_tril,
    unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  PinholeRigSplitFixedPoseFixedPrincipalPointResJacFirstKernel<<<n_blocks,
                                                                 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, sensor_from_rig_indices,
      focal, focal_num_alloc, focal_indices, point, point_num_alloc,
      point_indices, pixel, pixel_num_alloc, pose, pose_num_alloc,
      principal_point, principal_point_num_alloc, out_res, out_res_num_alloc,
      out_rTr, out_sensor_from_rig_jac, out_sensor_from_rig_jac_num_alloc,
      out_sensor_from_rig_njtr, out_sensor_from_rig_njtr_num_alloc,
      out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, out_focal_jac,
      out_focal_jac_num_alloc, out_focal_njtr, out_focal_njtr_num_alloc,
      out_focal_precond_diag, out_focal_precond_diag_num_alloc,
      out_focal_precond_tril, out_focal_precond_tril_num_alloc, out_point_jac,
      out_point_jac_num_alloc, out_point_njtr, out_point_njtr_num_alloc,
      out_point_precond_diag, out_point_precond_diag_num_alloc,
      out_point_precond_tril, out_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar