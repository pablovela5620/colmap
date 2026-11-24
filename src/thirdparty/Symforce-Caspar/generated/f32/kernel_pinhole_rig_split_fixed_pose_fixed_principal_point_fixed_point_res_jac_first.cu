#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_pinhole_rig_split_fixed_pose_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeRigSplitFixedPoseFixedPrincipalPointFixedPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *focal,
        unsigned int focal_num_alloc, SharedIndex *focal_indices, float *pixel,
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
        float *out_focal_jac, unsigned int out_focal_jac_num_alloc,
        float *const out_focal_njtr, unsigned int out_focal_njtr_num_alloc,
        float *const out_focal_precond_diag,
        unsigned int out_focal_precond_diag_num_alloc,
        float *const out_focal_precond_tril,
        unsigned int out_focal_precond_tril_num_alloc, size_t problem_size) {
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

  __shared__ float out_rTr_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75,
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87;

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
  if (global_thread_idx < problem_size) {
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r8, r9, r10);
  };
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
    r30 = fmaf(r8, r30, r7);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r7, r31, r32);
    r33 = r11 * r13;
    r33 = r33 * r20;
    r34 = r12 * r14;
    r34 = r34 * r27;
    r35 = r33 + r34;
    r36 = r11 * r11;
    r36 = r36 * r27;
    r37 = 1.00000000000000000e+00;
    r38 = r12 * r12;
    r38 = fmaf(r27, r38, r37);
    r39 = r36 + r38;
    r40 = r12 * r13;
    r40 = r40 * r20;
    r41 = r11 * r14;
    r41 = r41 * r20;
    r42 = r40 + r41;
    r43 = r20 * r19;
    r43 = r43 * r24;
    r44 = fmaf(r28, r22, r43);
    r45 = r24 * r24;
    r45 = r27 * r45;
    r46 = r37 + r45;
    r47 = r21 * r21;
    r47 = r47 * r27;
    r46 = r46 + r47;
    r30 = fmaf(r7, r35, r30);
    r30 = fmaf(r32, r39, r30);
    r30 = fmaf(r31, r42, r30);
    r30 = fmaf(r9, r44, r30);
    r30 = fmaf(r10, r46, r30);
    r46 = copysign(1.0, r30);
    r46 = fmaf(r0, r46, r30);
    r0 = 1.0 / r46;
  };
  LoadShared<2, float, float>(focal, 0 * focal_num_alloc, focal_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_indices_loc[threadIdx.x].target, r30, r44);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r45 = r37 + r45;
    r39 = r19 * r19;
    r39 = r39 * r27;
    r45 = r45 + r39;
    r45 = fmaf(r8, r45, r5);
    r5 = r24 * r22;
    r48 = fmaf(r19, r29, r5);
    r49 = r20 * r24;
    r49 = fmaf(r28, r49, r23);
    r23 = r12 * r14;
    r23 = r23 * r20;
    r33 = r33 + r23;
    r50 = r13 * r14;
    r50 = r50 * r27;
    r51 = r11 * r12;
    r51 = r51 * r20;
    r52 = r50 + r51;
    r53 = r13 * r13;
    r53 = r53 * r27;
    r38 = r53 + r38;
    r45 = fmaf(r9, r48, r45);
    r45 = fmaf(r10, r49, r45);
    r45 = fmaf(r32, r33, r45);
    r45 = fmaf(r31, r52, r45);
    r45 = fmaf(r7, r38, r45);
    r38 = r30 * r45;
    r2 = fmaf(r0, r38, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r20 * r19;
    r1 = fmaf(r28, r1, r5);
    r1 = fmaf(r8, r1, r6);
    r6 = r13 * r14;
    r6 = r6 * r20;
    r51 = r51 + r6;
    r53 = r37 + r53;
    r53 = r53 + r36;
    r36 = r11 * r14;
    r36 = r36 * r27;
    r40 = r40 + r36;
    r43 = fmaf(r21, r29, r43);
    r39 = r37 + r39;
    r39 = r39 + r47;
    r1 = fmaf(r7, r51, r1);
    r1 = fmaf(r31, r53, r1);
    r1 = fmaf(r32, r40, r1);
    r1 = fmaf(r10, r43, r1);
    r1 = fmaf(r9, r39, r1);
    r39 = r44 * r1;
    r3 = fmaf(r0, r39, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r43 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r43 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r43 = r20 * r24;
    r53 = r12 * r17;
    r47 = 5.00000000000000000e-01;
    r37 = -5.00000000000000000e-01;
    r5 = r11 * r37;
    r49 = r18 * r5;
    r53 = fmaf(r47, r53, r49);
    r48 = r14 * r15;
    r54 = r13 * r16;
    r54 = r54 * r37;
    r48 = fmaf(r37, r48, r54);
    r53 = r53 + r48;
    r55 = r20 * r28;
    r56 = r13 * r18;
    r57 = r16 * r5;
    r56 = fmaf(r47, r56, r57);
    r58 = r14 * r17;
    r59 = r12 * r15;
    r59 = r59 * r37;
    r58 = fmaf(r37, r58, r59);
    r56 = r56 + r58;
    r55 = fmaf(r56, r55, r53 * r43);
    r43 = r20 * r19;
    r60 = r13 * r17;
    r60 = r60 * r47;
    r61 = fmaf(r15, r5, r60);
    r62 = r12 * r16;
    r63 = r14 * r47;
    r64 = r18 * r63;
    r62 = fmaf(r47, r62, r64);
    r61 = r61 + r62;
    r65 = r37 * r26;
    r66 = fmaf(r16, r63, r65);
    r5 = r17 * r5;
    r67 = fmaf(r37, r25, r5);
    r66 = r66 + r67;
    r43 = fmaf(r66, r22, r61 * r43);
    r55 = r55 + r43;
    r33 = fmaf(r31, r33, r10 * r55);
    r55 = r11 * r12;
    r55 = r55 * r27;
    r6 = r6 + r55;
    r68 = r24 * r56;
    r69 = -4.00000000000000000e+00;
    r68 = r68 * r69;
    r70 = r19 * r69;
    r71 = r66 * r70;
    r72 = r68 + r71;
    r73 = r19 * r27;
    r73 = fmaf(r66, r29, r53 * r73);
    r74 = r20 * r24;
    r74 = fmaf(r56, r22, r61 * r74);
    r73 = r73 + r74;
    r33 = fmaf(r32, r6, r33);
    r33 = fmaf(r8, r72, r33);
    r33 = fmaf(r9, r73, r33);
    r73 = r30 * r33;
    r72 = r20 * r28;
    r72 = fmaf(r53, r22, r61 * r72);
    r6 = r20 * r24;
    r75 = r20 * r19;
    r75 = fmaf(r56, r75, r66 * r6);
    r72 = r72 + r75;
    r6 = r27 * r24;
    r56 = fmaf(r56, r29, r53 * r6);
    r56 = r56 + r43;
    r56 = fmaf(r8, r56, r9 * r72);
    r72 = r13 * r13;
    r43 = r11 * r11;
    r43 = r43 * r4;
    r6 = r72 + r43;
    r76 = r14 * r14;
    r77 = r12 * r12;
    r77 = r77 * r4;
    r78 = r76 + r77;
    r79 = r6 + r78;
    r80 = r12 * r13;
    r80 = r80 * r27;
    r36 = r36 + r80;
    r81 = r21 * r61;
    r81 = r81 * r69;
    r68 = r68 + r81;
    r56 = fmaf(r31, r79, r56);
    r56 = fmaf(r32, r36, r56);
    r56 = fmaf(r10, r68, r56);
    r68 = r30 * r4;
    r36 = r46 * r46;
    r79 = 1.0 / r36;
    r68 = r68 * r45;
    r68 = r68 * r79;
    r73 = fmaf(r56, r68, r0 * r73);
    r71 = r81 + r71;
    r81 = r21 * r27;
    r61 = fmaf(r61, r29, r53 * r81);
    r61 = r61 + r75;
    r61 = fmaf(r10, r61, r9 * r71);
    r77 = r72 + r77;
    r72 = r11 * r11;
    r71 = r14 * r14;
    r71 = r71 * r4;
    r75 = r72 + r71;
    r77 = r77 + r75;
    r81 = r20 * r19;
    r82 = r20 * r28;
    r82 = fmaf(r66, r82, r53 * r81);
    r82 = r82 + r74;
    r61 = fmaf(r32, r77, r61);
    r61 = fmaf(r31, r40, r61);
    r61 = fmaf(r8, r82, r61);
    r82 = r44 * r61;
    r40 = r4 * r79;
    r77 = r56 * r40;
    r77 = fmaf(r39, r77, r0 * r82);
    r82 = r20 * r28;
    r74 = r13 * r18;
    r74 = r74 * r37;
    r59 = r59 + r74;
    r59 = r59 + r57;
    r59 = fmaf(r17, r63, r59);
    r57 = r14 * r16;
    r57 = r57 * r37;
    r26 = fmaf(r47, r26, r57);
    r26 = r26 + r67;
    r82 = fmaf(r26, r22, r59 * r82);
    r67 = r20 * r19;
    r81 = r11 * r15;
    r81 = r81 * r47;
    r60 = r60 + r81;
    r66 = r12 * r16;
    r60 = fmaf(r37, r66, r60);
    r60 = r60 + r64;
    r64 = r20 * r24;
    r66 = r11 * r18;
    r53 = r12 * r17;
    r53 = r53 * r37;
    r66 = fmaf(r47, r66, r53);
    r66 = r66 + r48;
    r64 = fmaf(r66, r64, r60 * r67);
    r82 = r82 + r64;
    r67 = r27 * r24;
    r67 = fmaf(r60, r29, r26 * r67);
    r48 = r20 * r19;
    r48 = fmaf(r66, r22, r59 * r48);
    r67 = r67 + r48;
    r67 = fmaf(r8, r67, r9 * r82);
    r82 = r12 * r12;
    r83 = r13 * r13;
    r83 = r83 * r4;
    r84 = r82 + r83;
    r75 = r75 + r84;
    r85 = r24 * r69;
    r85 = r85 * r60;
    r86 = r21 * r69;
    r86 = r86 * r59;
    r87 = r85 + r86;
    r67 = fmaf(r32, r35, r67);
    r67 = fmaf(r7, r75, r67);
    r67 = fmaf(r10, r87, r67);
    r87 = r20 * r24;
    r75 = r20 * r28;
    r75 = fmaf(r60, r75, r26 * r87);
    r75 = r75 + r48;
    r48 = r11 * r13;
    r48 = r48 * r27;
    r34 = r34 + r48;
    r34 = fmaf(r7, r34, r10 * r75);
    r83 = r72 + r83;
    r83 = r83 + r78;
    r78 = r66 * r70;
    r85 = r85 + r78;
    r72 = r19 * r27;
    r72 = fmaf(r66, r29, r26 * r72);
    r75 = r20 * r24;
    r60 = fmaf(r60, r22, r59 * r75);
    r72 = r72 + r60;
    r34 = fmaf(r32, r83, r34);
    r34 = fmaf(r8, r85, r34);
    r34 = fmaf(r9, r72, r34);
    r72 = r30 * r34;
    r72 = fmaf(r0, r72, r67 * r68);
    r85 = r67 * r40;
    r83 = r21 * r27;
    r59 = fmaf(r59, r29, r26 * r83);
    r59 = r59 + r64;
    r51 = fmaf(r32, r51, r10 * r59);
    r80 = r41 + r80;
    r41 = r20 * r19;
    r32 = r20 * r28;
    r32 = fmaf(r66, r32, r26 * r41);
    r32 = r32 + r60;
    r78 = r86 + r78;
    r51 = fmaf(r7, r80, r51);
    r51 = fmaf(r8, r32, r51);
    r51 = fmaf(r9, r78, r51);
    r78 = r44 * r51;
    r78 = fmaf(r0, r78, r39 * r85);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r73, r77, r72, r78);
    r85 = r30 * r0;
    r32 = r44 * r0;
    r80 = r19 * r27;
    r86 = r11 * r16;
    r86 = fmaf(r47, r86, r74);
    r86 = r86 + r58;
    r58 = r13 * r17;
    r58 = fmaf(r37, r58, r81);
    r58 = r58 + r62;
    r80 = fmaf(r58, r29, r86 * r80);
    r62 = r20 * r24;
    r5 = r57 + r5;
    r5 = r5 + r65;
    r5 = fmaf(r47, r25, r5);
    r53 = r54 + r53;
    r53 = r53 + r49;
    r53 = fmaf(r15, r63, r53);
    r62 = fmaf(r53, r22, r5 * r62);
    r80 = r80 + r62;
    r63 = r24 * r69;
    r63 = r63 * r53;
    r70 = r58 * r70;
    r49 = r63 + r70;
    r49 = fmaf(r8, r49, r9 * r80);
    r71 = r82 + r71;
    r71 = r71 + r6;
    r6 = r20 * r24;
    r82 = r20 * r28;
    r82 = fmaf(r53, r82, r86 * r6);
    r6 = r20 * r19;
    r6 = fmaf(r58, r22, r5 * r6);
    r82 = r82 + r6;
    r49 = fmaf(r7, r52, r49);
    r49 = fmaf(r31, r71, r49);
    r49 = fmaf(r10, r82, r49);
    r82 = r30 * r49;
    r69 = r21 * r69;
    r69 = r69 * r5;
    r63 = r63 + r69;
    r71 = r20 * r28;
    r22 = fmaf(r86, r22, r5 * r71);
    r71 = r20 * r24;
    r52 = r20 * r19;
    r52 = fmaf(r53, r52, r58 * r71);
    r22 = r22 + r52;
    r22 = fmaf(r9, r22, r10 * r63);
    r48 = r23 + r48;
    r23 = r27 * r24;
    r53 = fmaf(r53, r29, r86 * r23);
    r53 = r53 + r6;
    r22 = fmaf(r31, r48, r22);
    r22 = fmaf(r7, r42, r22);
    r22 = fmaf(r8, r53, r22);
    r82 = fmaf(r22, r68, r0 * r82);
    r70 = r69 + r70;
    r69 = r20 * r19;
    r53 = r20 * r28;
    r53 = fmaf(r58, r53, r86 * r69);
    r53 = r53 + r62;
    r53 = fmaf(r8, r53, r9 * r70);
    r8 = r21 * r27;
    r29 = fmaf(r5, r29, r86 * r8);
    r29 = r29 + r52;
    r55 = r50 + r55;
    r43 = r76 + r43;
    r43 = r43 + r84;
    r53 = fmaf(r10, r29, r53);
    r53 = fmaf(r31, r55, r53);
    r53 = fmaf(r7, r43, r53);
    r43 = r44 * r53;
    r7 = r22 * r40;
    r7 = fmaf(r39, r7, r0 * r43);
    WriteIdx4<1024, float, float, float4>(out_sensor_from_rig_jac,
                                          4 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r82, r7, r85, r32);
    r32 = r40 * r39;
    WriteIdx2<1024, float, float, float2>(out_sensor_from_rig_jac,
                                          8 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r68, r32);
    r32 = r4 * r3;
    r85 = r4 * r2;
    r85 = fmaf(r73, r85, r77 * r32);
    r32 = r4 * r2;
    r43 = r4 * r3;
    r43 = fmaf(r78, r43, r72 * r32);
    r32 = r4 * r3;
    r55 = r4 * r2;
    r55 = fmaf(r82, r55, r7 * r32);
    r32 = r4 * r2;
    r32 = r32 * r0;
    r31 = r30 * r32;
    WriteSum4<float, float>((float *)inout_shared, r85, r43, r55, r31);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r31 = r44 * r4;
    r31 = r31 * r3;
    r31 = r31 * r0;
    r55 = r3 * r79;
    r43 = r2 * r79;
    r43 = fmaf(r38, r43, r39 * r55);
    WriteSum2<float, float>((float *)inout_shared, r31, r43);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r43 = r30 * r30;
    r43 = r43 * r79;
    r31 = fmaf(r77, r77, r73 * r73);
    r55 = fmaf(r72, r72, r78 * r78);
    r85 = fmaf(r7, r7, r82 * r82);
    WriteSum4<float, float>((float *)inout_shared, r31, r55, r85, r43);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r43 = r44 * r44;
    r43 = r43 * r79;
    r85 = r30 * r45;
    r36 = r46 * r36;
    r46 = r46 * r36;
    r46 = 1.0 / r46;
    r85 = r85 * r46;
    r55 = r1 * r46;
    r31 = r44 * r39;
    r55 = fmaf(r31, r55, r38 * r85);
    WriteSum2<float, float>((float *)inout_shared, r43, r55);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r55 = fmaf(r77, r78, r73 * r72);
    r43 = fmaf(r77, r7, r73 * r82);
    r85 = r30 * r73;
    r85 = r85 * r0;
    r29 = r44 * r77;
    r29 = r29 * r0;
    WriteSum4<float, float>((float *)inout_shared, r55, r43, r85, r29);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r29 = fmaf(r78, r7, r72 * r82);
    r85 = r30 * r72;
    r85 = r85 * r0;
    r43 = r44 * r78;
    r43 = r43 * r0;
    r55 = r77 * r40;
    r73 = fmaf(r73, r68, r39 * r55);
    WriteSum4<float, float>((float *)inout_shared, r73, r29, r85, r43);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r43 = r30 * r82;
    r43 = r43 * r0;
    r85 = r44 * r7;
    r85 = r85 * r0;
    r29 = r78 * r40;
    r72 = fmaf(r72, r68, r39 * r29);
    r29 = r7 * r40;
    r68 = fmaf(r82, r68, r39 * r29);
    WriteSum4<float, float>((float *)inout_shared, r72, r43, r85, r68);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r68 = 0.00000000000000000e+00;
    r85 = r30 * r4;
    r36 = 1.0 / r36;
    r85 = r85 * r36;
    r85 = r85 * r38;
    r36 = r4 * r36;
    r36 = r36 * r31;
    WriteSum3<float, float>((float *)inout_shared, r68, r85, r36);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r36 = r45 * r0;
    r85 = r1 * r0;
    WriteIdx2<1024, float, float, float2>(out_focal_jac,
                                          0 * out_focal_jac_num_alloc,
                                          global_thread_idx, r36, r85);
    r32 = r45 * r32;
    r85 = r4 * r1;
    r85 = r85 * r3;
    r85 = r85 * r0;
    WriteSum2<float, float>((float *)inout_shared, r32, r85);
  };
  FlushSumShared<2, float>(out_focal_njtr, 0 * out_focal_njtr_num_alloc,
                           focal_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r85 = r45 * r45;
    r85 = r85 * r79;
    r32 = r1 * r1;
    r32 = r32 * r79;
    WriteSum2<float, float>((float *)inout_shared, r85, r32);
  };
  FlushSumShared<2, float>(out_focal_precond_diag,
                           0 * out_focal_precond_diag_num_alloc,
                           focal_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void PinholeRigSplitFixedPoseFixedPrincipalPointFixedPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *focal,
    unsigned int focal_num_alloc, SharedIndex *focal_indices, float *pixel,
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
    float *out_focal_jac, unsigned int out_focal_jac_num_alloc,
    float *const out_focal_njtr, unsigned int out_focal_njtr_num_alloc,
    float *const out_focal_precond_diag,
    unsigned int out_focal_precond_diag_num_alloc,
    float *const out_focal_precond_tril,
    unsigned int out_focal_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  PinholeRigSplitFixedPoseFixedPrincipalPointFixedPointResJacFirstKernel<<<
      n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, sensor_from_rig_indices,
      focal, focal_num_alloc, focal_indices, pixel, pixel_num_alloc, pose,
      pose_num_alloc, principal_point, principal_point_num_alloc, point,
      point_num_alloc, out_res, out_res_num_alloc, out_rTr,
      out_sensor_from_rig_jac, out_sensor_from_rig_jac_num_alloc,
      out_sensor_from_rig_njtr, out_sensor_from_rig_njtr_num_alloc,
      out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, out_focal_jac,
      out_focal_jac_num_alloc, out_focal_njtr, out_focal_njtr_num_alloc,
      out_focal_precond_diag, out_focal_precond_diag_num_alloc,
      out_focal_precond_tril, out_focal_precond_tril_num_alloc, problem_size);
}

} // namespace caspar