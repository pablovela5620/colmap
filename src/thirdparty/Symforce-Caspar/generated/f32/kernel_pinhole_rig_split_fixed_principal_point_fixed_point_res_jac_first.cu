#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_pinhole_rig_split_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeRigSplitFixedPrincipalPointFixedPointResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *focal,
        unsigned int focal_num_alloc, SharedIndex *focal_indices, float *pixel,
        unsigned int pixel_num_alloc, float *principal_point,
        unsigned int principal_point_num_alloc, float *point,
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
        float *out_focal_jac, unsigned int out_focal_jac_num_alloc,
        float *const out_focal_njtr, unsigned int out_focal_njtr_num_alloc,
        float *const out_focal_precond_diag,
        unsigned int out_focal_precond_diag_num_alloc,
        float *const out_focal_precond_tril,
        unsigned int out_focal_precond_tril_num_alloc, size_t problem_size) {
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
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90,
      r91, r92, r93, r94, r95, r96, r97, r98, r99, r100, r101, r102, r103, r104,
      r105, r106, r107, r108, r109;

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
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r11, r12, r13,
                       r14);
  };
  __syncthreads();
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r15,
                       r16, r17, r18);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r19 = fmaf(r12, r15, r13 * r18);
    r20 = r11 * r16;
    r19 = fmaf(r4, r20, r19);
    r19 = fmaf(r14, r17, r19);
    r20 = 2.00000000000000000e+00;
    r21 = fmaf(r14, r15, r11 * r18);
    r22 = r12 * r17;
    r21 = fmaf(r4, r22, r21);
    r21 = fmaf(r13, r16, r21);
    r22 = r20 * r21;
    r23 = r19 * r22;
    r24 = r13 * r15;
    r24 = fmaf(r4, r24, r12 * r18);
    r25 = r14 * r16;
    r26 = r11 * r17;
    r24 = r24 + r25;
    r24 = r24 + r26;
    r27 = -2.00000000000000000e+00;
    r28 = fmaf(r12, r16, r11 * r15);
    r28 = fmaf(r13, r17, r28);
    r28 = fmaf(r4, r28, r14 * r18);
    r29 = r27 * r28;
    r30 = fmaf(r24, r29, r23);
    r30 = fmaf(r8, r30, r7);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r7, r31, r32);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r33 = r15 * r17;
    r33 = r33 * r20;
    r34 = r16 * r18;
    r34 = r34 * r27;
    r35 = r33 + r34;
    r36 = r15 * r15;
    r37 = r27 * r36;
    r38 = 1.00000000000000000e+00;
    r39 = r16 * r16;
    r39 = fmaf(r27, r39, r38);
    r40 = r37 + r39;
    r41 = r16 * r17;
    r41 = r41 * r20;
    r42 = r15 * r18;
    r42 = r42 * r20;
    r43 = r41 + r42;
    r44 = r20 * r19;
    r44 = r44 * r24;
    r45 = fmaf(r28, r22, r44);
    r46 = r27 * r24;
    r46 = r46 * r24;
    r47 = r38 + r46;
    r48 = r21 * r21;
    r48 = r48 * r27;
    r47 = r47 + r48;
    r30 = fmaf(r7, r35, r30);
    r30 = fmaf(r32, r40, r30);
    r30 = fmaf(r31, r43, r30);
    r30 = fmaf(r9, r45, r30);
    r30 = fmaf(r10, r47, r30);
    r47 = copysign(1.0, r30);
    r47 = fmaf(r0, r47, r30);
    r0 = 1.0 / r47;
  };
  LoadShared<2, float, float>(focal, 0 * focal_num_alloc, focal_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_indices_loc[threadIdx.x].target, r30, r45);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r46 = r38 + r46;
    r49 = r19 * r19;
    r49 = r49 * r27;
    r46 = r46 + r49;
    r46 = fmaf(r8, r46, r5);
    r5 = r24 * r22;
    r50 = fmaf(r19, r29, r5);
    r51 = r20 * r24;
    r51 = fmaf(r28, r51, r23);
    r23 = r16 * r18;
    r23 = r23 * r20;
    r33 = r33 + r23;
    r52 = r17 * r18;
    r52 = r52 * r27;
    r53 = r15 * r16;
    r53 = r53 * r20;
    r54 = r52 + r53;
    r55 = r17 * r17;
    r55 = r55 * r27;
    r39 = r55 + r39;
    r46 = fmaf(r9, r50, r46);
    r46 = fmaf(r10, r51, r46);
    r46 = fmaf(r32, r33, r46);
    r46 = fmaf(r31, r54, r46);
    r46 = fmaf(r7, r39, r46);
    r51 = r30 * r46;
    r2 = fmaf(r0, r51, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r20 * r19;
    r1 = fmaf(r28, r1, r5);
    r1 = fmaf(r8, r1, r6);
    r6 = r17 * r18;
    r6 = r6 * r20;
    r53 = r53 + r6;
    r55 = r38 + r55;
    r55 = r55 + r37;
    r37 = r15 * r18;
    r37 = r37 * r27;
    r41 = r41 + r37;
    r44 = fmaf(r21, r29, r44);
    r49 = r38 + r49;
    r49 = r49 + r48;
    r1 = fmaf(r7, r53, r1);
    r1 = fmaf(r31, r55, r1);
    r1 = fmaf(r32, r41, r1);
    r1 = fmaf(r10, r44, r1);
    r1 = fmaf(r9, r49, r1);
    r49 = r45 * r1;
    r3 = fmaf(r0, r49, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r44 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r44 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r44 = r20 * r28;
    r48 = r14 * r17;
    r38 = 5.00000000000000000e-01;
    r48 = r48 * r38;
    r5 = r13 * r38;
    r50 = r18 * r5;
    r56 = r48 + r50;
    r57 = r12 * r15;
    r58 = r11 * r16;
    r59 = -5.00000000000000000e-01;
    r58 = r58 * r59;
    r57 = fmaf(r38, r57, r58);
    r56 = r56 + r57;
    r60 = r13 * r16;
    r60 = r60 * r59;
    r61 = r12 * r17;
    r61 = fmaf(r38, r61, r60);
    r62 = r11 * r18;
    r62 = r62 * r59;
    r63 = r14 * r15;
    r63 = r63 * r59;
    r64 = r62 + r63;
    r61 = r61 + r64;
    r65 = r24 * r61;
    r44 = fmaf(r20, r65, r56 * r44);
    r66 = r20 * r19;
    r67 = r13 * r17;
    r67 = r67 * r59;
    r68 = r12 * r59;
    r69 = r16 * r68;
    r70 = r67 + r69;
    r71 = r14 * r18;
    r71 = r71 * r38;
    r72 = r11 * r15;
    r72 = fmaf(r59, r72, r71);
    r70 = r70 + r72;
    r66 = r66 * r70;
    r73 = r59 * r26;
    r74 = fmaf(r15, r5, r73);
    r75 = r18 * r68;
    r76 = r59 * r25;
    r77 = r75 + r76;
    r74 = r74 + r77;
    r78 = fmaf(r74, r22, r66);
    r44 = r44 + r78;
    r79 = r20 * r24;
    r79 = r79 * r70;
    r80 = r19 * r27;
    r80 = fmaf(r61, r80, r79);
    r81 = r56 * r22;
    r80 = r80 + r81;
    r80 = fmaf(r74, r29, r80);
    r80 = fmaf(r9, r80, r10 * r44);
    r44 = r24 * r56;
    r82 = -4.00000000000000000e+00;
    r44 = r44 * r82;
    r83 = r19 * r82;
    r84 = r74 * r83;
    r85 = r44 + r84;
    r80 = fmaf(r8, r85, r80);
    r85 = r30 * r80;
    r86 = r20 * r24;
    r86 = r86 * r74;
    r87 = r20 * r19;
    r87 = fmaf(r56, r87, r86);
    r88 = r20 * r28;
    r88 = r88 * r70;
    r89 = r61 * r22;
    r90 = r88 + r89;
    r91 = r87 + r90;
    r56 = fmaf(r56, r29, r27 * r65);
    r56 = r56 + r78;
    r56 = fmaf(r8, r56, r9 * r91);
    r91 = r21 * r70;
    r91 = r91 * r82;
    r44 = r44 + r91;
    r56 = fmaf(r10, r44, r56);
    r44 = r30 * r4;
    r92 = r47 * r47;
    r93 = 1.0 / r92;
    r44 = r44 * r46;
    r44 = r44 * r93;
    r85 = fmaf(r56, r44, r0 * r85);
    r94 = r4 * r93;
    r95 = r56 * r94;
    r96 = r21 * r27;
    r97 = r70 * r29;
    r96 = fmaf(r61, r96, r97);
    r96 = r96 + r87;
    r84 = r91 + r84;
    r84 = fmaf(r9, r84, r10 * r96);
    r96 = r20 * r28;
    r96 = fmaf(r74, r96, r81);
    r81 = r20 * r19;
    r81 = fmaf(r61, r81, r79);
    r96 = r96 + r81;
    r84 = fmaf(r8, r96, r84);
    r96 = r45 * r84;
    r96 = fmaf(r0, r96, r49 * r95);
    r95 = r27 * r24;
    r95 = fmaf(r74, r95, r97);
    r79 = r20 * r19;
    r91 = r11 * r16;
    r87 = r15 * r68;
    r91 = fmaf(r38, r91, r87);
    r98 = r13 * r18;
    r98 = r98 * r59;
    r99 = r14 * r17;
    r99 = r99 * r59;
    r100 = r98 + r99;
    r91 = r91 + r100;
    r79 = r79 * r91;
    r14 = r14 * r15;
    r14 = r14 * r38;
    r101 = r16 * r5;
    r102 = r14 + r101;
    r103 = r11 * r18;
    r68 = r17 * r68;
    r103 = fmaf(r38, r103, r68);
    r102 = r102 + r103;
    r104 = fmaf(r102, r22, r79);
    r95 = r95 + r104;
    r105 = r20 * r24;
    r105 = r105 * r102;
    r106 = r20 * r28;
    r106 = fmaf(r91, r106, r105);
    r106 = r106 + r78;
    r106 = fmaf(r9, r106, r8 * r95);
    r95 = r24 * r70;
    r95 = r95 * r82;
    r78 = r21 * r82;
    r78 = r78 * r91;
    r107 = r95 + r78;
    r106 = fmaf(r10, r107, r106);
    r88 = r86 + r88;
    r88 = r88 + r104;
    r104 = r102 * r83;
    r95 = r95 + r104;
    r95 = fmaf(r8, r95, r10 * r88);
    r88 = r19 * r27;
    r88 = fmaf(r102, r29, r74 * r88);
    r86 = r20 * r24;
    r107 = r70 * r22;
    r86 = fmaf(r91, r86, r107);
    r88 = r88 + r86;
    r95 = fmaf(r9, r88, r95);
    r88 = r30 * r95;
    r88 = fmaf(r0, r88, r106 * r44);
    r108 = r106 * r94;
    r105 = r66 + r105;
    r66 = r21 * r27;
    r105 = fmaf(r74, r66, r105);
    r105 = fmaf(r91, r29, r105);
    r66 = r20 * r19;
    r109 = r20 * r28;
    r109 = fmaf(r102, r109, r74 * r66);
    r109 = r109 + r86;
    r109 = fmaf(r8, r109, r10 * r105);
    r104 = r78 + r104;
    r109 = fmaf(r9, r104, r109);
    r104 = r45 * r109;
    r104 = fmaf(r0, r104, r49 * r108);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r85, r96,
        r88, r104);
    r108 = r21 * r82;
    r25 = r38 * r25;
    r26 = r38 * r26;
    r78 = r25 + r26;
    r105 = r12 * r18;
    r66 = r13 * r15;
    r66 = r66 * r59;
    r105 = fmaf(r38, r105, r66);
    r78 = r78 + r105;
    r108 = r108 * r78;
    r65 = r82 * r65;
    r59 = r108 + r65;
    r102 = r20 * r19;
    r102 = r102 * r78;
    r74 = r27 * r24;
    r74 = fmaf(r91, r74, r102);
    r74 = r74 + r107;
    r74 = fmaf(r61, r29, r74);
    r74 = fmaf(r8, r74, r10 * r59);
    r59 = r20 * r28;
    r59 = fmaf(r91, r22, r78 * r59);
    r59 = r59 + r81;
    r74 = fmaf(r9, r59, r74);
    r59 = r20 * r24;
    r59 = r59 * r78;
    r107 = r19 * r27;
    r107 = fmaf(r91, r107, r59);
    r107 = r107 + r89;
    r107 = r107 + r97;
    r70 = r70 * r83;
    r65 = r65 + r70;
    r65 = fmaf(r8, r65, r9 * r107);
    r107 = r20 * r28;
    r107 = fmaf(r61, r107, r102);
    r107 = r107 + r86;
    r65 = fmaf(r10, r107, r65);
    r107 = r30 * r65;
    r107 = fmaf(r0, r107, r74 * r44);
    r59 = r79 + r59;
    r59 = r59 + r90;
    r90 = r21 * r27;
    r78 = fmaf(r78, r29, r91 * r90);
    r78 = r78 + r81;
    r78 = fmaf(r10, r78, r8 * r59);
    r70 = r108 + r70;
    r78 = fmaf(r9, r70, r78);
    r70 = r45 * r78;
    r108 = r74 * r94;
    r108 = fmaf(r49, r108, r0 * r70);
    r70 = r30 * r39;
    r70 = fmaf(r35, r44, r0 * r70);
    r59 = r45 * r53;
    r81 = r35 * r94;
    r81 = fmaf(r49, r81, r0 * r59);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r107, r108,
        r70, r81);
    r59 = r30 * r54;
    r59 = fmaf(r0, r59, r43 * r44);
    r90 = r43 * r94;
    r91 = r45 * r55;
    r91 = fmaf(r0, r91, r49 * r90);
    r90 = r30 * r33;
    r90 = fmaf(r40, r44, r0 * r90);
    r79 = r45 * r41;
    r86 = r40 * r94;
    r86 = fmaf(r49, r86, r0 * r79);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r59, r91,
        r90, r86);
    r79 = r4 * r3;
    r102 = r4 * r2;
    r102 = fmaf(r85, r102, r96 * r79);
    r79 = r4 * r2;
    r61 = r4 * r3;
    r61 = fmaf(r104, r61, r88 * r79);
    r79 = r4 * r2;
    r97 = r4 * r3;
    r97 = fmaf(r108, r97, r107 * r79);
    r79 = r4 * r2;
    r89 = r4 * r3;
    r89 = fmaf(r81, r89, r70 * r79);
    WriteSum4<float, float>((float *)inout_shared, r102, r61, r97, r89);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r89 = r4 * r2;
    r97 = r4 * r3;
    r97 = fmaf(r91, r97, r59 * r89);
    r89 = r4 * r3;
    r61 = r4 * r2;
    r61 = fmaf(r90, r61, r86 * r89);
    WriteSum2<float, float>((float *)inout_shared, r97, r61);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r61 = fmaf(r85, r85, r96 * r96);
    r97 = fmaf(r104, r104, r88 * r88);
    r89 = fmaf(r108, r108, r107 * r107);
    r102 = fmaf(r81, r81, r70 * r70);
    WriteSum4<float, float>((float *)inout_shared, r61, r97, r89, r102);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r102 = fmaf(r91, r91, r59 * r59);
    r89 = fmaf(r90, r90, r86 * r86);
    WriteSum2<float, float>((float *)inout_shared, r102, r89);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r89 = fmaf(r85, r88, r96 * r104);
    r102 = fmaf(r85, r107, r96 * r108);
    r97 = fmaf(r96, r81, r85 * r70);
    r61 = fmaf(r85, r59, r96 * r91);
    WriteSum4<float, float>((float *)inout_shared, r89, r102, r97, r61);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r96 = fmaf(r96, r86, r85 * r90);
    r85 = fmaf(r88, r107, r104 * r108);
    r61 = fmaf(r104, r81, r88 * r70);
    r97 = fmaf(r88, r59, r104 * r91);
    WriteSum4<float, float>((float *)inout_shared, r96, r85, r61, r97);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r104 = fmaf(r104, r86, r88 * r90);
    r88 = fmaf(r107, r70, r108 * r81);
    r97 = fmaf(r108, r91, r107 * r59);
    r107 = fmaf(r107, r90, r108 * r86);
    WriteSum4<float, float>((float *)inout_shared, r104, r88, r97, r107);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r107 = fmaf(r70, r59, r81 * r91);
    r70 = fmaf(r70, r90, r81 * r86);
    r86 = fmaf(r91, r86, r59 * r90);
    WriteSum3<float, float>((float *)inout_shared, r107, r70, r86);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r86 = r20 * r24;
    r101 = r101 + r68;
    r101 = r101 + r64;
    r64 = r20 * r28;
    r48 = r58 + r48;
    r48 = r48 + r98;
    r48 = r48 + r87;
    r64 = fmaf(r48, r64, r101 * r86);
    r86 = r20 * r19;
    r98 = r12 * r16;
    r98 = r98 * r38;
    r5 = r17 * r5;
    r70 = r98 + r5;
    r70 = r70 + r72;
    r76 = r76 + r73;
    r76 = r76 + r105;
    r86 = fmaf(r76, r22, r70 * r86);
    r64 = r64 + r86;
    r64 = fmaf(r31, r33, r10 * r64);
    r105 = r15 * r16;
    r105 = r105 * r27;
    r6 = r6 + r105;
    r72 = r24 * r82;
    r72 = r72 * r48;
    r107 = r76 * r83;
    r91 = r72 + r107;
    r90 = r19 * r27;
    r90 = fmaf(r76, r29, r101 * r90);
    r59 = r20 * r24;
    r59 = fmaf(r48, r22, r70 * r59);
    r90 = r90 + r59;
    r64 = fmaf(r32, r6, r64);
    r64 = fmaf(r8, r91, r64);
    r64 = fmaf(r9, r90, r64);
    r90 = r30 * r64;
    r91 = r20 * r28;
    r91 = fmaf(r101, r22, r70 * r91);
    r6 = r20 * r24;
    r81 = r20 * r19;
    r81 = fmaf(r48, r81, r76 * r6);
    r91 = r91 + r81;
    r6 = r27 * r24;
    r48 = fmaf(r48, r29, r101 * r6);
    r48 = r48 + r86;
    r48 = fmaf(r8, r48, r9 * r91);
    r91 = r17 * r17;
    r86 = r4 * r36;
    r6 = r91 + r86;
    r97 = r18 * r18;
    r88 = r16 * r16;
    r88 = r88 * r4;
    r104 = r97 + r88;
    r108 = r6 + r104;
    r61 = r16 * r17;
    r61 = r61 * r27;
    r37 = r37 + r61;
    r85 = r21 * r82;
    r85 = r85 * r70;
    r72 = r72 + r85;
    r48 = fmaf(r31, r108, r48);
    r48 = fmaf(r32, r37, r48);
    r48 = fmaf(r10, r72, r48);
    r90 = fmaf(r48, r44, r0 * r90);
    r107 = r85 + r107;
    r85 = r21 * r27;
    r70 = fmaf(r70, r29, r101 * r85);
    r70 = r70 + r81;
    r70 = fmaf(r10, r70, r9 * r107);
    r88 = r91 + r88;
    r91 = r4 * r97;
    r107 = r36 + r91;
    r88 = r88 + r107;
    r81 = r20 * r19;
    r85 = r20 * r28;
    r85 = fmaf(r76, r85, r101 * r81);
    r85 = r85 + r59;
    r70 = fmaf(r32, r88, r70);
    r70 = fmaf(r31, r41, r70);
    r70 = fmaf(r8, r85, r70);
    r85 = r45 * r70;
    r88 = r48 * r94;
    r88 = fmaf(r49, r88, r0 * r85);
    r85 = r20 * r28;
    r99 = r58 + r99;
    r99 = r99 + r50;
    r99 = r99 + r87;
    r26 = r66 + r26;
    r26 = r26 + r77;
    r85 = fmaf(r26, r22, r99 * r85);
    r77 = r20 * r19;
    r87 = r11 * r15;
    r87 = r87 * r38;
    r38 = r71 + r87;
    r38 = r38 + r69;
    r38 = r38 + r5;
    r5 = r20 * r24;
    r62 = r62 + r60;
    r62 = r62 + r14;
    r62 = r62 + r68;
    r5 = fmaf(r62, r5, r38 * r77);
    r85 = r85 + r5;
    r77 = r27 * r24;
    r77 = fmaf(r38, r29, r26 * r77);
    r68 = r20 * r19;
    r68 = fmaf(r62, r22, r99 * r68);
    r77 = r77 + r68;
    r77 = fmaf(r8, r77, r9 * r85);
    r85 = r16 * r16;
    r14 = r17 * r17;
    r14 = r14 * r4;
    r69 = r85 + r14;
    r107 = r107 + r69;
    r50 = r24 * r82;
    r50 = r50 * r38;
    r58 = r21 * r82;
    r58 = r58 * r99;
    r59 = r50 + r58;
    r77 = fmaf(r32, r35, r77);
    r77 = fmaf(r7, r107, r77);
    r77 = fmaf(r10, r59, r77);
    r59 = r20 * r24;
    r107 = r20 * r28;
    r107 = fmaf(r38, r107, r26 * r59);
    r107 = r107 + r68;
    r68 = r15 * r17;
    r68 = r68 * r27;
    r34 = r34 + r68;
    r34 = fmaf(r7, r34, r10 * r107);
    r14 = r36 + r14;
    r14 = r14 + r104;
    r104 = r62 * r83;
    r50 = r50 + r104;
    r36 = r19 * r27;
    r36 = fmaf(r62, r29, r26 * r36);
    r107 = r20 * r24;
    r38 = fmaf(r38, r22, r99 * r107);
    r36 = r36 + r38;
    r34 = fmaf(r32, r14, r34);
    r34 = fmaf(r8, r50, r34);
    r34 = fmaf(r9, r36, r34);
    r36 = r30 * r34;
    r36 = fmaf(r0, r36, r77 * r44);
    r50 = r77 * r94;
    r14 = r21 * r27;
    r99 = fmaf(r99, r29, r26 * r14);
    r99 = r99 + r5;
    r32 = fmaf(r32, r53, r10 * r99);
    r61 = r42 + r61;
    r42 = r20 * r19;
    r99 = r20 * r28;
    r99 = fmaf(r62, r99, r26 * r42);
    r99 = r99 + r38;
    r104 = r58 + r104;
    r32 = fmaf(r7, r61, r32);
    r32 = fmaf(r8, r99, r32);
    r32 = fmaf(r9, r104, r32);
    r104 = r45 * r32;
    r104 = fmaf(r0, r104, r49 * r50);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r90, r88, r36, r104);
    r50 = r30 * r0;
    r99 = r45 * r0;
    r61 = r19 * r27;
    r100 = r57 + r100;
    r67 = r71 + r67;
    r67 = r67 + r98;
    r67 = r67 + r87;
    r61 = fmaf(r67, r29, r100 * r61);
    r87 = r20 * r24;
    r75 = r66 + r75;
    r75 = r75 + r73;
    r75 = r75 + r25;
    r60 = r63 + r60;
    r60 = r60 + r103;
    r87 = fmaf(r60, r22, r75 * r87);
    r61 = r61 + r87;
    r103 = r24 * r82;
    r103 = r103 * r60;
    r83 = r67 * r83;
    r63 = r103 + r83;
    r63 = fmaf(r8, r63, r9 * r61);
    r91 = r85 + r91;
    r91 = r91 + r6;
    r6 = r20 * r24;
    r85 = r20 * r28;
    r85 = fmaf(r60, r85, r100 * r6);
    r6 = r20 * r19;
    r6 = fmaf(r67, r22, r75 * r6);
    r85 = r85 + r6;
    r63 = fmaf(r7, r54, r63);
    r63 = fmaf(r31, r91, r63);
    r63 = fmaf(r10, r85, r63);
    r85 = r30 * r63;
    r82 = r21 * r82;
    r82 = r82 * r75;
    r103 = r103 + r82;
    r91 = r20 * r28;
    r22 = fmaf(r100, r22, r75 * r91);
    r91 = r20 * r24;
    r61 = r20 * r19;
    r61 = fmaf(r60, r61, r67 * r91);
    r22 = r22 + r61;
    r22 = fmaf(r9, r22, r10 * r103);
    r68 = r23 + r68;
    r23 = r27 * r24;
    r60 = fmaf(r60, r29, r100 * r23);
    r60 = r60 + r6;
    r22 = fmaf(r31, r68, r22);
    r22 = fmaf(r7, r43, r22);
    r22 = fmaf(r8, r60, r22);
    r85 = fmaf(r22, r44, r0 * r85);
    r83 = r82 + r83;
    r82 = r20 * r19;
    r60 = r20 * r28;
    r60 = fmaf(r67, r60, r100 * r82);
    r60 = r60 + r87;
    r60 = fmaf(r8, r60, r9 * r83);
    r8 = r21 * r27;
    r29 = fmaf(r75, r29, r100 * r8);
    r29 = r29 + r61;
    r105 = r52 + r105;
    r86 = r97 + r86;
    r86 = r86 + r69;
    r60 = fmaf(r10, r29, r60);
    r60 = fmaf(r31, r105, r60);
    r60 = fmaf(r7, r86, r60);
    r86 = r45 * r60;
    r7 = r22 * r94;
    r7 = fmaf(r49, r7, r0 * r86);
    WriteIdx4<1024, float, float, float4>(out_sensor_from_rig_jac,
                                          4 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r85, r7, r50, r99);
    r99 = r94 * r49;
    WriteIdx2<1024, float, float, float2>(out_sensor_from_rig_jac,
                                          8 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r44, r99);
    r99 = r4 * r3;
    r50 = r4 * r2;
    r50 = fmaf(r90, r50, r88 * r99);
    r99 = r4 * r2;
    r86 = r4 * r3;
    r86 = fmaf(r104, r86, r36 * r99);
    r99 = r4 * r3;
    r105 = r4 * r2;
    r105 = fmaf(r85, r105, r7 * r99);
    r99 = r4 * r2;
    r99 = r99 * r0;
    r31 = r30 * r99;
    WriteSum4<float, float>((float *)inout_shared, r50, r86, r105, r31);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r31 = r45 * r4;
    r31 = r31 * r3;
    r31 = r31 * r0;
    r105 = r3 * r93;
    r86 = r2 * r93;
    r86 = fmaf(r51, r86, r49 * r105);
    WriteSum2<float, float>((float *)inout_shared, r31, r86);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r86 = r30 * r30;
    r86 = r86 * r93;
    r31 = fmaf(r88, r88, r90 * r90);
    r105 = fmaf(r36, r36, r104 * r104);
    r50 = fmaf(r7, r7, r85 * r85);
    WriteSum4<float, float>((float *)inout_shared, r31, r105, r50, r86);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r86 = r45 * r45;
    r86 = r86 * r93;
    r50 = r30 * r46;
    r92 = r47 * r92;
    r47 = r47 * r92;
    r47 = 1.0 / r47;
    r50 = r50 * r47;
    r105 = r1 * r47;
    r31 = r45 * r49;
    r105 = fmaf(r31, r105, r51 * r50);
    WriteSum2<float, float>((float *)inout_shared, r86, r105);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r105 = fmaf(r88, r104, r90 * r36);
    r86 = fmaf(r88, r7, r90 * r85);
    r50 = r30 * r90;
    r50 = r50 * r0;
    r29 = r45 * r88;
    r29 = r29 * r0;
    WriteSum4<float, float>((float *)inout_shared, r105, r86, r50, r29);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r29 = fmaf(r104, r7, r36 * r85);
    r50 = r30 * r36;
    r50 = r50 * r0;
    r86 = r45 * r104;
    r86 = r86 * r0;
    r105 = r88 * r94;
    r90 = fmaf(r90, r44, r49 * r105);
    WriteSum4<float, float>((float *)inout_shared, r90, r29, r50, r86);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r86 = r30 * r85;
    r86 = r86 * r0;
    r50 = r45 * r7;
    r50 = r50 * r0;
    r29 = r104 * r94;
    r36 = fmaf(r36, r44, r49 * r29);
    r29 = r7 * r94;
    r44 = fmaf(r85, r44, r49 * r29);
    WriteSum4<float, float>((float *)inout_shared, r36, r86, r50, r44);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r44 = 0.00000000000000000e+00;
    r50 = r30 * r4;
    r92 = 1.0 / r92;
    r50 = r50 * r92;
    r50 = r50 * r51;
    r92 = r4 * r92;
    r92 = r92 * r31;
    WriteSum3<float, float>((float *)inout_shared, r44, r50, r92);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r92 = r46 * r0;
    r50 = r1 * r0;
    WriteIdx2<1024, float, float, float2>(out_focal_jac,
                                          0 * out_focal_jac_num_alloc,
                                          global_thread_idx, r92, r50);
    r99 = r46 * r99;
    r50 = r4 * r1;
    r50 = r50 * r3;
    r50 = r50 * r0;
    WriteSum2<float, float>((float *)inout_shared, r99, r50);
  };
  FlushSumShared<2, float>(out_focal_njtr, 0 * out_focal_njtr_num_alloc,
                           focal_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r50 = r46 * r46;
    r50 = r50 * r93;
    r99 = r1 * r1;
    r99 = r99 * r93;
    WriteSum2<float, float>((float *)inout_shared, r50, r99);
  };
  FlushSumShared<2, float>(out_focal_precond_diag,
                           0 * out_focal_precond_diag_num_alloc,
                           focal_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void PinholeRigSplitFixedPrincipalPointFixedPointResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *focal,
    unsigned int focal_num_alloc, SharedIndex *focal_indices, float *pixel,
    unsigned int pixel_num_alloc, float *principal_point,
    unsigned int principal_point_num_alloc, float *point,
    unsigned int point_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr, float *out_pose_jac,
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
  PinholeRigSplitFixedPrincipalPointFixedPointResJacFirstKernel<<<n_blocks,
                                                                  1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, sensor_from_rig_indices, focal,
      focal_num_alloc, focal_indices, pixel, pixel_num_alloc, principal_point,
      principal_point_num_alloc, point, point_num_alloc, out_res,
      out_res_num_alloc, out_rTr, out_pose_jac, out_pose_jac_num_alloc,
      out_pose_njtr, out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, out_sensor_from_rig_jac,
      out_sensor_from_rig_jac_num_alloc, out_sensor_from_rig_njtr,
      out_sensor_from_rig_njtr_num_alloc, out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, out_focal_jac,
      out_focal_jac_num_alloc, out_focal_njtr, out_focal_njtr_num_alloc,
      out_focal_precond_diag, out_focal_precond_diag_num_alloc,
      out_focal_precond_tril, out_focal_precond_tril_num_alloc, problem_size);
}

} // namespace caspar