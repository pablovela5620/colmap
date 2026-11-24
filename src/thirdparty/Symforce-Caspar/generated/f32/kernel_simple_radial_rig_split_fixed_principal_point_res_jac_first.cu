#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_rig_split_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialRigSplitFixedPrincipalPointResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc,
        SharedIndex *focal_and_extra_indices, float *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *principal_point,
        unsigned int principal_point_num_alloc, float *out_res,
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
        float *out_focal_and_extra_jac,
        unsigned int out_focal_and_extra_jac_num_alloc,
        float *const out_focal_and_extra_njtr,
        unsigned int out_focal_and_extra_njtr_num_alloc,
        float *const out_focal_and_extra_precond_diag,
        unsigned int out_focal_and_extra_precond_diag_num_alloc,
        float *const out_focal_and_extra_precond_tril,
        unsigned int out_focal_and_extra_precond_tril_num_alloc,
        float *out_point_jac, unsigned int out_point_jac_num_alloc,
        float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
        float *const out_point_precond_diag,
        unsigned int out_point_precond_diag_num_alloc,
        float *const out_point_precond_tril,
        unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {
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
  __shared__ SharedIndex focal_and_extra_indices_loc[1024];
  focal_and_extra_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? focal_and_extra_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});
  __shared__ SharedIndex point_indices_loc[1024];
  point_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? point_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75,
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90,
      r91, r92, r93, r94, r95, r96, r97, r98, r99, r100, r101, r102, r103, r104,
      r105, r106, r107, r108, r109, r110, r111, r112, r113, r114, r115, r116,
      r117, r118, r119, r120, r121, r122, r123, r124, r125, r126, r127, r128;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(principal_point,
                                         0 * principal_point_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r2 = fmaf(r2, r4, r0);
  };
  LoadShared<3, float, float>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r0, r5,
                       r6);
  };
  __syncthreads();
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r7, r8, r9);
  };
  __syncthreads();
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r10, r11, r12,
                       r13);
  };
  __syncthreads();
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r14,
                       r15, r16, r17);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r18 = fmaf(r11, r14, r12 * r17);
    r19 = r10 * r15;
    r18 = fmaf(r4, r19, r18);
    r18 = fmaf(r13, r16, r18);
    r19 = r18 * r18;
    r20 = -2.00000000000000000e+00;
    r19 = r19 * r20;
    r21 = 1.00000000000000000e+00;
    r22 = r12 * r14;
    r22 = fmaf(r4, r22, r11 * r17);
    r23 = r13 * r15;
    r24 = r10 * r16;
    r22 = r22 + r23;
    r22 = r22 + r24;
    r25 = r20 * r22;
    r25 = fmaf(r22, r25, r21);
    r26 = r19 + r25;
    r0 = fmaf(r7, r26, r0);
    r27 = 2.00000000000000000e+00;
    r28 = fmaf(r13, r14, r10 * r17);
    r29 = r11 * r16;
    r28 = fmaf(r4, r29, r28);
    r28 = fmaf(r12, r15, r28);
    r29 = r27 * r28;
    r29 = r29 * r22;
    r30 = r18 * r20;
    r31 = fmaf(r11, r15, r10 * r14);
    r31 = fmaf(r12, r16, r31);
    r31 = fmaf(r4, r31, r13 * r17);
    r30 = fmaf(r31, r30, r29);
    r32 = r27 * r18;
    r32 = r32 * r28;
    r33 = r27 * r31;
    r34 = fmaf(r22, r33, r32);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r35, r36, r37);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r38 = r14 * r16;
    r38 = r38 * r27;
    r39 = r15 * r17;
    r39 = r39 * r27;
    r40 = r38 + r39;
    r41 = r16 * r17;
    r41 = r41 * r20;
    r42 = r14 * r15;
    r42 = r42 * r27;
    r43 = r41 + r42;
    r44 = r15 * r15;
    r44 = r44 * r20;
    r45 = r21 + r44;
    r46 = r16 * r16;
    r46 = r46 * r20;
    r45 = r45 + r46;
    r0 = fmaf(r8, r30, r0);
    r0 = fmaf(r9, r34, r0);
    r0 = fmaf(r37, r40, r0);
    r0 = fmaf(r36, r43, r0);
    r0 = fmaf(r35, r45, r0);
  };
  LoadShared<2, float, float>(focal_and_extra, 0 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r47,
                       r48);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r49 = r0 * r0;
    r50 = 9.99999999999999955e-07;
    r51 = r20 * r22;
    r51 = fmaf(r31, r51, r32);
    r6 = fmaf(r7, r51, r6);
    r32 = r15 * r17;
    r32 = r32 * r20;
    r38 = r38 + r32;
    r44 = r21 + r44;
    r52 = r14 * r14;
    r53 = r20 * r52;
    r44 = r44 + r53;
    r54 = r15 * r16;
    r54 = r54 * r27;
    r55 = r14 * r17;
    r55 = r55 * r27;
    r56 = r54 + r55;
    r57 = r27 * r18;
    r57 = r57 * r22;
    r58 = fmaf(r28, r33, r57);
    r59 = r28 * r28;
    r59 = r59 * r20;
    r25 = r59 + r25;
    r6 = fmaf(r35, r38, r6);
    r6 = fmaf(r37, r44, r6);
    r6 = fmaf(r36, r56, r6);
    r6 = fmaf(r8, r58, r6);
    r6 = fmaf(r9, r25, r6);
    r60 = copysign(1.0, r6);
    r60 = fmaf(r50, r60, r6);
    r50 = r60 * r60;
    r6 = 1.0 / r50;
    r29 = fmaf(r18, r33, r29);
    r5 = fmaf(r7, r29, r5);
    r61 = r16 * r17;
    r61 = r61 * r27;
    r42 = r42 + r61;
    r46 = r21 + r46;
    r46 = r46 + r53;
    r53 = r14 * r17;
    r53 = r53 * r20;
    r54 = r54 + r53;
    r62 = r28 * r20;
    r62 = fmaf(r31, r62, r57);
    r19 = r21 + r19;
    r19 = r19 + r59;
    r5 = fmaf(r35, r42, r5);
    r5 = fmaf(r36, r46, r5);
    r5 = fmaf(r37, r54, r5);
    r5 = fmaf(r9, r62, r5);
    r5 = fmaf(r8, r19, r5);
    r59 = r5 * r5;
    r59 = fmaf(r6, r59, r6 * r49);
    r21 = fmaf(r48, r59, r21);
    r49 = r0 * r21;
    r57 = 1.0 / r60;
    r63 = r47 * r57;
    r2 = fmaf(r63, r49, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r5 * r21;
    r3 = fmaf(r63, r1, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r1 = fmaf(r3, r3, r2 * r2);
  };
  {
    auto group = cg::tiled_partition<32>(cg::this_thread_block());
    __syncthreads();
    float tot = cg::reduce(
        group, global_thread_idx < problem_size ? r1 : static_cast<float>(0),
        cg::plus<float>());
    if (group.thread_rank() == 0) {
      ((float *)inout_shared)[group.meta_group_rank()] = tot;
    }
    __syncthreads();
    if (group.meta_group_rank() == 0) {
      tot = cg::reduce(group, ((float *)inout_shared)[group.thread_rank()],
                       cg::plus<float>());
      if (group.thread_rank() == 0) {
        atomicAdd(&out_rTr[0], tot);
      }
    }
  }
  if (global_thread_idx < problem_size) {
    r1 = r12 * r15;
    r49 = -5.00000000000000000e-01;
    r1 = r1 * r49;
    r64 = r11 * r16;
    r65 = 5.00000000000000000e-01;
    r64 = fmaf(r65, r64, r1);
    r66 = r10 * r17;
    r66 = r66 * r49;
    r67 = r13 * r14;
    r67 = r67 * r49;
    r68 = r66 + r67;
    r64 = r64 + r68;
    r69 = r22 * r64;
    r70 = r13 * r16;
    r70 = r70 * r65;
    r71 = r12 * r65;
    r72 = r17 * r71;
    r73 = r70 + r72;
    r74 = r11 * r14;
    r75 = r10 * r15;
    r75 = r75 * r49;
    r74 = fmaf(r65, r74, r75);
    r73 = r73 + r74;
    r76 = fmaf(r73, r33, r27 * r69);
    r77 = r27 * r28;
    r78 = r49 * r24;
    r79 = fmaf(r14, r71, r78);
    r80 = r11 * r49;
    r81 = r17 * r80;
    r82 = r49 * r23;
    r83 = r81 + r82;
    r79 = r79 + r83;
    r84 = r27 * r18;
    r85 = r12 * r16;
    r85 = r85 * r49;
    r86 = r15 * r80;
    r87 = r85 + r86;
    r88 = r13 * r17;
    r88 = r88 * r65;
    r89 = r10 * r14;
    r89 = fmaf(r49, r89, r88);
    r87 = r87 + r89;
    r84 = r84 * r87;
    r77 = fmaf(r79, r77, r84);
    r76 = r76 + r77;
    r90 = r27 * r22;
    r90 = r90 * r87;
    r91 = r27 * r28;
    r91 = r91 * r73;
    r92 = r90 + r91;
    r93 = r18 * r20;
    r92 = fmaf(r64, r93, r92);
    r94 = r20 * r31;
    r92 = fmaf(r79, r94, r92);
    r92 = fmaf(r8, r92, r9 * r76);
    r76 = r22 * r73;
    r94 = -4.00000000000000000e+00;
    r76 = r76 * r94;
    r93 = r18 * r94;
    r95 = r79 * r93;
    r96 = r76 + r95;
    r92 = fmaf(r7, r96, r92);
    r96 = r21 * r92;
    r97 = r27 * r22;
    r97 = r97 * r79;
    r98 = r27 * r18;
    r98 = fmaf(r73, r98, r97);
    r99 = r27 * r28;
    r99 = r99 * r64;
    r100 = r87 * r33;
    r101 = r99 + r100;
    r102 = r98 + r101;
    r103 = r20 * r31;
    r103 = fmaf(r20, r69, r73 * r103);
    r103 = r103 + r77;
    r103 = fmaf(r7, r103, r8 * r102);
    r102 = r28 * r87;
    r102 = r102 * r94;
    r76 = r76 + r102;
    r103 = fmaf(r9, r76, r103);
    r76 = r47 * r4;
    r76 = r76 * r6;
    r76 = r76 * r0;
    r76 = r76 * r21;
    r96 = fmaf(r103, r76, r63 * r96);
    r73 = r27 * r5;
    r104 = r28 * r20;
    r105 = r20 * r31;
    r105 = r105 * r87;
    r104 = fmaf(r64, r104, r105);
    r104 = r104 + r98;
    r95 = r102 + r95;
    r95 = fmaf(r8, r95, r9 * r104);
    r91 = fmaf(r79, r33, r91);
    r104 = r27 * r18;
    r104 = fmaf(r64, r104, r90);
    r91 = r91 + r104;
    r95 = fmaf(r7, r91, r95);
    r73 = r73 * r95;
    r91 = r27 * r0;
    r91 = r91 * r92;
    r91 = fmaf(r6, r91, r6 * r73);
    r73 = r5 * r5;
    r50 = r60 * r50;
    r60 = 1.0 / r50;
    r90 = r20 * r60;
    r73 = r73 * r103;
    r91 = fmaf(r90, r73, r91);
    r102 = r0 * r0;
    r102 = r102 * r103;
    r91 = fmaf(r90, r102, r91);
    r102 = r91 * r63;
    r73 = r48 * r0;
    r96 = fmaf(r73, r102, r96);
    r102 = r21 * r95;
    r98 = r47 * r5;
    r106 = r103 * r98;
    r107 = r21 * r6;
    r108 = r4 * r107;
    r106 = fmaf(r108, r106, r63 * r102);
    r102 = r48 * r5;
    r102 = r102 * r91;
    r106 = fmaf(r63, r102, r106);
    r102 = r20 * r22;
    r102 = fmaf(r79, r102, r105);
    r109 = r27 * r18;
    r110 = r10 * r15;
    r111 = r14 * r80;
    r110 = fmaf(r65, r110, r111);
    r112 = r12 * r17;
    r112 = r112 * r49;
    r113 = r13 * r16;
    r113 = r113 * r49;
    r114 = r112 + r113;
    r110 = r110 + r114;
    r109 = r109 * r110;
    r115 = r27 * r28;
    r13 = r13 * r14;
    r13 = r13 * r65;
    r116 = r15 * r71;
    r117 = r13 + r116;
    r118 = r10 * r17;
    r80 = r16 * r80;
    r118 = fmaf(r65, r118, r80);
    r117 = r117 + r118;
    r115 = fmaf(r117, r115, r109);
    r102 = r102 + r115;
    r119 = r27 * r22;
    r119 = r119 * r117;
    r120 = fmaf(r110, r33, r119);
    r120 = r120 + r77;
    r120 = fmaf(r8, r120, r7 * r102);
    r102 = r22 * r87;
    r102 = r102 * r94;
    r77 = r28 * r110;
    r121 = r94 * r77;
    r122 = r102 + r121;
    r120 = fmaf(r9, r122, r120);
    r122 = r27 * r0;
    r100 = r97 + r100;
    r100 = r100 + r115;
    r115 = r117 * r93;
    r102 = r102 + r115;
    r102 = fmaf(r7, r102, r9 * r100);
    r100 = r18 * r20;
    r97 = r20 * r31;
    r97 = fmaf(r117, r97, r79 * r100);
    r100 = r27 * r28;
    r100 = r100 * r87;
    r123 = r27 * r22;
    r123 = fmaf(r110, r123, r100);
    r97 = r97 + r123;
    r102 = fmaf(r8, r97, r102);
    r122 = r122 * r102;
    r97 = r0 * r0;
    r97 = r97 * r120;
    r97 = fmaf(r90, r97, r6 * r122);
    r122 = r5 * r5;
    r122 = r122 * r120;
    r97 = fmaf(r90, r122, r97);
    r124 = r27 * r5;
    r119 = r84 + r119;
    r84 = r28 * r20;
    r119 = fmaf(r79, r84, r119);
    r125 = r20 * r31;
    r119 = fmaf(r110, r125, r119);
    r125 = r27 * r18;
    r117 = fmaf(r117, r33, r79 * r125);
    r117 = r117 + r123;
    r117 = fmaf(r7, r117, r9 * r119);
    r115 = r121 + r115;
    r117 = fmaf(r8, r115, r117);
    r124 = r124 * r117;
    r97 = fmaf(r6, r124, r97);
    r124 = r97 * r63;
    r124 = fmaf(r73, r124, r120 * r76);
    r122 = r21 * r102;
    r124 = fmaf(r63, r122, r124);
    r122 = r120 * r98;
    r115 = r21 * r117;
    r115 = fmaf(r63, r115, r108 * r122);
    r122 = r48 * r5;
    r122 = r122 * r97;
    r115 = fmaf(r63, r122, r115);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r96, r106,
        r124, r115);
    r122 = r0 * r0;
    r121 = r28 * r94;
    r23 = r65 * r23;
    r24 = r65 * r24;
    r119 = r23 + r24;
    r125 = r11 * r17;
    r79 = r12 * r14;
    r79 = r79 * r49;
    r125 = fmaf(r65, r125, r79);
    r119 = r119 + r125;
    r121 = r121 * r119;
    r69 = r94 * r69;
    r49 = r121 + r69;
    r84 = r27 * r18;
    r84 = r84 * r119;
    r100 = r100 + r84;
    r126 = r20 * r22;
    r100 = fmaf(r110, r126, r100);
    r127 = r20 * r31;
    r100 = fmaf(r64, r127, r100);
    r100 = fmaf(r7, r100, r9 * r49);
    r49 = fmaf(r119, r33, r27 * r77);
    r49 = r49 + r104;
    r100 = fmaf(r8, r49, r100);
    r122 = r122 * r100;
    r49 = r27 * r0;
    r105 = r99 + r105;
    r99 = r27 * r22;
    r99 = r99 * r119;
    r127 = r18 * r20;
    r105 = fmaf(r110, r127, r105);
    r105 = r105 + r99;
    r87 = r87 * r93;
    r69 = r69 + r87;
    r69 = fmaf(r7, r69, r8 * r105);
    r64 = fmaf(r64, r33, r84);
    r64 = r64 + r123;
    r69 = fmaf(r9, r64, r69);
    r49 = r49 * r69;
    r49 = fmaf(r6, r49, r90 * r122);
    r122 = r5 * r5;
    r122 = r122 * r100;
    r49 = fmaf(r90, r122, r49);
    r64 = r27 * r5;
    r99 = r109 + r99;
    r99 = r99 + r101;
    r101 = r20 * r31;
    r77 = fmaf(r20, r77, r119 * r101);
    r77 = r77 + r104;
    r77 = fmaf(r9, r77, r7 * r99);
    r87 = r121 + r87;
    r77 = fmaf(r8, r87, r77);
    r64 = r64 * r77;
    r49 = fmaf(r6, r64, r49);
    r64 = r49 * r63;
    r64 = fmaf(r100, r76, r73 * r64);
    r122 = r21 * r69;
    r64 = fmaf(r63, r122, r64);
    r122 = r21 * r77;
    r87 = r100 * r98;
    r87 = fmaf(r108, r87, r63 * r122);
    r122 = r48 * r5;
    r122 = r122 * r49;
    r87 = fmaf(r63, r122, r87);
    r122 = r45 * r21;
    r122 = fmaf(r38, r76, r63 * r122);
    r121 = r38 * r5;
    r121 = r121 * r5;
    r99 = r27 * r42;
    r99 = r99 * r5;
    r99 = fmaf(r6, r99, r90 * r121);
    r121 = r38 * r0;
    r121 = r121 * r0;
    r99 = fmaf(r90, r121, r99);
    r104 = r27 * r45;
    r104 = r104 * r0;
    r99 = fmaf(r6, r104, r99);
    r104 = r99 * r63;
    r122 = fmaf(r73, r104, r122);
    r104 = r48 * r5;
    r104 = r104 * r99;
    r121 = r38 * r98;
    r121 = fmaf(r108, r121, r63 * r104);
    r104 = r42 * r21;
    r121 = fmaf(r63, r104, r121);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r64, r87,
        r122, r121);
    r104 = r56 * r5;
    r104 = r104 * r5;
    r101 = r27 * r46;
    r101 = r101 * r5;
    r101 = fmaf(r6, r101, r90 * r104);
    r104 = r56 * r0;
    r104 = r104 * r0;
    r101 = fmaf(r90, r104, r101);
    r119 = r27 * r43;
    r119 = r119 * r0;
    r101 = fmaf(r6, r119, r101);
    r119 = r101 * r63;
    r119 = fmaf(r56, r76, r73 * r119);
    r104 = r43 * r21;
    r119 = fmaf(r63, r104, r119);
    r104 = r48 * r5;
    r104 = r104 * r101;
    r109 = r46 * r21;
    r109 = fmaf(r63, r109, r63 * r104);
    r104 = r56 * r98;
    r109 = fmaf(r108, r104, r109);
    r104 = r27 * r54;
    r104 = r104 * r5;
    r123 = r44 * r5;
    r123 = r123 * r5;
    r123 = fmaf(r90, r123, r6 * r104);
    r104 = r27 * r40;
    r104 = r104 * r0;
    r123 = fmaf(r6, r104, r123);
    r84 = r44 * r0;
    r84 = r84 * r0;
    r123 = fmaf(r90, r84, r123);
    r84 = r123 * r63;
    r84 = fmaf(r73, r84, r44 * r76);
    r104 = r40 * r21;
    r84 = fmaf(r63, r104, r84);
    r104 = r54 * r21;
    r105 = r44 * r98;
    r105 = fmaf(r108, r105, r63 * r104);
    r104 = r48 * r5;
    r104 = r104 * r123;
    r105 = fmaf(r63, r104, r105);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r119, r109,
        r84, r105);
    r104 = r4 * r3;
    r127 = r4 * r2;
    r127 = fmaf(r96, r127, r106 * r104);
    r104 = r4 * r3;
    r110 = r4 * r2;
    r110 = fmaf(r124, r110, r115 * r104);
    r104 = r4 * r2;
    r126 = r4 * r3;
    r126 = fmaf(r87, r126, r64 * r104);
    r104 = r4 * r2;
    r128 = r4 * r3;
    r128 = fmaf(r121, r128, r122 * r104);
    WriteSum4<float, float>((float *)inout_shared, r127, r110, r126, r128);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r128 = r4 * r2;
    r126 = r4 * r3;
    r126 = fmaf(r109, r126, r119 * r128);
    r128 = r4 * r2;
    r110 = r4 * r3;
    r110 = fmaf(r105, r110, r84 * r128);
    WriteSum2<float, float>((float *)inout_shared, r126, r110);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r110 = fmaf(r96, r96, r106 * r106);
    r126 = fmaf(r115, r115, r124 * r124);
    r128 = fmaf(r87, r87, r64 * r64);
    r127 = fmaf(r122, r122, r121 * r121);
    WriteSum4<float, float>((float *)inout_shared, r110, r126, r128, r127);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r127 = fmaf(r109, r109, r119 * r119);
    r128 = fmaf(r105, r105, r84 * r84);
    WriteSum2<float, float>((float *)inout_shared, r127, r128);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r128 = fmaf(r96, r124, r106 * r115);
    r127 = fmaf(r96, r64, r106 * r87);
    r126 = fmaf(r96, r122, r106 * r121);
    r110 = fmaf(r106, r109, r96 * r119);
    WriteSum4<float, float>((float *)inout_shared, r128, r127, r126, r110);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r106 = fmaf(r106, r105, r96 * r84);
    r96 = fmaf(r124, r64, r115 * r87);
    r110 = fmaf(r124, r122, r115 * r121);
    r126 = fmaf(r115, r109, r124 * r119);
    WriteSum4<float, float>((float *)inout_shared, r106, r96, r110, r126);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r124 = fmaf(r124, r84, r115 * r105);
    r115 = fmaf(r87, r121, r64 * r122);
    r126 = fmaf(r87, r109, r64 * r119);
    r87 = fmaf(r87, r105, r64 * r84);
    WriteSum4<float, float>((float *)inout_shared, r124, r115, r126, r87);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r87 = fmaf(r122, r119, r121 * r109);
    r122 = fmaf(r122, r84, r121 * r105);
    r105 = fmaf(r109, r105, r119 * r84);
    WriteSum3<float, float>((float *)inout_shared, r87, r122, r105);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r105 = r27 * r22;
    r116 = r116 + r80;
    r116 = r116 + r68;
    r70 = r75 + r70;
    r70 = r70 + r112;
    r70 = r70 + r111;
    r105 = fmaf(r70, r33, r116 * r105);
    r112 = r27 * r18;
    r68 = r11 * r15;
    r68 = r68 * r65;
    r71 = r16 * r71;
    r122 = r68 + r71;
    r122 = r122 + r89;
    r89 = r27 * r28;
    r82 = r82 + r78;
    r82 = r82 + r125;
    r89 = fmaf(r82, r89, r122 * r112);
    r105 = r105 + r89;
    r105 = fmaf(r36, r40, r9 * r105);
    r112 = r14 * r15;
    r112 = r112 * r20;
    r61 = r61 + r112;
    r125 = r22 * r94;
    r125 = r125 * r70;
    r87 = r82 * r93;
    r109 = r125 + r87;
    r84 = r18 * r20;
    r119 = r20 * r31;
    r119 = fmaf(r82, r119, r116 * r84);
    r84 = r27 * r22;
    r121 = r27 * r28;
    r121 = fmaf(r70, r121, r122 * r84);
    r119 = r119 + r121;
    r105 = fmaf(r37, r61, r105);
    r105 = fmaf(r7, r109, r105);
    r105 = fmaf(r8, r119, r105);
    r119 = r21 * r105;
    r109 = r27 * r28;
    r109 = fmaf(r122, r33, r116 * r109);
    r61 = r27 * r22;
    r84 = r27 * r18;
    r84 = fmaf(r70, r84, r82 * r61);
    r109 = r109 + r84;
    r61 = r20 * r22;
    r126 = r20 * r31;
    r126 = fmaf(r70, r126, r116 * r61);
    r126 = r126 + r89;
    r126 = fmaf(r7, r126, r8 * r109);
    r109 = r16 * r16;
    r89 = r4 * r52;
    r61 = r109 + r89;
    r70 = r17 * r17;
    r115 = r15 * r15;
    r115 = r115 * r4;
    r124 = r70 + r115;
    r64 = r61 + r124;
    r110 = r15 * r16;
    r110 = r110 * r20;
    r53 = r53 + r110;
    r96 = r28 * r94;
    r96 = r96 * r122;
    r125 = r125 + r96;
    r126 = fmaf(r36, r64, r126);
    r126 = fmaf(r37, r53, r126);
    r126 = fmaf(r9, r125, r126);
    r119 = fmaf(r126, r76, r63 * r119);
    r125 = r5 * r5;
    r125 = r125 * r126;
    r53 = r27 * r0;
    r53 = r53 * r105;
    r53 = fmaf(r6, r53, r90 * r125);
    r125 = r27 * r5;
    r87 = r96 + r87;
    r96 = r28 * r20;
    r64 = r20 * r31;
    r64 = fmaf(r122, r64, r116 * r96);
    r64 = r64 + r84;
    r64 = fmaf(r9, r64, r8 * r87);
    r115 = r109 + r115;
    r109 = r4 * r70;
    r87 = r52 + r109;
    r115 = r115 + r87;
    r84 = r27 * r18;
    r82 = fmaf(r82, r33, r116 * r84);
    r82 = r82 + r121;
    r64 = fmaf(r37, r115, r64);
    r64 = fmaf(r36, r54, r64);
    r64 = fmaf(r7, r82, r64);
    r125 = r125 * r64;
    r53 = fmaf(r6, r125, r53);
    r82 = r0 * r0;
    r82 = r82 * r126;
    r53 = fmaf(r90, r82, r53);
    r82 = r53 * r63;
    r119 = fmaf(r73, r82, r119);
    r82 = r126 * r98;
    r125 = r48 * r5;
    r125 = r125 * r53;
    r125 = fmaf(r63, r125, r108 * r82);
    r82 = r21 * r64;
    r125 = fmaf(r63, r82, r125);
    r82 = r27 * r28;
    r24 = r79 + r24;
    r24 = r24 + r83;
    r113 = r75 + r113;
    r113 = r113 + r72;
    r113 = r113 + r111;
    r82 = fmaf(r113, r33, r24 * r82);
    r111 = r27 * r18;
    r72 = r10 * r14;
    r72 = r72 * r65;
    r65 = r88 + r72;
    r65 = r65 + r86;
    r65 = r65 + r71;
    r71 = r27 * r22;
    r66 = r66 + r1;
    r66 = r66 + r13;
    r66 = r66 + r80;
    r71 = fmaf(r66, r71, r65 * r111);
    r82 = r82 + r71;
    r111 = r20 * r22;
    r80 = r20 * r31;
    r80 = fmaf(r65, r80, r24 * r111);
    r111 = r27 * r18;
    r13 = r27 * r28;
    r13 = fmaf(r66, r13, r113 * r111);
    r80 = r80 + r13;
    r80 = fmaf(r7, r80, r8 * r82);
    r82 = r15 * r15;
    r111 = r16 * r16;
    r111 = r111 * r4;
    r86 = r82 + r111;
    r87 = r87 + r86;
    r75 = r22 * r94;
    r75 = r75 * r65;
    r83 = r28 * r94;
    r83 = r83 * r113;
    r115 = r75 + r83;
    r80 = fmaf(r37, r38, r80);
    r80 = fmaf(r35, r87, r80);
    r80 = fmaf(r9, r115, r80);
    r115 = r27 * r22;
    r115 = fmaf(r65, r33, r24 * r115);
    r115 = r115 + r13;
    r13 = r14 * r16;
    r13 = r13 * r20;
    r32 = r32 + r13;
    r32 = fmaf(r35, r32, r9 * r115);
    r111 = r52 + r111;
    r111 = r111 + r124;
    r124 = r66 * r93;
    r75 = r75 + r124;
    r52 = r18 * r20;
    r115 = r20 * r31;
    r115 = fmaf(r66, r115, r24 * r52);
    r52 = r27 * r28;
    r87 = r27 * r22;
    r87 = fmaf(r113, r87, r65 * r52);
    r115 = r115 + r87;
    r32 = fmaf(r37, r111, r32);
    r32 = fmaf(r7, r75, r32);
    r32 = fmaf(r8, r115, r32);
    r115 = r21 * r32;
    r115 = fmaf(r63, r115, r80 * r76);
    r75 = r5 * r5;
    r111 = r80 * r90;
    r52 = r27 * r5;
    r65 = r28 * r20;
    r121 = r20 * r31;
    r121 = fmaf(r113, r121, r24 * r65);
    r121 = r121 + r71;
    r37 = fmaf(r37, r42, r9 * r121);
    r110 = r55 + r110;
    r55 = r27 * r18;
    r66 = fmaf(r66, r33, r24 * r55);
    r66 = r66 + r87;
    r124 = r83 + r124;
    r37 = fmaf(r35, r110, r37);
    r37 = fmaf(r7, r66, r37);
    r37 = fmaf(r8, r124, r37);
    r52 = r52 * r37;
    r52 = fmaf(r6, r52, r111 * r75);
    r75 = r27 * r0;
    r75 = r75 * r32;
    r52 = fmaf(r6, r75, r52);
    r124 = r0 * r0;
    r52 = fmaf(r111, r124, r52);
    r124 = r52 * r63;
    r115 = fmaf(r73, r124, r115);
    r124 = r48 * r5;
    r124 = r124 * r52;
    r75 = r21 * r37;
    r75 = fmaf(r63, r75, r63 * r124);
    r124 = r80 * r98;
    r75 = fmaf(r108, r124, r75);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r119, r125, r115, r75);
    r124 = r47 * r48;
    r124 = r124 * r27;
    r124 = r124 * r0;
    r124 = r124 * r5;
    r124 = r124 * r60;
    r111 = r18 * r20;
    r114 = r74 + r114;
    r74 = r20 * r31;
    r85 = r88 + r85;
    r85 = r85 + r68;
    r85 = r85 + r72;
    r74 = fmaf(r85, r74, r114 * r111);
    r111 = r27 * r22;
    r81 = r79 + r81;
    r81 = r81 + r78;
    r81 = r81 + r23;
    r23 = r27 * r28;
    r1 = r67 + r1;
    r1 = r1 + r118;
    r23 = fmaf(r1, r23, r81 * r111);
    r74 = r74 + r23;
    r111 = r22 * r94;
    r111 = r111 * r1;
    r93 = r85 * r93;
    r118 = r111 + r93;
    r118 = fmaf(r7, r118, r8 * r74);
    r109 = r82 + r109;
    r109 = r109 + r61;
    r61 = r27 * r22;
    r61 = fmaf(r1, r33, r114 * r61);
    r82 = r27 * r28;
    r74 = r27 * r18;
    r74 = fmaf(r81, r74, r85 * r82);
    r61 = r61 + r74;
    r118 = fmaf(r35, r43, r118);
    r118 = fmaf(r36, r109, r118);
    r118 = fmaf(r9, r61, r118);
    r61 = r21 * r118;
    r94 = r28 * r94;
    r94 = r94 * r81;
    r111 = r111 + r94;
    r109 = r27 * r28;
    r109 = fmaf(r81, r33, r114 * r109);
    r82 = r27 * r22;
    r67 = r27 * r18;
    r67 = fmaf(r1, r67, r85 * r82);
    r109 = r109 + r67;
    r109 = fmaf(r8, r109, r9 * r111);
    r13 = r39 + r13;
    r39 = r20 * r22;
    r111 = r20 * r31;
    r111 = fmaf(r1, r111, r114 * r39);
    r111 = r111 + r74;
    r109 = fmaf(r36, r13, r109);
    r109 = fmaf(r35, r56, r109);
    r109 = fmaf(r7, r111, r109);
    r61 = fmaf(r109, r76, r63 * r61);
    r111 = r5 * r5;
    r111 = r111 * r109;
    r13 = r0 * r0;
    r13 = r13 * r109;
    r13 = fmaf(r90, r13, r90 * r111);
    r111 = r27 * r5;
    r93 = r94 + r93;
    r94 = r27 * r18;
    r33 = fmaf(r85, r33, r114 * r94);
    r33 = r33 + r23;
    r33 = fmaf(r7, r33, r8 * r93);
    r7 = r28 * r20;
    r93 = r20 * r31;
    r93 = fmaf(r81, r93, r114 * r7);
    r93 = r93 + r67;
    r112 = r41 + r112;
    r89 = r70 + r89;
    r89 = r89 + r86;
    r33 = fmaf(r9, r93, r33);
    r33 = fmaf(r36, r112, r33);
    r33 = fmaf(r35, r89, r33);
    r111 = r111 * r33;
    r13 = fmaf(r6, r111, r13);
    r89 = r27 * r0;
    r89 = r89 * r118;
    r13 = fmaf(r6, r89, r13);
    r89 = r13 * r63;
    r61 = fmaf(r73, r89, r61);
    r89 = r48 * r5;
    r89 = r89 * r13;
    r111 = r109 * r98;
    r111 = fmaf(r108, r111, r63 * r89);
    r89 = r21 * r33;
    r111 = fmaf(r63, r89, r111);
    r89 = r47 * r27;
    r89 = r89 * r0;
    r89 = r89 * r60;
    r35 = r21 * r63;
    r89 = fmaf(r73, r89, r35);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r61, r111, r89, r124);
    r112 = r47 * r48;
    r112 = r112 * r27;
    r112 = r112 * r5;
    r112 = r112 * r5;
    r112 = fmaf(r60, r112, r35);
    r35 = r0 * r0;
    r60 = r5 * r5;
    r60 = fmaf(r90, r60, r90 * r35);
    r35 = r60 * r63;
    r35 = fmaf(r73, r35, r76);
    r36 = r48 * r5;
    r36 = r36 * r60;
    r36 = fmaf(r63, r36, r98 * r108);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r124, r112, r35, r36);
    r93 = r4 * r2;
    r9 = r4 * r3;
    r9 = fmaf(r125, r9, r119 * r93);
    r93 = r4 * r2;
    r86 = r4 * r3;
    r86 = fmaf(r75, r86, r115 * r93);
    r93 = r4 * r3;
    r70 = r4 * r2;
    r70 = fmaf(r61, r70, r111 * r93);
    r93 = r4 * r2;
    r41 = r3 * r90;
    r67 = r73 * r98;
    r41 = fmaf(r67, r41, r89 * r93);
    WriteSum4<float, float>((float *)inout_shared, r9, r86, r70, r41);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r41 = r4 * r2;
    r70 = r4 * r3;
    r70 = fmaf(r36, r70, r35 * r41);
    r41 = r4 * r3;
    r86 = r2 * r90;
    r86 = fmaf(r67, r86, r112 * r41);
    WriteSum2<float, float>((float *)inout_shared, r86, r70);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r70 = fmaf(r125, r125, r119 * r119);
    r86 = fmaf(r115, r115, r75 * r75);
    r41 = fmaf(r61, r61, r111 * r111);
    r9 = r48 * r5;
    r93 = 4.00000000000000000e+00;
    r50 = r50 * r50;
    r50 = 1.0 / r50;
    r7 = r47 * r0;
    r9 = r9 * r93;
    r9 = r9 * r50;
    r9 = r9 * r67;
    r9 = r9 * r7;
    r7 = fmaf(r89, r89, r9);
    WriteSum4<float, float>((float *)inout_shared, r70, r86, r41, r7);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r9 = fmaf(r112, r112, r9);
    r7 = fmaf(r35, r35, r36 * r36);
    WriteSum2<float, float>((float *)inout_shared, r9, r7);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r7 = fmaf(r119, r115, r125 * r75);
    r9 = fmaf(r125, r111, r119 * r61);
    r41 = fmaf(r125, r124, r119 * r89);
    r86 = fmaf(r119, r124, r125 * r112);
    WriteSum4<float, float>((float *)inout_shared, r7, r9, r41, r86);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r119 = fmaf(r119, r35, r125 * r36);
    r125 = fmaf(r115, r61, r75 * r111);
    r86 = fmaf(r75, r124, r115 * r89);
    r41 = fmaf(r115, r124, r75 * r112);
    WriteSum4<float, float>((float *)inout_shared, r119, r125, r86, r41);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r75 = fmaf(r75, r36, r115 * r35);
    r115 = fmaf(r61, r35, r111 * r36);
    r41 = fmaf(r111, r124, r61 * r89);
    r61 = fmaf(r61, r124, r111 * r112);
    WriteSum4<float, float>((float *)inout_shared, r75, r41, r61, r115);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r115 = fmaf(r89, r124, r112 * r124);
    r89 = fmaf(r36, r124, r89 * r35);
    r124 = fmaf(r35, r124, r112 * r36);
    WriteSum3<float, float>((float *)inout_shared, r115, r89, r124);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r124 = r47 * r57;
    r124 = r124 * r0;
    r124 = r124 * r59;
    r89 = r0 * r21;
    r89 = r89 * r57;
    r115 = r5 * r21;
    r115 = r115 * r57;
    r35 = r59 * r63;
    r36 = r5 * r35;
    WriteIdx4<1024, float, float, float4>(
        out_focal_and_extra_jac, 0 * out_focal_and_extra_jac_num_alloc,
        global_thread_idx, r89, r115, r124, r36);
    r36 = r4 * r0;
    r36 = r36 * r21;
    r36 = r36 * r2;
    r115 = r4 * r5;
    r115 = r115 * r21;
    r115 = r115 * r3;
    r115 = fmaf(r57, r115, r57 * r36);
    r36 = r4 * r2;
    r57 = r4 * r5;
    r57 = r57 * r3;
    r57 = fmaf(r35, r57, r124 * r36);
    WriteSum2<float, float>((float *)inout_shared, r115, r57);
  };
  FlushSumShared<2, float>(out_focal_and_extra_njtr,
                           0 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r57 = r0 * r0;
    r57 = r57 * r21;
    r115 = r5 * r5;
    r115 = r115 * r21;
    r115 = fmaf(r107, r115, r107 * r57);
    r57 = r47 * r47;
    r57 = r57 * r5;
    r57 = r57 * r5;
    r57 = r57 * r59;
    r57 = r57 * r59;
    r36 = r47 * r47;
    r36 = r36 * r0;
    r36 = r36 * r0;
    r36 = r36 * r59;
    r36 = r36 * r59;
    r36 = fmaf(r6, r36, r6 * r57);
    WriteSum2<float, float>((float *)inout_shared, r115, r36);
  };
  FlushSumShared<2, float>(out_focal_and_extra_precond_diag,
                           0 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r36 = r47 * r0;
    r36 = r36 * r0;
    r36 = r36 * r59;
    r115 = r5 * r59;
    r115 = r115 * r107;
    r115 = fmaf(r98, r115, r107 * r36);
    WriteSum1<float, float>((float *)inout_shared, r115);
  };
  FlushSumShared<1, float>(out_focal_and_extra_precond_tril,
                           0 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r115 = r27 * r29;
    r115 = r115 * r5;
    r36 = r27 * r26;
    r36 = r36 * r0;
    r36 = fmaf(r6, r36, r6 * r115);
    r115 = r51 * r0;
    r115 = r115 * r0;
    r36 = fmaf(r90, r115, r36);
    r107 = r51 * r5;
    r107 = r107 * r5;
    r36 = fmaf(r90, r107, r36);
    r107 = r36 * r63;
    r115 = r26 * r21;
    r115 = fmaf(r63, r115, r73 * r107);
    r115 = fmaf(r51, r76, r115);
    r107 = r29 * r21;
    r57 = r48 * r5;
    r57 = r57 * r36;
    r57 = fmaf(r63, r57, r63 * r107);
    r107 = r51 * r98;
    r57 = fmaf(r108, r107, r57);
    r107 = r30 * r21;
    r107 = fmaf(r58, r76, r63 * r107);
    r35 = r58 * r5;
    r35 = r35 * r5;
    r124 = r27 * r30;
    r124 = r124 * r0;
    r124 = fmaf(r6, r124, r90 * r35);
    r35 = r27 * r19;
    r35 = r35 * r5;
    r124 = fmaf(r6, r35, r124);
    r89 = r58 * r0;
    r89 = r89 * r0;
    r124 = fmaf(r90, r89, r124);
    r89 = r124 * r63;
    r107 = fmaf(r73, r89, r107);
    r89 = r58 * r98;
    r35 = r48 * r5;
    r35 = r35 * r124;
    r35 = fmaf(r63, r35, r108 * r89);
    r89 = r19 * r21;
    r35 = fmaf(r63, r89, r35);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r115,
        r57, r107, r35);
    r89 = r34 * r21;
    r89 = fmaf(r63, r89, r25 * r76);
    r76 = r27 * r62;
    r76 = r76 * r5;
    r112 = r25 * r5;
    r112 = r112 * r5;
    r112 = fmaf(r90, r112, r6 * r76);
    r76 = r25 * r0;
    r76 = r76 * r0;
    r112 = fmaf(r90, r76, r112);
    r61 = r27 * r34;
    r61 = r61 * r0;
    r112 = fmaf(r6, r61, r112);
    r61 = r112 * r63;
    r89 = fmaf(r73, r61, r89);
    r61 = r48 * r5;
    r61 = r61 * r112;
    r73 = r25 * r98;
    r73 = fmaf(r108, r73, r63 * r61);
    r61 = r62 * r21;
    r73 = fmaf(r63, r61, r73);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r89, r73);
    r61 = r4 * r3;
    r108 = r4 * r2;
    r108 = fmaf(r115, r108, r57 * r61);
    r61 = r4 * r3;
    r76 = r4 * r2;
    r76 = fmaf(r107, r76, r35 * r61);
    r61 = r4 * r2;
    r6 = r4 * r3;
    r6 = fmaf(r73, r6, r89 * r61);
    WriteSum3<float, float>((float *)inout_shared, r108, r76, r6);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r6 = fmaf(r115, r115, r57 * r57);
    r76 = fmaf(r35, r35, r107 * r107);
    r108 = fmaf(r89, r89, r73 * r73);
    WriteSum3<float, float>((float *)inout_shared, r6, r76, r108);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r108 = fmaf(r57, r35, r115 * r107);
    r115 = fmaf(r115, r89, r57 * r73);
    r89 = fmaf(r107, r89, r35 * r73);
    WriteSum3<float, float>((float *)inout_shared, r108, r115, r89);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
}

void SimpleRadialRigSplitFixedPrincipalPointResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc,
    SharedIndex *focal_and_extra_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *principal_point,
    unsigned int principal_point_num_alloc, float *out_res,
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
    float *out_focal_and_extra_jac,
    unsigned int out_focal_and_extra_jac_num_alloc,
    float *const out_focal_and_extra_njtr,
    unsigned int out_focal_and_extra_njtr_num_alloc,
    float *const out_focal_and_extra_precond_diag,
    unsigned int out_focal_and_extra_precond_diag_num_alloc,
    float *const out_focal_and_extra_precond_tril,
    unsigned int out_focal_and_extra_precond_tril_num_alloc,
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
  SimpleRadialRigSplitFixedPrincipalPointResJacFirstKernel<<<n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, sensor_from_rig_indices, focal_and_extra,
      focal_and_extra_num_alloc, focal_and_extra_indices, point,
      point_num_alloc, point_indices, pixel, pixel_num_alloc, principal_point,
      principal_point_num_alloc, out_res, out_res_num_alloc, out_rTr,
      out_pose_jac, out_pose_jac_num_alloc, out_pose_njtr,
      out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, out_sensor_from_rig_jac,
      out_sensor_from_rig_jac_num_alloc, out_sensor_from_rig_njtr,
      out_sensor_from_rig_njtr_num_alloc, out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, out_focal_and_extra_jac,
      out_focal_and_extra_jac_num_alloc, out_focal_and_extra_njtr,
      out_focal_and_extra_njtr_num_alloc, out_focal_and_extra_precond_diag,
      out_focal_and_extra_precond_diag_num_alloc,
      out_focal_and_extra_precond_tril,
      out_focal_and_extra_precond_tril_num_alloc, out_point_jac,
      out_point_jac_num_alloc, out_point_njtr, out_point_njtr_num_alloc,
      out_point_precond_diag, out_point_precond_diag_num_alloc,
      out_point_precond_tril, out_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar