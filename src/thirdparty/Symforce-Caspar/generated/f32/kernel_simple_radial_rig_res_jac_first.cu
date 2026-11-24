#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_rig_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) SimpleRadialRigResJacFirstKernel(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *calib,
    unsigned int calib_num_alloc, SharedIndex *calib_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *out_res,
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

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75,
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90,
      r91, r92, r93, r94, r95, r96, r97, r98, r99, r100, r101, r102, r103, r104,
      r105, r106, r107, r108, r109, r110, r111, r112, r113, r114, r115, r116,
      r117, r118, r119, r120, r121, r122, r123, r124, r125, r126, r127, r128;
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
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r9, r10, r11);
  };
  __syncthreads();
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r12, r13, r14,
                       r15);
  };
  __syncthreads();
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r16,
                       r17, r18, r19);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r20 = fmaf(r13, r16, r14 * r19);
    r21 = r12 * r17;
    r20 = fmaf(r6, r21, r20);
    r20 = fmaf(r15, r18, r20);
    r21 = r20 * r20;
    r22 = -2.00000000000000000e+00;
    r21 = r21 * r22;
    r23 = 1.00000000000000000e+00;
    r24 = r14 * r16;
    r24 = fmaf(r6, r24, r13 * r19);
    r25 = r15 * r17;
    r26 = r12 * r18;
    r24 = r24 + r25;
    r24 = r24 + r26;
    r27 = r22 * r24;
    r27 = fmaf(r24, r27, r23);
    r28 = r21 + r27;
    r2 = fmaf(r9, r28, r2);
    r29 = 2.00000000000000000e+00;
    r30 = fmaf(r15, r16, r12 * r19);
    r31 = r13 * r18;
    r30 = fmaf(r6, r31, r30);
    r30 = fmaf(r14, r17, r30);
    r31 = r29 * r30;
    r31 = r31 * r24;
    r32 = r20 * r22;
    r33 = fmaf(r13, r17, r12 * r16);
    r33 = fmaf(r14, r18, r33);
    r33 = fmaf(r6, r33, r15 * r19);
    r32 = fmaf(r33, r32, r31);
    r34 = r29 * r20;
    r34 = r34 * r30;
    r35 = r29 * r24;
    r35 = fmaf(r33, r35, r34);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r36, r37, r38);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r39 = r16 * r18;
    r39 = r39 * r29;
    r40 = r17 * r19;
    r40 = r40 * r29;
    r41 = r39 + r40;
    r42 = r18 * r19;
    r42 = r42 * r22;
    r43 = r16 * r17;
    r43 = r43 * r29;
    r44 = r42 + r43;
    r45 = r17 * r17;
    r45 = r45 * r22;
    r46 = r23 + r45;
    r47 = r18 * r18;
    r47 = r47 * r22;
    r46 = r46 + r47;
    r2 = fmaf(r10, r32, r2);
    r2 = fmaf(r11, r35, r2);
    r2 = fmaf(r38, r41, r2);
    r2 = fmaf(r37, r44, r2);
    r2 = fmaf(r36, r46, r2);
    r48 = r2 * r2;
    r49 = 9.99999999999999955e-07;
    r50 = r22 * r24;
    r50 = fmaf(r33, r50, r34);
    r8 = fmaf(r9, r50, r8);
    r34 = r17 * r19;
    r34 = r34 * r22;
    r39 = r39 + r34;
    r45 = r23 + r45;
    r51 = r16 * r16;
    r52 = r22 * r51;
    r45 = r45 + r52;
    r53 = r17 * r18;
    r53 = r53 * r29;
    r54 = r16 * r19;
    r54 = r54 * r29;
    r55 = r53 + r54;
    r56 = r29 * r20;
    r56 = r56 * r24;
    r57 = r29 * r30;
    r57 = fmaf(r33, r57, r56);
    r58 = r30 * r30;
    r58 = r58 * r22;
    r27 = r58 + r27;
    r8 = fmaf(r36, r39, r8);
    r8 = fmaf(r38, r45, r8);
    r8 = fmaf(r37, r55, r8);
    r8 = fmaf(r10, r57, r8);
    r8 = fmaf(r11, r27, r8);
    r59 = copysign(1.0, r8);
    r59 = fmaf(r49, r59, r8);
    r49 = r59 * r59;
    r8 = 1.0 / r49;
    r60 = r29 * r20;
    r60 = fmaf(r33, r60, r31);
    r7 = fmaf(r9, r60, r7);
    r31 = r18 * r19;
    r31 = r31 * r29;
    r43 = r43 + r31;
    r47 = r23 + r47;
    r47 = r47 + r52;
    r52 = r16 * r19;
    r52 = r52 * r22;
    r53 = r53 + r52;
    r61 = r30 * r22;
    r61 = fmaf(r33, r61, r56);
    r21 = r23 + r21;
    r21 = r21 + r58;
    r7 = fmaf(r36, r43, r7);
    r7 = fmaf(r37, r47, r7);
    r7 = fmaf(r38, r53, r7);
    r7 = fmaf(r11, r61, r7);
    r7 = fmaf(r10, r21, r7);
    r58 = r7 * r7;
    r58 = fmaf(r8, r58, r8 * r48);
    r48 = fmaf(r1, r58, r23);
    r56 = r2 * r48;
    r62 = 1.0 / r59;
    r63 = r0 * r62;
    r4 = fmaf(r63, r56, r4);
    r5 = fmaf(r5, r6, r3);
    r3 = r7 * r48;
    r5 = fmaf(r63, r3, r5);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r4, r5);
    r3 = fmaf(r5, r5, r4 * r4);
  };
  {
    auto group = cg::tiled_partition<32>(cg::this_thread_block());
    __syncthreads();
    float tot = cg::reduce(
        group, global_thread_idx < problem_size ? r3 : static_cast<float>(0),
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
    r3 = r1 * r2;
    r56 = r63 * r3;
    r64 = r30 * r22;
    r65 = r14 * r17;
    r66 = -5.00000000000000000e-01;
    r65 = r65 * r66;
    r67 = r13 * r18;
    r68 = 5.00000000000000000e-01;
    r67 = fmaf(r68, r67, r65);
    r69 = r12 * r19;
    r69 = r69 * r66;
    r70 = r15 * r16;
    r70 = r70 * r66;
    r71 = r69 + r70;
    r67 = r67 + r71;
    r72 = r14 * r18;
    r72 = r72 * r66;
    r73 = r13 * r66;
    r74 = r17 * r73;
    r75 = r72 + r74;
    r76 = r15 * r19;
    r76 = r76 * r68;
    r77 = r12 * r16;
    r77 = fmaf(r66, r77, r76);
    r75 = r75 + r77;
    r78 = r33 * r75;
    r79 = r22 * r78;
    r64 = fmaf(r67, r64, r79);
    r80 = r29 * r24;
    r81 = r14 * r68;
    r82 = r66 * r26;
    r83 = fmaf(r16, r81, r82);
    r84 = r19 * r73;
    r85 = r66 * r25;
    r86 = r84 + r85;
    r83 = r83 + r86;
    r80 = r80 * r83;
    r87 = r29 * r20;
    r88 = r15 * r18;
    r88 = r88 * r68;
    r89 = r19 * r81;
    r90 = r88 + r89;
    r91 = r13 * r16;
    r92 = r12 * r17;
    r92 = r92 * r66;
    r91 = fmaf(r68, r91, r92);
    r90 = r90 + r91;
    r87 = fmaf(r90, r87, r80);
    r64 = r64 + r87;
    r93 = -4.00000000000000000e+00;
    r94 = r30 * r93;
    r95 = r75 * r94;
    r96 = r20 * r83;
    r97 = r93 * r96;
    r98 = r95 + r97;
    r98 = fmaf(r10, r98, r11 * r64);
    r64 = r29 * r30;
    r64 = r64 * r90;
    r99 = r29 * r33;
    r99 = fmaf(r83, r99, r64);
    r100 = r29 * r24;
    r100 = r100 * r75;
    r101 = r29 * r20;
    r101 = fmaf(r67, r101, r100);
    r99 = r99 + r101;
    r98 = fmaf(r9, r99, r98);
    r99 = r98 * r8;
    r102 = r29 * r7;
    r103 = r29 * r2;
    r104 = r29 * r33;
    r105 = r24 * r67;
    r104 = fmaf(r29, r105, r90 * r104);
    r106 = r29 * r30;
    r107 = r29 * r20;
    r107 = r107 * r75;
    r106 = fmaf(r83, r106, r107);
    r104 = r104 + r106;
    r64 = r100 + r64;
    r100 = r20 * r22;
    r64 = fmaf(r67, r100, r64);
    r108 = r22 * r33;
    r64 = fmaf(r83, r108, r64);
    r64 = fmaf(r10, r64, r11 * r104);
    r104 = r24 * r90;
    r104 = r104 * r93;
    r97 = r104 + r97;
    r64 = fmaf(r9, r97, r64);
    r103 = r103 * r64;
    r103 = fmaf(r8, r103, r102 * r99);
    r99 = r7 * r7;
    r97 = r29 * r30;
    r97 = r97 * r67;
    r78 = r29 * r78;
    r108 = r97 + r78;
    r87 = r87 + r108;
    r100 = r22 * r33;
    r100 = fmaf(r22, r105, r90 * r100);
    r100 = r100 + r106;
    r100 = fmaf(r9, r100, r10 * r87);
    r95 = r104 + r95;
    r100 = fmaf(r11, r95, r100);
    r49 = r59 * r49;
    r59 = 1.0 / r49;
    r95 = r22 * r59;
    r104 = r100 * r95;
    r87 = r2 * r2;
    r103 = fmaf(r104, r99, r103);
    r103 = fmaf(r104, r87, r103);
    r104 = r0 * r6;
    r104 = r104 * r2;
    r104 = r104 * r8;
    r104 = r104 * r48;
    r90 = fmaf(r100, r104, r103 * r56);
    r109 = r48 * r64;
    r90 = fmaf(r63, r109, r90);
    r109 = r48 * r98;
    r110 = r7 * r100;
    r111 = r48 * r8;
    r112 = r0 * r111;
    r113 = r6 * r112;
    r110 = fmaf(r113, r110, r63 * r109);
    r109 = r1 * r7;
    r109 = r109 * r103;
    r110 = fmaf(r63, r109, r110);
    r109 = r29 * r2;
    r78 = r80 + r78;
    r80 = r29 * r20;
    r103 = r12 * r17;
    r114 = r16 * r73;
    r103 = fmaf(r68, r103, r114);
    r115 = r14 * r19;
    r115 = r115 * r66;
    r116 = r15 * r18;
    r116 = r116 * r66;
    r117 = r115 + r116;
    r103 = r103 + r117;
    r80 = r80 * r103;
    r118 = r29 * r30;
    r15 = r15 * r16;
    r15 = r15 * r68;
    r119 = r17 * r81;
    r120 = r15 + r119;
    r121 = r12 * r19;
    r73 = r18 * r73;
    r121 = fmaf(r68, r121, r73);
    r120 = r120 + r121;
    r118 = fmaf(r120, r118, r80);
    r78 = r78 + r118;
    r122 = r24 * r75;
    r122 = r122 * r93;
    r123 = r20 * r93;
    r123 = r123 * r120;
    r124 = r122 + r123;
    r124 = fmaf(r9, r124, r11 * r78);
    r78 = r22 * r33;
    r78 = fmaf(r22, r96, r120 * r78);
    r125 = r29 * r30;
    r125 = r125 * r75;
    r126 = r29 * r24;
    r126 = fmaf(r103, r126, r125);
    r78 = r78 + r126;
    r124 = fmaf(r10, r78, r124);
    r109 = r109 * r124;
    r78 = r2 * r2;
    r127 = r22 * r24;
    r127 = fmaf(r83, r127, r79);
    r127 = r127 + r118;
    r118 = r29 * r24;
    r118 = r118 * r120;
    r128 = r29 * r33;
    r128 = fmaf(r103, r128, r118);
    r128 = r128 + r106;
    r128 = fmaf(r10, r128, r9 * r127);
    r127 = r103 * r94;
    r122 = r122 + r127;
    r128 = fmaf(r11, r122, r128);
    r78 = r78 * r128;
    r78 = fmaf(r95, r78, r8 * r109);
    r109 = r7 * r7;
    r109 = r109 * r128;
    r78 = fmaf(r95, r109, r78);
    r118 = r107 + r118;
    r107 = r30 * r22;
    r118 = fmaf(r83, r107, r118);
    r83 = r22 * r33;
    r118 = fmaf(r103, r83, r118);
    r83 = r29 * r33;
    r96 = fmaf(r29, r96, r120 * r83);
    r96 = r96 + r126;
    r96 = fmaf(r9, r96, r11 * r118);
    r127 = r123 + r127;
    r96 = fmaf(r10, r127, r96);
    r127 = r96 * r8;
    r78 = fmaf(r102, r127, r78);
    r127 = fmaf(r128, r104, r78 * r56);
    r109 = r48 * r124;
    r127 = fmaf(r63, r109, r127);
    r109 = r48 * r96;
    r123 = r1 * r7;
    r123 = r123 * r78;
    r123 = fmaf(r63, r123, r63 * r109);
    r109 = r7 * r128;
    r123 = fmaf(r113, r109, r123);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r90, r110,
        r127, r123);
    r25 = r68 * r25;
    r26 = r68 * r26;
    r109 = r25 + r26;
    r78 = r13 * r19;
    r118 = r14 * r16;
    r118 = r118 * r66;
    r78 = fmaf(r68, r78, r118);
    r109 = r109 + r78;
    r66 = r109 * r94;
    r105 = r93 * r105;
    r83 = r66 + r105;
    r120 = r29 * r20;
    r120 = r120 * r109;
    r125 = r125 + r120;
    r107 = r22 * r24;
    r125 = fmaf(r103, r107, r125);
    r122 = r22 * r33;
    r125 = fmaf(r67, r122, r125);
    r125 = fmaf(r9, r125, r11 * r83);
    r83 = r29 * r30;
    r122 = r29 * r33;
    r122 = fmaf(r109, r122, r103 * r83);
    r122 = r122 + r101;
    r125 = fmaf(r10, r122, r125);
    r122 = r2 * r2;
    r122 = r122 * r125;
    r83 = r29 * r2;
    r107 = r29 * r24;
    r107 = r107 * r109;
    r97 = r97 + r107;
    r106 = r20 * r22;
    r97 = fmaf(r103, r106, r97);
    r97 = r97 + r79;
    r75 = r20 * r75;
    r75 = r75 * r93;
    r105 = r75 + r105;
    r105 = fmaf(r9, r105, r10 * r97);
    r97 = r29 * r33;
    r97 = fmaf(r67, r97, r120);
    r97 = r97 + r126;
    r105 = fmaf(r11, r97, r105);
    r83 = r83 * r105;
    r83 = fmaf(r8, r83, r95 * r122);
    r122 = r7 * r7;
    r122 = r122 * r125;
    r83 = fmaf(r95, r122, r83);
    r107 = r80 + r107;
    r107 = r107 + r108;
    r108 = r30 * r22;
    r80 = r22 * r33;
    r80 = fmaf(r109, r80, r103 * r108);
    r80 = r80 + r101;
    r80 = fmaf(r11, r80, r9 * r107);
    r66 = r75 + r66;
    r80 = fmaf(r10, r66, r80);
    r66 = r80 * r8;
    r83 = fmaf(r102, r66, r83);
    r66 = fmaf(r83, r56, r125 * r104);
    r122 = r48 * r105;
    r66 = fmaf(r63, r122, r66);
    r122 = r7 * r125;
    r75 = r48 * r80;
    r75 = fmaf(r63, r75, r113 * r122);
    r122 = r1 * r7;
    r122 = r122 * r83;
    r75 = fmaf(r63, r122, r75);
    r122 = r39 * r7;
    r122 = r122 * r7;
    r83 = r43 * r8;
    r83 = fmaf(r102, r83, r95 * r122);
    r122 = r39 * r2;
    r122 = r122 * r2;
    r83 = fmaf(r95, r122, r83);
    r107 = r29 * r46;
    r107 = r107 * r2;
    r83 = fmaf(r8, r107, r83);
    r107 = fmaf(r39, r104, r83 * r56);
    r122 = r46 * r48;
    r107 = fmaf(r63, r122, r107);
    r122 = r1 * r7;
    r122 = r122 * r83;
    r83 = r43 * r48;
    r83 = fmaf(r63, r83, r63 * r122);
    r122 = r39 * r7;
    r83 = fmaf(r113, r122, r83);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r66, r75,
        r107, r83);
    r122 = r44 * r48;
    r101 = r55 * r7;
    r101 = r101 * r7;
    r108 = r47 * r8;
    r108 = fmaf(r102, r108, r95 * r101);
    r101 = r55 * r2;
    r101 = r101 * r2;
    r108 = fmaf(r95, r101, r108);
    r109 = r29 * r44;
    r109 = r109 * r2;
    r108 = fmaf(r8, r109, r108);
    r122 = fmaf(r108, r56, r63 * r122);
    r122 = fmaf(r55, r104, r122);
    r109 = r55 * r7;
    r101 = r47 * r48;
    r101 = fmaf(r63, r101, r113 * r109);
    r109 = r1 * r7;
    r109 = r109 * r108;
    r101 = fmaf(r63, r109, r101);
    r109 = r41 * r48;
    r109 = fmaf(r45, r104, r63 * r109);
    r108 = r53 * r8;
    r103 = r45 * r7;
    r103 = r103 * r7;
    r103 = fmaf(r95, r103, r102 * r108);
    r108 = r29 * r41;
    r108 = r108 * r2;
    r103 = fmaf(r8, r108, r103);
    r97 = r45 * r2;
    r97 = r97 * r2;
    r103 = fmaf(r95, r97, r103);
    r109 = fmaf(r103, r56, r109);
    r97 = r53 * r48;
    r108 = r45 * r7;
    r108 = fmaf(r113, r108, r63 * r97);
    r97 = r1 * r7;
    r97 = r97 * r103;
    r108 = fmaf(r63, r97, r108);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r122, r101,
        r109, r108);
    r97 = r6 * r4;
    r103 = r6 * r5;
    r103 = fmaf(r110, r103, r90 * r97);
    r97 = r6 * r5;
    r126 = r6 * r4;
    r126 = fmaf(r127, r126, r123 * r97);
    r97 = r6 * r5;
    r120 = r6 * r4;
    r120 = fmaf(r66, r120, r75 * r97);
    r97 = r6 * r4;
    r67 = r6 * r5;
    r67 = fmaf(r83, r67, r107 * r97);
    WriteSum4<float, float>((float *)inout_shared, r103, r126, r120, r67);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r67 = r6 * r4;
    r120 = r6 * r5;
    r120 = fmaf(r101, r120, r122 * r67);
    r67 = r6 * r5;
    r126 = r6 * r4;
    r126 = fmaf(r109, r126, r108 * r67);
    WriteSum2<float, float>((float *)inout_shared, r120, r126);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r126 = fmaf(r90, r90, r110 * r110);
    r120 = fmaf(r127, r127, r123 * r123);
    r67 = fmaf(r75, r75, r66 * r66);
    r103 = fmaf(r83, r83, r107 * r107);
    WriteSum4<float, float>((float *)inout_shared, r126, r120, r67, r103);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r103 = fmaf(r122, r122, r101 * r101);
    r67 = fmaf(r108, r108, r109 * r109);
    WriteSum2<float, float>((float *)inout_shared, r103, r67);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r67 = fmaf(r90, r127, r110 * r123);
    r103 = fmaf(r90, r66, r110 * r75);
    r120 = fmaf(r90, r107, r110 * r83);
    r126 = fmaf(r90, r122, r110 * r101);
    WriteSum4<float, float>((float *)inout_shared, r67, r103, r120, r126);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r90 = fmaf(r90, r109, r110 * r108);
    r110 = fmaf(r127, r66, r123 * r75);
    r126 = fmaf(r127, r107, r123 * r83);
    r120 = fmaf(r127, r122, r123 * r101);
    WriteSum4<float, float>((float *)inout_shared, r90, r110, r126, r120);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r127 = fmaf(r127, r109, r123 * r108);
    r123 = fmaf(r75, r83, r66 * r107);
    r120 = fmaf(r75, r101, r66 * r122);
    r66 = fmaf(r66, r109, r75 * r108);
    WriteSum4<float, float>((float *)inout_shared, r127, r123, r120, r66);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r66 = fmaf(r107, r122, r83 * r101);
    r83 = fmaf(r83, r108, r107 * r109);
    r109 = fmaf(r122, r109, r101 * r108);
    WriteSum3<float, float>((float *)inout_shared, r66, r83, r109);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r109 = r29 * r24;
    r119 = r119 + r73;
    r119 = r119 + r71;
    r71 = r29 * r33;
    r88 = r92 + r88;
    r88 = r88 + r115;
    r88 = r88 + r114;
    r71 = fmaf(r88, r71, r119 * r109);
    r109 = r29 * r20;
    r115 = r13 * r17;
    r115 = r115 * r68;
    r81 = r18 * r81;
    r83 = r115 + r81;
    r83 = r83 + r77;
    r77 = r29 * r30;
    r85 = r85 + r82;
    r85 = r85 + r78;
    r77 = fmaf(r85, r77, r83 * r109);
    r71 = r71 + r77;
    r71 = fmaf(r37, r41, r11 * r71);
    r109 = r16 * r17;
    r109 = r109 * r22;
    r31 = r31 + r109;
    r78 = r20 * r93;
    r78 = r78 * r85;
    r66 = r24 * r93;
    r66 = r66 * r88;
    r122 = r78 + r66;
    r108 = r20 * r22;
    r101 = r22 * r33;
    r101 = fmaf(r85, r101, r119 * r108);
    r108 = r29 * r24;
    r107 = r29 * r30;
    r107 = fmaf(r88, r107, r83 * r108);
    r101 = r101 + r107;
    r71 = fmaf(r38, r31, r71);
    r71 = fmaf(r9, r122, r71);
    r71 = fmaf(r10, r101, r71);
    r101 = r48 * r71;
    r122 = r7 * r7;
    r31 = r29 * r30;
    r108 = r29 * r33;
    r108 = fmaf(r83, r108, r119 * r31);
    r31 = r29 * r24;
    r120 = r29 * r20;
    r120 = fmaf(r88, r120, r85 * r31);
    r108 = r108 + r120;
    r31 = r22 * r24;
    r123 = r22 * r33;
    r123 = fmaf(r88, r123, r119 * r31);
    r123 = r123 + r77;
    r123 = fmaf(r9, r123, r10 * r108);
    r108 = r18 * r18;
    r77 = r6 * r51;
    r31 = r108 + r77;
    r88 = r19 * r19;
    r127 = r17 * r17;
    r127 = r127 * r6;
    r75 = r88 + r127;
    r126 = r31 + r75;
    r110 = r17 * r18;
    r110 = r110 * r22;
    r52 = r52 + r110;
    r90 = r83 * r94;
    r66 = r66 + r90;
    r123 = fmaf(r37, r126, r123);
    r123 = fmaf(r38, r52, r123);
    r123 = fmaf(r11, r66, r123);
    r122 = r122 * r123;
    r66 = r29 * r2;
    r66 = r66 * r71;
    r66 = fmaf(r8, r66, r95 * r122);
    r90 = r78 + r90;
    r78 = r30 * r22;
    r122 = r22 * r33;
    r122 = fmaf(r83, r122, r119 * r78);
    r122 = r122 + r120;
    r122 = fmaf(r11, r122, r10 * r90);
    r127 = r108 + r127;
    r108 = r6 * r88;
    r90 = r51 + r108;
    r127 = r127 + r90;
    r120 = r29 * r20;
    r78 = r29 * r33;
    r78 = fmaf(r85, r78, r119 * r120);
    r78 = r78 + r107;
    r122 = fmaf(r38, r127, r122);
    r122 = fmaf(r37, r53, r122);
    r122 = fmaf(r9, r78, r122);
    r78 = r122 * r8;
    r66 = fmaf(r102, r78, r66);
    r127 = r2 * r2;
    r127 = r127 * r123;
    r66 = fmaf(r95, r127, r66);
    r101 = fmaf(r66, r56, r63 * r101);
    r101 = fmaf(r123, r104, r101);
    r127 = r48 * r122;
    r78 = r1 * r7;
    r78 = r78 * r66;
    r78 = fmaf(r63, r78, r63 * r127);
    r127 = r7 * r123;
    r78 = fmaf(r113, r127, r78);
    r127 = r29 * r24;
    r26 = r118 + r26;
    r26 = r26 + r86;
    r86 = r29 * r33;
    r66 = r12 * r16;
    r66 = r66 * r68;
    r68 = r76 + r66;
    r68 = r68 + r74;
    r68 = r68 + r81;
    r86 = fmaf(r68, r86, r26 * r127);
    r127 = r29 * r20;
    r116 = r92 + r116;
    r116 = r116 + r89;
    r116 = r116 + r114;
    r114 = r29 * r30;
    r69 = r69 + r65;
    r69 = r69 + r15;
    r69 = r69 + r73;
    r114 = fmaf(r69, r114, r116 * r127);
    r86 = r86 + r114;
    r127 = r16 * r18;
    r127 = r127 * r22;
    r34 = r34 + r127;
    r34 = fmaf(r36, r34, r11 * r86);
    r86 = r18 * r18;
    r86 = r86 * r6;
    r51 = r51 + r86;
    r51 = r51 + r75;
    r75 = r24 * r93;
    r75 = r75 * r68;
    r73 = r20 * r93;
    r73 = r73 * r69;
    r15 = r75 + r73;
    r89 = r20 * r22;
    r92 = r22 * r33;
    r92 = fmaf(r69, r92, r26 * r89);
    r89 = r29 * r30;
    r81 = r29 * r24;
    r81 = fmaf(r116, r81, r68 * r89);
    r92 = r92 + r81;
    r34 = fmaf(r38, r51, r34);
    r34 = fmaf(r9, r15, r34);
    r34 = fmaf(r10, r92, r34);
    r92 = r48 * r34;
    r15 = r29 * r30;
    r51 = r29 * r33;
    r51 = fmaf(r116, r51, r26 * r15);
    r15 = r29 * r20;
    r89 = r29 * r24;
    r89 = fmaf(r69, r89, r68 * r15);
    r51 = r51 + r89;
    r15 = r22 * r24;
    r74 = r22 * r33;
    r74 = fmaf(r68, r74, r26 * r15);
    r74 = r74 + r114;
    r74 = fmaf(r9, r74, r10 * r51);
    r51 = r17 * r17;
    r86 = r51 + r86;
    r90 = r90 + r86;
    r114 = r116 * r94;
    r75 = r75 + r114;
    r74 = fmaf(r38, r39, r74);
    r74 = fmaf(r36, r90, r74);
    r74 = fmaf(r11, r75, r74);
    r92 = fmaf(r74, r104, r63 * r92);
    r75 = r7 * r7;
    r75 = r75 * r74;
    r90 = r30 * r22;
    r15 = r22 * r33;
    r15 = fmaf(r116, r15, r26 * r90);
    r15 = r15 + r89;
    r38 = fmaf(r38, r43, r11 * r15);
    r110 = r54 + r110;
    r54 = r29 * r20;
    r15 = r29 * r33;
    r15 = fmaf(r69, r15, r26 * r54);
    r15 = r15 + r81;
    r114 = r73 + r114;
    r38 = fmaf(r36, r110, r38);
    r38 = fmaf(r9, r15, r38);
    r38 = fmaf(r10, r114, r38);
    r114 = r38 * r8;
    r114 = fmaf(r102, r114, r95 * r75);
    r75 = r29 * r2;
    r75 = r75 * r34;
    r114 = fmaf(r8, r75, r114);
    r15 = r2 * r2;
    r15 = r15 * r74;
    r114 = fmaf(r95, r15, r114);
    r92 = fmaf(r114, r56, r92);
    r15 = r1 * r7;
    r15 = r15 * r114;
    r114 = r7 * r74;
    r114 = fmaf(r113, r114, r63 * r15);
    r15 = r48 * r38;
    r114 = fmaf(r63, r15, r114);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r101, r78, r92, r114);
    r15 = r0 * r1;
    r15 = r15 * r29;
    r15 = r15 * r2;
    r15 = r15 * r7;
    r15 = r15 * r59;
    r75 = r24 * r93;
    r65 = r70 + r65;
    r65 = r65 + r121;
    r75 = r75 * r65;
    r84 = r118 + r84;
    r84 = r84 + r82;
    r84 = r84 + r25;
    r94 = r84 * r94;
    r25 = r75 + r94;
    r82 = r29 * r30;
    r117 = r91 + r117;
    r91 = r29 * r33;
    r91 = fmaf(r84, r91, r117 * r82);
    r82 = r29 * r24;
    r72 = r76 + r72;
    r72 = r72 + r115;
    r72 = r72 + r66;
    r66 = r29 * r20;
    r66 = fmaf(r65, r66, r72 * r82);
    r91 = r91 + r66;
    r91 = fmaf(r10, r91, r11 * r25);
    r127 = r40 + r127;
    r40 = r22 * r24;
    r25 = r22 * r33;
    r25 = fmaf(r65, r25, r117 * r40);
    r40 = r29 * r30;
    r82 = r29 * r20;
    r82 = fmaf(r84, r82, r72 * r40);
    r25 = r25 + r82;
    r91 = fmaf(r37, r127, r91);
    r91 = fmaf(r36, r55, r91);
    r91 = fmaf(r9, r25, r91);
    r25 = r7 * r7;
    r25 = r25 * r91;
    r127 = r2 * r2;
    r127 = r127 * r91;
    r127 = fmaf(r95, r127, r95 * r25);
    r93 = r20 * r93;
    r93 = r93 * r72;
    r94 = r93 + r94;
    r25 = r29 * r20;
    r40 = r29 * r33;
    r40 = fmaf(r72, r40, r117 * r25);
    r25 = r29 * r24;
    r115 = r29 * r30;
    r115 = fmaf(r65, r115, r84 * r25);
    r40 = r40 + r115;
    r40 = fmaf(r9, r40, r10 * r94);
    r94 = r30 * r22;
    r25 = r22 * r33;
    r25 = fmaf(r84, r25, r117 * r94);
    r25 = r25 + r66;
    r109 = r42 + r109;
    r77 = r88 + r77;
    r77 = r77 + r86;
    r40 = fmaf(r11, r25, r40);
    r40 = fmaf(r37, r109, r40);
    r40 = fmaf(r36, r77, r40);
    r77 = r40 * r8;
    r127 = fmaf(r102, r77, r127);
    r109 = r29 * r2;
    r25 = r20 * r22;
    r86 = r22 * r33;
    r86 = fmaf(r72, r86, r117 * r25);
    r86 = r86 + r115;
    r93 = r75 + r93;
    r93 = fmaf(r9, r93, r10 * r86);
    r108 = r51 + r108;
    r108 = r108 + r31;
    r31 = r29 * r24;
    r51 = r29 * r33;
    r51 = fmaf(r65, r51, r117 * r31);
    r51 = r51 + r82;
    r93 = fmaf(r36, r44, r93);
    r93 = fmaf(r37, r108, r93);
    r93 = fmaf(r11, r51, r93);
    r109 = r109 * r93;
    r127 = fmaf(r8, r109, r127);
    r109 = fmaf(r127, r56, r91 * r104);
    r77 = r48 * r93;
    r109 = fmaf(r63, r77, r109);
    r77 = r48 * r40;
    r51 = r7 * r91;
    r51 = fmaf(r113, r51, r63 * r77);
    r77 = r1 * r7;
    r77 = r77 * r127;
    r51 = fmaf(r63, r77, r51);
    r77 = r48 * r63;
    r127 = r0 * r29;
    r127 = r127 * r2;
    r127 = r127 * r59;
    r127 = fmaf(r3, r127, r77);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r109, r51, r127, r15);
    r11 = r1 * r7;
    r59 = r0 * r59;
    r59 = r59 * r102;
    r11 = fmaf(r59, r11, r77);
    r77 = r2 * r2;
    r59 = r7 * r7;
    r59 = fmaf(r95, r59, r95 * r77);
    r77 = fmaf(r59, r56, r104);
    r108 = r1 * r7;
    r108 = r108 * r59;
    r108 = fmaf(r7, r113, r63 * r108);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r15, r11, r77, r108);
    r59 = r6 * r5;
    r37 = r6 * r4;
    r37 = fmaf(r101, r37, r78 * r59);
    r59 = r6 * r4;
    r36 = r6 * r5;
    r36 = fmaf(r114, r36, r92 * r59);
    r59 = r6 * r5;
    r82 = r6 * r4;
    r82 = fmaf(r109, r82, r51 * r59);
    r59 = r6 * r4;
    r31 = r0 * r7;
    r31 = r31 * r5;
    r31 = r31 * r95;
    r31 = fmaf(r3, r31, r127 * r59);
    WriteSum4<float, float>((float *)inout_shared, r37, r36, r82, r31);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r31 = r6 * r4;
    r82 = r6 * r5;
    r82 = fmaf(r108, r82, r77 * r31);
    r31 = r6 * r5;
    r36 = r0 * r7;
    r36 = r36 * r4;
    r36 = r36 * r95;
    r36 = fmaf(r3, r36, r11 * r31);
    WriteSum2<float, float>((float *)inout_shared, r36, r82);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r82 = fmaf(r101, r101, r78 * r78);
    r36 = fmaf(r92, r92, r114 * r114);
    r31 = fmaf(r51, r51, r109 * r109);
    r37 = r0 * r0;
    r59 = 4.00000000000000000e+00;
    r49 = r49 * r49;
    r49 = 1.0 / r49;
    r37 = r37 * r1;
    r37 = r37 * r2;
    r37 = r37 * r7;
    r37 = r37 * r7;
    r37 = r37 * r59;
    r37 = r37 * r49;
    r37 = r37 * r3;
    r3 = fmaf(r127, r127, r37);
    WriteSum4<float, float>((float *)inout_shared, r82, r36, r31, r3);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r37 = fmaf(r11, r11, r37);
    r3 = fmaf(r77, r77, r108 * r108);
    WriteSum2<float, float>((float *)inout_shared, r37, r3);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r3 = fmaf(r78, r114, r101 * r92);
    r37 = fmaf(r101, r109, r78 * r51);
    r31 = fmaf(r78, r15, r101 * r127);
    r36 = fmaf(r101, r15, r78 * r11);
    WriteSum4<float, float>((float *)inout_shared, r3, r37, r31, r36);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r78 = fmaf(r78, r108, r101 * r77);
    r101 = fmaf(r114, r51, r92 * r109);
    r36 = fmaf(r114, r15, r92 * r127);
    r31 = fmaf(r92, r15, r114 * r11);
    WriteSum4<float, float>((float *)inout_shared, r78, r101, r36, r31);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r114 = fmaf(r114, r108, r92 * r77);
    r92 = fmaf(r109, r77, r51 * r108);
    r31 = fmaf(r51, r15, r109 * r127);
    r109 = fmaf(r109, r15, r51 * r11);
    WriteSum4<float, float>((float *)inout_shared, r114, r31, r109, r92);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r92 = fmaf(r127, r15, r11 * r15);
    r127 = fmaf(r108, r15, r127 * r77);
    r15 = fmaf(r77, r15, r11 * r108);
    WriteSum3<float, float>((float *)inout_shared, r92, r127, r15);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r15 = r2 * r48;
    r15 = r15 * r62;
    r127 = r7 * r48;
    r127 = r127 * r62;
    r92 = r2 * r58;
    r92 = r92 * r63;
    r77 = r7 * r58;
    r77 = r77 * r63;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 0 * out_calib_jac_num_alloc, global_thread_idx, r15,
        r127, r92, r77);
    r108 = r6 * r4;
    r11 = r6 * r5;
    r109 = r6 * r2;
    r109 = r109 * r48;
    r109 = r109 * r4;
    r31 = r6 * r7;
    r31 = r31 * r48;
    r31 = r31 * r5;
    r31 = fmaf(r62, r31, r62 * r109);
    r109 = r6 * r2;
    r109 = r109 * r58;
    r109 = r109 * r4;
    r62 = r6 * r7;
    r62 = r62 * r58;
    r62 = r62 * r5;
    r62 = fmaf(r63, r62, r63 * r109);
    WriteSum4<float, float>((float *)inout_shared, r31, r62, r108, r11);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r11 = r2 * r2;
    r11 = r11 * r48;
    r108 = r7 * r7;
    r108 = r108 * r48;
    r108 = fmaf(r111, r108, r111 * r11);
    r11 = r0 * r0;
    r111 = r58 * r58;
    r11 = r11 * r8;
    r11 = r11 * r111;
    r87 = fmaf(r11, r87, r11 * r99);
    WriteSum4<float, float>((float *)inout_shared, r108, r87, r23, r23);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r23 = r2 * r2;
    r23 = r23 * r58;
    r87 = r7 * r7;
    r87 = r87 * r58;
    r87 = fmaf(r112, r87, r112 * r23);
    WriteSum4<float, float>((float *)inout_shared, r87, r15, r127, r92);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r92 = 0.00000000000000000e+00;
    WriteSum2<float, float>((float *)inout_shared, r77, r92);
  };
  FlushSumShared<2, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r92 = r60 * r8;
    r77 = r29 * r28;
    r77 = r77 * r2;
    r77 = fmaf(r8, r77, r102 * r92);
    r92 = r50 * r2;
    r92 = r92 * r2;
    r77 = fmaf(r95, r92, r77);
    r127 = r50 * r7;
    r127 = r127 * r7;
    r77 = fmaf(r95, r127, r77);
    r127 = fmaf(r50, r104, r77 * r56);
    r92 = r28 * r48;
    r127 = fmaf(r63, r92, r127);
    r92 = r50 * r7;
    r15 = r60 * r48;
    r15 = fmaf(r63, r15, r113 * r92);
    r92 = r1 * r7;
    r92 = r92 * r77;
    r15 = fmaf(r63, r92, r15);
    r92 = r32 * r48;
    r77 = r57 * r7;
    r77 = r77 * r7;
    r87 = r29 * r32;
    r87 = r87 * r2;
    r87 = fmaf(r8, r87, r95 * r77);
    r77 = r21 * r8;
    r87 = fmaf(r102, r77, r87);
    r23 = r57 * r2;
    r23 = r23 * r2;
    r87 = fmaf(r95, r23, r87);
    r92 = fmaf(r87, r56, r63 * r92);
    r92 = fmaf(r57, r104, r92);
    r23 = r21 * r48;
    r77 = r57 * r7;
    r77 = fmaf(r113, r77, r63 * r23);
    r23 = r1 * r7;
    r23 = r23 * r87;
    r77 = fmaf(r63, r23, r77);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r127,
        r15, r92, r77);
    r23 = r35 * r48;
    r23 = fmaf(r63, r23, r27 * r104);
    r104 = r61 * r8;
    r87 = r27 * r7;
    r87 = r87 * r7;
    r87 = fmaf(r95, r87, r102 * r104);
    r104 = r27 * r2;
    r104 = r104 * r2;
    r87 = fmaf(r95, r104, r87);
    r95 = r29 * r35;
    r95 = r95 * r2;
    r87 = fmaf(r8, r95, r87);
    r23 = fmaf(r87, r56, r23);
    r56 = r61 * r48;
    r95 = r1 * r7;
    r95 = r95 * r87;
    r95 = fmaf(r63, r95, r63 * r56);
    r56 = r27 * r7;
    r95 = fmaf(r113, r56, r95);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r23, r95);
    r56 = r6 * r4;
    r113 = r6 * r5;
    r113 = fmaf(r15, r113, r127 * r56);
    r56 = r6 * r5;
    r63 = r6 * r4;
    r63 = fmaf(r92, r63, r77 * r56);
    r56 = r6 * r4;
    r87 = r6 * r5;
    r87 = fmaf(r95, r87, r23 * r56);
    WriteSum3<float, float>((float *)inout_shared, r113, r63, r87);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r87 = fmaf(r15, r15, r127 * r127);
    r63 = fmaf(r77, r77, r92 * r92);
    r113 = fmaf(r23, r23, r95 * r95);
    WriteSum3<float, float>((float *)inout_shared, r87, r63, r113);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r113 = fmaf(r15, r77, r127 * r92);
    r15 = fmaf(r15, r95, r127 * r23);
    r95 = fmaf(r77, r95, r92 * r23);
    WriteSum3<float, float>((float *)inout_shared, r113, r15, r95);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
}

void SimpleRadialRigResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *calib,
    unsigned int calib_num_alloc, SharedIndex *calib_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *out_res,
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
  SimpleRadialRigResJacFirstKernel<<<n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, sensor_from_rig_indices, calib,
      calib_num_alloc, calib_indices, point, point_num_alloc, point_indices,
      pixel, pixel_num_alloc, out_res, out_res_num_alloc, out_rTr, out_pose_jac,
      out_pose_jac_num_alloc, out_pose_njtr, out_pose_njtr_num_alloc,
      out_pose_precond_diag, out_pose_precond_diag_num_alloc,
      out_pose_precond_tril, out_pose_precond_tril_num_alloc,
      out_sensor_from_rig_jac, out_sensor_from_rig_jac_num_alloc,
      out_sensor_from_rig_njtr, out_sensor_from_rig_njtr_num_alloc,
      out_sensor_from_rig_precond_diag,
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