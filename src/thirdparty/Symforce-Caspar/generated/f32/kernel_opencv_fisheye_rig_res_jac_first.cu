#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) OpencvFisheyeRigResJacFirstKernel(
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
      r117, r118, r119, r120, r121, r122, r123, r124, r125, r126, r127, r128,
      r129, r130, r131, r132, r133, r134, r135, r136, r137, r138, r139, r140,
      r141, r142, r143, r144, r145, r146, r147, r148, r149, r150, r151, r152,
      r153, r154, r155, r156, r157, r158, r159, r160;
  LoadShared<4, float, float>(calib, 4 * calib_num_alloc, calib_indices_loc,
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
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r10, r11, r12);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r13 = 1.00000000000000000e+00;
    r14 = -2.00000000000000000e+00;
  };
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r15, r16, r17,
                       r18);
  };
  __syncthreads();
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r19,
                       r20, r21, r22);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r23 = r17 * r22;
    r24 = r16 * r19;
    r25 = r23 + r24;
    r26 = r18 * r21;
    r27 = r15 * r20;
    r25 = r25 + r26;
    r25 = fmaf(r6, r27, r25);
    r28 = r14 * r25;
    r28 = r28 * r25;
    r29 = r13 + r28;
    r30 = r17 * r19;
    r30 = fmaf(r6, r30, r16 * r22);
    r30 = fmaf(r18, r20, r30);
    r30 = fmaf(r15, r21, r30);
    r31 = r14 * r30;
    r31 = r31 * r30;
    r29 = r29 + r31;
    r7 = fmaf(r10, r29, r7);
    r32 = 2.00000000000000000e+00;
    r33 = r32 * r30;
    r34 = fmaf(r18, r19, r15 * r22);
    r35 = r16 * r21;
    r34 = fmaf(r6, r35, r34);
    r34 = fmaf(r17, r20, r34);
    r33 = r33 * r34;
    r35 = fmaf(r16, r20, r15 * r19);
    r35 = fmaf(r17, r21, r35);
    r35 = fmaf(r6, r35, r18 * r22);
    r36 = r14 * r35;
    r37 = fmaf(r25, r36, r33);
    r38 = r25 * r32;
    r38 = r38 * r34;
    r39 = r32 * r30;
    r39 = fmaf(r35, r39, r38);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r40, r41, r42);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r43 = r19 * r21;
    r43 = r43 * r32;
    r44 = r20 * r22;
    r44 = r44 * r32;
    r45 = r43 + r44;
    r46 = r21 * r22;
    r46 = r46 * r14;
    r47 = r19 * r20;
    r47 = r47 * r32;
    r48 = r46 + r47;
    r49 = r21 * r21;
    r49 = r49 * r14;
    r50 = r20 * r20;
    r50 = fmaf(r14, r50, r13);
    r51 = r49 + r50;
    r7 = fmaf(r11, r37, r7);
    r7 = fmaf(r12, r39, r7);
    r7 = fmaf(r42, r45, r7);
    r7 = fmaf(r41, r48, r7);
    r7 = fmaf(r40, r51, r7);
    r52 = r7 * r7;
    r53 = r7 * r7;
    r54 = r2 + r53;
    r55 = r25 * r32;
    r55 = fmaf(r35, r55, r33);
    r8 = fmaf(r10, r55, r8);
    r33 = r21 * r22;
    r33 = r33 * r32;
    r47 = r47 + r33;
    r49 = r13 + r49;
    r56 = r19 * r19;
    r56 = r56 * r14;
    r49 = r49 + r56;
    r57 = r20 * r21;
    r57 = r57 * r32;
    r58 = r19 * r22;
    r58 = r58 * r14;
    r59 = r57 + r58;
    r60 = r25 * r32;
    r60 = r60 * r30;
    r61 = fmaf(r34, r36, r60);
    r28 = r13 + r28;
    r62 = r14 * r34;
    r62 = r62 * r34;
    r28 = r28 + r62;
    r8 = fmaf(r40, r47, r8);
    r8 = fmaf(r41, r49, r8);
    r8 = fmaf(r42, r59, r8);
    r8 = fmaf(r12, r61, r8);
    r8 = fmaf(r11, r28, r8);
    r63 = r8 * r8;
    r38 = fmaf(r30, r36, r38);
    r9 = fmaf(r10, r38, r9);
    r64 = r20 * r22;
    r64 = r64 * r14;
    r43 = r43 + r64;
    r50 = r56 + r50;
    r56 = r19 * r22;
    r56 = r56 * r32;
    r57 = r57 + r56;
    r65 = r32 * r34;
    r65 = fmaf(r35, r65, r60);
    r31 = r13 + r31;
    r31 = r31 + r62;
    r9 = fmaf(r40, r43, r9);
    r9 = fmaf(r42, r50, r9);
    r9 = fmaf(r41, r57, r9);
    r9 = fmaf(r11, r65, r9);
    r9 = fmaf(r12, r31, r9);
    r54 = r54 + r63;
    r54 = fmaf(r9, r9, r54);
    r62 = 1.0 / r54;
    r52 = fmaf(r62, r52, r2);
    r60 = r8 * r8;
    r52 = fmaf(r62, r60, r52);
    r60 = sqrtf(r52);
    r66 = rsqrtf(r54);
    r67 = r9 * r66;
    r2 = copysignf(r2, r67);
    r67 = r2 + r67;
    r2 = atan2f(r60, r67);
    r68 = rsqrtf(r52);
    r69 = r2 * r68;
    r70 = r2 * r2;
  };
  LoadShared<4, float, float>(calib, 0 * calib_num_alloc, calib_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       calib_indices_loc[threadIdx.x].target, r71, r72, r73,
                       r74);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r75 = r2 * r2;
    r76 = r2 * r2;
    r77 = r1 * r2;
    r77 = fmaf(r2, r77, r0);
    r76 = fmaf(r77, r76, r74);
    r75 = fmaf(r76, r75, r73);
    r70 = fmaf(r75, r70, r13);
    r73 = r70 * r66;
    r74 = r71 * r7;
    r0 = r73 * r74;
    r4 = fmaf(r69, r0, r4);
    r5 = fmaf(r5, r6, r3);
    r3 = r69 * r73;
    r78 = r72 * r8;
    r5 = fmaf(r78, r3, r5);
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
    r3 = r32 * r7;
    r79 = r32 * r35;
    r80 = 5.00000000000000000e-01;
    r81 = r80 * r24;
    r82 = r80 * r26;
    r83 = r81 + r82;
    r84 = -5.00000000000000000e-01;
    r85 = r84 * r27;
    r86 = fmaf(r80, r23, r85);
    r83 = r83 + r86;
    r87 = r17 * r20;
    r87 = r87 * r84;
    r88 = r16 * r21;
    r88 = fmaf(r80, r88, r87);
    r89 = r15 * r22;
    r89 = r89 * r84;
    r90 = r18 * r19;
    r90 = r90 * r84;
    r91 = r89 + r90;
    r88 = r88 + r91;
    r92 = r30 * r88;
    r79 = fmaf(r32, r92, r83 * r79);
    r93 = r32 * r34;
    r94 = r17 * r19;
    r95 = r15 * r21;
    r95 = r95 * r84;
    r94 = fmaf(r80, r94, r95);
    r96 = r16 * r22;
    r96 = r96 * r84;
    r97 = r18 * r20;
    r97 = r97 * r84;
    r98 = r96 + r97;
    r94 = r94 + r98;
    r99 = r25 * r32;
    r100 = r16 * r20;
    r100 = r100 * r84;
    r101 = r17 * r21;
    r101 = r101 * r84;
    r102 = r100 + r101;
    r103 = r18 * r22;
    r103 = r103 * r80;
    r104 = r15 * r19;
    r104 = fmaf(r84, r104, r103);
    r102 = r102 + r104;
    r99 = r99 * r102;
    r93 = fmaf(r94, r93, r99);
    r79 = r79 + r93;
    r105 = r32 * r30;
    r105 = r105 * r102;
    r106 = r32 * r34;
    r106 = r106 * r83;
    r107 = r105 + r106;
    r108 = r14 * r25;
    r107 = fmaf(r88, r108, r107);
    r107 = fmaf(r94, r36, r107);
    r107 = fmaf(r11, r107, r12 * r79);
    r79 = r30 * r83;
    r108 = -4.00000000000000000e+00;
    r79 = r79 * r108;
    r109 = r25 * r108;
    r110 = r94 * r109;
    r111 = r79 + r110;
    r107 = fmaf(r10, r111, r107);
    r111 = r32 * r8;
    r112 = r14 * r34;
    r113 = r102 * r36;
    r112 = fmaf(r88, r112, r113);
    r114 = r32 * r30;
    r114 = r114 * r94;
    r115 = r25 * r32;
    r115 = fmaf(r83, r115, r114);
    r112 = r112 + r115;
    r116 = r34 * r102;
    r116 = r116 * r108;
    r110 = r116 + r110;
    r110 = fmaf(r11, r110, r12 * r112);
    r112 = r32 * r35;
    r112 = fmaf(r94, r112, r106);
    r106 = r25 * r32;
    r106 = fmaf(r88, r106, r105);
    r112 = r112 + r106;
    r110 = fmaf(r10, r112, r110);
    r111 = fmaf(r110, r111, r107 * r3);
    r3 = r32 * r9;
    r112 = r32 * r34;
    r112 = r112 * r88;
    r105 = r32 * r35;
    r105 = r105 * r102;
    r117 = r112 + r105;
    r115 = r115 + r117;
    r83 = fmaf(r83, r36, r14 * r92);
    r83 = r83 + r93;
    r83 = fmaf(r10, r83, r11 * r115);
    r116 = r79 + r116;
    r83 = fmaf(r12, r116, r83);
    r111 = fmaf(r83, r3, r111);
    r3 = r70 * r69;
    r116 = r54 * r54;
    r54 = r54 * r116;
    r54 = rsqrtf(r54);
    r79 = r84 * r54;
    r3 = r3 * r79;
    r115 = r74 * r3;
    r118 = r2 * r2;
    r119 = r80 * r68;
    r120 = 1.0 / r67;
    r119 = r119 * r120;
    r116 = 1.0 / r116;
    r120 = r6 * r116;
    r121 = r120 * r53;
    r122 = r32 * r8;
    r122 = r122 * r110;
    r122 = fmaf(r62, r122, r111 * r121);
    r123 = r111 * r120;
    r122 = fmaf(r63, r123, r122);
    r124 = r32 * r7;
    r124 = r124 * r107;
    r122 = fmaf(r62, r124, r122);
    r67 = r67 * r67;
    r124 = 1.0 / r67;
    r124 = r60 * r124;
    r60 = r6 * r124;
    r123 = r9 * r111;
    r83 = fmaf(r83, r66, r79 * r123);
    r83 = fmaf(r83, r60, r122 * r119);
    r123 = r76 * r83;
    r125 = r32 * r2;
    r126 = r67 + r52;
    r126 = 1.0 / r126;
    r67 = r126 * r67;
    r125 = r125 * r67;
    r126 = r2 * r2;
    r127 = r77 * r83;
    r128 = r1 * r125;
    r129 = r2 * r2;
    r128 = r128 * r129;
    r127 = fmaf(r83, r128, r125 * r127);
    r126 = fmaf(r127, r126, r125 * r123);
    r123 = r75 * r83;
    r123 = fmaf(r125, r123, r126 * r118);
    r118 = r123 * r74;
    r126 = r66 * r69;
    r118 = fmaf(r126, r118, r111 * r115);
    r127 = r83 * r68;
    r127 = r127 * r67;
    r118 = fmaf(r0, r127, r118);
    r130 = r84 * r2;
    r131 = r52 * r52;
    r131 = r52 * r131;
    r131 = rsqrtf(r131);
    r130 = r130 * r131;
    r130 = r130 * r0;
    r132 = r71 * r107;
    r132 = r132 * r69;
    r118 = fmaf(r73, r132, r118);
    r118 = fmaf(r122, r130, r118);
    r132 = r72 * r110;
    r132 = r132 * r69;
    r127 = r84 * r2;
    r127 = r127 * r122;
    r127 = r127 * r131;
    r127 = r127 * r73;
    r127 = fmaf(r78, r127, r73 * r132);
    r132 = r83 * r68;
    r132 = r132 * r73;
    r132 = r132 * r67;
    r127 = fmaf(r78, r132, r127);
    r122 = r78 * r126;
    r133 = r111 * r78;
    r127 = fmaf(r3, r133, r127);
    r127 = fmaf(r123, r122, r127);
    r105 = r114 + r105;
    r114 = r25 * r32;
    r26 = r84 * r26;
    r27 = fmaf(r80, r27, r26);
    r23 = r84 * r23;
    r24 = r84 * r24;
    r133 = r23 + r24;
    r27 = r27 + r133;
    r114 = r114 * r27;
    r132 = r32 * r34;
    r134 = r18 * r19;
    r134 = r134 * r80;
    r135 = r17 * r20;
    r135 = r135 * r80;
    r136 = r134 + r135;
    r137 = r15 * r22;
    r138 = r16 * r21;
    r138 = r138 * r84;
    r137 = fmaf(r80, r137, r138);
    r136 = r136 + r137;
    r132 = fmaf(r136, r132, r114);
    r105 = r105 + r132;
    r139 = r30 * r102;
    r139 = r139 * r108;
    r140 = r136 * r109;
    r141 = r139 + r140;
    r141 = fmaf(r10, r141, r12 * r105);
    r105 = r14 * r25;
    r105 = fmaf(r136, r36, r94 * r105);
    r142 = r32 * r34;
    r142 = r142 * r102;
    r143 = r32 * r30;
    r143 = fmaf(r27, r143, r142);
    r105 = r105 + r143;
    r141 = fmaf(r11, r105, r141);
    r105 = r71 * r141;
    r105 = r105 * r69;
    r144 = r32 * r8;
    r145 = r14 * r34;
    r145 = fmaf(r94, r145, r99);
    r99 = r32 * r30;
    r99 = r99 * r136;
    r145 = r145 + r99;
    r145 = fmaf(r27, r36, r145);
    r146 = r25 * r32;
    r147 = r32 * r35;
    r147 = fmaf(r136, r147, r94 * r146);
    r147 = r147 + r143;
    r147 = fmaf(r10, r147, r12 * r145);
    r145 = r34 * r27;
    r146 = r108 * r145;
    r140 = r140 + r146;
    r147 = fmaf(r11, r140, r147);
    r140 = r32 * r7;
    r140 = fmaf(r141, r140, r147 * r144);
    r144 = r32 * r9;
    r136 = r14 * r30;
    r136 = fmaf(r94, r136, r113);
    r136 = r136 + r132;
    r132 = r32 * r35;
    r132 = fmaf(r27, r132, r99);
    r132 = r132 + r93;
    r132 = fmaf(r11, r132, r10 * r136);
    r146 = r139 + r146;
    r132 = fmaf(r12, r146, r132);
    r140 = fmaf(r132, r144, r140);
    r105 = fmaf(r140, r115, r73 * r105);
    r144 = r9 * r140;
    r144 = fmaf(r79, r144, r132 * r66);
    r132 = r32 * r7;
    r132 = r132 * r141;
    r146 = r140 * r120;
    r146 = fmaf(r63, r146, r62 * r132);
    r132 = r32 * r8;
    r132 = r132 * r147;
    r146 = fmaf(r62, r132, r146);
    r146 = fmaf(r140, r121, r146);
    r144 = fmaf(r146, r119, r144 * r60);
    r132 = r144 * r68;
    r132 = r132 * r67;
    r105 = fmaf(r0, r132, r105);
    r139 = r75 * r144;
    r136 = r2 * r2;
    r93 = r76 * r144;
    r99 = r2 * r2;
    r94 = r77 * r144;
    r94 = fmaf(r144, r128, r125 * r94);
    r99 = fmaf(r94, r99, r125 * r93);
    r136 = fmaf(r99, r136, r125 * r139);
    r139 = r136 * r74;
    r105 = fmaf(r126, r139, r105);
    r105 = fmaf(r146, r130, r105);
    r139 = r84 * r2;
    r139 = r139 * r146;
    r139 = r139 * r131;
    r139 = r139 * r73;
    r139 = fmaf(r78, r139, r136 * r122);
    r146 = r144 * r68;
    r146 = r146 * r73;
    r146 = r146 * r67;
    r139 = fmaf(r78, r146, r139);
    r132 = r140 * r78;
    r139 = fmaf(r3, r132, r139);
    r99 = r72 * r147;
    r99 = r99 * r69;
    r139 = fmaf(r73, r99, r139);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r118, r127,
        r105, r139);
    r99 = r2 * r2;
    r132 = r32 * r9;
    r146 = r34 * r108;
    r18 = r18 * r20;
    r18 = r18 * r80;
    r93 = r15 * r21;
    r93 = r93 * r80;
    r94 = r18 + r93;
    r148 = r16 * r22;
    r149 = r17 * r19;
    r149 = r149 * r84;
    r148 = fmaf(r80, r148, r149);
    r94 = r94 + r148;
    r146 = r146 * r94;
    r92 = r108 * r92;
    r150 = r146 + r92;
    r151 = r25 * r32;
    r151 = r151 * r94;
    r142 = r142 + r151;
    r152 = r14 * r30;
    r142 = fmaf(r27, r152, r142);
    r142 = fmaf(r88, r36, r142);
    r142 = fmaf(r10, r142, r12 * r150);
    r150 = r32 * r35;
    r150 = fmaf(r32, r145, r94 * r150);
    r150 = r150 + r106;
    r142 = fmaf(r11, r150, r142);
    r150 = r32 * r8;
    r152 = r32 * r30;
    r152 = r152 * r94;
    r114 = r114 + r152;
    r114 = r114 + r117;
    r94 = fmaf(r94, r36, r14 * r145);
    r94 = r94 + r106;
    r94 = fmaf(r12, r94, r10 * r114);
    r102 = r102 * r109;
    r146 = r146 + r102;
    r94 = fmaf(r11, r146, r94);
    r150 = fmaf(r94, r150, r142 * r132);
    r132 = r32 * r7;
    r152 = r112 + r152;
    r112 = r14 * r25;
    r152 = fmaf(r27, r112, r152);
    r152 = r152 + r113;
    r102 = r92 + r102;
    r102 = fmaf(r10, r102, r11 * r152);
    r152 = r32 * r35;
    r152 = fmaf(r88, r152, r151);
    r152 = r152 + r143;
    r102 = fmaf(r12, r152, r102);
    r150 = fmaf(r102, r132, r150);
    r132 = r150 * r120;
    r132 = fmaf(r150, r121, r63 * r132);
    r152 = r32 * r8;
    r152 = r152 * r94;
    r132 = fmaf(r62, r152, r132);
    r143 = r32 * r7;
    r143 = r143 * r102;
    r132 = fmaf(r62, r143, r132);
    r143 = r9 * r150;
    r142 = fmaf(r142, r66, r79 * r143);
    r142 = fmaf(r142, r60, r132 * r119);
    r143 = r76 * r142;
    r152 = r2 * r2;
    r151 = r77 * r142;
    r151 = fmaf(r125, r151, r142 * r128);
    r152 = fmaf(r151, r152, r125 * r143);
    r143 = r75 * r142;
    r143 = fmaf(r125, r143, r152 * r99);
    r99 = r143 * r74;
    r152 = r71 * r102;
    r152 = r152 * r69;
    r152 = fmaf(r73, r152, r126 * r99);
    r99 = r142 * r68;
    r99 = r99 * r67;
    r152 = fmaf(r0, r99, r152);
    r152 = fmaf(r150, r115, r152);
    r152 = fmaf(r132, r130, r152);
    r99 = r84 * r2;
    r99 = r99 * r132;
    r99 = r99 * r131;
    r99 = r99 * r73;
    r132 = r142 * r68;
    r132 = r132 * r73;
    r132 = r132 * r67;
    r132 = fmaf(r78, r132, r78 * r99);
    r99 = r72 * r94;
    r99 = r99 * r69;
    r132 = fmaf(r73, r99, r132);
    r151 = r150 * r78;
    r132 = fmaf(r3, r151, r132);
    r132 = fmaf(r143, r122, r132);
    r151 = r32 * r51;
    r99 = r32 * r47;
    r99 = fmaf(r8, r99, r7 * r151);
    r151 = r32 * r43;
    r99 = fmaf(r9, r151, r99);
    r151 = r9 * r99;
    r151 = fmaf(r43, r66, r79 * r151);
    r88 = r99 * r120;
    r92 = r32 * r51;
    r92 = r92 * r7;
    r92 = fmaf(r62, r92, r63 * r88);
    r88 = r32 * r47;
    r88 = r88 * r8;
    r92 = fmaf(r62, r88, r92);
    r92 = fmaf(r99, r121, r92);
    r151 = fmaf(r92, r119, r151 * r60);
    r88 = r151 * r68;
    r88 = r88 * r67;
    r113 = r71 * r51;
    r113 = r113 * r69;
    r113 = fmaf(r73, r113, r0 * r88);
    r88 = r75 * r151;
    r112 = r2 * r2;
    r27 = r2 * r2;
    r146 = r77 * r151;
    r146 = fmaf(r125, r146, r151 * r128);
    r114 = r76 * r151;
    r114 = fmaf(r125, r114, r146 * r27);
    r112 = fmaf(r114, r112, r125 * r88);
    r88 = r112 * r74;
    r113 = fmaf(r126, r88, r113);
    r113 = fmaf(r99, r115, r113);
    r113 = fmaf(r92, r130, r113);
    r88 = r72 * r47;
    r88 = r88 * r69;
    r114 = r151 * r68;
    r114 = r114 * r73;
    r114 = r114 * r67;
    r114 = fmaf(r78, r114, r73 * r88);
    r88 = r99 * r78;
    r114 = fmaf(r3, r88, r114);
    r27 = r84 * r2;
    r27 = r27 * r92;
    r27 = r27 * r131;
    r27 = r27 * r73;
    r114 = fmaf(r78, r27, r114);
    r114 = fmaf(r112, r122, r114);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r152, r132,
        r113, r114);
    r27 = r32 * r48;
    r88 = r32 * r49;
    r88 = fmaf(r8, r88, r7 * r27);
    r27 = r32 * r57;
    r88 = fmaf(r9, r27, r88);
    r27 = r88 * r120;
    r92 = r32 * r48;
    r92 = r92 * r7;
    r92 = fmaf(r62, r92, r63 * r27);
    r27 = r32 * r49;
    r27 = r27 * r8;
    r92 = fmaf(r62, r27, r92);
    r92 = fmaf(r88, r121, r92);
    r27 = fmaf(r88, r115, r92 * r130);
    r146 = r9 * r88;
    r146 = fmaf(r57, r66, r79 * r146);
    r146 = fmaf(r146, r60, r92 * r119);
    r106 = r75 * r146;
    r145 = r2 * r2;
    r117 = r2 * r2;
    r153 = r77 * r146;
    r153 = fmaf(r125, r153, r146 * r128);
    r154 = r76 * r146;
    r154 = fmaf(r125, r154, r153 * r117);
    r145 = fmaf(r154, r145, r125 * r106);
    r106 = r145 * r74;
    r27 = fmaf(r126, r106, r27);
    r154 = r71 * r48;
    r154 = r154 * r69;
    r27 = fmaf(r73, r154, r27);
    r117 = r146 * r68;
    r117 = r117 * r67;
    r27 = fmaf(r0, r117, r27);
    r117 = r88 * r78;
    r117 = fmaf(r145, r122, r3 * r117);
    r154 = r72 * r49;
    r154 = r154 * r69;
    r117 = fmaf(r73, r154, r117);
    r106 = r146 * r68;
    r106 = r106 * r73;
    r106 = r106 * r67;
    r117 = fmaf(r78, r106, r117);
    r153 = r84 * r2;
    r153 = r153 * r92;
    r153 = r153 * r131;
    r153 = r153 * r73;
    r117 = fmaf(r78, r153, r117);
    r153 = r32 * r45;
    r106 = r32 * r59;
    r106 = fmaf(r8, r106, r7 * r153);
    r153 = r32 * r50;
    r106 = fmaf(r9, r153, r106);
    r153 = r106 * r120;
    r153 = fmaf(r63, r153, r106 * r121);
    r154 = r32 * r45;
    r154 = r154 * r7;
    r153 = fmaf(r62, r154, r153);
    r92 = r32 * r59;
    r92 = r92 * r8;
    r153 = fmaf(r62, r92, r153);
    r92 = r9 * r106;
    r92 = fmaf(r50, r66, r79 * r92);
    r92 = fmaf(r92, r60, r153 * r119);
    r154 = r92 * r68;
    r154 = r154 * r67;
    r155 = r75 * r92;
    r156 = r2 * r2;
    r157 = r2 * r2;
    r158 = r77 * r92;
    r158 = fmaf(r125, r158, r92 * r128);
    r159 = r76 * r92;
    r159 = fmaf(r125, r159, r158 * r157);
    r156 = fmaf(r159, r156, r125 * r155);
    r155 = r156 * r74;
    r155 = fmaf(r126, r155, r0 * r154);
    r154 = r71 * r45;
    r154 = r154 * r69;
    r155 = fmaf(r73, r154, r155);
    r155 = fmaf(r106, r115, r155);
    r155 = fmaf(r153, r130, r155);
    r154 = r106 * r78;
    r159 = r92 * r68;
    r159 = r159 * r73;
    r159 = r159 * r67;
    r159 = fmaf(r78, r159, r3 * r154);
    r154 = r84 * r2;
    r154 = r154 * r153;
    r154 = r154 * r131;
    r154 = r154 * r73;
    r159 = fmaf(r78, r154, r159);
    r153 = r72 * r59;
    r153 = r153 * r69;
    r159 = fmaf(r73, r153, r159);
    r159 = fmaf(r156, r122, r159);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r27, r117,
        r155, r159);
    r153 = r6 * r4;
    r154 = r6 * r5;
    r154 = fmaf(r127, r154, r118 * r153);
    r153 = r6 * r5;
    r157 = r6 * r4;
    r157 = fmaf(r105, r157, r139 * r153);
    r153 = r6 * r5;
    r158 = r6 * r4;
    r158 = fmaf(r152, r158, r132 * r153);
    r153 = r6 * r4;
    r160 = r6 * r5;
    r160 = fmaf(r114, r160, r113 * r153);
    WriteSum4<float, float>((float *)inout_shared, r154, r157, r158, r160);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r160 = r6 * r4;
    r158 = r6 * r5;
    r158 = fmaf(r117, r158, r27 * r160);
    r160 = r6 * r5;
    r157 = r6 * r4;
    r157 = fmaf(r155, r157, r159 * r160);
    WriteSum2<float, float>((float *)inout_shared, r158, r157);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r157 = fmaf(r127, r127, r118 * r118);
    r158 = fmaf(r139, r139, r105 * r105);
    r160 = fmaf(r132, r132, r152 * r152);
    r154 = fmaf(r113, r113, r114 * r114);
    WriteSum4<float, float>((float *)inout_shared, r157, r158, r160, r154);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r154 = fmaf(r27, r27, r117 * r117);
    r160 = fmaf(r155, r155, r159 * r159);
    WriteSum2<float, float>((float *)inout_shared, r154, r160);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r160 = fmaf(r118, r105, r127 * r139);
    r154 = fmaf(r118, r152, r127 * r132);
    r158 = fmaf(r118, r113, r127 * r114);
    r157 = fmaf(r118, r27, r127 * r117);
    WriteSum4<float, float>((float *)inout_shared, r160, r154, r158, r157);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r118 = fmaf(r118, r155, r127 * r159);
    r127 = fmaf(r105, r152, r139 * r132);
    r157 = fmaf(r139, r114, r105 * r113);
    r158 = fmaf(r105, r27, r139 * r117);
    WriteSum4<float, float>((float *)inout_shared, r118, r127, r157, r158);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r105 = fmaf(r105, r155, r139 * r159);
    r139 = fmaf(r132, r114, r152 * r113);
    r158 = fmaf(r152, r27, r132 * r117);
    r132 = fmaf(r132, r159, r152 * r155);
    WriteSum4<float, float>((float *)inout_shared, r105, r139, r158, r132);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r132 = fmaf(r113, r27, r114 * r117);
    r114 = fmaf(r114, r159, r113 * r155);
    r159 = fmaf(r117, r159, r27 * r155);
    WriteSum3<float, float>((float *)inout_shared, r132, r114, r159);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r159 = r32 * r7;
    r114 = r32 * r30;
    r135 = r135 + r138;
    r135 = r135 + r91;
    r91 = r32 * r35;
    r82 = r85 + r82;
    r82 = r82 + r133;
    r91 = fmaf(r82, r91, r135 * r114);
    r114 = r25 * r32;
    r133 = r16 * r20;
    r133 = r133 * r80;
    r132 = r17 * r21;
    r132 = r132 * r80;
    r117 = r133 + r132;
    r117 = r117 + r104;
    r104 = r32 * r34;
    r97 = r97 + r95;
    r97 = r97 + r148;
    r104 = fmaf(r97, r104, r117 * r114);
    r91 = r91 + r104;
    r91 = fmaf(r41, r45, r12 * r91);
    r114 = r19 * r20;
    r114 = r114 * r14;
    r33 = r33 + r114;
    r148 = r30 * r108;
    r148 = r148 * r82;
    r155 = r97 * r109;
    r27 = r148 + r155;
    r113 = r14 * r25;
    r113 = fmaf(r97, r36, r135 * r113);
    r158 = r32 * r30;
    r139 = r32 * r34;
    r139 = fmaf(r82, r139, r117 * r158);
    r113 = r113 + r139;
    r91 = fmaf(r42, r33, r91);
    r91 = fmaf(r10, r27, r91);
    r91 = fmaf(r11, r113, r91);
    r113 = r32 * r8;
    r27 = r34 * r108;
    r27 = r27 * r117;
    r155 = r27 + r155;
    r33 = r14 * r34;
    r33 = fmaf(r117, r36, r135 * r33);
    r158 = r32 * r30;
    r105 = r25 * r32;
    r105 = fmaf(r82, r105, r97 * r158);
    r33 = r33 + r105;
    r33 = fmaf(r12, r33, r11 * r155);
    r155 = r21 * r21;
    r158 = r22 * r22;
    r158 = r158 * r6;
    r152 = r155 + r158;
    r157 = r19 * r19;
    r127 = r20 * r20;
    r127 = r127 * r6;
    r118 = r157 + r127;
    r154 = r152 + r118;
    r160 = r25 * r32;
    r153 = r32 * r35;
    r153 = fmaf(r97, r153, r135 * r160);
    r153 = r153 + r139;
    r33 = fmaf(r42, r154, r33);
    r33 = fmaf(r41, r59, r33);
    r33 = fmaf(r10, r153, r33);
    r113 = fmaf(r33, r113, r91 * r159);
    r159 = r32 * r9;
    r153 = r32 * r34;
    r154 = r32 * r35;
    r154 = fmaf(r117, r154, r135 * r153);
    r154 = r154 + r105;
    r105 = r14 * r30;
    r82 = fmaf(r82, r36, r135 * r105);
    r82 = r82 + r104;
    r82 = fmaf(r10, r82, r11 * r154);
    r127 = r155 + r127;
    r155 = r22 * r22;
    r154 = r19 * r19;
    r154 = r154 * r6;
    r104 = r155 + r154;
    r127 = r127 + r104;
    r105 = r20 * r21;
    r105 = r105 * r14;
    r58 = r58 + r105;
    r27 = r148 + r27;
    r82 = fmaf(r41, r127, r82);
    r82 = fmaf(r42, r58, r82);
    r82 = fmaf(r12, r27, r82);
    r113 = fmaf(r82, r159, r113);
    r159 = r71 * r91;
    r159 = r159 * r69;
    r159 = fmaf(r73, r159, r113 * r115);
    r27 = r32 * r7;
    r27 = r27 * r91;
    r27 = fmaf(r113, r121, r62 * r27);
    r58 = r113 * r120;
    r27 = fmaf(r63, r58, r27);
    r127 = r32 * r8;
    r127 = r127 * r33;
    r27 = fmaf(r62, r127, r27);
    r127 = r9 * r113;
    r82 = fmaf(r82, r66, r79 * r127);
    r82 = fmaf(r82, r60, r27 * r119);
    r127 = r82 * r68;
    r127 = r127 * r67;
    r159 = fmaf(r0, r127, r159);
    r58 = r2 * r2;
    r148 = r76 * r82;
    r135 = r2 * r2;
    r153 = r77 * r82;
    r153 = fmaf(r82, r128, r125 * r153);
    r135 = fmaf(r153, r135, r125 * r148);
    r148 = r75 * r82;
    r148 = fmaf(r125, r148, r135 * r58);
    r58 = r148 * r74;
    r159 = fmaf(r126, r58, r159);
    r159 = fmaf(r27, r130, r159);
    r58 = r82 * r68;
    r58 = r58 * r73;
    r58 = r58 * r67;
    r58 = fmaf(r78, r58, r148 * r122);
    r127 = r113 * r78;
    r58 = fmaf(r3, r127, r58);
    r135 = r72 * r33;
    r135 = r135 * r69;
    r58 = fmaf(r73, r135, r58);
    r153 = r84 * r2;
    r153 = r153 * r27;
    r153 = r153 * r131;
    r153 = r153 * r73;
    r58 = fmaf(r78, r153, r58);
    r153 = r32 * r7;
    r135 = r32 * r30;
    r93 = r149 + r93;
    r93 = r93 + r98;
    r98 = r32 * r35;
    r100 = r103 + r100;
    r127 = r15 * r19;
    r127 = r127 * r80;
    r100 = r100 + r132;
    r100 = r100 + r127;
    r98 = fmaf(r100, r98, r93 * r135);
    r135 = r25 * r32;
    r24 = r24 + r26;
    r24 = r24 + r86;
    r86 = r32 * r34;
    r89 = r89 + r87;
    r89 = r89 + r134;
    r89 = r89 + r138;
    r86 = fmaf(r89, r86, r24 * r135);
    r98 = r98 + r86;
    r135 = r19 * r21;
    r135 = r135 * r14;
    r64 = r64 + r135;
    r64 = fmaf(r40, r64, r12 * r98);
    r98 = r21 * r21;
    r98 = r98 * r6;
    r155 = r155 + r98;
    r155 = r155 + r118;
    r118 = r30 * r108;
    r118 = r118 * r100;
    r138 = r89 * r109;
    r134 = r118 + r138;
    r132 = r14 * r25;
    r132 = fmaf(r89, r36, r93 * r132);
    r80 = r32 * r34;
    r27 = r32 * r30;
    r27 = fmaf(r24, r27, r100 * r80);
    r132 = r132 + r27;
    r64 = fmaf(r42, r155, r64);
    r64 = fmaf(r10, r134, r64);
    r64 = fmaf(r11, r132, r64);
    r153 = r153 * r64;
    r132 = r32 * r9;
    r134 = r32 * r34;
    r155 = r32 * r35;
    r155 = fmaf(r24, r155, r93 * r134);
    r134 = r25 * r32;
    r80 = r32 * r30;
    r80 = fmaf(r89, r80, r100 * r134);
    r155 = r155 + r80;
    r134 = r14 * r30;
    r100 = fmaf(r100, r36, r93 * r134);
    r100 = r100 + r86;
    r100 = fmaf(r10, r100, r11 * r155);
    r158 = r157 + r158;
    r157 = r20 * r20;
    r98 = r157 + r98;
    r158 = r158 + r98;
    r155 = r34 * r108;
    r155 = r155 * r24;
    r118 = r118 + r155;
    r100 = fmaf(r42, r43, r100);
    r100 = fmaf(r40, r158, r100);
    r100 = fmaf(r12, r118, r100);
    r118 = r32 * r7;
    r118 = fmaf(r64, r118, r100 * r132);
    r132 = r32 * r8;
    r158 = r14 * r34;
    r24 = fmaf(r24, r36, r93 * r158);
    r24 = r24 + r80;
    r42 = fmaf(r42, r47, r12 * r24);
    r105 = r56 + r105;
    r56 = r25 * r32;
    r24 = r32 * r35;
    r24 = fmaf(r89, r24, r93 * r56);
    r24 = r24 + r27;
    r138 = r155 + r138;
    r42 = fmaf(r40, r105, r42);
    r42 = fmaf(r10, r24, r42);
    r42 = fmaf(r11, r138, r42);
    r118 = fmaf(r42, r132, r118);
    r132 = r118 * r120;
    r132 = fmaf(r63, r132, r62 * r153);
    r153 = r32 * r8;
    r153 = r153 * r42;
    r132 = fmaf(r62, r153, r132);
    r132 = fmaf(r118, r121, r132);
    r153 = r9 * r118;
    r153 = fmaf(r79, r153, r100 * r66);
    r153 = fmaf(r132, r119, r153 * r60);
    r100 = r153 * r68;
    r100 = r100 * r67;
    r100 = fmaf(r0, r100, r132 * r130);
    r138 = r75 * r153;
    r24 = r2 * r2;
    r105 = r76 * r153;
    r155 = r2 * r2;
    r27 = r77 * r153;
    r27 = fmaf(r125, r27, r153 * r128);
    r155 = fmaf(r27, r155, r125 * r105);
    r24 = fmaf(r155, r24, r125 * r138);
    r138 = r24 * r74;
    r100 = fmaf(r126, r138, r100);
    r155 = r71 * r64;
    r155 = r155 * r69;
    r100 = fmaf(r73, r155, r100);
    r100 = fmaf(r118, r115, r100);
    r155 = r72 * r42;
    r155 = r155 * r69;
    r155 = fmaf(r24, r122, r73 * r155);
    r138 = r84 * r2;
    r138 = r138 * r132;
    r138 = r138 * r131;
    r138 = r138 * r73;
    r155 = fmaf(r78, r138, r155);
    r132 = r153 * r68;
    r132 = r132 * r73;
    r132 = r132 * r67;
    r155 = fmaf(r78, r132, r155);
    r105 = r118 * r78;
    r155 = fmaf(r3, r105, r155);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r159, r58, r100, r155);
    r105 = r14 * r25;
    r85 = r81 + r85;
    r85 = r85 + r23;
    r85 = r85 + r26;
    r101 = r103 + r101;
    r101 = r101 + r133;
    r101 = r101 + r127;
    r105 = fmaf(r101, r36, r85 * r105);
    r127 = r32 * r30;
    r95 = r96 + r95;
    r95 = r95 + r149;
    r95 = r95 + r18;
    r18 = r32 * r34;
    r87 = r90 + r87;
    r87 = r87 + r137;
    r18 = fmaf(r87, r18, r95 * r127);
    r105 = r105 + r18;
    r127 = r30 * r108;
    r127 = r127 * r87;
    r109 = r101 * r109;
    r137 = r127 + r109;
    r137 = fmaf(r10, r137, r11 * r105);
    r154 = r157 + r154;
    r154 = r154 + r152;
    r152 = r32 * r30;
    r157 = r32 * r35;
    r157 = fmaf(r87, r157, r85 * r152);
    r152 = r32 * r34;
    r105 = r25 * r32;
    r105 = fmaf(r95, r105, r101 * r152);
    r157 = r157 + r105;
    r137 = fmaf(r40, r48, r137);
    r137 = fmaf(r41, r154, r137);
    r137 = fmaf(r12, r157, r137);
    r157 = r71 * r137;
    r157 = r157 * r69;
    r154 = r32 * r9;
    r108 = r34 * r108;
    r108 = r108 * r95;
    r127 = r127 + r108;
    r152 = r32 * r34;
    r90 = r32 * r35;
    r90 = fmaf(r95, r90, r85 * r152);
    r152 = r32 * r30;
    r149 = r25 * r32;
    r149 = fmaf(r87, r149, r101 * r152);
    r90 = r90 + r149;
    r90 = fmaf(r11, r90, r12 * r127);
    r135 = r44 + r135;
    r44 = r14 * r30;
    r87 = fmaf(r87, r36, r85 * r44);
    r87 = r87 + r105;
    r90 = fmaf(r41, r135, r90);
    r90 = fmaf(r40, r57, r90);
    r90 = fmaf(r10, r87, r90);
    r87 = r32 * r7;
    r87 = fmaf(r137, r87, r90 * r154);
    r154 = r32 * r8;
    r109 = r108 + r109;
    r108 = r25 * r32;
    r135 = r32 * r35;
    r135 = fmaf(r101, r135, r85 * r108);
    r135 = r135 + r18;
    r135 = fmaf(r10, r135, r11 * r109);
    r10 = r14 * r34;
    r36 = fmaf(r95, r36, r85 * r10);
    r36 = r36 + r149;
    r114 = r46 + r114;
    r98 = r104 + r98;
    r135 = fmaf(r12, r36, r135);
    r135 = fmaf(r41, r114, r135);
    r135 = fmaf(r40, r98, r135);
    r87 = fmaf(r135, r154, r87);
    r154 = r32 * r7;
    r154 = r154 * r137;
    r154 = fmaf(r62, r154, r87 * r121);
    r98 = r87 * r120;
    r154 = fmaf(r63, r98, r154);
    r40 = r32 * r8;
    r40 = r40 * r135;
    r154 = fmaf(r62, r40, r154);
    r40 = r9 * r87;
    r40 = fmaf(r79, r40, r90 * r66);
    r40 = fmaf(r40, r60, r154 * r119);
    r90 = r40 * r68;
    r90 = r90 * r67;
    r90 = fmaf(r0, r90, r73 * r157);
    r157 = r75 * r40;
    r98 = r2 * r2;
    r114 = r76 * r40;
    r41 = r2 * r2;
    r36 = r77 * r40;
    r36 = fmaf(r40, r128, r125 * r36);
    r41 = fmaf(r36, r41, r125 * r114);
    r98 = fmaf(r41, r98, r125 * r157);
    r157 = r98 * r74;
    r90 = fmaf(r126, r157, r90);
    r90 = fmaf(r154, r130, r90);
    r90 = fmaf(r87, r115, r90);
    r157 = r72 * r135;
    r157 = r157 * r69;
    r157 = fmaf(r98, r122, r73 * r157);
    r41 = r87 * r78;
    r157 = fmaf(r3, r41, r157);
    r114 = r40 * r68;
    r114 = r114 * r73;
    r114 = r114 * r67;
    r157 = fmaf(r78, r114, r157);
    r36 = r84 * r2;
    r36 = r36 * r154;
    r36 = r36 * r131;
    r36 = r36 * r73;
    r157 = fmaf(r78, r36, r157);
    r36 = r6 * r7;
    r36 = r36 * r70;
    r36 = r36 * r54;
    r36 = r36 * r69;
    r114 = r9 * r54;
    r114 = r114 * r124;
    r124 = r14 * r7;
    r124 = r124 * r8;
    r124 = r124 * r8;
    r41 = r32 * r7;
    r41 = fmaf(r62, r41, r116 * r124);
    r124 = r14 * r7;
    r124 = r124 * r7;
    r124 = r124 * r7;
    r41 = fmaf(r116, r124, r41);
    r124 = fmaf(r41, r119, r7 * r114);
    r154 = r75 * r124;
    r12 = r2 * r2;
    r104 = r2 * r2;
    r46 = r77 * r124;
    r46 = fmaf(r124, r128, r125 * r46);
    r149 = r76 * r124;
    r149 = fmaf(r125, r149, r46 * r104);
    r12 = fmaf(r149, r12, r125 * r154);
    r154 = r12 * r74;
    r154 = fmaf(r126, r154, r74 * r36);
    r36 = r71 * r69;
    r154 = fmaf(r73, r36, r154);
    r149 = r124 * r68;
    r149 = r149 * r67;
    r154 = fmaf(r0, r149, r154);
    r154 = fmaf(r41, r130, r154);
    r149 = r124 * r68;
    r149 = r149 * r73;
    r149 = r149 * r67;
    r36 = r6 * r7;
    r36 = r36 * r70;
    r36 = r36 * r54;
    r36 = r36 * r69;
    r36 = fmaf(r78, r36, r78 * r149);
    r149 = r84 * r2;
    r149 = r149 * r41;
    r149 = r149 * r131;
    r149 = r149 * r73;
    r36 = fmaf(r78, r149, r36);
    r36 = fmaf(r12, r122, r36);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r90, r157, r154, r36);
    r149 = r14 * r7;
    r149 = r149 * r7;
    r149 = r149 * r8;
    r41 = r14 * r8;
    r41 = r41 * r8;
    r41 = r41 * r8;
    r41 = fmaf(r116, r41, r116 * r149);
    r149 = r32 * r8;
    r41 = fmaf(r62, r149, r41);
    r114 = fmaf(r41, r119, r8 * r114);
    r149 = r114 * r68;
    r149 = r149 * r67;
    r104 = r6 * r8;
    r104 = r104 * r70;
    r104 = r104 * r54;
    r104 = r104 * r69;
    r104 = fmaf(r74, r104, r0 * r149);
    r149 = r75 * r114;
    r46 = r2 * r2;
    r95 = r2 * r2;
    r10 = r77 * r114;
    r10 = fmaf(r114, r128, r125 * r10);
    r85 = r76 * r114;
    r85 = fmaf(r125, r85, r10 * r95);
    r46 = fmaf(r85, r46, r125 * r149);
    r149 = r46 * r74;
    r104 = fmaf(r126, r149, r104);
    r104 = fmaf(r41, r130, r104);
    r149 = r84 * r2;
    r149 = r149 * r41;
    r149 = r149 * r131;
    r149 = r149 * r73;
    r149 = fmaf(r46, r122, r78 * r149);
    r41 = r72 * r69;
    r149 = fmaf(r73, r41, r149);
    r85 = r6 * r8;
    r85 = r85 * r70;
    r85 = r85 * r54;
    r85 = r85 * r69;
    r149 = fmaf(r78, r85, r149);
    r95 = r114 * r68;
    r95 = r95 * r73;
    r95 = r95 * r67;
    r149 = fmaf(r78, r95, r149);
    r95 = r14 * r8;
    r95 = r95 * r8;
    r95 = r95 * r9;
    r85 = r14 * r7;
    r85 = r85 * r7;
    r85 = r85 * r9;
    r85 = fmaf(r116, r85, r116 * r95);
    r95 = r6 * r9;
    r95 = r95 * r70;
    r95 = r95 * r54;
    r95 = r95 * r69;
    r95 = fmaf(r74, r95, r85 * r130);
    r116 = r2 * r2;
    r41 = r6 * r9;
    r41 = r41 * r9;
    r41 = fmaf(r54, r41, r66);
    r41 = fmaf(r41, r60, r85 * r119);
    r10 = r76 * r41;
    r109 = r2 * r2;
    r11 = r77 * r41;
    r11 = fmaf(r125, r11, r41 * r128);
    r109 = fmaf(r11, r109, r125 * r10);
    r10 = r75 * r41;
    r10 = fmaf(r125, r10, r109 * r116);
    r116 = r10 * r74;
    r95 = fmaf(r126, r116, r95);
    r109 = r41 * r68;
    r109 = r109 * r67;
    r95 = fmaf(r0, r109, r95);
    r109 = r84 * r2;
    r109 = r109 * r85;
    r109 = r109 * r131;
    r109 = r109 * r73;
    r85 = r41 * r68;
    r85 = r85 * r73;
    r85 = r85 * r67;
    r85 = fmaf(r78, r85, r78 * r109);
    r109 = r6 * r9;
    r109 = r109 * r70;
    r109 = r109 * r54;
    r109 = r109 * r69;
    r85 = fmaf(r78, r109, r85);
    r85 = fmaf(r10, r122, r85);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r104, r149, r95, r85);
    r109 = r6 * r4;
    r54 = r6 * r5;
    r54 = fmaf(r58, r54, r159 * r109);
    r109 = r6 * r4;
    r116 = r6 * r5;
    r116 = fmaf(r155, r116, r100 * r109);
    r109 = r6 * r4;
    r11 = r6 * r5;
    r11 = fmaf(r157, r11, r90 * r109);
    r109 = r6 * r5;
    r18 = r6 * r4;
    r18 = fmaf(r154, r18, r36 * r109);
    WriteSum4<float, float>((float *)inout_shared, r54, r116, r11, r18);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r18 = r6 * r5;
    r11 = r6 * r4;
    r11 = fmaf(r104, r11, r149 * r18);
    r18 = r6 * r5;
    r116 = r6 * r4;
    r116 = fmaf(r95, r116, r85 * r18);
    WriteSum2<float, float>((float *)inout_shared, r11, r116);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r116 = fmaf(r159, r159, r58 * r58);
    r11 = fmaf(r100, r100, r155 * r155);
    r18 = fmaf(r157, r157, r90 * r90);
    r54 = fmaf(r154, r154, r36 * r36);
    WriteSum4<float, float>((float *)inout_shared, r116, r11, r18, r54);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r54 = fmaf(r104, r104, r149 * r149);
    r18 = fmaf(r95, r95, r85 * r85);
    WriteSum2<float, float>((float *)inout_shared, r54, r18);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r18 = fmaf(r58, r155, r159 * r100);
    r54 = fmaf(r159, r90, r58 * r157);
    r11 = fmaf(r159, r154, r58 * r36);
    r116 = fmaf(r58, r149, r159 * r104);
    WriteSum4<float, float>((float *)inout_shared, r18, r54, r11, r116);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r58 = fmaf(r58, r85, r159 * r95);
    r159 = fmaf(r155, r157, r100 * r90);
    r116 = fmaf(r100, r154, r155 * r36);
    r11 = fmaf(r155, r149, r100 * r104);
    WriteSum4<float, float>((float *)inout_shared, r58, r159, r116, r11);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r100 = fmaf(r100, r95, r155 * r85);
    r155 = fmaf(r90, r154, r157 * r36);
    r11 = fmaf(r157, r149, r90 * r104);
    r90 = fmaf(r90, r95, r157 * r85);
    WriteSum4<float, float>((float *)inout_shared, r100, r155, r11, r90);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r90 = fmaf(r36, r149, r154 * r104);
    r36 = fmaf(r36, r85, r154 * r95);
    r85 = fmaf(r149, r85, r104 * r95);
    WriteSum3<float, float>((float *)inout_shared, r90, r36, r85);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r85 = r7 * r69;
    r85 = r85 * r73;
    r36 = r8 * r69;
    r36 = r36 * r73;
    r90 = r74 * r126;
    r90 = r90 * r129;
    r149 = r129 * r122;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 0 * out_calib_jac_num_alloc, global_thread_idx, r85, r36,
        r90, r149);
    r95 = r2 * r2;
    r95 = r95 * r74;
    r95 = r95 * r126;
    r95 = r95 * r129;
    r104 = r129 * r122;
    r104 = r104 * r129;
    r154 = r2 * r2;
    r154 = r154 * r2;
    r154 = r154 * r2;
    r154 = r154 * r74;
    r154 = r154 * r126;
    r154 = r154 * r129;
    r11 = r129 * r122;
    r155 = r2 * r2;
    r155 = r155 * r129;
    r11 = r11 * r155;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 4 * out_calib_jac_num_alloc, global_thread_idx, r95,
        r104, r154, r11);
    r100 = r2 * r2;
    r100 = r100 * r2;
    r100 = r100 * r2;
    r100 = r100 * r2;
    r100 = r100 * r2;
    r100 = r100 * r74;
    r100 = r100 * r126;
    r100 = r100 * r129;
    r157 = r129 * r122;
    r157 = r157 * r155;
    r157 = r157 * r129;
    WriteIdx2<1024, float, float, float2>(out_calib_jac,
                                          8 * out_calib_jac_num_alloc,
                                          global_thread_idx, r100, r157);
    r116 = r6 * r7;
    r116 = r116 * r4;
    r116 = r116 * r69;
    r116 = r116 * r73;
    r159 = r6 * r8;
    r159 = r159 * r5;
    r159 = r159 * r69;
    r159 = r159 * r73;
    r58 = r72 * r6;
    r54 = r2 * r2;
    r54 = r54 * r2;
    r58 = r58 * r8;
    r58 = r58 * r68;
    r58 = r58 * r66;
    r58 = r58 * r5;
    r58 = r58 * r54;
    r54 = r6 * r4;
    r54 = r54 * r74;
    r54 = r54 * r126;
    r54 = fmaf(r129, r54, r58);
    r18 = r6 * r2;
    r18 = r18 * r2;
    r18 = r18 * r4;
    r18 = r18 * r74;
    r18 = r18 * r126;
    r18 = fmaf(r129, r18, r129 * r58);
    WriteSum4<float, float>((float *)inout_shared, r116, r159, r54, r18);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r18 = r6 * r4;
    r54 = r6 * r5;
    r159 = r72 * r6;
    r116 = r2 * r2;
    r116 = r116 * r2;
    r116 = r116 * r2;
    r116 = r116 * r2;
    r116 = r116 * r2;
    r116 = r116 * r2;
    r159 = r159 * r8;
    r159 = r159 * r68;
    r159 = r159 * r66;
    r159 = r159 * r5;
    r159 = r159 * r116;
    r116 = r6 * r2;
    r116 = r116 * r2;
    r116 = r116 * r2;
    r116 = r116 * r2;
    r116 = r116 * r4;
    r116 = r116 * r74;
    r116 = r116 * r126;
    r116 = fmaf(r129, r116, r159);
    r58 = r6 * r2;
    r58 = r58 * r2;
    r58 = r58 * r2;
    r58 = r58 * r2;
    r58 = r58 * r2;
    r58 = r58 * r2;
    r58 = r58 * r4;
    r58 = r58 * r74;
    r58 = r58 * r126;
    r58 = fmaf(r129, r58, r129 * r159);
    WriteSum4<float, float>((float *)inout_shared, r116, r58, r18, r54);
  };
  FlushSumShared<4, float>(out_calib_njtr, 4 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r54 = r70 * r70;
    r18 = r2 * r2;
    r52 = 1.0 / r52;
    r18 = r18 * r62;
    r18 = r18 * r52;
    r54 = r54 * r18;
    r53 = r53 * r54;
    r54 = r63 * r54;
    r58 = r71 * r7;
    r155 = r18 * r155;
    r58 = r58 * r74;
    r116 = r72 * r8;
    r116 = r116 * r78;
    r116 = fmaf(r155, r116, r155 * r58);
    r58 = r63 * r62;
    r159 = r72 * r72;
    r109 = r2 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r58 = r58 * r52;
    r58 = r58 * r159;
    r108 = r71 * r7;
    r101 = r155 * r129;
    r108 = r108 * r2;
    r108 = r108 * r2;
    r108 = r108 * r74;
    r108 = fmaf(r101, r108, r109 * r58);
    WriteSum4<float, float>((float *)inout_shared, r53, r54, r116, r108);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r116 = r63 * r62;
    r54 = r2 * r2;
    r54 = r54 * r2;
    r54 = r54 * r2;
    r54 = r54 * r2;
    r54 = r54 * r2;
    r54 = r54 * r2;
    r54 = r54 * r2;
    r54 = r54 * r2;
    r54 = r54 * r2;
    r54 = r54 * r2;
    r54 = r54 * r2;
    r54 = r54 * r2;
    r54 = r54 * r2;
    r116 = r116 * r52;
    r116 = r116 * r159;
    r53 = r71 * r7;
    r53 = r53 * r2;
    r53 = r53 * r2;
    r53 = r53 * r2;
    r53 = r53 * r2;
    r53 = r53 * r2;
    r53 = r53 * r2;
    r53 = r53 * r74;
    r53 = fmaf(r101, r53, r54 * r116);
    r116 = r71 * r7;
    r116 = r116 * r2;
    r116 = r116 * r2;
    r116 = r116 * r2;
    r116 = r116 * r2;
    r116 = r116 * r2;
    r116 = r116 * r2;
    r116 = r116 * r2;
    r116 = r116 * r2;
    r116 = r116 * r2;
    r116 = r116 * r2;
    r116 = r116 * r74;
    r54 = r2 * r2;
    r58 = r63 * r62;
    r109 = r2 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r109 = r109 * r2;
    r58 = r58 * r52;
    r58 = r58 * r159;
    r58 = r58 * r109;
    r54 = fmaf(r58, r54, r101 * r116);
    WriteSum4<float, float>((float *)inout_shared, r53, r54, r13, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           4 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = 0.00000000000000000e+00;
    r54 = r7 * r70;
    r54 = r54 * r74;
    r54 = r54 * r18;
    r54 = r54 * r129;
    r116 = r7 * r70;
    r116 = r116 * r74;
    r116 = r116 * r155;
    r109 = r7 * r70;
    r109 = r109 * r74;
    r109 = r109 * r101;
    WriteSum4<float, float>((float *)inout_shared, r13, r54, r116, r109);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r109 = r7 * r2;
    r109 = r109 * r2;
    r109 = r109 * r70;
    r109 = r109 * r74;
    r109 = r109 * r101;
    r116 = r8 * r70;
    r116 = r116 * r78;
    r116 = r116 * r18;
    r116 = r116 * r129;
    WriteSum4<float, float>((float *)inout_shared, r109, r85, r13, r116);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r116 = r8 * r70;
    r116 = r116 * r78;
    r116 = r116 * r155;
    r155 = r8 * r78;
    r155 = r155 * r101;
    r85 = r70 * r155;
    r109 = r2 * r2;
    r109 = r109 * r155;
    r109 = r70 * r109;
    WriteSum4<float, float>((float *)inout_shared, r116, r85, r109, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           8 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r109 = r71 * r7;
    r109 = r109 * r74;
    r155 = fmaf(r72, r155, r101 * r109);
    r109 = r63 * r62;
    r85 = r2 * r2;
    r85 = r85 * r2;
    r85 = r85 * r2;
    r85 = r85 * r2;
    r85 = r85 * r2;
    r85 = r85 * r2;
    r85 = r85 * r2;
    r85 = r85 * r2;
    r85 = r85 * r2;
    r85 = r85 * r2;
    r85 = r85 * r2;
    r109 = r109 * r52;
    r109 = r109 * r159;
    r159 = r71 * r7;
    r159 = r159 * r2;
    r159 = r159 * r2;
    r159 = r159 * r2;
    r159 = r159 * r2;
    r159 = r159 * r74;
    r159 = fmaf(r101, r159, r85 * r109);
    WriteSum4<float, float>((float *)inout_shared, r36, r155, r108, r159);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           12 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r90, r149, r159, r53);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           16 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r53 = r71 * r7;
    r53 = r53 * r2;
    r53 = r53 * r2;
    r53 = r53 * r2;
    r53 = r53 * r2;
    r53 = r53 * r2;
    r53 = r53 * r2;
    r53 = r53 * r2;
    r53 = r53 * r2;
    r53 = r53 * r74;
    r53 = fmaf(r101, r53, r58);
    WriteSum4<float, float>((float *)inout_shared, r95, r104, r53, r154);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           20 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r11, r100, r157, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           24 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = r2 * r2;
    r157 = r2 * r2;
    r100 = r32 * r29;
    r11 = r32 * r55;
    r11 = fmaf(r8, r11, r7 * r100);
    r100 = r32 * r38;
    r11 = fmaf(r9, r100, r11);
    r100 = r9 * r11;
    r100 = fmaf(r38, r66, r79 * r100);
    r154 = r32 * r55;
    r154 = r154 * r8;
    r53 = r11 * r120;
    r53 = fmaf(r63, r53, r62 * r154);
    r154 = r32 * r29;
    r154 = r154 * r7;
    r53 = fmaf(r62, r154, r53);
    r53 = fmaf(r11, r121, r53);
    r100 = fmaf(r53, r119, r100 * r60);
    r154 = r77 * r100;
    r154 = fmaf(r125, r154, r100 * r128);
    r104 = r76 * r100;
    r104 = fmaf(r125, r104, r154 * r157);
    r157 = r75 * r100;
    r157 = fmaf(r125, r157, r104 * r13);
    r13 = r157 * r74;
    r104 = r71 * r29;
    r104 = r104 * r69;
    r104 = fmaf(r73, r104, r126 * r13);
    r13 = r100 * r68;
    r13 = r13 * r67;
    r104 = fmaf(r0, r13, r104);
    r104 = fmaf(r53, r130, r104);
    r104 = fmaf(r11, r115, r104);
    r13 = r100 * r68;
    r13 = r13 * r73;
    r13 = r13 * r67;
    r154 = r72 * r55;
    r154 = r154 * r69;
    r154 = fmaf(r73, r154, r78 * r13);
    r13 = r11 * r78;
    r154 = fmaf(r3, r13, r154);
    r95 = r84 * r2;
    r95 = r95 * r53;
    r95 = r95 * r131;
    r95 = r95 * r73;
    r154 = fmaf(r78, r95, r154);
    r154 = fmaf(r157, r122, r154);
    r95 = r32 * r28;
    r13 = r32 * r65;
    r13 = fmaf(r9, r13, r8 * r95);
    r95 = r32 * r37;
    r13 = fmaf(r7, r95, r13);
    r95 = r71 * r37;
    r95 = r95 * r69;
    r95 = fmaf(r73, r95, r13 * r115);
    r53 = r32 * r28;
    r53 = r53 * r8;
    r58 = r13 * r120;
    r58 = fmaf(r63, r58, r62 * r53);
    r53 = r32 * r37;
    r53 = r53 * r7;
    r58 = fmaf(r62, r53, r58);
    r58 = fmaf(r13, r121, r58);
    r53 = r9 * r13;
    r53 = fmaf(r79, r53, r65 * r66);
    r53 = fmaf(r58, r119, r53 * r60);
    r101 = r75 * r53;
    r159 = r2 * r2;
    r149 = r2 * r2;
    r90 = r77 * r53;
    r90 = fmaf(r53, r128, r125 * r90);
    r108 = r76 * r53;
    r108 = fmaf(r125, r108, r90 * r149);
    r159 = fmaf(r108, r159, r125 * r101);
    r101 = r159 * r74;
    r95 = fmaf(r126, r101, r95);
    r108 = r53 * r68;
    r108 = r108 * r67;
    r95 = fmaf(r0, r108, r95);
    r95 = fmaf(r58, r130, r95);
    r108 = r53 * r68;
    r108 = r108 * r73;
    r108 = r108 * r67;
    r108 = fmaf(r159, r122, r78 * r108);
    r101 = r84 * r2;
    r101 = r101 * r58;
    r101 = r101 * r131;
    r101 = r101 * r73;
    r108 = fmaf(r78, r101, r108);
    r58 = r72 * r28;
    r58 = r58 * r69;
    r108 = fmaf(r73, r58, r108);
    r149 = r13 * r78;
    r108 = fmaf(r3, r149, r108);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r104,
        r154, r95, r108);
    r149 = r2 * r2;
    r58 = r2 * r2;
    r101 = r32 * r39;
    r90 = r32 * r31;
    r90 = fmaf(r9, r90, r7 * r101);
    r101 = r32 * r61;
    r90 = fmaf(r8, r101, r90);
    r101 = r9 * r90;
    r66 = fmaf(r31, r66, r79 * r101);
    r101 = r90 * r120;
    r79 = r32 * r39;
    r79 = r79 * r7;
    r79 = fmaf(r62, r79, r63 * r101);
    r101 = r32 * r61;
    r101 = r101 * r8;
    r79 = fmaf(r62, r101, r79);
    r79 = fmaf(r90, r121, r79);
    r119 = fmaf(r79, r119, r66 * r60);
    r60 = r77 * r119;
    r60 = fmaf(r125, r60, r119 * r128);
    r128 = r76 * r119;
    r128 = fmaf(r125, r128, r60 * r58);
    r58 = r75 * r119;
    r58 = fmaf(r125, r58, r128 * r149);
    r149 = r58 * r74;
    r115 = fmaf(r90, r115, r126 * r149);
    r149 = r119 * r68;
    r149 = r149 * r67;
    r115 = fmaf(r0, r149, r115);
    r0 = r71 * r39;
    r0 = r0 * r69;
    r115 = fmaf(r73, r0, r115);
    r115 = fmaf(r79, r130, r115);
    r130 = r119 * r68;
    r130 = r130 * r73;
    r130 = r130 * r67;
    r67 = r84 * r2;
    r67 = r67 * r79;
    r67 = r67 * r131;
    r67 = r67 * r73;
    r67 = fmaf(r78, r67, r78 * r130);
    r130 = r90 * r78;
    r67 = fmaf(r3, r130, r67);
    r3 = r72 * r61;
    r3 = r3 * r69;
    r67 = fmaf(r73, r3, r67);
    r67 = fmaf(r58, r122, r67);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r115, r67);
    r3 = r6 * r5;
    r122 = r6 * r4;
    r122 = fmaf(r104, r122, r154 * r3);
    r3 = r6 * r4;
    r130 = r6 * r5;
    r130 = fmaf(r108, r130, r95 * r3);
    r3 = r6 * r5;
    r131 = r6 * r4;
    r131 = fmaf(r115, r131, r67 * r3);
    WriteSum3<float, float>((float *)inout_shared, r122, r130, r131);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r131 = fmaf(r154, r154, r104 * r104);
    r130 = fmaf(r108, r108, r95 * r95);
    r122 = fmaf(r115, r115, r67 * r67);
    WriteSum3<float, float>((float *)inout_shared, r131, r130, r122);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r122 = fmaf(r104, r95, r154 * r108);
    r104 = fmaf(r104, r115, r154 * r67);
    r67 = fmaf(r108, r67, r95 * r115);
    WriteSum3<float, float>((float *)inout_shared, r122, r104, r67);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
}

void OpencvFisheyeRigResJacFirst(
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
  OpencvFisheyeRigResJacFirstKernel<<<n_blocks, 1024>>>(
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