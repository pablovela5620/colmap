#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_pinhole_rig_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) PinholeRigResJacFirstKernel(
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
      r117, r118, r119;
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
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r13, r14, r15,
                       r16);
  };
  __syncthreads();
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r17,
                       r18, r19, r20);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r21 = fmaf(r14, r17, r15 * r20);
    r22 = r13 * r18;
    r21 = fmaf(r6, r22, r21);
    r21 = fmaf(r16, r19, r21);
    r22 = 2.00000000000000000e+00;
    r23 = fmaf(r16, r17, r13 * r20);
    r24 = r14 * r19;
    r23 = fmaf(r6, r24, r23);
    r23 = fmaf(r15, r18, r23);
    r24 = r22 * r23;
    r25 = r21 * r24;
    r26 = r15 * r17;
    r26 = fmaf(r6, r26, r14 * r20);
    r27 = r16 * r18;
    r28 = r13 * r19;
    r26 = r26 + r27;
    r26 = r26 + r28;
    r29 = -2.00000000000000000e+00;
    r30 = fmaf(r14, r18, r13 * r17);
    r30 = fmaf(r15, r19, r30);
    r30 = fmaf(r6, r30, r16 * r20);
    r31 = r29 * r30;
    r32 = fmaf(r26, r31, r25);
    r9 = fmaf(r10, r32, r9);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r33, r34, r35);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r36 = r17 * r19;
    r36 = r36 * r22;
    r37 = r18 * r20;
    r37 = r37 * r29;
    r38 = r36 + r37;
    r39 = r17 * r17;
    r40 = r29 * r39;
    r41 = 1.00000000000000000e+00;
    r42 = r18 * r18;
    r42 = fmaf(r29, r42, r41);
    r43 = r40 + r42;
    r44 = r18 * r19;
    r44 = r44 * r22;
    r45 = r17 * r20;
    r45 = r45 * r22;
    r46 = r44 + r45;
    r47 = r22 * r21;
    r47 = r47 * r26;
    r48 = fmaf(r30, r24, r47);
    r49 = r29 * r26;
    r49 = r49 * r26;
    r50 = r41 + r49;
    r51 = r23 * r23;
    r51 = r51 * r29;
    r50 = r50 + r51;
    r9 = fmaf(r33, r38, r9);
    r9 = fmaf(r35, r43, r9);
    r9 = fmaf(r34, r46, r9);
    r9 = fmaf(r11, r48, r9);
    r9 = fmaf(r12, r50, r9);
    r52 = copysign(1.0, r9);
    r52 = fmaf(r2, r52, r9);
    r2 = 1.0 / r52;
    r49 = r41 + r49;
    r9 = r21 * r21;
    r9 = r9 * r29;
    r49 = r49 + r9;
    r7 = fmaf(r10, r49, r7);
    r53 = r26 * r24;
    r54 = fmaf(r21, r31, r53);
    r55 = r22 * r26;
    r55 = fmaf(r30, r55, r25);
    r25 = r18 * r20;
    r25 = r25 * r22;
    r36 = r36 + r25;
    r56 = r19 * r20;
    r56 = r56 * r29;
    r57 = r17 * r18;
    r57 = r57 * r22;
    r58 = r56 + r57;
    r59 = r19 * r19;
    r59 = r59 * r29;
    r42 = r59 + r42;
    r7 = fmaf(r11, r54, r7);
    r7 = fmaf(r12, r55, r7);
    r7 = fmaf(r35, r36, r7);
    r7 = fmaf(r34, r58, r7);
    r7 = fmaf(r33, r42, r7);
    r60 = r0 * r7;
    r4 = fmaf(r2, r60, r4);
    r5 = fmaf(r5, r6, r3);
    r3 = r22 * r21;
    r3 = fmaf(r30, r3, r53);
    r8 = fmaf(r10, r3, r8);
    r53 = r19 * r20;
    r53 = r53 * r22;
    r57 = r57 + r53;
    r59 = r41 + r59;
    r59 = r59 + r40;
    r40 = r17 * r20;
    r40 = r40 * r29;
    r44 = r44 + r40;
    r47 = fmaf(r23, r31, r47);
    r9 = r41 + r9;
    r9 = r9 + r51;
    r8 = fmaf(r33, r57, r8);
    r8 = fmaf(r34, r59, r8);
    r8 = fmaf(r35, r44, r8);
    r8 = fmaf(r12, r47, r8);
    r8 = fmaf(r11, r9, r8);
    r51 = r1 * r8;
    r5 = fmaf(r2, r51, r5);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r4, r5);
    r61 = fmaf(r5, r5, r4 * r4);
  };
  {
    auto group = cg::tiled_partition<32>(cg::this_thread_block());
    __syncthreads();
    float tot = cg::reduce(
        group, global_thread_idx < problem_size ? r61 : static_cast<float>(0),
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
    r61 = r22 * r26;
    r62 = 5.00000000000000000e-01;
    r63 = r15 * r62;
    r64 = -5.00000000000000000e-01;
    r65 = r64 * r28;
    r66 = fmaf(r17, r63, r65);
    r67 = r14 * r64;
    r68 = r20 * r67;
    r69 = r64 * r27;
    r70 = r68 + r69;
    r66 = r66 + r70;
    r61 = r61 * r66;
    r71 = r22 * r21;
    r72 = r16 * r19;
    r72 = r72 * r62;
    r73 = r20 * r63;
    r74 = r72 + r73;
    r75 = r14 * r17;
    r76 = r13 * r18;
    r76 = r76 * r64;
    r75 = fmaf(r62, r75, r76);
    r74 = r74 + r75;
    r71 = fmaf(r74, r71, r61);
    r77 = r22 * r30;
    r78 = r15 * r19;
    r78 = r78 * r64;
    r79 = r18 * r67;
    r80 = r78 + r79;
    r81 = r16 * r20;
    r81 = r81 * r62;
    r82 = r13 * r17;
    r82 = fmaf(r64, r82, r81);
    r80 = r80 + r82;
    r77 = r77 * r80;
    r83 = r15 * r18;
    r83 = r83 * r64;
    r84 = r14 * r19;
    r84 = fmaf(r62, r84, r83);
    r85 = r13 * r20;
    r85 = r85 * r64;
    r86 = r16 * r17;
    r86 = r86 * r64;
    r87 = r85 + r86;
    r84 = r84 + r87;
    r88 = r84 * r24;
    r89 = r77 + r88;
    r90 = r71 + r89;
    r91 = r29 * r26;
    r91 = fmaf(r74, r31, r84 * r91);
    r92 = r22 * r21;
    r92 = r92 * r80;
    r93 = fmaf(r66, r24, r92);
    r91 = r91 + r93;
    r91 = fmaf(r10, r91, r11 * r90);
    r90 = r23 * r80;
    r94 = -4.00000000000000000e+00;
    r90 = r90 * r94;
    r95 = r26 * r94;
    r96 = r74 * r95;
    r97 = r90 + r96;
    r91 = fmaf(r12, r97, r91);
    r97 = r0 * r6;
    r98 = r52 * r52;
    r99 = 1.0 / r98;
    r97 = r97 * r7;
    r97 = r97 * r99;
    r100 = r22 * r26;
    r101 = r22 * r30;
    r101 = fmaf(r74, r101, r84 * r100);
    r101 = r101 + r93;
    r100 = r22 * r26;
    r100 = r100 * r80;
    r102 = r21 * r29;
    r102 = fmaf(r84, r102, r100);
    r74 = r74 * r24;
    r102 = r102 + r74;
    r102 = fmaf(r66, r31, r102);
    r102 = fmaf(r11, r102, r12 * r101);
    r101 = r21 * r66;
    r103 = r94 * r101;
    r96 = r96 + r103;
    r102 = fmaf(r10, r96, r102);
    r96 = r0 * r102;
    r96 = fmaf(r2, r96, r91 * r97);
    r104 = r23 * r29;
    r105 = r80 * r31;
    r104 = fmaf(r84, r104, r105);
    r104 = r104 + r71;
    r103 = r90 + r103;
    r103 = fmaf(r11, r103, r12 * r104);
    r104 = r22 * r30;
    r104 = fmaf(r66, r104, r74);
    r74 = r22 * r21;
    r74 = fmaf(r84, r74, r100);
    r104 = r104 + r74;
    r103 = fmaf(r10, r104, r103);
    r104 = r1 * r103;
    r100 = r6 * r99;
    r90 = r91 * r100;
    r90 = fmaf(r51, r90, r2 * r104);
    r77 = r61 + r77;
    r61 = r22 * r21;
    r104 = r13 * r18;
    r71 = r17 * r67;
    r104 = fmaf(r62, r104, r71);
    r106 = r15 * r20;
    r106 = r106 * r64;
    r107 = r16 * r19;
    r107 = r107 * r64;
    r108 = r106 + r107;
    r104 = r104 + r108;
    r61 = r61 * r104;
    r16 = r16 * r17;
    r16 = r16 * r62;
    r109 = r18 * r63;
    r110 = r16 + r109;
    r111 = r13 * r20;
    r67 = r19 * r67;
    r111 = fmaf(r62, r111, r67);
    r110 = r110 + r111;
    r112 = fmaf(r110, r24, r61);
    r77 = r77 + r112;
    r113 = r21 * r94;
    r113 = r113 * r110;
    r114 = r80 * r95;
    r115 = r113 + r114;
    r115 = fmaf(r10, r115, r12 * r77);
    r77 = fmaf(r110, r31, r29 * r101);
    r116 = r22 * r26;
    r117 = r80 * r24;
    r116 = fmaf(r104, r116, r117);
    r77 = r77 + r116;
    r115 = fmaf(r11, r77, r115);
    r77 = r0 * r115;
    r118 = r29 * r26;
    r118 = fmaf(r66, r118, r105);
    r118 = r118 + r112;
    r112 = r22 * r26;
    r112 = r112 * r110;
    r119 = r22 * r30;
    r119 = fmaf(r104, r119, r112);
    r119 = r119 + r93;
    r119 = fmaf(r11, r119, r10 * r118);
    r118 = r23 * r94;
    r118 = r118 * r104;
    r114 = r118 + r114;
    r119 = fmaf(r12, r114, r119);
    r77 = fmaf(r119, r97, r2 * r77);
    r114 = r119 * r100;
    r112 = r92 + r112;
    r92 = r23 * r29;
    r112 = fmaf(r66, r92, r112);
    r112 = fmaf(r104, r31, r112);
    r92 = r22 * r30;
    r101 = fmaf(r22, r101, r110 * r92);
    r101 = r101 + r116;
    r101 = fmaf(r10, r101, r12 * r112);
    r118 = r113 + r118;
    r101 = fmaf(r11, r118, r101);
    r118 = r1 * r101;
    r118 = fmaf(r2, r118, r51 * r114);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r96, r90,
        r77, r118);
    r114 = r23 * r94;
    r27 = r62 * r27;
    r28 = r62 * r28;
    r113 = r27 + r28;
    r112 = r14 * r20;
    r92 = r15 * r17;
    r92 = r92 * r64;
    r112 = fmaf(r62, r112, r92);
    r113 = r113 + r112;
    r114 = r114 * r113;
    r64 = r84 * r95;
    r110 = r114 + r64;
    r66 = r22 * r21;
    r66 = r66 * r113;
    r93 = r29 * r26;
    r93 = fmaf(r104, r93, r66);
    r93 = r93 + r117;
    r93 = fmaf(r84, r31, r93);
    r93 = fmaf(r10, r93, r12 * r110);
    r110 = r22 * r30;
    r110 = fmaf(r104, r24, r113 * r110);
    r110 = r110 + r74;
    r93 = fmaf(r11, r110, r93);
    r110 = r22 * r26;
    r110 = r110 * r113;
    r117 = r21 * r29;
    r117 = fmaf(r104, r117, r110);
    r117 = r117 + r88;
    r117 = r117 + r105;
    r80 = r21 * r80;
    r80 = r80 * r94;
    r64 = r80 + r64;
    r64 = fmaf(r10, r64, r11 * r117);
    r117 = r22 * r30;
    r117 = fmaf(r84, r117, r66);
    r117 = r117 + r116;
    r64 = fmaf(r12, r117, r64);
    r117 = r0 * r64;
    r117 = fmaf(r2, r117, r93 * r97);
    r116 = r93 * r100;
    r110 = r61 + r110;
    r110 = r110 + r89;
    r89 = r23 * r29;
    r113 = fmaf(r113, r31, r104 * r89);
    r113 = r113 + r74;
    r113 = fmaf(r12, r113, r10 * r110);
    r80 = r114 + r80;
    r113 = fmaf(r11, r80, r113);
    r80 = r1 * r113;
    r80 = fmaf(r2, r80, r51 * r116);
    r116 = r0 * r42;
    r116 = fmaf(r38, r97, r2 * r116);
    r114 = r1 * r57;
    r110 = r38 * r100;
    r110 = fmaf(r51, r110, r2 * r114);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r117, r80,
        r116, r110);
    r114 = r0 * r58;
    r114 = fmaf(r46, r97, r2 * r114);
    r74 = r1 * r59;
    r89 = r46 * r100;
    r89 = fmaf(r51, r89, r2 * r74);
    r74 = r0 * r36;
    r74 = fmaf(r43, r97, r2 * r74);
    r104 = r43 * r100;
    r61 = r1 * r44;
    r61 = fmaf(r2, r61, r51 * r104);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r114, r89,
        r74, r61);
    r104 = r6 * r5;
    r66 = r6 * r4;
    r66 = fmaf(r96, r66, r90 * r104);
    r104 = r6 * r5;
    r84 = r6 * r4;
    r84 = fmaf(r77, r84, r118 * r104);
    r104 = r6 * r4;
    r105 = r6 * r5;
    r105 = fmaf(r80, r105, r117 * r104);
    r104 = r6 * r4;
    r88 = r6 * r5;
    r88 = fmaf(r110, r88, r116 * r104);
    WriteSum4<float, float>((float *)inout_shared, r66, r84, r105, r88);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r88 = r6 * r5;
    r105 = r6 * r4;
    r105 = fmaf(r114, r105, r89 * r88);
    r88 = r6 * r4;
    r84 = r6 * r5;
    r84 = fmaf(r61, r84, r74 * r88);
    WriteSum2<float, float>((float *)inout_shared, r105, r84);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r84 = fmaf(r96, r96, r90 * r90);
    r105 = fmaf(r77, r77, r118 * r118);
    r88 = fmaf(r117, r117, r80 * r80);
    r66 = fmaf(r116, r116, r110 * r110);
    WriteSum4<float, float>((float *)inout_shared, r84, r105, r88, r66);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r66 = fmaf(r114, r114, r89 * r89);
    r88 = fmaf(r61, r61, r74 * r74);
    WriteSum2<float, float>((float *)inout_shared, r66, r88);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r88 = fmaf(r90, r118, r96 * r77);
    r66 = fmaf(r96, r117, r90 * r80);
    r105 = fmaf(r90, r110, r96 * r116);
    r84 = fmaf(r96, r114, r90 * r89);
    WriteSum4<float, float>((float *)inout_shared, r88, r66, r105, r84);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r90 = fmaf(r90, r61, r96 * r74);
    r96 = fmaf(r118, r80, r77 * r117);
    r84 = fmaf(r77, r116, r118 * r110);
    r105 = fmaf(r77, r114, r118 * r89);
    WriteSum4<float, float>((float *)inout_shared, r90, r96, r84, r105);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r77 = fmaf(r77, r74, r118 * r61);
    r118 = fmaf(r80, r110, r117 * r116);
    r105 = fmaf(r80, r89, r117 * r114);
    r117 = fmaf(r117, r74, r80 * r61);
    WriteSum4<float, float>((float *)inout_shared, r77, r118, r105, r117);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r117 = fmaf(r110, r89, r116 * r114);
    r110 = fmaf(r110, r61, r116 * r74);
    r74 = fmaf(r114, r74, r89 * r61);
    WriteSum3<float, float>((float *)inout_shared, r117, r110, r74);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r74 = r22 * r30;
    r110 = r14 * r18;
    r110 = r110 * r62;
    r63 = r19 * r63;
    r117 = r110 + r63;
    r117 = r117 + r82;
    r109 = r109 + r67;
    r109 = r109 + r87;
    r74 = fmaf(r109, r24, r117 * r74);
    r87 = r22 * r26;
    r69 = r69 + r65;
    r69 = r69 + r112;
    r112 = r22 * r21;
    r72 = r76 + r72;
    r72 = r72 + r106;
    r72 = r72 + r71;
    r112 = fmaf(r72, r112, r69 * r87);
    r74 = r74 + r112;
    r87 = r29 * r26;
    r87 = fmaf(r72, r31, r109 * r87);
    r106 = r22 * r21;
    r106 = fmaf(r69, r24, r117 * r106);
    r87 = r87 + r106;
    r87 = fmaf(r10, r87, r11 * r74);
    r74 = r19 * r19;
    r82 = r6 * r39;
    r114 = r74 + r82;
    r61 = r20 * r20;
    r89 = r18 * r18;
    r89 = r89 * r6;
    r116 = r61 + r89;
    r105 = r114 + r116;
    r118 = r18 * r19;
    r118 = r118 * r29;
    r40 = r40 + r118;
    r77 = r23 * r94;
    r77 = r77 * r117;
    r80 = r72 * r95;
    r84 = r77 + r80;
    r87 = fmaf(r34, r105, r87);
    r87 = fmaf(r35, r40, r87);
    r87 = fmaf(r12, r84, r87);
    r84 = r22 * r26;
    r40 = r22 * r30;
    r40 = fmaf(r72, r40, r109 * r84);
    r40 = r40 + r106;
    r40 = fmaf(r34, r36, r12 * r40);
    r106 = r17 * r18;
    r106 = r106 * r29;
    r53 = r53 + r106;
    r84 = r21 * r94;
    r84 = r84 * r69;
    r80 = r84 + r80;
    r105 = r21 * r29;
    r105 = fmaf(r69, r31, r109 * r105);
    r96 = r22 * r26;
    r72 = fmaf(r72, r24, r117 * r96);
    r105 = r105 + r72;
    r40 = fmaf(r35, r53, r40);
    r40 = fmaf(r10, r80, r40);
    r40 = fmaf(r11, r105, r40);
    r105 = r0 * r40;
    r105 = fmaf(r2, r105, r87 * r97);
    r84 = r77 + r84;
    r77 = r23 * r29;
    r117 = fmaf(r117, r31, r109 * r77);
    r117 = r117 + r112;
    r117 = fmaf(r12, r117, r11 * r84);
    r89 = r74 + r89;
    r74 = r6 * r61;
    r84 = r39 + r74;
    r89 = r89 + r84;
    r112 = r22 * r21;
    r77 = r22 * r30;
    r77 = fmaf(r69, r77, r109 * r112);
    r77 = r77 + r72;
    r117 = fmaf(r35, r89, r117);
    r117 = fmaf(r34, r44, r117);
    r117 = fmaf(r10, r77, r117);
    r77 = r1 * r117;
    r89 = r87 * r100;
    r89 = fmaf(r51, r89, r2 * r77);
    r77 = r22 * r26;
    r28 = r92 + r28;
    r28 = r28 + r70;
    r70 = r22 * r30;
    r72 = r13 * r17;
    r72 = r72 * r62;
    r62 = r81 + r72;
    r62 = r62 + r79;
    r62 = r62 + r63;
    r70 = fmaf(r62, r70, r28 * r77);
    r77 = r22 * r21;
    r107 = r76 + r107;
    r107 = r107 + r73;
    r107 = r107 + r71;
    r85 = r85 + r83;
    r85 = r85 + r16;
    r85 = r85 + r67;
    r77 = fmaf(r85, r24, r107 * r77);
    r70 = r70 + r77;
    r67 = r17 * r19;
    r67 = r67 * r29;
    r37 = r37 + r67;
    r37 = fmaf(r33, r37, r12 * r70);
    r70 = r19 * r19;
    r70 = r70 * r6;
    r39 = r39 + r70;
    r39 = r39 + r116;
    r116 = r21 * r94;
    r116 = r116 * r85;
    r16 = r62 * r95;
    r71 = r116 + r16;
    r73 = r21 * r29;
    r73 = fmaf(r85, r31, r28 * r73);
    r76 = r22 * r26;
    r76 = fmaf(r62, r24, r107 * r76);
    r73 = r73 + r76;
    r37 = fmaf(r35, r39, r37);
    r37 = fmaf(r10, r71, r37);
    r37 = fmaf(r11, r73, r37);
    r73 = r0 * r37;
    r71 = r22 * r30;
    r71 = fmaf(r28, r24, r107 * r71);
    r39 = r22 * r21;
    r63 = r22 * r26;
    r63 = fmaf(r85, r63, r62 * r39);
    r71 = r71 + r63;
    r39 = r29 * r26;
    r62 = fmaf(r62, r31, r28 * r39);
    r62 = r62 + r77;
    r62 = fmaf(r10, r62, r11 * r71);
    r71 = r18 * r18;
    r70 = r71 + r70;
    r84 = r84 + r70;
    r77 = r23 * r94;
    r77 = r77 * r107;
    r16 = r77 + r16;
    r62 = fmaf(r35, r38, r62);
    r62 = fmaf(r33, r84, r62);
    r62 = fmaf(r12, r16, r62);
    r73 = fmaf(r62, r97, r2 * r73);
    r16 = r62 * r100;
    r84 = r23 * r29;
    r107 = fmaf(r107, r31, r28 * r84);
    r107 = r107 + r63;
    r35 = fmaf(r35, r57, r12 * r107);
    r118 = r45 + r118;
    r45 = r22 * r21;
    r107 = r22 * r30;
    r107 = fmaf(r85, r107, r28 * r45);
    r107 = r107 + r76;
    r77 = r116 + r77;
    r35 = fmaf(r33, r118, r35);
    r35 = fmaf(r10, r107, r35);
    r35 = fmaf(r11, r77, r35);
    r77 = r1 * r35;
    r77 = fmaf(r2, r77, r51 * r16);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r105, r89, r73, r77);
    r16 = r0 * r2;
    r107 = r1 * r2;
    r118 = r23 * r94;
    r68 = r92 + r68;
    r68 = r68 + r65;
    r68 = r68 + r27;
    r118 = r118 * r68;
    r83 = r86 + r83;
    r83 = r83 + r111;
    r95 = r83 * r95;
    r111 = r118 + r95;
    r86 = r22 * r30;
    r108 = r75 + r108;
    r86 = fmaf(r108, r24, r68 * r86);
    r75 = r22 * r26;
    r78 = r81 + r78;
    r78 = r78 + r110;
    r78 = r78 + r72;
    r72 = r22 * r21;
    r72 = fmaf(r83, r72, r78 * r75);
    r86 = r86 + r72;
    r86 = fmaf(r11, r86, r12 * r111);
    r67 = r25 + r67;
    r25 = r29 * r26;
    r25 = fmaf(r83, r31, r108 * r25);
    r111 = r22 * r21;
    r111 = fmaf(r78, r24, r68 * r111);
    r25 = r25 + r111;
    r86 = fmaf(r34, r67, r86);
    r86 = fmaf(r33, r46, r86);
    r86 = fmaf(r10, r25, r86);
    r25 = r21 * r29;
    r25 = fmaf(r78, r31, r108 * r25);
    r67 = r22 * r26;
    r24 = fmaf(r83, r24, r68 * r67);
    r25 = r25 + r24;
    r94 = r21 * r94;
    r94 = r94 * r78;
    r95 = r94 + r95;
    r95 = fmaf(r10, r95, r11 * r25);
    r74 = r71 + r74;
    r74 = r74 + r114;
    r114 = r22 * r26;
    r71 = r22 * r30;
    r71 = fmaf(r83, r71, r108 * r114);
    r71 = r71 + r111;
    r95 = fmaf(r33, r58, r95);
    r95 = fmaf(r34, r74, r95);
    r95 = fmaf(r12, r71, r95);
    r71 = r0 * r95;
    r71 = fmaf(r2, r71, r86 * r97);
    r74 = r86 * r100;
    r94 = r118 + r94;
    r118 = r22 * r21;
    r111 = r22 * r30;
    r111 = fmaf(r78, r111, r108 * r118);
    r111 = r111 + r24;
    r111 = fmaf(r10, r111, r11 * r94);
    r10 = r23 * r29;
    r31 = fmaf(r68, r31, r108 * r10);
    r31 = r31 + r72;
    r106 = r56 + r106;
    r82 = r61 + r82;
    r82 = r82 + r70;
    r111 = fmaf(r12, r31, r111);
    r111 = fmaf(r34, r106, r111);
    r111 = fmaf(r33, r82, r111);
    r82 = r1 * r111;
    r82 = fmaf(r2, r82, r51 * r74);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r71, r82, r16, r107);
    r107 = r100 * r51;
    WriteIdx2<1024, float, float, float2>(out_sensor_from_rig_jac,
                                          8 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r97, r107);
    r107 = r6 * r4;
    r16 = r6 * r5;
    r16 = fmaf(r89, r16, r105 * r107);
    r107 = r6 * r5;
    r74 = r6 * r4;
    r74 = fmaf(r73, r74, r77 * r107);
    r107 = r6 * r4;
    r33 = r6 * r5;
    r33 = fmaf(r82, r33, r71 * r107);
    r107 = r6 * r4;
    r107 = r107 * r2;
    r106 = r0 * r107;
    WriteSum4<float, float>((float *)inout_shared, r16, r74, r33, r106);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r106 = r1 * r6;
    r106 = r106 * r5;
    r106 = r106 * r2;
    r33 = r5 * r99;
    r74 = r4 * r99;
    r74 = fmaf(r60, r74, r51 * r33);
    WriteSum2<float, float>((float *)inout_shared, r106, r74);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r74 = r0 * r0;
    r74 = r74 * r99;
    r106 = fmaf(r89, r89, r105 * r105);
    r33 = fmaf(r73, r73, r77 * r77);
    r16 = fmaf(r82, r82, r71 * r71);
    WriteSum4<float, float>((float *)inout_shared, r106, r33, r16, r74);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r74 = r1 * r1;
    r74 = r74 * r99;
    r98 = r52 * r98;
    r52 = r52 * r98;
    r52 = 1.0 / r52;
    r16 = r8 * r52;
    r33 = r1 * r51;
    r106 = r0 * r7;
    r106 = r106 * r52;
    r106 = fmaf(r60, r106, r33 * r16);
    WriteSum2<float, float>((float *)inout_shared, r74, r106);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r106 = fmaf(r105, r73, r89 * r77);
    r74 = fmaf(r105, r71, r89 * r82);
    r16 = r0 * r105;
    r16 = r16 * r2;
    r34 = r1 * r89;
    r34 = r34 * r2;
    WriteSum4<float, float>((float *)inout_shared, r106, r74, r16, r34);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r34 = fmaf(r77, r82, r73 * r71);
    r16 = r0 * r73;
    r16 = r16 * r2;
    r74 = r1 * r77;
    r74 = r74 * r2;
    r106 = r89 * r100;
    r106 = fmaf(r51, r106, r105 * r97);
    WriteSum4<float, float>((float *)inout_shared, r106, r34, r16, r74);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r74 = r0 * r71;
    r74 = r74 * r2;
    r16 = r1 * r82;
    r16 = r16 * r2;
    r34 = r77 * r100;
    r73 = fmaf(r73, r97, r51 * r34);
    r34 = r82 * r100;
    r71 = fmaf(r71, r97, r51 * r34);
    WriteSum4<float, float>((float *)inout_shared, r73, r74, r16, r71);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r71 = 0.00000000000000000e+00;
    r16 = r0 * r6;
    r98 = 1.0 / r98;
    r16 = r16 * r98;
    r16 = r16 * r60;
    r98 = r6 * r98;
    r98 = r98 * r33;
    WriteSum3<float, float>((float *)inout_shared, r71, r16, r98);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r98 = r7 * r2;
    r16 = r8 * r2;
    WriteIdx2<1024, float, float, float2>(out_calib_jac,
                                          0 * out_calib_jac_num_alloc,
                                          global_thread_idx, r98, r16);
    r33 = r6 * r4;
    r60 = r6 * r5;
    r107 = r7 * r107;
    r74 = r6 * r8;
    r74 = r74 * r5;
    r74 = r74 * r2;
    WriteSum4<float, float>((float *)inout_shared, r107, r74, r33, r60);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r60 = r7 * r7;
    r60 = r60 * r99;
    r33 = r8 * r8;
    r33 = r33 * r99;
    WriteSum4<float, float>((float *)inout_shared, r60, r33, r41, r41);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r71, r98, r71, r71);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum2<float, float>((float *)inout_shared, r16, r71);
  };
  FlushSumShared<2, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r71 = r0 * r49;
    r71 = fmaf(r2, r71, r32 * r97);
    r16 = r1 * r3;
    r98 = r32 * r100;
    r98 = fmaf(r51, r98, r2 * r16);
    r16 = r0 * r54;
    r16 = fmaf(r2, r16, r48 * r97);
    r41 = r1 * r9;
    r33 = r48 * r100;
    r33 = fmaf(r51, r33, r2 * r41);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r71, r98,
        r16, r33);
    r41 = r0 * r55;
    r97 = fmaf(r50, r97, r2 * r41);
    r41 = r1 * r47;
    r60 = r50 * r100;
    r60 = fmaf(r51, r60, r2 * r41);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r97, r60);
    r41 = r6 * r5;
    r51 = r6 * r4;
    r51 = fmaf(r71, r51, r98 * r41);
    r41 = r6 * r5;
    r2 = r6 * r4;
    r2 = fmaf(r16, r2, r33 * r41);
    r41 = r6 * r5;
    r74 = r6 * r4;
    r74 = fmaf(r97, r74, r60 * r41);
    WriteSum3<float, float>((float *)inout_shared, r51, r2, r74);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r74 = fmaf(r71, r71, r98 * r98);
    r2 = fmaf(r33, r33, r16 * r16);
    r51 = fmaf(r97, r97, r60 * r60);
    WriteSum3<float, float>((float *)inout_shared, r74, r2, r51);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r51 = fmaf(r71, r16, r98 * r33);
    r98 = fmaf(r98, r60, r71 * r97);
    r60 = fmaf(r33, r60, r16 * r97);
    WriteSum3<float, float>((float *)inout_shared, r51, r98, r60);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
}

void PinholeRigResJacFirst(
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
  PinholeRigResJacFirstKernel<<<n_blocks, 1024>>>(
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