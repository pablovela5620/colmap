#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_pinhole_rig_split_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void
__launch_bounds__(1024, 1) PinholeRigSplitFixedPrincipalPointResJacFirstKernel(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *focal,
    unsigned int focal_num_alloc, SharedIndex *focal_indices, float *point,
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
      r117, r118;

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
    r7 = fmaf(r8, r30, r7);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r31, r32, r33);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r34 = r15 * r17;
    r34 = r34 * r20;
    r35 = r16 * r18;
    r35 = r35 * r27;
    r36 = r34 + r35;
    r37 = r15 * r15;
    r38 = r27 * r37;
    r39 = 1.00000000000000000e+00;
    r40 = r16 * r16;
    r40 = fmaf(r27, r40, r39);
    r41 = r38 + r40;
    r42 = r16 * r17;
    r42 = r42 * r20;
    r43 = r15 * r18;
    r43 = r43 * r20;
    r44 = r42 + r43;
    r45 = r20 * r19;
    r45 = r45 * r24;
    r46 = fmaf(r28, r22, r45);
    r47 = r27 * r24;
    r47 = r47 * r24;
    r48 = r39 + r47;
    r49 = r21 * r21;
    r49 = r49 * r27;
    r48 = r48 + r49;
    r7 = fmaf(r31, r36, r7);
    r7 = fmaf(r33, r41, r7);
    r7 = fmaf(r32, r44, r7);
    r7 = fmaf(r9, r46, r7);
    r7 = fmaf(r10, r48, r7);
    r50 = copysign(1.0, r7);
    r50 = fmaf(r0, r50, r7);
    r0 = 1.0 / r50;
  };
  LoadShared<2, float, float>(focal, 0 * focal_num_alloc, focal_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_indices_loc[threadIdx.x].target, r7, r51);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r47 = r39 + r47;
    r52 = r19 * r19;
    r52 = r52 * r27;
    r47 = r47 + r52;
    r5 = fmaf(r8, r47, r5);
    r53 = r24 * r22;
    r54 = fmaf(r19, r29, r53);
    r55 = r20 * r24;
    r55 = fmaf(r28, r55, r23);
    r23 = r16 * r18;
    r23 = r23 * r20;
    r34 = r34 + r23;
    r56 = r17 * r18;
    r56 = r56 * r27;
    r57 = r15 * r16;
    r57 = r57 * r20;
    r58 = r56 + r57;
    r59 = r17 * r17;
    r59 = r59 * r27;
    r40 = r59 + r40;
    r5 = fmaf(r9, r54, r5);
    r5 = fmaf(r10, r55, r5);
    r5 = fmaf(r33, r34, r5);
    r5 = fmaf(r32, r58, r5);
    r5 = fmaf(r31, r40, r5);
    r60 = r7 * r5;
    r2 = fmaf(r0, r60, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r20 * r19;
    r1 = fmaf(r28, r1, r53);
    r6 = fmaf(r8, r1, r6);
    r53 = r17 * r18;
    r53 = r53 * r20;
    r57 = r57 + r53;
    r59 = r39 + r59;
    r59 = r59 + r38;
    r38 = r15 * r18;
    r38 = r38 * r27;
    r42 = r42 + r38;
    r45 = fmaf(r21, r29, r45);
    r52 = r39 + r52;
    r52 = r52 + r49;
    r6 = fmaf(r31, r57, r6);
    r6 = fmaf(r32, r59, r6);
    r6 = fmaf(r33, r42, r6);
    r6 = fmaf(r10, r45, r6);
    r6 = fmaf(r9, r52, r6);
    r49 = r51 * r6;
    r3 = fmaf(r0, r49, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r39 = fmaf(r2, r2, r3 * r3);
  };
  {
    auto group = cg::tiled_partition<32>(cg::this_thread_block());
    __syncthreads();
    float tot = cg::reduce(
        group, global_thread_idx < problem_size ? r39 : static_cast<float>(0),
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
    r39 = r20 * r28;
    r61 = r14 * r17;
    r62 = 5.00000000000000000e-01;
    r61 = r61 * r62;
    r63 = r13 * r62;
    r64 = r18 * r63;
    r65 = r61 + r64;
    r66 = r12 * r15;
    r67 = r11 * r16;
    r68 = -5.00000000000000000e-01;
    r67 = r67 * r68;
    r66 = fmaf(r62, r66, r67);
    r65 = r65 + r66;
    r69 = r13 * r16;
    r69 = r69 * r68;
    r70 = r12 * r17;
    r70 = fmaf(r62, r70, r69);
    r71 = r11 * r18;
    r71 = r71 * r68;
    r72 = r14 * r15;
    r72 = r72 * r68;
    r73 = r71 + r72;
    r70 = r70 + r73;
    r74 = r24 * r70;
    r39 = fmaf(r20, r74, r65 * r39);
    r75 = r20 * r19;
    r76 = r13 * r17;
    r76 = r76 * r68;
    r77 = r12 * r68;
    r78 = r16 * r77;
    r79 = r76 + r78;
    r80 = r14 * r18;
    r80 = r80 * r62;
    r81 = r11 * r15;
    r81 = fmaf(r68, r81, r80);
    r79 = r79 + r81;
    r75 = r75 * r79;
    r82 = r68 * r26;
    r83 = fmaf(r15, r63, r82);
    r84 = r18 * r77;
    r85 = r68 * r25;
    r86 = r84 + r85;
    r83 = r83 + r86;
    r87 = fmaf(r83, r22, r75);
    r39 = r39 + r87;
    r88 = r20 * r24;
    r88 = r88 * r79;
    r89 = r19 * r27;
    r89 = fmaf(r70, r89, r88);
    r90 = r65 * r22;
    r89 = r89 + r90;
    r89 = fmaf(r83, r29, r89);
    r89 = fmaf(r9, r89, r10 * r39);
    r39 = r24 * r65;
    r91 = -4.00000000000000000e+00;
    r39 = r39 * r91;
    r92 = r19 * r91;
    r93 = r83 * r92;
    r94 = r39 + r93;
    r89 = fmaf(r8, r94, r89);
    r94 = r7 * r89;
    r95 = r20 * r24;
    r95 = r95 * r83;
    r96 = r20 * r19;
    r96 = fmaf(r65, r96, r95);
    r97 = r20 * r28;
    r97 = r97 * r79;
    r98 = r70 * r22;
    r99 = r97 + r98;
    r100 = r96 + r99;
    r65 = fmaf(r65, r29, r27 * r74);
    r65 = r65 + r87;
    r65 = fmaf(r8, r65, r9 * r100);
    r100 = r21 * r79;
    r100 = r100 * r91;
    r39 = r39 + r100;
    r65 = fmaf(r10, r39, r65);
    r39 = r7 * r4;
    r101 = r50 * r50;
    r102 = 1.0 / r101;
    r39 = r39 * r5;
    r39 = r39 * r102;
    r94 = fmaf(r65, r39, r0 * r94);
    r103 = r4 * r102;
    r104 = r65 * r103;
    r105 = r21 * r27;
    r106 = r79 * r29;
    r105 = fmaf(r70, r105, r106);
    r105 = r105 + r96;
    r93 = r100 + r93;
    r93 = fmaf(r9, r93, r10 * r105);
    r105 = r20 * r28;
    r105 = fmaf(r83, r105, r90);
    r90 = r20 * r19;
    r90 = fmaf(r70, r90, r88);
    r105 = r105 + r90;
    r93 = fmaf(r8, r105, r93);
    r105 = r51 * r93;
    r105 = fmaf(r0, r105, r49 * r104);
    r104 = r27 * r24;
    r104 = fmaf(r83, r104, r106);
    r88 = r20 * r19;
    r100 = r11 * r16;
    r96 = r15 * r77;
    r100 = fmaf(r62, r100, r96);
    r107 = r13 * r18;
    r107 = r107 * r68;
    r108 = r14 * r17;
    r108 = r108 * r68;
    r109 = r107 + r108;
    r100 = r100 + r109;
    r88 = r88 * r100;
    r14 = r14 * r15;
    r14 = r14 * r62;
    r110 = r16 * r63;
    r111 = r14 + r110;
    r112 = r11 * r18;
    r77 = r17 * r77;
    r112 = fmaf(r62, r112, r77);
    r111 = r111 + r112;
    r113 = fmaf(r111, r22, r88);
    r104 = r104 + r113;
    r114 = r20 * r24;
    r114 = r114 * r111;
    r115 = r20 * r28;
    r115 = fmaf(r100, r115, r114);
    r115 = r115 + r87;
    r115 = fmaf(r9, r115, r8 * r104);
    r104 = r24 * r79;
    r104 = r104 * r91;
    r87 = r21 * r91;
    r87 = r87 * r100;
    r116 = r104 + r87;
    r115 = fmaf(r10, r116, r115);
    r97 = r95 + r97;
    r97 = r97 + r113;
    r113 = r111 * r92;
    r104 = r104 + r113;
    r104 = fmaf(r8, r104, r10 * r97);
    r97 = r19 * r27;
    r97 = fmaf(r111, r29, r83 * r97);
    r95 = r20 * r24;
    r116 = r79 * r22;
    r95 = fmaf(r100, r95, r116);
    r97 = r97 + r95;
    r104 = fmaf(r9, r97, r104);
    r97 = r7 * r104;
    r97 = fmaf(r0, r97, r115 * r39);
    r117 = r115 * r103;
    r114 = r75 + r114;
    r75 = r21 * r27;
    r114 = fmaf(r83, r75, r114);
    r114 = fmaf(r100, r29, r114);
    r75 = r20 * r19;
    r118 = r20 * r28;
    r118 = fmaf(r111, r118, r83 * r75);
    r118 = r118 + r95;
    r118 = fmaf(r8, r118, r10 * r114);
    r113 = r87 + r113;
    r118 = fmaf(r9, r113, r118);
    r113 = r51 * r118;
    r113 = fmaf(r0, r113, r49 * r117);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r94, r105,
        r97, r113);
    r117 = r21 * r91;
    r25 = r62 * r25;
    r26 = r62 * r26;
    r87 = r25 + r26;
    r114 = r12 * r18;
    r75 = r13 * r15;
    r75 = r75 * r68;
    r114 = fmaf(r62, r114, r75);
    r87 = r87 + r114;
    r117 = r117 * r87;
    r74 = r91 * r74;
    r68 = r117 + r74;
    r111 = r20 * r19;
    r111 = r111 * r87;
    r83 = r27 * r24;
    r83 = fmaf(r100, r83, r111);
    r83 = r83 + r116;
    r83 = fmaf(r70, r29, r83);
    r83 = fmaf(r8, r83, r10 * r68);
    r68 = r20 * r28;
    r68 = fmaf(r100, r22, r87 * r68);
    r68 = r68 + r90;
    r83 = fmaf(r9, r68, r83);
    r68 = r20 * r24;
    r68 = r68 * r87;
    r116 = r19 * r27;
    r116 = fmaf(r100, r116, r68);
    r116 = r116 + r98;
    r116 = r116 + r106;
    r79 = r79 * r92;
    r74 = r74 + r79;
    r74 = fmaf(r8, r74, r9 * r116);
    r116 = r20 * r28;
    r116 = fmaf(r70, r116, r111);
    r116 = r116 + r95;
    r74 = fmaf(r10, r116, r74);
    r116 = r7 * r74;
    r116 = fmaf(r0, r116, r83 * r39);
    r68 = r88 + r68;
    r68 = r68 + r99;
    r99 = r21 * r27;
    r87 = fmaf(r87, r29, r100 * r99);
    r87 = r87 + r90;
    r87 = fmaf(r10, r87, r8 * r68);
    r79 = r117 + r79;
    r87 = fmaf(r9, r79, r87);
    r79 = r51 * r87;
    r117 = r83 * r103;
    r117 = fmaf(r49, r117, r0 * r79);
    r79 = r7 * r40;
    r79 = fmaf(r36, r39, r0 * r79);
    r68 = r51 * r57;
    r90 = r36 * r103;
    r90 = fmaf(r49, r90, r0 * r68);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r116, r117,
        r79, r90);
    r68 = r7 * r58;
    r68 = fmaf(r0, r68, r44 * r39);
    r99 = r44 * r103;
    r100 = r51 * r59;
    r100 = fmaf(r0, r100, r49 * r99);
    r99 = r7 * r34;
    r99 = fmaf(r41, r39, r0 * r99);
    r88 = r51 * r42;
    r95 = r41 * r103;
    r95 = fmaf(r49, r95, r0 * r88);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r68, r100,
        r99, r95);
    r88 = r4 * r3;
    r111 = r4 * r2;
    r111 = fmaf(r94, r111, r105 * r88);
    r88 = r4 * r2;
    r70 = r4 * r3;
    r70 = fmaf(r113, r70, r97 * r88);
    r88 = r4 * r2;
    r106 = r4 * r3;
    r106 = fmaf(r117, r106, r116 * r88);
    r88 = r4 * r2;
    r98 = r4 * r3;
    r98 = fmaf(r90, r98, r79 * r88);
    WriteSum4<float, float>((float *)inout_shared, r111, r70, r106, r98);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r98 = r4 * r2;
    r106 = r4 * r3;
    r106 = fmaf(r100, r106, r68 * r98);
    r98 = r4 * r3;
    r70 = r4 * r2;
    r70 = fmaf(r99, r70, r95 * r98);
    WriteSum2<float, float>((float *)inout_shared, r106, r70);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r70 = fmaf(r94, r94, r105 * r105);
    r106 = fmaf(r113, r113, r97 * r97);
    r98 = fmaf(r117, r117, r116 * r116);
    r111 = fmaf(r90, r90, r79 * r79);
    WriteSum4<float, float>((float *)inout_shared, r70, r106, r98, r111);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r111 = fmaf(r100, r100, r68 * r68);
    r98 = fmaf(r99, r99, r95 * r95);
    WriteSum2<float, float>((float *)inout_shared, r111, r98);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r98 = fmaf(r94, r97, r105 * r113);
    r111 = fmaf(r94, r116, r105 * r117);
    r106 = fmaf(r105, r90, r94 * r79);
    r70 = fmaf(r94, r68, r105 * r100);
    WriteSum4<float, float>((float *)inout_shared, r98, r111, r106, r70);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r105 = fmaf(r105, r95, r94 * r99);
    r94 = fmaf(r97, r116, r113 * r117);
    r70 = fmaf(r113, r90, r97 * r79);
    r106 = fmaf(r97, r68, r113 * r100);
    WriteSum4<float, float>((float *)inout_shared, r105, r94, r70, r106);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r113 = fmaf(r113, r95, r97 * r99);
    r97 = fmaf(r116, r79, r117 * r90);
    r106 = fmaf(r117, r100, r116 * r68);
    r116 = fmaf(r116, r99, r117 * r95);
    WriteSum4<float, float>((float *)inout_shared, r113, r97, r106, r116);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r116 = fmaf(r79, r68, r90 * r100);
    r79 = fmaf(r79, r99, r90 * r95);
    r95 = fmaf(r100, r95, r68 * r99);
    WriteSum3<float, float>((float *)inout_shared, r116, r79, r95);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r95 = r20 * r24;
    r110 = r110 + r77;
    r110 = r110 + r73;
    r73 = r20 * r28;
    r61 = r67 + r61;
    r61 = r61 + r107;
    r61 = r61 + r96;
    r73 = fmaf(r61, r73, r110 * r95);
    r95 = r20 * r19;
    r107 = r12 * r16;
    r107 = r107 * r62;
    r63 = r17 * r63;
    r79 = r107 + r63;
    r79 = r79 + r81;
    r85 = r85 + r82;
    r85 = r85 + r114;
    r95 = fmaf(r85, r22, r79 * r95);
    r73 = r73 + r95;
    r73 = fmaf(r32, r34, r10 * r73);
    r114 = r15 * r16;
    r114 = r114 * r27;
    r53 = r53 + r114;
    r81 = r24 * r91;
    r81 = r81 * r61;
    r116 = r85 * r92;
    r100 = r81 + r116;
    r99 = r19 * r27;
    r99 = fmaf(r85, r29, r110 * r99);
    r68 = r20 * r24;
    r68 = fmaf(r61, r22, r79 * r68);
    r99 = r99 + r68;
    r73 = fmaf(r33, r53, r73);
    r73 = fmaf(r8, r100, r73);
    r73 = fmaf(r9, r99, r73);
    r99 = r7 * r73;
    r100 = r20 * r28;
    r100 = fmaf(r110, r22, r79 * r100);
    r53 = r20 * r24;
    r90 = r20 * r19;
    r90 = fmaf(r61, r90, r85 * r53);
    r100 = r100 + r90;
    r53 = r27 * r24;
    r61 = fmaf(r61, r29, r110 * r53);
    r61 = r61 + r95;
    r61 = fmaf(r8, r61, r9 * r100);
    r100 = r17 * r17;
    r95 = r4 * r37;
    r53 = r100 + r95;
    r106 = r18 * r18;
    r97 = r16 * r16;
    r97 = r97 * r4;
    r113 = r106 + r97;
    r117 = r53 + r113;
    r70 = r16 * r17;
    r70 = r70 * r27;
    r38 = r38 + r70;
    r94 = r21 * r91;
    r94 = r94 * r79;
    r81 = r81 + r94;
    r61 = fmaf(r32, r117, r61);
    r61 = fmaf(r33, r38, r61);
    r61 = fmaf(r10, r81, r61);
    r99 = fmaf(r61, r39, r0 * r99);
    r116 = r94 + r116;
    r94 = r21 * r27;
    r79 = fmaf(r79, r29, r110 * r94);
    r79 = r79 + r90;
    r79 = fmaf(r10, r79, r9 * r116);
    r97 = r100 + r97;
    r100 = r4 * r106;
    r116 = r37 + r100;
    r97 = r97 + r116;
    r90 = r20 * r19;
    r94 = r20 * r28;
    r94 = fmaf(r85, r94, r110 * r90);
    r94 = r94 + r68;
    r79 = fmaf(r33, r97, r79);
    r79 = fmaf(r32, r42, r79);
    r79 = fmaf(r8, r94, r79);
    r94 = r51 * r79;
    r97 = r61 * r103;
    r97 = fmaf(r49, r97, r0 * r94);
    r94 = r20 * r28;
    r108 = r67 + r108;
    r108 = r108 + r64;
    r108 = r108 + r96;
    r26 = r75 + r26;
    r26 = r26 + r86;
    r94 = fmaf(r26, r22, r108 * r94);
    r86 = r20 * r19;
    r96 = r11 * r15;
    r96 = r96 * r62;
    r62 = r80 + r96;
    r62 = r62 + r78;
    r62 = r62 + r63;
    r63 = r20 * r24;
    r71 = r71 + r69;
    r71 = r71 + r14;
    r71 = r71 + r77;
    r63 = fmaf(r71, r63, r62 * r86);
    r94 = r94 + r63;
    r86 = r27 * r24;
    r86 = fmaf(r62, r29, r26 * r86);
    r77 = r20 * r19;
    r77 = fmaf(r71, r22, r108 * r77);
    r86 = r86 + r77;
    r86 = fmaf(r8, r86, r9 * r94);
    r94 = r16 * r16;
    r14 = r17 * r17;
    r14 = r14 * r4;
    r78 = r94 + r14;
    r116 = r116 + r78;
    r64 = r24 * r91;
    r64 = r64 * r62;
    r67 = r21 * r91;
    r67 = r67 * r108;
    r68 = r64 + r67;
    r86 = fmaf(r33, r36, r86);
    r86 = fmaf(r31, r116, r86);
    r86 = fmaf(r10, r68, r86);
    r68 = r20 * r24;
    r116 = r20 * r28;
    r116 = fmaf(r62, r116, r26 * r68);
    r116 = r116 + r77;
    r77 = r15 * r17;
    r77 = r77 * r27;
    r35 = r35 + r77;
    r35 = fmaf(r31, r35, r10 * r116);
    r14 = r37 + r14;
    r14 = r14 + r113;
    r113 = r71 * r92;
    r64 = r64 + r113;
    r37 = r19 * r27;
    r37 = fmaf(r71, r29, r26 * r37);
    r116 = r20 * r24;
    r62 = fmaf(r62, r22, r108 * r116);
    r37 = r37 + r62;
    r35 = fmaf(r33, r14, r35);
    r35 = fmaf(r8, r64, r35);
    r35 = fmaf(r9, r37, r35);
    r37 = r7 * r35;
    r37 = fmaf(r0, r37, r86 * r39);
    r64 = r86 * r103;
    r14 = r21 * r27;
    r108 = fmaf(r108, r29, r26 * r14);
    r108 = r108 + r63;
    r33 = fmaf(r33, r57, r10 * r108);
    r70 = r43 + r70;
    r43 = r20 * r19;
    r108 = r20 * r28;
    r108 = fmaf(r71, r108, r26 * r43);
    r108 = r108 + r62;
    r113 = r67 + r113;
    r33 = fmaf(r31, r70, r33);
    r33 = fmaf(r8, r108, r33);
    r33 = fmaf(r9, r113, r33);
    r113 = r51 * r33;
    r113 = fmaf(r0, r113, r49 * r64);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r99, r97, r37, r113);
    r64 = r7 * r0;
    r108 = r51 * r0;
    r70 = r19 * r27;
    r109 = r66 + r109;
    r76 = r80 + r76;
    r76 = r76 + r107;
    r76 = r76 + r96;
    r70 = fmaf(r76, r29, r109 * r70);
    r96 = r20 * r24;
    r84 = r75 + r84;
    r84 = r84 + r82;
    r84 = r84 + r25;
    r69 = r72 + r69;
    r69 = r69 + r112;
    r96 = fmaf(r69, r22, r84 * r96);
    r70 = r70 + r96;
    r112 = r24 * r91;
    r112 = r112 * r69;
    r92 = r76 * r92;
    r72 = r112 + r92;
    r72 = fmaf(r8, r72, r9 * r70);
    r100 = r94 + r100;
    r100 = r100 + r53;
    r53 = r20 * r24;
    r94 = r20 * r28;
    r94 = fmaf(r69, r94, r109 * r53);
    r53 = r20 * r19;
    r53 = fmaf(r76, r22, r84 * r53);
    r94 = r94 + r53;
    r72 = fmaf(r31, r58, r72);
    r72 = fmaf(r32, r100, r72);
    r72 = fmaf(r10, r94, r72);
    r94 = r7 * r72;
    r91 = r21 * r91;
    r91 = r91 * r84;
    r112 = r112 + r91;
    r100 = r20 * r28;
    r22 = fmaf(r109, r22, r84 * r100);
    r100 = r20 * r24;
    r70 = r20 * r19;
    r70 = fmaf(r69, r70, r76 * r100);
    r22 = r22 + r70;
    r22 = fmaf(r9, r22, r10 * r112);
    r77 = r23 + r77;
    r23 = r27 * r24;
    r69 = fmaf(r69, r29, r109 * r23);
    r69 = r69 + r53;
    r22 = fmaf(r32, r77, r22);
    r22 = fmaf(r31, r44, r22);
    r22 = fmaf(r8, r69, r22);
    r94 = fmaf(r22, r39, r0 * r94);
    r92 = r91 + r92;
    r91 = r20 * r19;
    r69 = r20 * r28;
    r69 = fmaf(r76, r69, r109 * r91);
    r69 = r69 + r96;
    r69 = fmaf(r8, r69, r9 * r92);
    r8 = r21 * r27;
    r29 = fmaf(r84, r29, r109 * r8);
    r29 = r29 + r70;
    r114 = r56 + r114;
    r95 = r106 + r95;
    r95 = r95 + r78;
    r69 = fmaf(r10, r29, r69);
    r69 = fmaf(r32, r114, r69);
    r69 = fmaf(r31, r95, r69);
    r95 = r51 * r69;
    r31 = r22 * r103;
    r31 = fmaf(r49, r31, r0 * r95);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r94, r31, r64, r108);
    r108 = r103 * r49;
    WriteIdx2<1024, float, float, float2>(out_sensor_from_rig_jac,
                                          8 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r39, r108);
    r108 = r4 * r3;
    r64 = r4 * r2;
    r64 = fmaf(r99, r64, r97 * r108);
    r108 = r4 * r2;
    r95 = r4 * r3;
    r95 = fmaf(r113, r95, r37 * r108);
    r108 = r4 * r3;
    r114 = r4 * r2;
    r114 = fmaf(r94, r114, r31 * r108);
    r108 = r4 * r2;
    r108 = r108 * r0;
    r32 = r7 * r108;
    WriteSum4<float, float>((float *)inout_shared, r64, r95, r114, r32);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r32 = r51 * r4;
    r32 = r32 * r3;
    r32 = r32 * r0;
    r114 = r3 * r102;
    r95 = r2 * r102;
    r95 = fmaf(r60, r95, r49 * r114);
    WriteSum2<float, float>((float *)inout_shared, r32, r95);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r95 = r7 * r7;
    r95 = r95 * r102;
    r32 = fmaf(r97, r97, r99 * r99);
    r114 = fmaf(r37, r37, r113 * r113);
    r64 = fmaf(r31, r31, r94 * r94);
    WriteSum4<float, float>((float *)inout_shared, r32, r114, r64, r95);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r95 = r51 * r51;
    r95 = r95 * r102;
    r64 = r7 * r5;
    r101 = r50 * r101;
    r50 = r50 * r101;
    r50 = 1.0 / r50;
    r64 = r64 * r50;
    r114 = r6 * r50;
    r32 = r51 * r49;
    r114 = fmaf(r32, r114, r60 * r64);
    WriteSum2<float, float>((float *)inout_shared, r95, r114);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r114 = fmaf(r97, r113, r99 * r37);
    r95 = fmaf(r97, r31, r99 * r94);
    r64 = r7 * r99;
    r64 = r64 * r0;
    r29 = r51 * r97;
    r29 = r29 * r0;
    WriteSum4<float, float>((float *)inout_shared, r114, r95, r64, r29);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r29 = fmaf(r113, r31, r37 * r94);
    r64 = r7 * r37;
    r64 = r64 * r0;
    r95 = r51 * r113;
    r95 = r95 * r0;
    r114 = r97 * r103;
    r99 = fmaf(r99, r39, r49 * r114);
    WriteSum4<float, float>((float *)inout_shared, r99, r29, r64, r95);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r95 = r7 * r94;
    r95 = r95 * r0;
    r64 = r51 * r31;
    r64 = r64 * r0;
    r29 = r113 * r103;
    r37 = fmaf(r37, r39, r49 * r29);
    r29 = r31 * r103;
    r94 = fmaf(r94, r39, r49 * r29);
    WriteSum4<float, float>((float *)inout_shared, r37, r95, r64, r94);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r94 = 0.00000000000000000e+00;
    r64 = r7 * r4;
    r101 = 1.0 / r101;
    r64 = r64 * r101;
    r64 = r64 * r60;
    r101 = r4 * r101;
    r101 = r101 * r32;
    WriteSum3<float, float>((float *)inout_shared, r94, r64, r101);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r101 = r5 * r0;
    r64 = r6 * r0;
    WriteIdx2<1024, float, float, float2>(out_focal_jac,
                                          0 * out_focal_jac_num_alloc,
                                          global_thread_idx, r101, r64);
    r108 = r5 * r108;
    r64 = r4 * r6;
    r64 = r64 * r3;
    r64 = r64 * r0;
    WriteSum2<float, float>((float *)inout_shared, r108, r64);
  };
  FlushSumShared<2, float>(out_focal_njtr, 0 * out_focal_njtr_num_alloc,
                           focal_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r64 = r5 * r5;
    r64 = r64 * r102;
    r108 = r6 * r6;
    r108 = r108 * r102;
    WriteSum2<float, float>((float *)inout_shared, r64, r108);
  };
  FlushSumShared<2, float>(out_focal_precond_diag,
                           0 * out_focal_precond_diag_num_alloc,
                           focal_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r108 = r7 * r47;
    r108 = fmaf(r0, r108, r30 * r39);
    r64 = r51 * r1;
    r101 = r30 * r103;
    r101 = fmaf(r49, r101, r0 * r64);
    r64 = r7 * r54;
    r64 = fmaf(r0, r64, r46 * r39);
    r94 = r51 * r52;
    r32 = r46 * r103;
    r32 = fmaf(r49, r32, r0 * r94);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r108,
        r101, r64, r32);
    r94 = r7 * r55;
    r39 = fmaf(r48, r39, r0 * r94);
    r94 = r51 * r45;
    r60 = r48 * r103;
    r60 = fmaf(r49, r60, r0 * r94);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r39, r60);
    r94 = r4 * r2;
    r49 = r4 * r3;
    r49 = fmaf(r101, r49, r108 * r94);
    r94 = r4 * r3;
    r0 = r4 * r2;
    r0 = fmaf(r64, r0, r32 * r94);
    r94 = r4 * r3;
    r95 = r4 * r2;
    r95 = fmaf(r39, r95, r60 * r94);
    WriteSum3<float, float>((float *)inout_shared, r49, r0, r95);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r95 = fmaf(r101, r101, r108 * r108);
    r0 = fmaf(r32, r32, r64 * r64);
    r49 = fmaf(r60, r60, r39 * r39);
    WriteSum3<float, float>((float *)inout_shared, r95, r0, r49);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r49 = fmaf(r108, r64, r101 * r32);
    r101 = fmaf(r101, r60, r108 * r39);
    r39 = fmaf(r64, r39, r32 * r60);
    WriteSum3<float, float>((float *)inout_shared, r49, r101, r39);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
}

void PinholeRigSplitFixedPrincipalPointResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *focal,
    unsigned int focal_num_alloc, SharedIndex *focal_indices, float *point,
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
  PinholeRigSplitFixedPrincipalPointResJacFirstKernel<<<n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, sensor_from_rig_indices, focal,
      focal_num_alloc, focal_indices, point, point_num_alloc, point_indices,
      pixel, pixel_num_alloc, principal_point, principal_point_num_alloc,
      out_res, out_res_num_alloc, out_rTr, out_pose_jac, out_pose_jac_num_alloc,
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
      out_focal_precond_tril, out_focal_precond_tril_num_alloc, out_point_jac,
      out_point_jac_num_alloc, out_point_njtr, out_point_njtr_num_alloc,
      out_point_precond_diag, out_point_precond_diag_num_alloc,
      out_point_precond_tril, out_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar