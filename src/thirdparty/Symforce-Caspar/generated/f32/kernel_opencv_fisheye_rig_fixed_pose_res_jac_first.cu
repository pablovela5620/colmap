#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_fixed_pose_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeRigFixedPoseResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *calib,
        unsigned int calib_num_alloc, SharedIndex *calib_indices, float *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
        float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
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

  __shared__ float out_rTr_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75,
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90,
      r91, r92, r93, r94, r95, r96, r97, r98, r99, r100, r101, r102, r103, r104,
      r105, r106, r107, r108, r109, r110, r111, r112, r113, r114, r115, r116,
      r117, r118, r119;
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
    ReadIdx4<1024, float, float, float4>(pose, 0 * pose_num_alloc,
                                         global_thread_idx, r19, r20, r21, r22);
    r23 = r18 * r21;
    r24 = r15 * r20;
    r25 = r23 + r24;
    r26 = r16 * r19;
    r25 = fmaf(r6, r26, r25);
    r27 = r17 * r22;
    r25 = r25 + r27;
    r26 = r14 * r25;
    r26 = r26 * r25;
    r28 = r13 + r26;
    r29 = r15 * r21;
    r29 = fmaf(r6, r29, r18 * r20);
    r29 = fmaf(r16, r22, r29);
    r29 = fmaf(r17, r19, r29);
    r30 = r29 * r29;
    r30 = r14 * r30;
    r28 = r28 + r30;
    r7 = fmaf(r10, r28, r7);
    r31 = 2.00000000000000000e+00;
    r32 = r31 * r29;
    r33 = fmaf(r15, r22, r18 * r19);
    r34 = r17 * r20;
    r33 = fmaf(r6, r34, r33);
    r33 = fmaf(r16, r21, r33);
    r32 = r32 * r33;
    r34 = fmaf(r16, r20, r15 * r19);
    r34 = fmaf(r17, r21, r34);
    r34 = fmaf(r6, r34, r18 * r22);
    r35 = r14 * r34;
    r36 = fmaf(r25, r35, r32);
    r37 = r25 * r31;
    r37 = r37 * r33;
    r38 = r31 * r29;
    r38 = fmaf(r34, r38, r37);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r39, r40, r41);
    r42 = r15 * r17;
    r42 = r42 * r31;
    r43 = r16 * r18;
    r43 = r43 * r31;
    r44 = r42 + r43;
    r45 = r17 * r18;
    r45 = r45 * r14;
    r46 = r15 * r16;
    r46 = r46 * r31;
    r47 = r45 + r46;
    r48 = r17 * r17;
    r48 = r48 * r14;
    r49 = r16 * r16;
    r50 = fmaf(r14, r49, r13);
    r51 = r48 + r50;
    r7 = fmaf(r11, r36, r7);
    r7 = fmaf(r12, r38, r7);
    r7 = fmaf(r41, r44, r7);
    r7 = fmaf(r40, r47, r7);
    r7 = fmaf(r39, r51, r7);
    r51 = r7 * r7;
    r52 = fmaf(r7, r7, r2);
    r53 = r25 * r31;
    r53 = fmaf(r34, r53, r32);
    r8 = fmaf(r10, r53, r8);
    r32 = r17 * r18;
    r32 = r32 * r31;
    r46 = r46 + r32;
    r48 = r13 + r48;
    r54 = r15 * r15;
    r54 = r54 * r14;
    r48 = r48 + r54;
    r55 = r16 * r17;
    r55 = r55 * r31;
    r56 = r15 * r18;
    r56 = r56 * r14;
    r57 = r55 + r56;
    r58 = r25 * r31;
    r58 = r58 * r29;
    r59 = fmaf(r33, r35, r58);
    r26 = r13 + r26;
    r60 = r33 * r33;
    r60 = r14 * r60;
    r26 = r26 + r60;
    r8 = fmaf(r39, r46, r8);
    r8 = fmaf(r40, r48, r8);
    r8 = fmaf(r41, r57, r8);
    r8 = fmaf(r12, r59, r8);
    r8 = fmaf(r11, r26, r8);
    r48 = r8 * r8;
    r37 = fmaf(r29, r35, r37);
    r9 = fmaf(r10, r37, r9);
    r61 = r16 * r18;
    r61 = r61 * r14;
    r42 = r42 + r61;
    r50 = r54 + r50;
    r54 = r15 * r18;
    r54 = r54 * r31;
    r55 = r55 + r54;
    r62 = r31 * r33;
    r62 = fmaf(r34, r62, r58);
    r30 = r13 + r30;
    r30 = r30 + r60;
    r9 = fmaf(r39, r42, r9);
    r9 = fmaf(r41, r50, r9);
    r9 = fmaf(r40, r55, r9);
    r9 = fmaf(r11, r62, r9);
    r9 = fmaf(r12, r30, r9);
    r52 = r52 + r48;
    r52 = fmaf(r9, r9, r52);
    r50 = 1.0 / r52;
    r51 = fmaf(r50, r51, r2);
    r60 = r8 * r8;
    r51 = fmaf(r50, r60, r51);
    r60 = sqrtf(r51);
    r58 = rsqrtf(r52);
    r63 = r9 * r58;
    r2 = copysignf(r2, r63);
    r63 = r2 + r63;
    r2 = atan2f(r60, r63);
  };
  LoadShared<4, float, float>(calib, 0 * calib_num_alloc, calib_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       calib_indices_loc[threadIdx.x].target, r64, r65, r66,
                       r67);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r68 = r64 * r7;
    r69 = r2 * r68;
    r70 = r2 * r2;
    r0 = fmaf(r1, r70, r0);
    r67 = fmaf(r0, r70, r67);
    r66 = fmaf(r67, r70, r66);
    r71 = fmaf(r66, r70, r13);
    r72 = rsqrtf(r51);
    r73 = r72 * r58;
    r74 = r71 * r73;
    r4 = fmaf(r74, r69, r4);
    r5 = fmaf(r5, r6, r3);
    r3 = r65 * r8;
    r69 = r2 * r3;
    r5 = fmaf(r74, r69, r5);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r4, r5);
    r69 = fmaf(r5, r5, r4 * r4);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r69 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r69 = r31 * r7;
    r75 = r31 * r29;
    r76 = r15 * r22;
    r77 = -5.00000000000000000e-01;
    r76 = r76 * r77;
    r78 = r16 * r21;
    r79 = 5.00000000000000000e-01;
    r78 = fmaf(r79, r78, r76);
    r80 = r18 * r19;
    r81 = r17 * r20;
    r81 = r81 * r77;
    r80 = fmaf(r77, r80, r81);
    r78 = r78 + r80;
    r82 = r31 * r34;
    r83 = r77 * r24;
    r84 = fmaf(r79, r27, r83);
    r85 = r16 * r19;
    r85 = r85 * r77;
    r86 = fmaf(r77, r23, r85);
    r84 = r84 + r86;
    r82 = fmaf(r84, r82, r78 * r75);
    r75 = r25 * r31;
    r87 = r15 * r19;
    r88 = r17 * r21;
    r88 = r88 * r79;
    r87 = fmaf(r77, r87, r88);
    r89 = r18 * r22;
    r89 = r89 * r79;
    r90 = r16 * r20;
    r90 = fmaf(r79, r90, r89);
    r87 = r87 + r90;
    r91 = r31 * r33;
    r92 = r18 * r20;
    r93 = r17 * r19;
    r93 = r93 * r77;
    r92 = fmaf(r79, r92, r93);
    r94 = r15 * r21;
    r94 = r94 * r77;
    r95 = r16 * r22;
    r95 = fmaf(r77, r95, r94);
    r92 = r92 + r95;
    r91 = fmaf(r92, r91, r87 * r75);
    r82 = r82 + r91;
    r44 = fmaf(r40, r44, r12 * r82);
    r82 = r15 * r16;
    r82 = r82 * r14;
    r32 = r32 + r82;
    r75 = r29 * r84;
    r96 = -4.00000000000000000e+00;
    r75 = r75 * r96;
    r97 = r25 * r96;
    r98 = r92 * r97;
    r99 = r75 + r98;
    r100 = r14 * r25;
    r100 = fmaf(r92, r35, r78 * r100);
    r101 = r31 * r29;
    r102 = r31 * r33;
    r102 = fmaf(r84, r102, r87 * r101);
    r100 = r100 + r102;
    r44 = fmaf(r41, r32, r44);
    r44 = fmaf(r10, r99, r44);
    r44 = fmaf(r11, r100, r44);
    r100 = r31 * r8;
    r99 = r33 * r87;
    r99 = r99 * r96;
    r98 = r99 + r98;
    r32 = r14 * r33;
    r32 = fmaf(r87, r35, r78 * r32);
    r101 = r31 * r29;
    r103 = r25 * r31;
    r103 = fmaf(r84, r103, r92 * r101);
    r32 = r32 + r103;
    r32 = fmaf(r12, r32, r11 * r98);
    r98 = r17 * r17;
    r101 = r18 * r18;
    r101 = r101 * r6;
    r104 = r98 + r101;
    r105 = r15 * r15;
    r106 = r6 * r49;
    r107 = r105 + r106;
    r108 = r104 + r107;
    r109 = r25 * r31;
    r110 = r31 * r34;
    r110 = fmaf(r92, r110, r78 * r109);
    r110 = r110 + r102;
    r32 = fmaf(r41, r108, r32);
    r32 = fmaf(r40, r57, r32);
    r32 = fmaf(r10, r110, r32);
    r100 = fmaf(r32, r100, r44 * r69);
    r69 = r31 * r9;
    r110 = r31 * r33;
    r57 = r31 * r34;
    r57 = fmaf(r87, r57, r78 * r110);
    r57 = r57 + r103;
    r103 = r14 * r29;
    r84 = fmaf(r84, r35, r78 * r103);
    r84 = r84 + r91;
    r84 = fmaf(r10, r84, r11 * r57);
    r106 = r98 + r106;
    r98 = r18 * r18;
    r57 = r15 * r15;
    r57 = r57 * r6;
    r91 = r98 + r57;
    r106 = r106 + r91;
    r103 = r16 * r17;
    r103 = r103 * r14;
    r56 = r56 + r103;
    r99 = r75 + r99;
    r84 = fmaf(r40, r106, r84);
    r84 = fmaf(r41, r56, r84);
    r84 = fmaf(r12, r99, r84);
    r100 = fmaf(r84, r69, r100);
    r69 = r100 * r68;
    r99 = r2 * r71;
    r56 = r52 * r52;
    r52 = r52 * r56;
    r52 = rsqrtf(r52);
    r99 = r99 * r72;
    r99 = r99 * r52;
    r106 = r77 * r99;
    r75 = r64 * r2;
    r75 = r75 * r44;
    r75 = fmaf(r74, r75, r106 * r69);
    r69 = r79 * r72;
    r78 = 1.0 / r63;
    r69 = r69 * r78;
    r78 = r31 * r7;
    r78 = r78 * r44;
    r44 = r7 * r7;
    r110 = r6 * r100;
    r56 = 1.0 / r56;
    r110 = r110 * r56;
    r44 = fmaf(r110, r44, r50 * r78);
    r78 = r8 * r8;
    r44 = fmaf(r110, r78, r44);
    r110 = r31 * r8;
    r110 = r110 * r32;
    r44 = fmaf(r50, r110, r44);
    r63 = r63 * r63;
    r110 = 1.0 / r63;
    r110 = r60 * r110;
    r60 = r6 * r110;
    r78 = r9 * r77;
    r78 = r78 * r100;
    r84 = fmaf(r84, r58, r52 * r78);
    r84 = fmaf(r84, r60, r44 * r69);
    r78 = r84 * r68;
    r87 = r63 + r51;
    r87 = 1.0 / r87;
    r63 = r87 * r63;
    r78 = r78 * r63;
    r75 = fmaf(r74, r78, r75);
    r87 = r2 * r67;
    r108 = r31 * r63;
    r87 = r87 * r84;
    r102 = r2 * r0;
    r102 = r102 * r84;
    r109 = r2 * r70;
    r1 = r1 * r109;
    r1 = r1 * r108;
    r102 = fmaf(r84, r1, r108 * r102);
    r102 = fmaf(r102, r70, r108 * r87);
    r66 = r2 * r66;
    r66 = r66 * r108;
    r102 = fmaf(r84, r66, r102 * r70);
    r87 = r2 * r102;
    r87 = r87 * r73;
    r75 = fmaf(r68, r87, r75);
    r92 = r44 * r68;
    r111 = r77 * r2;
    r112 = r51 * r51;
    r112 = r51 * r112;
    r112 = rsqrtf(r112);
    r111 = r111 * r71;
    r111 = r111 * r58;
    r111 = r111 * r112;
    r75 = fmaf(r111, r92, r75);
    r92 = r2 * r102;
    r92 = r92 * r73;
    r87 = r84 * r3;
    r87 = r87 * r63;
    r87 = fmaf(r74, r87, r3 * r92);
    r92 = r3 * r106;
    r72 = r65 * r72;
    r72 = r72 * r58;
    r72 = r72 * r2;
    r72 = r72 * r71;
    r78 = r44 * r3;
    r87 = fmaf(r111, r78, r87);
    r87 = fmaf(r100, r92, r87);
    r87 = fmaf(r32, r72, r87);
    r78 = r31 * r7;
    r32 = r31 * r29;
    r112 = r18 * r20;
    r112 = r112 * r77;
    r113 = r17 * r19;
    r113 = fmaf(r79, r113, r112);
    r113 = r113 + r95;
    r95 = r31 * r34;
    r88 = r89 + r88;
    r89 = r15 * r19;
    r89 = r89 * r79;
    r114 = r16 * r20;
    r88 = fmaf(r77, r114, r88);
    r88 = r88 + r89;
    r95 = fmaf(r88, r95, r113 * r32);
    r32 = r25 * r31;
    r83 = r85 + r83;
    r27 = r77 * r27;
    r83 = fmaf(r79, r23, r83);
    r83 = r83 + r27;
    r23 = r31 * r33;
    r85 = r15 * r22;
    r114 = r16 * r21;
    r114 = r114 * r77;
    r85 = fmaf(r79, r85, r114);
    r85 = r85 + r80;
    r23 = fmaf(r85, r23, r83 * r32);
    r95 = r95 + r23;
    r32 = r15 * r17;
    r32 = r32 * r14;
    r61 = r61 + r32;
    r61 = fmaf(r39, r61, r12 * r95);
    r95 = r17 * r17;
    r95 = r95 * r6;
    r98 = r98 + r95;
    r98 = r98 + r107;
    r107 = r29 * r96;
    r107 = r107 * r88;
    r80 = r85 * r97;
    r115 = r107 + r80;
    r116 = r14 * r25;
    r116 = fmaf(r85, r35, r113 * r116);
    r117 = r31 * r33;
    r118 = r31 * r29;
    r118 = fmaf(r83, r118, r88 * r117);
    r116 = r116 + r118;
    r61 = fmaf(r41, r98, r61);
    r61 = fmaf(r10, r115, r61);
    r61 = fmaf(r11, r116, r61);
    r78 = r78 * r61;
    r116 = r6 * r8;
    r115 = r31 * r9;
    r98 = r31 * r33;
    r117 = r31 * r34;
    r117 = fmaf(r83, r117, r113 * r98);
    r98 = r25 * r31;
    r119 = r31 * r29;
    r119 = fmaf(r85, r119, r88 * r98);
    r117 = r117 + r119;
    r98 = r14 * r29;
    r88 = fmaf(r88, r35, r113 * r98);
    r88 = r88 + r23;
    r88 = fmaf(r10, r88, r11 * r117);
    r101 = r105 + r101;
    r95 = r49 + r95;
    r101 = r101 + r95;
    r105 = r33 * r96;
    r105 = r105 * r83;
    r107 = r107 + r105;
    r88 = fmaf(r41, r42, r88);
    r88 = fmaf(r39, r101, r88);
    r88 = fmaf(r12, r107, r88);
    r107 = r31 * r7;
    r107 = fmaf(r61, r107, r88 * r115);
    r115 = r31 * r8;
    r101 = r14 * r33;
    r83 = fmaf(r83, r35, r113 * r101);
    r83 = r83 + r119;
    r46 = fmaf(r41, r46, r12 * r83);
    r103 = r54 + r103;
    r54 = r25 * r31;
    r41 = r31 * r34;
    r41 = fmaf(r85, r41, r113 * r54);
    r41 = r41 + r118;
    r80 = r105 + r80;
    r46 = fmaf(r39, r103, r46);
    r46 = fmaf(r10, r41, r46);
    r46 = fmaf(r11, r80, r46);
    r107 = fmaf(r46, r115, r107);
    r116 = r116 * r8;
    r116 = r116 * r107;
    r116 = fmaf(r56, r116, r50 * r78);
    r78 = r31 * r8;
    r78 = r78 * r46;
    r116 = fmaf(r50, r78, r116);
    r115 = r6 * r7;
    r115 = r115 * r7;
    r115 = r115 * r107;
    r116 = fmaf(r56, r115, r116);
    r115 = r116 * r111;
    r78 = r9 * r77;
    r78 = r78 * r107;
    r78 = fmaf(r52, r78, r88 * r58);
    r116 = fmaf(r116, r69, r78 * r60);
    r78 = r116 * r68;
    r78 = r78 * r63;
    r78 = fmaf(r74, r78, r68 * r115);
    r88 = r107 * r68;
    r78 = fmaf(r106, r88, r78);
    r80 = r2 * r67;
    r80 = r80 * r116;
    r41 = r2 * r0;
    r41 = r41 * r116;
    r41 = fmaf(r108, r41, r116 * r1);
    r41 = fmaf(r41, r70, r108 * r80);
    r41 = fmaf(r41, r70, r116 * r66);
    r80 = r2 * r41;
    r80 = r80 * r73;
    r78 = fmaf(r68, r80, r78);
    r103 = r64 * r2;
    r103 = r103 * r61;
    r78 = fmaf(r74, r103, r78);
    r103 = r2 * r41;
    r103 = r103 * r73;
    r103 = fmaf(r3, r103, r46 * r72);
    r46 = r116 * r3;
    r46 = r46 * r63;
    r103 = fmaf(r74, r46, r103);
    r103 = fmaf(r3, r115, r103);
    r103 = fmaf(r107, r92, r103);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r75, r87, r78, r103);
    r46 = r64 * r2;
    r115 = r14 * r25;
    r24 = fmaf(r79, r24, r27);
    r24 = r24 + r86;
    r86 = r17 * r21;
    r86 = fmaf(r77, r86, r89);
    r86 = r86 + r90;
    r115 = fmaf(r86, r35, r24 * r115);
    r90 = r31 * r29;
    r93 = r94 + r93;
    r94 = r16 * r22;
    r93 = fmaf(r79, r94, r93);
    r93 = r93 + r112;
    r94 = r31 * r33;
    r81 = r76 + r81;
    r76 = r18 * r19;
    r81 = fmaf(r79, r76, r81);
    r81 = r81 + r114;
    r94 = fmaf(r81, r94, r93 * r90);
    r115 = r115 + r94;
    r90 = r29 * r96;
    r90 = r90 * r81;
    r97 = r86 * r97;
    r76 = r90 + r97;
    r76 = fmaf(r10, r76, r11 * r115);
    r57 = r49 + r57;
    r57 = r57 + r104;
    r104 = r31 * r29;
    r49 = r31 * r34;
    r49 = fmaf(r81, r49, r24 * r104);
    r104 = r31 * r33;
    r115 = r25 * r31;
    r115 = fmaf(r93, r115, r86 * r104);
    r49 = r49 + r115;
    r76 = fmaf(r39, r47, r76);
    r76 = fmaf(r40, r57, r76);
    r76 = fmaf(r12, r49, r76);
    r46 = r46 * r76;
    r49 = r6 * r7;
    r57 = r31 * r9;
    r96 = r33 * r96;
    r96 = r96 * r93;
    r90 = r90 + r96;
    r47 = r31 * r33;
    r104 = r31 * r34;
    r104 = fmaf(r93, r104, r24 * r47);
    r47 = r31 * r29;
    r114 = r25 * r31;
    r114 = fmaf(r81, r114, r86 * r47);
    r104 = r104 + r114;
    r104 = fmaf(r11, r104, r12 * r90);
    r32 = r43 + r32;
    r43 = r14 * r29;
    r81 = fmaf(r81, r35, r24 * r43);
    r81 = r81 + r115;
    r104 = fmaf(r40, r32, r104);
    r104 = fmaf(r39, r55, r104);
    r104 = fmaf(r10, r81, r104);
    r81 = r31 * r7;
    r81 = fmaf(r76, r81, r104 * r57);
    r57 = r31 * r8;
    r97 = r96 + r97;
    r96 = r25 * r31;
    r55 = r31 * r34;
    r55 = fmaf(r86, r55, r24 * r96);
    r55 = r55 + r94;
    r55 = fmaf(r10, r55, r11 * r97);
    r10 = r14 * r33;
    r35 = fmaf(r93, r35, r24 * r10);
    r35 = r35 + r114;
    r82 = r45 + r82;
    r95 = r91 + r95;
    r55 = fmaf(r12, r35, r55);
    r55 = fmaf(r40, r82, r55);
    r55 = fmaf(r39, r95, r55);
    r81 = fmaf(r55, r57, r81);
    r49 = r49 * r7;
    r49 = r49 * r81;
    r57 = r31 * r7;
    r57 = r57 * r76;
    r57 = fmaf(r50, r57, r56 * r49);
    r49 = r6 * r8;
    r49 = r49 * r8;
    r49 = r49 * r81;
    r57 = fmaf(r56, r49, r57);
    r76 = r31 * r8;
    r76 = r76 * r55;
    r57 = fmaf(r50, r76, r57);
    r76 = r9 * r77;
    r76 = r76 * r81;
    r76 = fmaf(r52, r76, r104 * r58);
    r76 = fmaf(r76, r60, r57 * r69);
    r104 = r76 * r68;
    r104 = r104 * r63;
    r104 = fmaf(r74, r104, r74 * r46);
    r46 = r57 * r68;
    r104 = fmaf(r111, r46, r104);
    r49 = r2 * r67;
    r49 = r49 * r76;
    r95 = r2 * r0;
    r95 = r95 * r76;
    r95 = fmaf(r76, r1, r108 * r95);
    r95 = fmaf(r95, r70, r108 * r49);
    r95 = fmaf(r95, r70, r76 * r66);
    r49 = r2 * r95;
    r49 = r49 * r73;
    r104 = fmaf(r68, r49, r104);
    r39 = r81 * r68;
    r104 = fmaf(r106, r39, r104);
    r39 = r2 * r95;
    r39 = r39 * r73;
    r39 = fmaf(r3, r39, r55 * r72);
    r55 = r76 * r3;
    r55 = r55 * r63;
    r39 = fmaf(r74, r55, r39);
    r49 = r57 * r3;
    r39 = fmaf(r111, r49, r39);
    r39 = fmaf(r81, r92, r39);
    r49 = r6 * r99;
    r55 = r7 * r68;
    r46 = r9 * r52;
    r46 = r46 * r110;
    r110 = r14 * r7;
    r110 = r110 * r8;
    r110 = r110 * r8;
    r82 = r31 * r7;
    r82 = fmaf(r50, r82, r56 * r110);
    r110 = r14 * r7;
    r110 = r110 * r7;
    r110 = r110 * r7;
    r82 = fmaf(r56, r110, r82);
    r110 = fmaf(r82, r69, r7 * r46);
    r40 = r2 * r0;
    r40 = r40 * r110;
    r40 = fmaf(r110, r1, r108 * r40);
    r35 = r2 * r67;
    r35 = r35 * r110;
    r35 = fmaf(r108, r35, r40 * r70);
    r35 = fmaf(r35, r70, r110 * r66);
    r40 = r2 * r35;
    r40 = r40 * r73;
    r40 = fmaf(r68, r40, r55 * r49);
    r49 = r64 * r2;
    r40 = fmaf(r74, r49, r40);
    r12 = r110 * r68;
    r12 = r12 * r63;
    r40 = fmaf(r74, r12, r40);
    r91 = r82 * r68;
    r40 = fmaf(r111, r91, r40);
    r91 = r110 * r3;
    r91 = r91 * r63;
    r12 = r6 * r7;
    r12 = r12 * r3;
    r12 = fmaf(r99, r12, r74 * r91);
    r91 = r82 * r3;
    r12 = fmaf(r111, r91, r12);
    r49 = r2 * r35;
    r49 = r49 * r73;
    r12 = fmaf(r3, r49, r12);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r104, r39, r40, r12);
    r49 = r14 * r7;
    r49 = r49 * r7;
    r49 = r49 * r8;
    r91 = r14 * r8;
    r91 = r91 * r8;
    r91 = r91 * r8;
    r91 = fmaf(r56, r91, r56 * r49);
    r49 = r31 * r8;
    r91 = fmaf(r50, r49, r91);
    r46 = fmaf(r91, r69, r8 * r46);
    r49 = r46 * r68;
    r49 = r49 * r63;
    r45 = r6 * r8;
    r45 = r45 * r68;
    r45 = fmaf(r99, r45, r74 * r49);
    r49 = r2 * r0;
    r49 = r49 * r46;
    r49 = fmaf(r46, r1, r108 * r49);
    r114 = r2 * r67;
    r114 = r114 * r46;
    r114 = fmaf(r108, r114, r49 * r70);
    r114 = fmaf(r114, r70, r46 * r66);
    r49 = r2 * r114;
    r49 = r49 * r73;
    r45 = fmaf(r68, r49, r45);
    r93 = r91 * r68;
    r45 = fmaf(r111, r93, r45);
    r93 = r91 * r3;
    r93 = fmaf(r111, r93, r72);
    r49 = r2 * r114;
    r49 = r49 * r73;
    r93 = fmaf(r3, r49, r93);
    r10 = r6 * r99;
    r24 = r8 * r3;
    r93 = fmaf(r24, r10, r93);
    r97 = r46 * r3;
    r97 = r97 * r63;
    r93 = fmaf(r74, r97, r93);
    r97 = r14 * r8;
    r97 = r97 * r8;
    r97 = r97 * r9;
    r10 = r14 * r7;
    r10 = r10 * r7;
    r10 = r10 * r9;
    r10 = fmaf(r56, r10, r56 * r97);
    r97 = r10 * r68;
    r49 = r6 * r9;
    r49 = r49 * r68;
    r49 = fmaf(r99, r49, r111 * r97);
    r97 = r2 * r67;
    r11 = r6 * r9;
    r11 = r11 * r9;
    r11 = fmaf(r52, r11, r58);
    r11 = fmaf(r11, r60, r10 * r69);
    r97 = r97 * r11;
    r94 = r2 * r0;
    r94 = r94 * r11;
    r94 = fmaf(r108, r94, r11 * r1);
    r94 = fmaf(r94, r70, r108 * r97);
    r94 = fmaf(r11, r66, r94 * r70);
    r97 = r2 * r94;
    r97 = r97 * r73;
    r49 = fmaf(r68, r97, r49);
    r96 = r11 * r68;
    r96 = r96 * r63;
    r49 = fmaf(r74, r96, r49);
    r96 = r10 * r3;
    r97 = r11 * r3;
    r97 = r97 * r63;
    r97 = fmaf(r74, r97, r111 * r96);
    r96 = r2 * r94;
    r96 = r96 * r73;
    r97 = fmaf(r3, r96, r97);
    r86 = r6 * r9;
    r86 = r86 * r3;
    r97 = fmaf(r99, r86, r97);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r45, r93, r49, r97);
    r86 = r6 * r5;
    r4 = r6 * r4;
    r86 = fmaf(r75, r4, r87 * r86);
    r96 = r6 * r5;
    r96 = fmaf(r78, r4, r103 * r96);
    r32 = r6 * r5;
    r32 = fmaf(r104, r4, r39 * r32);
    r115 = r6 * r5;
    r115 = fmaf(r40, r4, r12 * r115);
    WriteSum4<float, float>((float *)inout_shared, r86, r96, r32, r115);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r115 = r6 * r5;
    r115 = fmaf(r45, r4, r93 * r115);
    r32 = r6 * r5;
    r32 = fmaf(r49, r4, r97 * r32);
    WriteSum2<float, float>((float *)inout_shared, r115, r32);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r32 = fmaf(r75, r75, r87 * r87);
    r115 = fmaf(r78, r78, r103 * r103);
    r96 = fmaf(r39, r39, r104 * r104);
    r86 = fmaf(r40, r40, r12 * r12);
    WriteSum4<float, float>((float *)inout_shared, r32, r115, r96, r86);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r86 = fmaf(r45, r45, r93 * r93);
    r96 = fmaf(r49, r49, r97 * r97);
    WriteSum2<float, float>((float *)inout_shared, r86, r96);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r96 = fmaf(r87, r103, r75 * r78);
    r86 = fmaf(r75, r104, r87 * r39);
    r115 = fmaf(r75, r40, r87 * r12);
    r32 = fmaf(r87, r93, r75 * r45);
    WriteSum4<float, float>((float *)inout_shared, r96, r86, r115, r32);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r87 = fmaf(r87, r97, r75 * r49);
    r75 = fmaf(r103, r39, r78 * r104);
    r32 = fmaf(r78, r40, r103 * r12);
    r115 = fmaf(r103, r93, r78 * r45);
    WriteSum4<float, float>((float *)inout_shared, r87, r75, r32, r115);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r78 = fmaf(r78, r49, r103 * r97);
    r103 = fmaf(r104, r40, r39 * r12);
    r115 = fmaf(r39, r93, r104 * r45);
    r104 = fmaf(r104, r49, r39 * r97);
    WriteSum4<float, float>((float *)inout_shared, r78, r103, r115, r104);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r104 = fmaf(r12, r93, r40 * r45);
    r12 = fmaf(r12, r97, r40 * r49);
    r97 = fmaf(r93, r97, r45 * r49);
    WriteSum3<float, float>((float *)inout_shared, r104, r12, r97);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r97 = r7 * r2;
    r97 = r97 * r74;
    r12 = r8 * r2;
    r12 = r12 * r74;
    r104 = r73 * r109;
    r104 = r104 * r68;
    r93 = r73 * r109;
    r93 = r93 * r3;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 0 * out_calib_jac_num_alloc, global_thread_idx, r97, r12,
        r104, r93);
    r49 = r73 * r68;
    r45 = r70 * r70;
    r40 = r2 * r45;
    r49 = r49 * r40;
    r115 = r73 * r3;
    r115 = r115 * r40;
    r103 = r73 * r68;
    r78 = r109 * r109;
    r39 = r2 * r78;
    r103 = r103 * r39;
    r32 = r73 * r3;
    r32 = r32 * r39;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 4 * out_calib_jac_num_alloc, global_thread_idx, r49,
        r115, r103, r32);
    r75 = r73 * r68;
    r87 = r45 * r45;
    r86 = r2 * r87;
    r75 = r75 * r86;
    r96 = r73 * r3;
    r96 = r96 * r86;
    WriteIdx2<1024, float, float, float2>(out_calib_jac,
                                          8 * out_calib_jac_num_alloc,
                                          global_thread_idx, r75, r96);
    r43 = r7 * r2;
    r43 = r43 * r74;
    r43 = r43 * r4;
    r90 = r6 * r8;
    r90 = r90 * r2;
    r90 = r90 * r5;
    r90 = r90 * r74;
    r47 = r6 * r5;
    r47 = r47 * r73;
    r47 = r47 * r109;
    r79 = r73 * r68;
    r79 = r79 * r4;
    r109 = fmaf(r109, r79, r3 * r47);
    r47 = r6 * r5;
    r47 = r47 * r73;
    r47 = r47 * r3;
    r40 = fmaf(r40, r79, r40 * r47);
    WriteSum4<float, float>((float *)inout_shared, r43, r90, r109, r40);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r40 = r6 * r5;
    r109 = r6 * r5;
    r109 = r109 * r73;
    r109 = r109 * r3;
    r39 = fmaf(r39, r79, r39 * r109);
    r109 = r6 * r5;
    r109 = r109 * r73;
    r109 = r109 * r3;
    r79 = fmaf(r86, r79, r86 * r109);
    WriteSum4<float, float>((float *)inout_shared, r39, r79, r4, r40);
  };
  FlushSumShared<4, float>(out_calib_njtr, 4 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r40 = r7 * r7;
    r51 = 1.0 / r51;
    r79 = r50 * r51;
    r40 = r40 * r71;
    r40 = r40 * r71;
    r40 = r40 * r70;
    r40 = r40 * r79;
    r39 = r8 * r8;
    r39 = r39 * r71;
    r39 = r39 * r71;
    r39 = r39 * r70;
    r39 = r39 * r79;
    r109 = r78 * r79;
    r90 = r64 * r55;
    r43 = r65 * r78;
    r43 = r43 * r79;
    r43 = fmaf(r24, r43, r90 * r109);
    r48 = r48 * r50;
    r109 = r65 * r65;
    r47 = r2 * r86;
    r48 = r48 * r51;
    r48 = r48 * r109;
    r48 = r48 * r47;
    r47 = r2 * r79;
    r47 = r47 * r86;
    r86 = r47 * r90;
    r109 = r48 + r86;
    WriteSum4<float, float>((float *)inout_shared, r40, r39, r43, r109);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r43 = r2 * r2;
    r43 = r43 * r70;
    r39 = fmaf(r43, r48, r43 * r86);
    r40 = r2 * r2;
    r51 = r2 * r2;
    r51 = r51 * r43;
    r40 = r40 * r51;
    r40 = fmaf(r48, r40, r86 * r40);
    WriteSum4<float, float>((float *)inout_shared, r39, r40, r13, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           4 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = 0.00000000000000000e+00;
    r40 = r71 * r79;
    r43 = r55 * r40;
    r112 = r45 * r43;
    r89 = r78 * r43;
    r43 = r87 * r43;
    WriteSum4<float, float>((float *)inout_shared, r13, r112, r89, r43);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r43 = r71 * r47;
    r43 = r43 * r55;
    r45 = r45 * r24;
    r45 = r45 * r40;
    WriteSum4<float, float>((float *)inout_shared, r43, r97, r13, r45);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r45 = r78 * r24;
    r45 = r45 * r40;
    r97 = r87 * r24;
    r97 = r97 * r40;
    r47 = r47 * r24;
    r47 = r71 * r47;
    WriteSum4<float, float>((float *)inout_shared, r45, r97, r47, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           8 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r47 = r87 * r79;
    r97 = r65 * r87;
    r97 = r97 * r79;
    r97 = fmaf(r24, r97, r90 * r47);
    r47 = fmaf(r70, r48, r70 * r86);
    WriteSum4<float, float>((float *)inout_shared, r12, r97, r109, r47);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           12 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r104, r93, r47, r39);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           16 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r51 = fmaf(r48, r51, r51 * r86);
    WriteSum4<float, float>((float *)inout_shared, r49, r115, r51, r103);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           20 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r32, r75, r96, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           24 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = r9 * r77;
    r96 = r31 * r28;
    r75 = r31 * r53;
    r75 = fmaf(r8, r75, r7 * r96);
    r96 = r31 * r37;
    r75 = fmaf(r9, r96, r75);
    r13 = r13 * r75;
    r13 = fmaf(r37, r58, r52 * r13);
    r96 = r31 * r53;
    r96 = r96 * r8;
    r32 = r6 * r8;
    r32 = r32 * r8;
    r32 = r32 * r75;
    r32 = fmaf(r56, r32, r50 * r96);
    r96 = r31 * r28;
    r96 = r96 * r7;
    r32 = fmaf(r50, r96, r32);
    r103 = r6 * r7;
    r103 = r103 * r7;
    r103 = r103 * r75;
    r32 = fmaf(r56, r103, r32);
    r13 = fmaf(r32, r69, r13 * r60);
    r103 = r2 * r0;
    r103 = r103 * r13;
    r103 = fmaf(r108, r103, r13 * r1);
    r96 = r2 * r67;
    r96 = r96 * r13;
    r96 = fmaf(r108, r96, r103 * r70);
    r96 = fmaf(r13, r66, r96 * r70);
    r103 = r2 * r96;
    r103 = r103 * r73;
    r51 = r64 * r28;
    r51 = r51 * r2;
    r51 = fmaf(r74, r51, r68 * r103);
    r103 = r32 * r68;
    r51 = fmaf(r111, r103, r51);
    r115 = r75 * r68;
    r51 = fmaf(r106, r115, r51);
    r49 = r13 * r68;
    r49 = r49 * r63;
    r51 = fmaf(r74, r49, r51);
    r49 = r13 * r3;
    r49 = r49 * r63;
    r49 = fmaf(r53, r72, r74 * r49);
    r115 = r2 * r96;
    r115 = r115 * r73;
    r49 = fmaf(r3, r115, r49);
    r103 = r32 * r3;
    r49 = fmaf(r111, r103, r49);
    r49 = fmaf(r75, r92, r49);
    r103 = r31 * r26;
    r115 = r31 * r62;
    r115 = fmaf(r9, r115, r8 * r103);
    r103 = r31 * r36;
    r115 = fmaf(r7, r103, r115);
    r103 = r115 * r68;
    r48 = r64 * r36;
    r48 = r48 * r2;
    r48 = fmaf(r74, r48, r106 * r103);
    r103 = r31 * r26;
    r103 = r103 * r8;
    r86 = r6 * r8;
    r86 = r86 * r8;
    r86 = r86 * r115;
    r86 = fmaf(r56, r86, r50 * r103);
    r103 = r31 * r36;
    r103 = r103 * r7;
    r86 = fmaf(r50, r103, r86);
    r39 = r6 * r7;
    r39 = r39 * r7;
    r39 = r39 * r115;
    r86 = fmaf(r56, r39, r86);
    r39 = r86 * r68;
    r48 = fmaf(r111, r39, r48);
    r103 = r9 * r77;
    r103 = r103 * r115;
    r103 = fmaf(r52, r103, r62 * r58);
    r103 = fmaf(r86, r69, r103 * r60);
    r47 = r2 * r0;
    r47 = r47 * r103;
    r47 = fmaf(r103, r1, r108 * r47);
    r93 = r2 * r67;
    r93 = r93 * r103;
    r93 = fmaf(r108, r93, r47 * r70);
    r93 = fmaf(r93, r70, r103 * r66);
    r47 = r2 * r93;
    r47 = r47 * r73;
    r48 = fmaf(r68, r47, r48);
    r104 = r103 * r68;
    r104 = r104 * r63;
    r48 = fmaf(r74, r104, r48);
    r104 = r103 * r3;
    r104 = r104 * r63;
    r47 = r2 * r93;
    r47 = r47 * r73;
    r47 = fmaf(r3, r47, r74 * r104);
    r104 = r86 * r3;
    r47 = fmaf(r111, r104, r47);
    r47 = fmaf(r26, r72, r47);
    r47 = fmaf(r115, r92, r47);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r51, r49,
        r48, r47);
    r104 = r9 * r77;
    r39 = r31 * r38;
    r109 = r31 * r30;
    r109 = fmaf(r9, r109, r7 * r39);
    r39 = r31 * r59;
    r109 = fmaf(r8, r39, r109);
    r104 = r104 * r109;
    r58 = fmaf(r30, r58, r52 * r104);
    r104 = r6 * r8;
    r104 = r104 * r8;
    r104 = r104 * r109;
    r52 = r31 * r38;
    r52 = r52 * r7;
    r52 = fmaf(r50, r52, r56 * r104);
    r104 = r31 * r59;
    r104 = r104 * r8;
    r52 = fmaf(r50, r104, r52);
    r50 = r6 * r7;
    r50 = r50 * r7;
    r50 = r50 * r109;
    r52 = fmaf(r56, r50, r52);
    r69 = fmaf(r52, r69, r58 * r60);
    r60 = r2 * r0;
    r60 = r60 * r69;
    r60 = fmaf(r108, r60, r69 * r1);
    r1 = r2 * r67;
    r1 = r1 * r69;
    r1 = fmaf(r108, r1, r60 * r70);
    r66 = fmaf(r69, r66, r1 * r70);
    r70 = r2 * r66;
    r70 = r70 * r73;
    r1 = r109 * r68;
    r1 = fmaf(r106, r1, r68 * r70);
    r70 = r69 * r68;
    r70 = r70 * r63;
    r1 = fmaf(r74, r70, r1);
    r106 = r64 * r38;
    r106 = r106 * r2;
    r1 = fmaf(r74, r106, r1);
    r60 = r52 * r68;
    r1 = fmaf(r111, r60, r1);
    r60 = r69 * r3;
    r60 = r60 * r63;
    r63 = r52 * r3;
    r63 = fmaf(r111, r63, r74 * r60);
    r60 = r2 * r66;
    r60 = r60 * r73;
    r63 = fmaf(r3, r60, r63);
    r63 = fmaf(r109, r92, r63);
    r63 = fmaf(r59, r72, r63);
    WriteIdx2<1024, float, float, float2>(
        out_point_jac, 4 * out_point_jac_num_alloc, global_thread_idx, r1, r63);
    r72 = r6 * r5;
    r72 = fmaf(r51, r4, r49 * r72);
    r60 = r6 * r5;
    r60 = fmaf(r48, r4, r47 * r60);
    r92 = r6 * r5;
    r4 = fmaf(r1, r4, r63 * r92);
    WriteSum3<float, float>((float *)inout_shared, r72, r60, r4);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r4 = fmaf(r49, r49, r51 * r51);
    r60 = fmaf(r47, r47, r48 * r48);
    r72 = fmaf(r1, r1, r63 * r63);
    WriteSum3<float, float>((float *)inout_shared, r4, r60, r72);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r72 = fmaf(r51, r48, r49 * r47);
    r51 = fmaf(r51, r1, r49 * r63);
    r63 = fmaf(r47, r63, r48 * r1);
    WriteSum3<float, float>((float *)inout_shared, r72, r51, r63);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeRigFixedPoseResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *calib,
    unsigned int calib_num_alloc, SharedIndex *calib_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
    float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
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
  OpencvFisheyeRigFixedPoseResJacFirstKernel<<<n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, sensor_from_rig_indices,
      calib, calib_num_alloc, calib_indices, point, point_num_alloc,
      point_indices, pixel, pixel_num_alloc, pose, pose_num_alloc, out_res,
      out_res_num_alloc, out_rTr, out_sensor_from_rig_jac,
      out_sensor_from_rig_jac_num_alloc, out_sensor_from_rig_njtr,
      out_sensor_from_rig_njtr_num_alloc, out_sensor_from_rig_precond_diag,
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