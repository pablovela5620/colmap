#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_rig_fixed_pose_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeRigFixedPoseFixedPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *calib,
        unsigned int calib_num_alloc, SharedIndex *calib_indices, float *pixel,
        unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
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
        float *out_calib_jac, unsigned int out_calib_jac_num_alloc,
        float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
        float *const out_calib_precond_diag,
        unsigned int out_calib_precond_diag_num_alloc,
        float *const out_calib_precond_tril,
        unsigned int out_calib_precond_tril_num_alloc, size_t problem_size) {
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

  __shared__ float out_rTr_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75,
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90,
      r91, r92, r93, r94, r95, r96, r97, r98, r99, r100, r101, r102, r103, r104,
      r105, r106, r107;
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
  if (global_thread_idx < problem_size) {
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r10, r11, r12);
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
    r28 = fmaf(r10, r28, r7);
    r7 = 2.00000000000000000e+00;
    r31 = r7 * r29;
    r32 = fmaf(r15, r22, r18 * r19);
    r33 = r17 * r20;
    r32 = fmaf(r6, r33, r32);
    r32 = fmaf(r16, r21, r32);
    r31 = r31 * r32;
    r33 = fmaf(r16, r20, r15 * r19);
    r33 = fmaf(r17, r21, r33);
    r33 = fmaf(r6, r33, r18 * r22);
    r34 = r14 * r33;
    r35 = fmaf(r25, r34, r31);
    r36 = r25 * r7;
    r36 = r36 * r32;
    r37 = r7 * r29;
    r37 = fmaf(r33, r37, r36);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r38, r39, r40);
    r41 = r15 * r17;
    r41 = r41 * r7;
    r42 = r16 * r18;
    r42 = r42 * r7;
    r43 = r41 + r42;
    r44 = r17 * r18;
    r44 = r44 * r14;
    r45 = r15 * r16;
    r45 = r45 * r7;
    r46 = r44 + r45;
    r47 = r17 * r17;
    r47 = r47 * r14;
    r48 = r16 * r16;
    r49 = fmaf(r14, r48, r13);
    r50 = r47 + r49;
    r28 = fmaf(r11, r35, r28);
    r28 = fmaf(r12, r37, r28);
    r28 = fmaf(r40, r43, r28);
    r28 = fmaf(r39, r46, r28);
    r28 = fmaf(r38, r50, r28);
    r50 = r28 * r28;
    r37 = fmaf(r28, r28, r2);
    r35 = r25 * r7;
    r35 = fmaf(r33, r35, r31);
    r35 = fmaf(r10, r35, r8);
    r8 = r17 * r18;
    r8 = r8 * r7;
    r45 = r45 + r8;
    r47 = r13 + r47;
    r31 = r15 * r15;
    r31 = r31 * r14;
    r47 = r47 + r31;
    r51 = r16 * r17;
    r51 = r51 * r7;
    r52 = r15 * r18;
    r52 = r52 * r14;
    r53 = r51 + r52;
    r54 = r25 * r7;
    r54 = r54 * r29;
    r55 = fmaf(r32, r34, r54);
    r26 = r13 + r26;
    r56 = r32 * r32;
    r56 = r14 * r56;
    r26 = r26 + r56;
    r35 = fmaf(r38, r45, r35);
    r35 = fmaf(r39, r47, r35);
    r35 = fmaf(r40, r53, r35);
    r35 = fmaf(r12, r55, r35);
    r35 = fmaf(r11, r26, r35);
    r36 = fmaf(r29, r34, r36);
    r36 = fmaf(r10, r36, r9);
    r9 = r16 * r18;
    r9 = r9 * r14;
    r41 = r41 + r9;
    r49 = r31 + r49;
    r31 = r15 * r18;
    r31 = r31 * r7;
    r51 = r51 + r31;
    r26 = r7 * r32;
    r26 = fmaf(r33, r26, r54);
    r30 = r13 + r30;
    r30 = r30 + r56;
    r36 = fmaf(r38, r41, r36);
    r36 = fmaf(r40, r49, r36);
    r36 = fmaf(r39, r51, r36);
    r36 = fmaf(r11, r26, r36);
    r36 = fmaf(r12, r30, r36);
    r37 = fmaf(r35, r35, r37);
    r37 = fmaf(r36, r36, r37);
    r30 = 1.0 / r37;
    r50 = fmaf(r30, r50, r2);
    r26 = r35 * r35;
    r50 = fmaf(r30, r26, r50);
    r26 = sqrtf(r50);
    r49 = rsqrtf(r37);
    r56 = r36 * r49;
    r2 = copysignf(r2, r56);
    r56 = r2 + r56;
    r2 = atan2f(r26, r56);
  };
  LoadShared<4, float, float>(calib, 0 * calib_num_alloc, calib_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       calib_indices_loc[threadIdx.x].target, r54, r55, r47,
                       r57);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r58 = r54 * r28;
    r59 = r2 * r58;
    r60 = r2 * r2;
    r0 = fmaf(r1, r60, r0);
    r57 = fmaf(r0, r60, r57);
    r47 = fmaf(r57, r60, r47);
    r61 = fmaf(r47, r60, r13);
    r62 = rsqrtf(r50);
    r63 = r62 * r49;
    r64 = r61 * r63;
    r4 = fmaf(r64, r59, r4);
    r5 = fmaf(r5, r6, r3);
    r3 = r55 * r35;
    r59 = r2 * r3;
    r5 = fmaf(r64, r59, r5);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r4, r5);
    r59 = fmaf(r5, r5, r4 * r4);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r59 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r59 = r7 * r28;
    r65 = r7 * r29;
    r66 = r15 * r22;
    r67 = -5.00000000000000000e-01;
    r66 = r66 * r67;
    r68 = r16 * r21;
    r69 = 5.00000000000000000e-01;
    r68 = fmaf(r69, r68, r66);
    r70 = r18 * r19;
    r71 = r17 * r20;
    r71 = r71 * r67;
    r70 = fmaf(r67, r70, r71);
    r68 = r68 + r70;
    r72 = r7 * r33;
    r73 = r67 * r24;
    r74 = fmaf(r69, r27, r73);
    r75 = r16 * r19;
    r75 = r75 * r67;
    r76 = fmaf(r67, r23, r75);
    r74 = r74 + r76;
    r72 = fmaf(r74, r72, r68 * r65);
    r65 = r25 * r7;
    r77 = r15 * r19;
    r78 = r17 * r21;
    r78 = r78 * r69;
    r77 = fmaf(r67, r77, r78);
    r79 = r18 * r22;
    r79 = r79 * r69;
    r80 = r16 * r20;
    r80 = fmaf(r69, r80, r79);
    r77 = r77 + r80;
    r81 = r7 * r32;
    r82 = r18 * r20;
    r83 = r17 * r19;
    r83 = r83 * r67;
    r82 = fmaf(r69, r82, r83);
    r84 = r15 * r21;
    r84 = r84 * r67;
    r85 = r16 * r22;
    r85 = fmaf(r67, r85, r84);
    r82 = r82 + r85;
    r81 = fmaf(r82, r81, r77 * r65);
    r72 = r72 + r81;
    r43 = fmaf(r39, r43, r12 * r72);
    r72 = r15 * r16;
    r72 = r72 * r14;
    r8 = r8 + r72;
    r65 = r29 * r74;
    r86 = -4.00000000000000000e+00;
    r65 = r65 * r86;
    r87 = r25 * r86;
    r88 = r82 * r87;
    r89 = r65 + r88;
    r90 = r14 * r25;
    r90 = fmaf(r82, r34, r68 * r90);
    r91 = r7 * r29;
    r92 = r7 * r32;
    r92 = fmaf(r74, r92, r77 * r91);
    r90 = r90 + r92;
    r43 = fmaf(r40, r8, r43);
    r43 = fmaf(r10, r89, r43);
    r43 = fmaf(r11, r90, r43);
    r90 = r7 * r35;
    r89 = r32 * r77;
    r89 = r89 * r86;
    r88 = r89 + r88;
    r8 = r14 * r32;
    r8 = fmaf(r77, r34, r68 * r8);
    r91 = r7 * r29;
    r93 = r25 * r7;
    r93 = fmaf(r74, r93, r82 * r91);
    r8 = r8 + r93;
    r8 = fmaf(r12, r8, r11 * r88);
    r88 = r17 * r17;
    r91 = r18 * r18;
    r91 = r91 * r6;
    r94 = r88 + r91;
    r95 = r15 * r15;
    r96 = r6 * r48;
    r97 = r95 + r96;
    r98 = r94 + r97;
    r99 = r25 * r7;
    r100 = r7 * r33;
    r100 = fmaf(r82, r100, r68 * r99);
    r100 = r100 + r92;
    r8 = fmaf(r40, r98, r8);
    r8 = fmaf(r39, r53, r8);
    r8 = fmaf(r10, r100, r8);
    r90 = fmaf(r8, r90, r43 * r59);
    r59 = r7 * r36;
    r100 = r7 * r32;
    r53 = r7 * r33;
    r53 = fmaf(r77, r53, r68 * r100);
    r53 = r53 + r93;
    r93 = r14 * r29;
    r74 = fmaf(r74, r34, r68 * r93);
    r74 = r74 + r81;
    r74 = fmaf(r10, r74, r11 * r53);
    r96 = r88 + r96;
    r88 = r18 * r18;
    r53 = r15 * r15;
    r53 = r53 * r6;
    r81 = r88 + r53;
    r96 = r96 + r81;
    r93 = r16 * r17;
    r93 = r93 * r14;
    r52 = r52 + r93;
    r89 = r65 + r89;
    r74 = fmaf(r39, r96, r74);
    r74 = fmaf(r40, r52, r74);
    r74 = fmaf(r12, r89, r74);
    r90 = fmaf(r74, r59, r90);
    r59 = r90 * r58;
    r89 = r2 * r61;
    r52 = r37 * r37;
    r37 = r37 * r52;
    r37 = rsqrtf(r37);
    r89 = r89 * r62;
    r89 = r89 * r37;
    r96 = r67 * r89;
    r65 = r54 * r2;
    r65 = r65 * r43;
    r65 = fmaf(r64, r65, r96 * r59);
    r62 = r69 * r62;
    r59 = 1.0 / r56;
    r62 = r62 * r59;
    r59 = r7 * r28;
    r59 = r59 * r43;
    r43 = r28 * r28;
    r68 = r6 * r90;
    r52 = 1.0 / r52;
    r68 = r68 * r52;
    r43 = fmaf(r68, r43, r30 * r59);
    r59 = r35 * r35;
    r43 = fmaf(r68, r59, r43);
    r68 = r7 * r35;
    r68 = r68 * r8;
    r43 = fmaf(r30, r68, r43);
    r56 = r56 * r56;
    r68 = 1.0 / r56;
    r68 = r26 * r68;
    r26 = r6 * r68;
    r59 = r36 * r67;
    r59 = r59 * r90;
    r74 = fmaf(r74, r49, r37 * r59);
    r74 = fmaf(r74, r26, r43 * r62);
    r59 = r56 + r50;
    r59 = 1.0 / r59;
    r56 = r59 * r56;
    r59 = r74 * r56;
    r59 = r59 * r64;
    r100 = r2 * r57;
    r77 = r7 * r56;
    r100 = r100 * r74;
    r98 = r2 * r0;
    r98 = r98 * r74;
    r92 = r2 * r60;
    r1 = r1 * r92;
    r1 = r1 * r77;
    r98 = fmaf(r74, r1, r77 * r98);
    r98 = fmaf(r98, r60, r77 * r100);
    r100 = r2 * r47;
    r100 = r100 * r74;
    r100 = fmaf(r77, r100, r98 * r60);
    r98 = r2 * r100;
    r98 = r98 * r63;
    r65 = fmaf(r58, r98, r65);
    r74 = r43 * r58;
    r99 = r67 * r2;
    r82 = r50 * r50;
    r82 = r50 * r82;
    r82 = rsqrtf(r82);
    r99 = r99 * r61;
    r99 = r99 * r49;
    r99 = r99 * r82;
    r65 = fmaf(r99, r74, r65);
    r65 = fmaf(r58, r59, r65);
    r74 = r2 * r100;
    r74 = r74 * r63;
    r59 = fmaf(r3, r59, r3 * r74);
    r74 = r3 * r96;
    r98 = r55 * r2;
    r98 = r98 * r8;
    r59 = fmaf(r64, r98, r59);
    r8 = r43 * r3;
    r59 = fmaf(r99, r8, r59);
    r59 = fmaf(r90, r74, r59);
    r8 = r7 * r28;
    r98 = r7 * r29;
    r82 = r18 * r20;
    r82 = r82 * r67;
    r101 = r17 * r19;
    r101 = fmaf(r69, r101, r82);
    r101 = r101 + r85;
    r85 = r7 * r33;
    r78 = r79 + r78;
    r79 = r15 * r19;
    r79 = r79 * r69;
    r102 = r16 * r20;
    r78 = fmaf(r67, r102, r78);
    r78 = r78 + r79;
    r85 = fmaf(r78, r85, r101 * r98);
    r98 = r25 * r7;
    r73 = r75 + r73;
    r27 = r67 * r27;
    r73 = fmaf(r69, r23, r73);
    r73 = r73 + r27;
    r23 = r7 * r32;
    r75 = r15 * r22;
    r102 = r16 * r21;
    r102 = r102 * r67;
    r75 = fmaf(r69, r75, r102);
    r75 = r75 + r70;
    r23 = fmaf(r75, r23, r73 * r98);
    r85 = r85 + r23;
    r98 = r15 * r17;
    r98 = r98 * r14;
    r9 = r9 + r98;
    r9 = fmaf(r38, r9, r12 * r85);
    r85 = r17 * r17;
    r85 = r85 * r6;
    r88 = r88 + r85;
    r88 = r88 + r97;
    r97 = r29 * r86;
    r97 = r97 * r78;
    r70 = r75 * r87;
    r103 = r97 + r70;
    r104 = r14 * r25;
    r104 = fmaf(r75, r34, r101 * r104);
    r105 = r7 * r32;
    r106 = r7 * r29;
    r106 = fmaf(r73, r106, r78 * r105);
    r104 = r104 + r106;
    r9 = fmaf(r40, r88, r9);
    r9 = fmaf(r10, r103, r9);
    r9 = fmaf(r11, r104, r9);
    r8 = r8 * r9;
    r104 = r6 * r35;
    r103 = r7 * r36;
    r88 = r7 * r32;
    r105 = r7 * r33;
    r105 = fmaf(r73, r105, r101 * r88);
    r88 = r25 * r7;
    r107 = r7 * r29;
    r107 = fmaf(r75, r107, r78 * r88);
    r105 = r105 + r107;
    r88 = r14 * r29;
    r78 = fmaf(r78, r34, r101 * r88);
    r78 = r78 + r23;
    r78 = fmaf(r10, r78, r11 * r105);
    r91 = r95 + r91;
    r85 = r48 + r85;
    r91 = r91 + r85;
    r95 = r32 * r86;
    r95 = r95 * r73;
    r97 = r97 + r95;
    r78 = fmaf(r40, r41, r78);
    r78 = fmaf(r38, r91, r78);
    r78 = fmaf(r12, r97, r78);
    r97 = r7 * r28;
    r97 = fmaf(r9, r97, r78 * r103);
    r103 = r7 * r35;
    r91 = r14 * r32;
    r73 = fmaf(r73, r34, r101 * r91);
    r73 = r73 + r107;
    r45 = fmaf(r40, r45, r12 * r73);
    r93 = r31 + r93;
    r31 = r25 * r7;
    r40 = r7 * r33;
    r40 = fmaf(r75, r40, r101 * r31);
    r40 = r40 + r106;
    r70 = r95 + r70;
    r45 = fmaf(r38, r93, r45);
    r45 = fmaf(r10, r40, r45);
    r45 = fmaf(r11, r70, r45);
    r97 = fmaf(r45, r103, r97);
    r104 = r104 * r35;
    r104 = r104 * r97;
    r104 = fmaf(r52, r104, r30 * r8);
    r8 = r7 * r35;
    r8 = r8 * r45;
    r104 = fmaf(r30, r8, r104);
    r103 = r6 * r28;
    r103 = r103 * r28;
    r103 = r103 * r97;
    r104 = fmaf(r52, r103, r104);
    r103 = r104 * r99;
    r8 = r36 * r67;
    r8 = r8 * r97;
    r8 = fmaf(r37, r8, r78 * r49);
    r104 = fmaf(r104, r62, r8 * r26);
    r8 = r104 * r58;
    r8 = r8 * r56;
    r8 = fmaf(r64, r8, r58 * r103);
    r78 = r97 * r58;
    r8 = fmaf(r96, r78, r8);
    r70 = r2 * r47;
    r70 = r70 * r104;
    r40 = r2 * r57;
    r40 = r40 * r104;
    r93 = r2 * r0;
    r93 = r93 * r104;
    r93 = fmaf(r77, r93, r104 * r1);
    r93 = fmaf(r93, r60, r77 * r40);
    r93 = fmaf(r93, r60, r77 * r70);
    r70 = r2 * r93;
    r70 = r70 * r63;
    r8 = fmaf(r58, r70, r8);
    r40 = r54 * r2;
    r40 = r40 * r9;
    r8 = fmaf(r64, r40, r8);
    r40 = r55 * r2;
    r40 = r40 * r45;
    r45 = r2 * r93;
    r45 = r45 * r63;
    r45 = fmaf(r3, r45, r64 * r40);
    r40 = r104 * r3;
    r40 = r40 * r56;
    r45 = fmaf(r64, r40, r45);
    r45 = fmaf(r3, r103, r45);
    r45 = fmaf(r97, r74, r45);
    WriteIdx4<1024, float, float, float4>(out_sensor_from_rig_jac,
                                          0 * out_sensor_from_rig_jac_num_alloc,
                                          global_thread_idx, r65, r59, r8, r45);
    r40 = r54 * r2;
    r103 = r14 * r25;
    r24 = fmaf(r69, r24, r27);
    r24 = r24 + r76;
    r76 = r17 * r21;
    r76 = fmaf(r67, r76, r79);
    r76 = r76 + r80;
    r103 = fmaf(r76, r34, r24 * r103);
    r80 = r7 * r29;
    r83 = r84 + r83;
    r84 = r16 * r22;
    r83 = fmaf(r69, r84, r83);
    r83 = r83 + r82;
    r84 = r7 * r32;
    r71 = r66 + r71;
    r66 = r18 * r19;
    r71 = fmaf(r69, r66, r71);
    r71 = r71 + r102;
    r84 = fmaf(r71, r84, r83 * r80);
    r103 = r103 + r84;
    r80 = r29 * r86;
    r80 = r80 * r71;
    r87 = r76 * r87;
    r66 = r80 + r87;
    r66 = fmaf(r10, r66, r11 * r103);
    r53 = r48 + r53;
    r53 = r53 + r94;
    r94 = r7 * r29;
    r48 = r7 * r33;
    r48 = fmaf(r71, r48, r24 * r94);
    r94 = r7 * r32;
    r103 = r25 * r7;
    r103 = fmaf(r83, r103, r76 * r94);
    r48 = r48 + r103;
    r66 = fmaf(r38, r46, r66);
    r66 = fmaf(r39, r53, r66);
    r66 = fmaf(r12, r48, r66);
    r40 = r40 * r66;
    r48 = r6 * r28;
    r53 = r7 * r36;
    r86 = r32 * r86;
    r86 = r86 * r83;
    r80 = r80 + r86;
    r46 = r7 * r32;
    r94 = r7 * r33;
    r94 = fmaf(r83, r94, r24 * r46);
    r46 = r7 * r29;
    r102 = r25 * r7;
    r102 = fmaf(r71, r102, r76 * r46);
    r94 = r94 + r102;
    r94 = fmaf(r11, r94, r12 * r80);
    r98 = r42 + r98;
    r42 = r14 * r29;
    r71 = fmaf(r71, r34, r24 * r42);
    r71 = r71 + r103;
    r94 = fmaf(r39, r98, r94);
    r94 = fmaf(r38, r51, r94);
    r94 = fmaf(r10, r71, r94);
    r71 = r7 * r28;
    r71 = fmaf(r66, r71, r94 * r53);
    r53 = r7 * r35;
    r87 = r86 + r87;
    r86 = r25 * r7;
    r51 = r7 * r33;
    r51 = fmaf(r76, r51, r24 * r86);
    r51 = r51 + r84;
    r51 = fmaf(r10, r51, r11 * r87);
    r10 = r14 * r32;
    r34 = fmaf(r83, r34, r24 * r10);
    r34 = r34 + r102;
    r72 = r44 + r72;
    r85 = r81 + r85;
    r51 = fmaf(r12, r34, r51);
    r51 = fmaf(r39, r72, r51);
    r51 = fmaf(r38, r85, r51);
    r71 = fmaf(r51, r53, r71);
    r48 = r48 * r28;
    r48 = r48 * r71;
    r53 = r7 * r28;
    r53 = r53 * r66;
    r53 = fmaf(r30, r53, r52 * r48);
    r48 = r6 * r35;
    r48 = r48 * r35;
    r48 = r48 * r71;
    r53 = fmaf(r52, r48, r53);
    r66 = r7 * r35;
    r66 = r66 * r51;
    r53 = fmaf(r30, r66, r53);
    r66 = r36 * r67;
    r66 = r66 * r71;
    r66 = fmaf(r37, r66, r94 * r49);
    r66 = fmaf(r66, r26, r53 * r62);
    r94 = r66 * r58;
    r94 = r94 * r56;
    r94 = fmaf(r64, r94, r64 * r40);
    r40 = r53 * r58;
    r94 = fmaf(r99, r40, r94);
    r48 = r2 * r47;
    r48 = r48 * r66;
    r85 = r2 * r57;
    r85 = r85 * r66;
    r38 = r2 * r0;
    r38 = r38 * r66;
    r38 = fmaf(r66, r1, r77 * r38);
    r38 = fmaf(r38, r60, r77 * r85);
    r38 = fmaf(r38, r60, r77 * r48);
    r48 = r2 * r38;
    r48 = r48 * r63;
    r94 = fmaf(r58, r48, r94);
    r85 = r71 * r58;
    r94 = fmaf(r96, r85, r94);
    r85 = r55 * r2;
    r85 = r85 * r51;
    r51 = r2 * r38;
    r51 = r51 * r63;
    r51 = fmaf(r3, r51, r64 * r85);
    r85 = r66 * r3;
    r85 = r85 * r56;
    r51 = fmaf(r64, r85, r51);
    r48 = r53 * r3;
    r51 = fmaf(r99, r48, r51);
    r51 = fmaf(r71, r74, r51);
    r48 = r6 * r89;
    r85 = r28 * r58;
    r74 = r2 * r47;
    r40 = r36 * r37;
    r40 = r40 * r68;
    r68 = r14 * r28;
    r68 = r68 * r35;
    r68 = r68 * r35;
    r96 = r7 * r28;
    r96 = fmaf(r30, r96, r52 * r68);
    r68 = r14 * r28;
    r68 = r68 * r28;
    r68 = r68 * r28;
    r96 = fmaf(r52, r68, r96);
    r68 = fmaf(r96, r62, r28 * r40);
    r74 = r74 * r68;
    r72 = r2 * r0;
    r72 = r72 * r68;
    r72 = fmaf(r68, r1, r77 * r72);
    r39 = r2 * r57;
    r39 = r39 * r68;
    r39 = fmaf(r77, r39, r72 * r60);
    r39 = fmaf(r39, r60, r77 * r74);
    r74 = r2 * r39;
    r74 = r74 * r63;
    r74 = fmaf(r58, r74, r85 * r48);
    r48 = r54 * r2;
    r74 = fmaf(r64, r48, r74);
    r72 = r68 * r58;
    r72 = r72 * r56;
    r74 = fmaf(r64, r72, r74);
    r34 = r96 * r58;
    r74 = fmaf(r99, r34, r74);
    r34 = r68 * r3;
    r34 = r34 * r56;
    r72 = r6 * r28;
    r72 = r72 * r3;
    r72 = fmaf(r89, r72, r64 * r34);
    r34 = r96 * r3;
    r72 = fmaf(r99, r34, r72);
    r48 = r2 * r39;
    r48 = r48 * r63;
    r72 = fmaf(r3, r48, r72);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r94, r51, r74, r72);
    r48 = r14 * r28;
    r48 = r48 * r28;
    r48 = r48 * r35;
    r34 = r14 * r35;
    r34 = r34 * r35;
    r34 = r34 * r35;
    r34 = fmaf(r52, r34, r52 * r48);
    r48 = r7 * r35;
    r34 = fmaf(r30, r48, r34);
    r40 = fmaf(r34, r62, r35 * r40);
    r48 = r40 * r58;
    r48 = r48 * r56;
    r12 = r6 * r35;
    r12 = r12 * r58;
    r12 = fmaf(r89, r12, r64 * r48);
    r48 = r2 * r47;
    r48 = r48 * r40;
    r81 = r2 * r0;
    r81 = r81 * r40;
    r81 = fmaf(r40, r1, r77 * r81);
    r44 = r2 * r57;
    r44 = r44 * r40;
    r44 = fmaf(r77, r44, r81 * r60);
    r44 = fmaf(r44, r60, r77 * r48);
    r48 = r2 * r44;
    r48 = r48 * r63;
    r12 = fmaf(r58, r48, r12);
    r81 = r34 * r58;
    r12 = fmaf(r99, r81, r12);
    r81 = r34 * r3;
    r48 = r2 * r44;
    r48 = r48 * r63;
    r48 = fmaf(r3, r48, r99 * r81);
    r81 = r55 * r2;
    r48 = fmaf(r64, r81, r48);
    r102 = r6 * r89;
    r83 = r35 * r3;
    r48 = fmaf(r83, r102, r48);
    r10 = r40 * r3;
    r10 = r10 * r56;
    r48 = fmaf(r64, r10, r48);
    r10 = r14 * r35;
    r10 = r10 * r35;
    r10 = r10 * r36;
    r102 = r14 * r28;
    r102 = r102 * r28;
    r102 = r102 * r36;
    r102 = fmaf(r52, r102, r52 * r10);
    r10 = r102 * r58;
    r52 = r6 * r36;
    r52 = r52 * r58;
    r52 = fmaf(r89, r52, r99 * r10);
    r10 = r2 * r57;
    r81 = r6 * r36;
    r81 = r81 * r36;
    r81 = fmaf(r37, r81, r49);
    r26 = fmaf(r81, r26, r102 * r62);
    r10 = r10 * r26;
    r81 = r2 * r0;
    r81 = r81 * r26;
    r81 = fmaf(r77, r81, r26 * r1);
    r81 = fmaf(r81, r60, r77 * r10);
    r10 = r2 * r47;
    r10 = r10 * r26;
    r10 = fmaf(r77, r10, r81 * r60);
    r81 = r2 * r10;
    r81 = r81 * r63;
    r52 = fmaf(r58, r81, r52);
    r77 = r26 * r58;
    r77 = r77 * r56;
    r52 = fmaf(r64, r77, r52);
    r77 = r102 * r3;
    r81 = r26 * r3;
    r81 = r81 * r56;
    r81 = fmaf(r64, r81, r99 * r77);
    r77 = r2 * r10;
    r77 = r77 * r63;
    r81 = fmaf(r3, r77, r81);
    r99 = r6 * r36;
    r99 = r99 * r3;
    r81 = fmaf(r89, r99, r81);
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r12, r48, r52, r81);
    r99 = r6 * r5;
    r4 = r6 * r4;
    r99 = fmaf(r65, r4, r59 * r99);
    r77 = r6 * r5;
    r77 = fmaf(r8, r4, r45 * r77);
    r56 = r6 * r5;
    r56 = fmaf(r94, r4, r51 * r56);
    r1 = r6 * r5;
    r1 = fmaf(r74, r4, r72 * r1);
    WriteSum4<float, float>((float *)inout_shared, r99, r77, r56, r1);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r1 = r6 * r5;
    r1 = fmaf(r12, r4, r48 * r1);
    r56 = r6 * r5;
    r56 = fmaf(r52, r4, r81 * r56);
    WriteSum2<float, float>((float *)inout_shared, r1, r56);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r56 = fmaf(r65, r65, r59 * r59);
    r1 = fmaf(r8, r8, r45 * r45);
    r77 = fmaf(r51, r51, r94 * r94);
    r99 = fmaf(r74, r74, r72 * r72);
    WriteSum4<float, float>((float *)inout_shared, r56, r1, r77, r99);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r99 = fmaf(r12, r12, r48 * r48);
    r77 = fmaf(r52, r52, r81 * r81);
    WriteSum2<float, float>((float *)inout_shared, r99, r77);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r77 = fmaf(r59, r45, r65 * r8);
    r99 = fmaf(r65, r94, r59 * r51);
    r1 = fmaf(r65, r74, r59 * r72);
    r56 = fmaf(r59, r48, r65 * r12);
    WriteSum4<float, float>((float *)inout_shared, r77, r99, r1, r56);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r59 = fmaf(r59, r81, r65 * r52);
    r65 = fmaf(r45, r51, r8 * r94);
    r56 = fmaf(r8, r74, r45 * r72);
    r1 = fmaf(r45, r48, r8 * r12);
    WriteSum4<float, float>((float *)inout_shared, r59, r65, r56, r1);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r8 = fmaf(r8, r52, r45 * r81);
    r45 = fmaf(r94, r74, r51 * r72);
    r1 = fmaf(r51, r48, r94 * r12);
    r94 = fmaf(r94, r52, r51 * r81);
    WriteSum4<float, float>((float *)inout_shared, r8, r45, r1, r94);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r94 = fmaf(r72, r48, r74 * r12);
    r72 = fmaf(r72, r81, r74 * r52);
    r81 = fmaf(r48, r81, r12 * r52);
    WriteSum3<float, float>((float *)inout_shared, r94, r72, r81);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r81 = r28 * r2;
    r81 = r81 * r64;
    r72 = r35 * r2;
    r72 = r72 * r64;
    r94 = r92 * r63;
    r94 = r94 * r58;
    r48 = r92 * r63;
    r48 = r48 * r3;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 0 * out_calib_jac_num_alloc, global_thread_idx, r81, r72,
        r94, r48);
    r52 = r60 * r60;
    r12 = r2 * r52;
    r74 = r63 * r12;
    r74 = r74 * r58;
    r1 = r63 * r12;
    r1 = r1 * r3;
    r45 = r63 * r58;
    r8 = r92 * r92;
    r51 = r2 * r8;
    r45 = r45 * r51;
    r56 = r63 * r3;
    r56 = r56 * r51;
    WriteIdx4<1024, float, float, float4>(out_calib_jac,
                                          4 * out_calib_jac_num_alloc,
                                          global_thread_idx, r74, r1, r45, r56);
    r65 = r63 * r58;
    r59 = r52 * r52;
    r99 = r2 * r59;
    r65 = r65 * r99;
    r77 = r63 * r3;
    r77 = r77 * r99;
    WriteIdx2<1024, float, float, float2>(out_calib_jac,
                                          8 * out_calib_jac_num_alloc,
                                          global_thread_idx, r65, r77);
    r62 = r28 * r2;
    r62 = r62 * r64;
    r62 = r62 * r4;
    r49 = r6 * r35;
    r49 = r49 * r2;
    r49 = r49 * r5;
    r49 = r49 * r64;
    r64 = r6 * r5;
    r64 = r64 * r92;
    r64 = r64 * r63;
    r37 = r63 * r58;
    r37 = r37 * r4;
    r92 = fmaf(r92, r37, r3 * r64);
    r64 = r6 * r5;
    r64 = r64 * r63;
    r64 = r64 * r12;
    r64 = fmaf(r12, r37, r3 * r64);
    WriteSum4<float, float>((float *)inout_shared, r62, r49, r92, r64);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r64 = r6 * r5;
    r92 = r6 * r5;
    r92 = r92 * r63;
    r92 = r92 * r3;
    r51 = fmaf(r51, r37, r51 * r92);
    r92 = r6 * r5;
    r92 = r92 * r63;
    r92 = r92 * r3;
    r37 = fmaf(r99, r37, r99 * r92);
    WriteSum4<float, float>((float *)inout_shared, r51, r37, r4, r64);
  };
  FlushSumShared<4, float>(out_calib_njtr, 4 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r64 = r28 * r28;
    r50 = 1.0 / r50;
    r50 = r30 * r50;
    r64 = r64 * r61;
    r64 = r64 * r61;
    r64 = r64 * r60;
    r64 = r64 * r50;
    r30 = r35 * r35;
    r30 = r30 * r61;
    r30 = r30 * r61;
    r30 = r30 * r60;
    r30 = r30 * r50;
    r60 = r8 * r50;
    r4 = r54 * r85;
    r37 = r8 * r50;
    r51 = r55 * r83;
    r37 = fmaf(r51, r37, r4 * r60);
    r12 = r12 * r12;
    r12 = r50 * r12;
    r60 = fmaf(r12, r51, r12 * r4);
    WriteSum4<float, float>((float *)inout_shared, r64, r30, r37, r60);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r37 = r2 * r2;
    r30 = r2 * r2;
    r30 = r30 * r12;
    r37 = r37 * r30;
    r64 = fmaf(r51, r37, r4 * r37);
    r99 = r2 * r2;
    r92 = r2 * r2;
    r92 = r92 * r37;
    r99 = r99 * r92;
    r99 = fmaf(r51, r99, r4 * r99);
    WriteSum4<float, float>((float *)inout_shared, r64, r99, r13, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           4 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = 0.00000000000000000e+00;
    r52 = r61 * r52;
    r52 = r52 * r50;
    r99 = r85 * r52;
    r37 = r61 * r8;
    r37 = r37 * r50;
    r37 = r37 * r85;
    r63 = r61 * r59;
    r63 = r63 * r50;
    r63 = r63 * r85;
    WriteSum4<float, float>((float *)inout_shared, r13, r99, r37, r63);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r85 = r61 * r85;
    r85 = r85 * r12;
    r52 = r83 * r52;
    WriteSum4<float, float>((float *)inout_shared, r85, r81, r13, r52);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r52 = r61 * r8;
    r52 = r52 * r50;
    r52 = r52 * r83;
    r81 = r61 * r59;
    r81 = r81 * r50;
    r81 = r81 * r83;
    r83 = r61 * r83;
    r83 = r83 * r12;
    WriteSum4<float, float>((float *)inout_shared, r52, r81, r83, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           8 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r83 = r59 * r50;
    r81 = r59 * r50;
    r81 = fmaf(r51, r81, r4 * r83);
    r30 = fmaf(r30, r51, r30 * r4);
    WriteSum4<float, float>((float *)inout_shared, r72, r81, r60, r30);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           12 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r94, r48, r30, r64);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           16 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r92 = fmaf(r51, r92, r4 * r92);
    WriteSum4<float, float>((float *)inout_shared, r74, r1, r92, r45);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           20 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r56, r65, r77, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           24 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeRigFixedPoseFixedPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *calib,
    unsigned int calib_num_alloc, SharedIndex *calib_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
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
    float *out_calib_jac, unsigned int out_calib_jac_num_alloc,
    float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
    float *const out_calib_precond_diag,
    unsigned int out_calib_precond_diag_num_alloc,
    float *const out_calib_precond_tril,
    unsigned int out_calib_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeRigFixedPoseFixedPointResJacFirstKernel<<<n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, sensor_from_rig_indices,
      calib, calib_num_alloc, calib_indices, pixel, pixel_num_alloc, pose,
      pose_num_alloc, point, point_num_alloc, out_res, out_res_num_alloc,
      out_rTr, out_sensor_from_rig_jac, out_sensor_from_rig_jac_num_alloc,
      out_sensor_from_rig_njtr, out_sensor_from_rig_njtr_num_alloc,
      out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, out_calib_jac,
      out_calib_jac_num_alloc, out_calib_njtr, out_calib_njtr_num_alloc,
      out_calib_precond_diag, out_calib_precond_diag_num_alloc,
      out_calib_precond_tril, out_calib_precond_tril_num_alloc, problem_size);
}

} // namespace caspar