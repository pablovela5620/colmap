#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void
__launch_bounds__(1024, 1) OpencvFisheyeFixedPointResJacFirstKernel(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *calib, unsigned int calib_num_alloc, SharedIndex *calib_indices,
    float *pixel, unsigned int pixel_num_alloc, float *point,
    unsigned int point_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr, float *out_pose_jac,
    unsigned int out_pose_jac_num_alloc, float *const out_pose_njtr,
    unsigned int out_pose_njtr_num_alloc, float *const out_pose_precond_diag,
    unsigned int out_pose_precond_diag_num_alloc,
    float *const out_pose_precond_tril,
    unsigned int out_pose_precond_tril_num_alloc, float *out_calib_jac,
    unsigned int out_calib_jac_num_alloc, float *const out_calib_njtr,
    unsigned int out_calib_njtr_num_alloc, float *const out_calib_precond_diag,
    unsigned int out_calib_precond_diag_num_alloc,
    float *const out_calib_precond_tril,
    unsigned int out_calib_precond_tril_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

  __shared__ SharedIndex pose_indices_loc[1024];
  pose_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? pose_indices[global_thread_idx]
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
      r91, r92;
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
    ReadIdx3<1024, float, float, float4>(sensor_from_rig,
                                         4 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r7, r8, r9);
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r10, r11, r12);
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
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig,
                                         0 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r19, r20, r21, r22);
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
    r29 = fmaf(r10, r29, r7);
    r7 = 2.00000000000000000e+00;
    r32 = r7 * r30;
    r33 = fmaf(r18, r19, r15 * r22);
    r34 = r16 * r21;
    r33 = fmaf(r6, r34, r33);
    r33 = fmaf(r17, r20, r33);
    r32 = r32 * r33;
    r34 = fmaf(r16, r20, r15 * r19);
    r34 = fmaf(r17, r21, r34);
    r34 = fmaf(r6, r34, r18 * r22);
    r35 = r14 * r34;
    r36 = fmaf(r25, r35, r32);
    r37 = r25 * r7;
    r37 = r37 * r33;
    r38 = r7 * r30;
    r38 = fmaf(r34, r38, r37);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r39, r40, r41);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r42 = r19 * r21;
    r42 = r42 * r7;
    r43 = r20 * r22;
    r43 = fmaf(r7, r43, r42);
    r44 = r21 * r22;
    r45 = r19 * r20;
    r45 = r45 * r7;
    r44 = fmaf(r14, r44, r45);
    r46 = r21 * r21;
    r46 = r46 * r14;
    r47 = r20 * r20;
    r47 = fmaf(r14, r47, r13);
    r48 = r46 + r47;
    r29 = fmaf(r11, r36, r29);
    r29 = fmaf(r12, r38, r29);
    r29 = fmaf(r41, r43, r29);
    r29 = fmaf(r40, r44, r29);
    r29 = fmaf(r39, r48, r29);
    r38 = r29 * r29;
    r36 = fmaf(r29, r29, r2);
    r49 = r25 * r7;
    r49 = fmaf(r34, r49, r32);
    r49 = fmaf(r10, r49, r8);
    r8 = r21 * r22;
    r8 = fmaf(r7, r8, r45);
    r46 = r13 + r46;
    r45 = r19 * r19;
    r45 = r45 * r14;
    r46 = r46 + r45;
    r32 = r20 * r21;
    r32 = r32 * r7;
    r50 = r19 * r22;
    r50 = fmaf(r14, r50, r32);
    r51 = r25 * r7;
    r51 = r51 * r30;
    r52 = fmaf(r33, r35, r51);
    r28 = r13 + r28;
    r53 = r14 * r33;
    r53 = r53 * r33;
    r28 = r28 + r53;
    r49 = fmaf(r39, r8, r49);
    r49 = fmaf(r40, r46, r49);
    r49 = fmaf(r41, r50, r49);
    r49 = fmaf(r12, r52, r49);
    r49 = fmaf(r11, r28, r49);
    r37 = fmaf(r30, r35, r37);
    r37 = fmaf(r10, r37, r9);
    r9 = r20 * r22;
    r9 = fmaf(r14, r9, r42);
    r47 = r45 + r47;
    r45 = r19 * r22;
    r45 = fmaf(r7, r45, r32);
    r32 = r7 * r33;
    r32 = fmaf(r34, r32, r51);
    r31 = r13 + r31;
    r31 = r31 + r53;
    r37 = fmaf(r39, r9, r37);
    r37 = fmaf(r41, r47, r37);
    r37 = fmaf(r40, r45, r37);
    r37 = fmaf(r11, r32, r37);
    r37 = fmaf(r12, r31, r37);
    r36 = fmaf(r49, r49, r36);
    r36 = fmaf(r37, r37, r36);
    r31 = 1.0 / r36;
    r38 = fmaf(r31, r38, r2);
    r32 = r49 * r49;
    r38 = fmaf(r31, r32, r38);
    r32 = sqrtf(r38);
    r40 = rsqrtf(r36);
    r41 = r37 * r40;
    r2 = copysignf(r2, r41);
    r41 = r2 + r41;
    r2 = atan2f(r32, r41);
  };
  LoadShared<4, float, float>(calib, 0 * calib_num_alloc, calib_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       calib_indices_loc[threadIdx.x].target, r39, r53, r51,
                       r42);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r28 = r39 * r29;
    r52 = r2 * r28;
    r54 = r2 * r2;
    r0 = fmaf(r1, r54, r0);
    r42 = fmaf(r0, r54, r42);
    r51 = fmaf(r42, r54, r51);
    r55 = fmaf(r51, r54, r13);
    r56 = rsqrtf(r38);
    r57 = r56 * r40;
    r58 = r55 * r57;
    r4 = fmaf(r58, r52, r4);
    r5 = fmaf(r5, r6, r3);
    r3 = r53 * r49;
    r52 = r2 * r3;
    r5 = fmaf(r58, r52, r5);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r4, r5);
    r52 = fmaf(r5, r5, r4 * r4);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r52 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r52 = r7 * r29;
    r59 = r7 * r34;
    r60 = 5.00000000000000000e-01;
    r61 = fmaf(r60, r24, r60 * r23);
    r62 = -5.00000000000000000e-01;
    r61 = fmaf(r62, r27, r61);
    r61 = fmaf(r60, r26, r61);
    r63 = r15 * r22;
    r64 = r18 * r19;
    r64 = fmaf(r62, r64, r62 * r63);
    r63 = r17 * r20;
    r64 = fmaf(r62, r63, r64);
    r65 = r16 * r21;
    r64 = fmaf(r60, r65, r64);
    r65 = r30 * r64;
    r59 = fmaf(r7, r65, r61 * r59);
    r63 = r7 * r33;
    r66 = r16 * r22;
    r67 = r17 * r19;
    r67 = fmaf(r60, r67, r62 * r66);
    r66 = r18 * r20;
    r67 = fmaf(r62, r66, r67);
    r68 = r15 * r21;
    r67 = fmaf(r62, r68, r67);
    r68 = r25 * r7;
    r66 = r18 * r22;
    r69 = r15 * r19;
    r69 = fmaf(r62, r69, r60 * r66);
    r66 = r16 * r20;
    r69 = fmaf(r62, r66, r69);
    r70 = r17 * r21;
    r69 = fmaf(r62, r70, r69);
    r68 = r68 * r69;
    r63 = fmaf(r67, r63, r68);
    r59 = r59 + r63;
    r70 = r7 * r30;
    r70 = r70 * r69;
    r66 = r7 * r33;
    r66 = r66 * r61;
    r71 = r70 + r66;
    r72 = r14 * r25;
    r71 = fmaf(r64, r72, r71);
    r71 = fmaf(r67, r35, r71);
    r71 = fmaf(r11, r71, r12 * r59);
    r59 = r30 * r61;
    r72 = -4.00000000000000000e+00;
    r59 = r59 * r72;
    r73 = r25 * r67;
    r74 = r72 * r73;
    r75 = r59 + r74;
    r71 = fmaf(r10, r75, r71);
    r75 = r7 * r49;
    r76 = r14 * r33;
    r77 = r69 * r35;
    r76 = fmaf(r64, r76, r77);
    r78 = r7 * r30;
    r78 = r78 * r67;
    r79 = r25 * r7;
    r79 = fmaf(r61, r79, r78);
    r76 = r76 + r79;
    r80 = r33 * r72;
    r81 = r69 * r80;
    r74 = r74 + r81;
    r74 = fmaf(r11, r74, r12 * r76);
    r76 = r7 * r34;
    r76 = fmaf(r67, r76, r66);
    r66 = r25 * r7;
    r66 = fmaf(r64, r66, r70);
    r76 = r76 + r66;
    r74 = fmaf(r10, r76, r74);
    r75 = fmaf(r74, r75, r71 * r52);
    r52 = r7 * r37;
    r76 = r7 * r33;
    r76 = r76 * r64;
    r70 = r7 * r34;
    r70 = r70 * r69;
    r82 = r76 + r70;
    r79 = r79 + r82;
    r61 = fmaf(r61, r35, r14 * r65);
    r61 = r61 + r63;
    r61 = fmaf(r10, r61, r11 * r79);
    r81 = r59 + r81;
    r61 = fmaf(r12, r81, r61);
    r75 = fmaf(r61, r52, r75);
    r52 = r2 * r55;
    r81 = r36 * r36;
    r36 = r36 * r81;
    r36 = rsqrtf(r36);
    r36 = r62 * r36;
    r52 = r52 * r56;
    r52 = r52 * r36;
    r59 = r75 * r52;
    r79 = r2 * r42;
    r56 = r60 * r56;
    r83 = 1.0 / r41;
    r56 = r56 * r83;
    r83 = r29 * r29;
    r81 = 1.0 / r81;
    r81 = r6 * r81;
    r83 = r83 * r75;
    r84 = r7 * r49;
    r84 = r84 * r74;
    r84 = fmaf(r31, r84, r81 * r83);
    r83 = r49 * r49;
    r83 = r83 * r75;
    r84 = fmaf(r81, r83, r84);
    r85 = r7 * r29;
    r85 = r85 * r71;
    r84 = fmaf(r31, r85, r84);
    r32 = r6 * r32;
    r41 = r41 * r41;
    r85 = 1.0 / r41;
    r32 = r32 * r85;
    r85 = r37 * r75;
    r61 = fmaf(r61, r40, r36 * r85);
    r61 = fmaf(r61, r32, r84 * r56);
    r85 = r41 + r38;
    r85 = 1.0 / r85;
    r41 = r85 * r41;
    r85 = r7 * r41;
    r79 = r79 * r61;
    r83 = r2 * r0;
    r83 = r83 * r61;
    r86 = r2 * r54;
    r1 = r1 * r86;
    r1 = r1 * r85;
    r83 = fmaf(r61, r1, r85 * r83);
    r83 = fmaf(r83, r54, r85 * r79);
    r79 = r2 * r51;
    r79 = r79 * r61;
    r79 = fmaf(r85, r79, r83 * r54);
    r83 = r2 * r79;
    r83 = r83 * r57;
    r83 = fmaf(r28, r83, r28 * r59);
    r87 = r61 * r28;
    r87 = r87 * r41;
    r83 = fmaf(r58, r87, r83);
    r88 = r84 * r28;
    r89 = r62 * r2;
    r90 = r38 * r38;
    r90 = r38 * r90;
    r90 = rsqrtf(r90);
    r89 = r89 * r55;
    r89 = r89 * r40;
    r89 = r89 * r90;
    r83 = fmaf(r89, r88, r83);
    r90 = r39 * r2;
    r90 = r90 * r71;
    r83 = fmaf(r58, r90, r83);
    r90 = r53 * r2;
    r90 = r90 * r74;
    r74 = r84 * r3;
    r74 = fmaf(r89, r74, r58 * r90);
    r90 = r61 * r3;
    r90 = r90 * r41;
    r74 = fmaf(r58, r90, r74);
    r88 = r2 * r79;
    r88 = r88 * r57;
    r74 = fmaf(r3, r88, r74);
    r74 = fmaf(r3, r59, r74);
    r59 = r39 * r2;
    r70 = r78 + r70;
    r78 = r25 * r7;
    r24 = fmaf(r62, r24, r62 * r23);
    r24 = fmaf(r60, r27, r24);
    r24 = fmaf(r62, r26, r24);
    r78 = r78 * r24;
    r26 = r7 * r33;
    r27 = r15 * r22;
    r23 = r18 * r19;
    r23 = fmaf(r60, r23, r60 * r27);
    r27 = r17 * r20;
    r23 = fmaf(r60, r27, r23);
    r88 = r16 * r21;
    r23 = fmaf(r62, r88, r23);
    r26 = fmaf(r23, r26, r78);
    r70 = r70 + r26;
    r88 = r30 * r69;
    r88 = r88 * r72;
    r27 = r25 * r72;
    r27 = r27 * r23;
    r90 = r88 + r27;
    r90 = fmaf(r10, r90, r12 * r70);
    r70 = fmaf(r23, r35, r14 * r73);
    r87 = r7 * r33;
    r87 = r87 * r69;
    r71 = r7 * r30;
    r71 = fmaf(r24, r71, r87);
    r70 = r70 + r71;
    r90 = fmaf(r11, r70, r90);
    r59 = r59 * r90;
    r70 = r7 * r49;
    r91 = r14 * r33;
    r91 = fmaf(r67, r91, r68);
    r68 = r7 * r30;
    r68 = r68 * r23;
    r91 = r91 + r68;
    r91 = fmaf(r24, r35, r91);
    r92 = r7 * r34;
    r73 = fmaf(r7, r73, r23 * r92);
    r73 = r73 + r71;
    r73 = fmaf(r10, r73, r12 * r91);
    r91 = r24 * r80;
    r27 = r27 + r91;
    r73 = fmaf(r11, r27, r73);
    r27 = r7 * r29;
    r27 = fmaf(r90, r27, r73 * r70);
    r70 = r7 * r37;
    r92 = r14 * r30;
    r92 = fmaf(r67, r92, r77);
    r92 = r92 + r26;
    r26 = r7 * r34;
    r26 = fmaf(r24, r26, r68);
    r26 = r26 + r63;
    r26 = fmaf(r11, r26, r10 * r92);
    r91 = r88 + r91;
    r26 = fmaf(r12, r91, r26);
    r27 = fmaf(r26, r70, r27);
    r70 = r27 * r28;
    r70 = fmaf(r52, r70, r58 * r59);
    r59 = r37 * r27;
    r59 = fmaf(r36, r59, r26 * r40);
    r26 = r7 * r29;
    r26 = r26 * r90;
    r90 = r49 * r49;
    r91 = r27 * r81;
    r90 = fmaf(r91, r90, r31 * r26);
    r26 = r7 * r49;
    r26 = r26 * r73;
    r90 = fmaf(r31, r26, r90);
    r88 = r29 * r29;
    r90 = fmaf(r91, r88, r90);
    r59 = fmaf(r90, r56, r59 * r32);
    r88 = r59 * r28;
    r88 = r88 * r41;
    r70 = fmaf(r58, r88, r70);
    r26 = r90 * r28;
    r70 = fmaf(r89, r26, r70);
    r91 = r2 * r51;
    r91 = r91 * r59;
    r92 = r2 * r42;
    r92 = r92 * r59;
    r63 = r2 * r0;
    r63 = r63 * r59;
    r63 = fmaf(r59, r1, r85 * r63);
    r63 = fmaf(r63, r54, r85 * r92);
    r63 = fmaf(r63, r54, r85 * r91);
    r91 = r2 * r63;
    r91 = r91 * r57;
    r70 = fmaf(r28, r91, r70);
    r91 = r2 * r63;
    r91 = r91 * r57;
    r26 = r90 * r3;
    r26 = fmaf(r89, r26, r3 * r91);
    r91 = r59 * r3;
    r91 = r91 * r41;
    r26 = fmaf(r58, r91, r26);
    r88 = r27 * r3;
    r26 = fmaf(r52, r88, r26);
    r92 = r53 * r2;
    r92 = r92 * r73;
    r26 = fmaf(r58, r92, r26);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r83, r74,
        r70, r26);
    r92 = r2 * r42;
    r88 = r49 * r49;
    r91 = r7 * r37;
    r73 = r16 * r22;
    r68 = r17 * r19;
    r68 = fmaf(r62, r68, r60 * r73);
    r73 = r18 * r20;
    r68 = fmaf(r60, r73, r68);
    r62 = r15 * r21;
    r68 = fmaf(r60, r62, r68);
    r80 = r68 * r80;
    r65 = r72 * r65;
    r62 = r80 + r65;
    r73 = r25 * r7;
    r73 = r73 * r68;
    r87 = r87 + r73;
    r60 = r14 * r30;
    r87 = fmaf(r24, r60, r87);
    r87 = fmaf(r64, r35, r87);
    r87 = fmaf(r10, r87, r12 * r62);
    r62 = r7 * r33;
    r60 = r7 * r34;
    r60 = fmaf(r68, r60, r24 * r62);
    r60 = r60 + r66;
    r87 = fmaf(r11, r60, r87);
    r60 = r7 * r49;
    r62 = r7 * r30;
    r62 = r62 * r68;
    r78 = r78 + r62;
    r78 = r78 + r82;
    r82 = r14 * r33;
    r35 = fmaf(r68, r35, r24 * r82);
    r35 = r35 + r66;
    r35 = fmaf(r12, r35, r10 * r78);
    r69 = r25 * r69;
    r69 = r69 * r72;
    r80 = r69 + r80;
    r35 = fmaf(r11, r80, r35);
    r60 = fmaf(r35, r60, r87 * r91);
    r91 = r7 * r29;
    r62 = r76 + r62;
    r76 = r14 * r25;
    r62 = fmaf(r24, r76, r62);
    r62 = r62 + r77;
    r65 = r69 + r65;
    r65 = fmaf(r10, r65, r11 * r62);
    r10 = r7 * r34;
    r10 = fmaf(r64, r10, r73);
    r10 = r10 + r71;
    r65 = fmaf(r12, r10, r65);
    r60 = fmaf(r65, r91, r60);
    r88 = r88 * r60;
    r91 = r29 * r29;
    r91 = r91 * r60;
    r91 = fmaf(r81, r91, r81 * r88);
    r88 = r7 * r49;
    r88 = r88 * r35;
    r91 = fmaf(r31, r88, r91);
    r10 = r7 * r29;
    r10 = r10 * r65;
    r91 = fmaf(r31, r10, r91);
    r10 = r37 * r60;
    r87 = fmaf(r87, r40, r36 * r10);
    r87 = fmaf(r87, r32, r91 * r56);
    r92 = r92 * r87;
    r10 = r2 * r0;
    r10 = r10 * r87;
    r10 = fmaf(r85, r10, r87 * r1);
    r10 = fmaf(r10, r54, r85 * r92);
    r92 = r2 * r51;
    r92 = r92 * r87;
    r92 = fmaf(r85, r92, r10 * r54);
    r10 = r2 * r92;
    r10 = r10 * r57;
    r88 = r39 * r2;
    r88 = r88 * r65;
    r88 = fmaf(r58, r88, r28 * r10);
    r10 = r60 * r28;
    r88 = fmaf(r52, r10, r88);
    r65 = r91 * r28;
    r88 = fmaf(r89, r65, r88);
    r87 = r87 * r41;
    r87 = r87 * r58;
    r88 = fmaf(r28, r87, r88);
    r65 = r91 * r3;
    r87 = fmaf(r3, r87, r89 * r65);
    r65 = r53 * r2;
    r65 = r65 * r35;
    r87 = fmaf(r58, r65, r87);
    r35 = r60 * r3;
    r87 = fmaf(r52, r35, r87);
    r10 = r2 * r92;
    r10 = r10 * r57;
    r87 = fmaf(r3, r10, r87);
    r10 = r7 * r48;
    r35 = r7 * r8;
    r35 = fmaf(r49, r35, r29 * r10);
    r10 = r7 * r9;
    r35 = fmaf(r37, r10, r35);
    r10 = r37 * r35;
    r10 = fmaf(r9, r40, r36 * r10);
    r65 = r49 * r49;
    r65 = r65 * r35;
    r12 = r7 * r48;
    r12 = r12 * r29;
    r12 = fmaf(r31, r12, r81 * r65);
    r65 = r29 * r29;
    r65 = r65 * r35;
    r12 = fmaf(r81, r65, r12);
    r71 = r7 * r8;
    r71 = r71 * r49;
    r12 = fmaf(r31, r71, r12);
    r10 = fmaf(r12, r56, r10 * r32);
    r71 = r10 * r28;
    r71 = r71 * r41;
    r65 = r39 * r48;
    r65 = r65 * r2;
    r65 = fmaf(r58, r65, r58 * r71);
    r71 = r35 * r28;
    r65 = fmaf(r52, r71, r65);
    r12 = r12 * r89;
    r73 = r2 * r51;
    r73 = r73 * r10;
    r64 = r2 * r0;
    r64 = r64 * r10;
    r64 = fmaf(r85, r64, r10 * r1);
    r62 = r2 * r42;
    r62 = r62 * r10;
    r62 = fmaf(r85, r62, r64 * r54);
    r62 = fmaf(r62, r54, r85 * r73);
    r73 = r2 * r62;
    r73 = r73 * r57;
    r65 = fmaf(r28, r73, r65);
    r65 = fmaf(r28, r12, r65);
    r73 = r53 * r8;
    r73 = r73 * r2;
    r71 = r10 * r3;
    r71 = r71 * r41;
    r71 = fmaf(r58, r71, r58 * r73);
    r73 = r35 * r3;
    r71 = fmaf(r52, r73, r71);
    r64 = r2 * r62;
    r64 = r64 * r57;
    r71 = fmaf(r3, r64, r71);
    r71 = fmaf(r3, r12, r71);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r88, r87,
        r65, r71);
    r64 = r49 * r49;
    r12 = r7 * r44;
    r73 = r7 * r46;
    r73 = fmaf(r49, r73, r29 * r12);
    r12 = r7 * r45;
    r73 = fmaf(r37, r12, r73);
    r64 = r64 * r73;
    r12 = r7 * r44;
    r12 = r12 * r29;
    r12 = fmaf(r31, r12, r81 * r64);
    r64 = r7 * r46;
    r64 = r64 * r49;
    r12 = fmaf(r31, r64, r12);
    r11 = r29 * r29;
    r11 = r11 * r73;
    r12 = fmaf(r81, r11, r12);
    r11 = r12 * r28;
    r64 = r73 * r28;
    r64 = fmaf(r52, r64, r89 * r11);
    r11 = r2 * r51;
    r69 = r37 * r73;
    r69 = fmaf(r45, r40, r36 * r69);
    r69 = fmaf(r69, r32, r12 * r56);
    r11 = r11 * r69;
    r77 = r2 * r0;
    r77 = r77 * r69;
    r77 = fmaf(r85, r77, r69 * r1);
    r76 = r2 * r42;
    r76 = r76 * r69;
    r76 = fmaf(r85, r76, r77 * r54);
    r76 = fmaf(r76, r54, r85 * r11);
    r11 = r2 * r76;
    r11 = r11 * r57;
    r64 = fmaf(r28, r11, r64);
    r77 = r39 * r44;
    r77 = r77 * r2;
    r64 = fmaf(r58, r77, r64);
    r24 = r69 * r28;
    r24 = r24 * r41;
    r64 = fmaf(r58, r24, r64);
    r24 = r73 * r3;
    r77 = r2 * r76;
    r77 = r77 * r57;
    r77 = fmaf(r3, r77, r52 * r24);
    r24 = r53 * r46;
    r24 = r24 * r2;
    r77 = fmaf(r58, r24, r77);
    r11 = r69 * r3;
    r11 = r11 * r41;
    r77 = fmaf(r58, r11, r77);
    r80 = r12 * r3;
    r77 = fmaf(r89, r80, r77);
    r80 = r29 * r29;
    r11 = r7 * r43;
    r24 = r7 * r50;
    r24 = fmaf(r49, r24, r29 * r11);
    r11 = r7 * r47;
    r24 = fmaf(r37, r11, r24);
    r80 = r80 * r24;
    r11 = r49 * r49;
    r11 = r11 * r24;
    r11 = fmaf(r81, r11, r81 * r80);
    r80 = r7 * r43;
    r80 = r80 * r29;
    r11 = fmaf(r31, r80, r11);
    r81 = r7 * r50;
    r81 = r81 * r49;
    r11 = fmaf(r31, r81, r11);
    r81 = r37 * r24;
    r40 = fmaf(r47, r40, r36 * r81);
    r32 = fmaf(r40, r32, r11 * r56);
    r40 = r32 * r28;
    r40 = r40 * r41;
    r56 = r2 * r51;
    r56 = r56 * r32;
    r81 = r2 * r0;
    r81 = r81 * r32;
    r81 = fmaf(r85, r81, r32 * r1);
    r1 = r2 * r42;
    r1 = r1 * r32;
    r1 = fmaf(r85, r1, r81 * r54);
    r1 = fmaf(r1, r54, r85 * r56);
    r56 = r2 * r1;
    r56 = r56 * r57;
    r56 = fmaf(r28, r56, r58 * r40);
    r40 = r39 * r43;
    r40 = r40 * r2;
    r56 = fmaf(r58, r40, r56);
    r85 = r24 * r28;
    r56 = fmaf(r52, r85, r56);
    r81 = r11 * r28;
    r56 = fmaf(r89, r81, r56);
    r81 = r24 * r3;
    r85 = r32 * r3;
    r85 = r85 * r41;
    r85 = fmaf(r58, r85, r52 * r81);
    r81 = r2 * r1;
    r81 = r81 * r57;
    r85 = fmaf(r3, r81, r85);
    r52 = r11 * r3;
    r85 = fmaf(r89, r52, r85);
    r89 = r53 * r50;
    r89 = r89 * r2;
    r85 = fmaf(r58, r89, r85);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r64, r77,
        r56, r85);
    r89 = r6 * r4;
    r52 = r6 * r5;
    r52 = fmaf(r74, r52, r83 * r89);
    r89 = r6 * r5;
    r81 = r6 * r4;
    r81 = fmaf(r70, r81, r26 * r89);
    r89 = r6 * r5;
    r41 = r6 * r4;
    r41 = fmaf(r88, r41, r87 * r89);
    r89 = r6 * r4;
    r40 = r6 * r5;
    r40 = fmaf(r71, r40, r65 * r89);
    WriteSum4<float, float>((float *)inout_shared, r52, r81, r41, r40);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r40 = r6 * r4;
    r41 = r6 * r5;
    r41 = fmaf(r77, r41, r64 * r40);
    r40 = r6 * r5;
    r81 = r6 * r4;
    r81 = fmaf(r56, r81, r85 * r40);
    WriteSum2<float, float>((float *)inout_shared, r41, r81);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r81 = fmaf(r74, r74, r83 * r83);
    r41 = fmaf(r26, r26, r70 * r70);
    r40 = fmaf(r87, r87, r88 * r88);
    r52 = fmaf(r65, r65, r71 * r71);
    WriteSum4<float, float>((float *)inout_shared, r81, r41, r40, r52);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r52 = fmaf(r64, r64, r77 * r77);
    r40 = fmaf(r56, r56, r85 * r85);
    WriteSum2<float, float>((float *)inout_shared, r52, r40);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r40 = fmaf(r83, r70, r74 * r26);
    r52 = fmaf(r83, r88, r74 * r87);
    r41 = fmaf(r83, r65, r74 * r71);
    r81 = fmaf(r83, r64, r74 * r77);
    WriteSum4<float, float>((float *)inout_shared, r40, r52, r41, r81);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r83 = fmaf(r83, r56, r74 * r85);
    r74 = fmaf(r70, r88, r26 * r87);
    r81 = fmaf(r26, r71, r70 * r65);
    r41 = fmaf(r70, r64, r26 * r77);
    WriteSum4<float, float>((float *)inout_shared, r83, r74, r81, r41);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r70 = fmaf(r70, r56, r26 * r85);
    r26 = fmaf(r87, r71, r88 * r65);
    r41 = fmaf(r88, r64, r87 * r77);
    r87 = fmaf(r87, r85, r88 * r56);
    WriteSum4<float, float>((float *)inout_shared, r70, r26, r41, r87);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r87 = fmaf(r65, r64, r71 * r77);
    r71 = fmaf(r71, r85, r65 * r56);
    r85 = fmaf(r77, r85, r64 * r56);
    WriteSum3<float, float>((float *)inout_shared, r87, r71, r85);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r85 = r29 * r2;
    r85 = r85 * r58;
    r71 = r49 * r2;
    r71 = r71 * r58;
    r87 = r86 * r57;
    r87 = r87 * r28;
    r77 = r86 * r57;
    r77 = r77 * r3;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 0 * out_calib_jac_num_alloc, global_thread_idx, r85, r71,
        r87, r77);
    r56 = r54 * r54;
    r64 = r2 * r56;
    r65 = r57 * r64;
    r65 = r65 * r28;
    r41 = r57 * r64;
    r41 = r41 * r3;
    r26 = r57 * r28;
    r70 = r86 * r86;
    r88 = r2 * r70;
    r26 = r26 * r88;
    r81 = r57 * r3;
    r81 = r81 * r88;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 4 * out_calib_jac_num_alloc, global_thread_idx, r65, r41,
        r26, r81);
    r74 = r57 * r28;
    r83 = r56 * r56;
    r52 = r2 * r83;
    r74 = r74 * r52;
    r40 = r57 * r3;
    r40 = r40 * r52;
    WriteIdx2<1024, float, float, float2>(out_calib_jac,
                                          8 * out_calib_jac_num_alloc,
                                          global_thread_idx, r74, r40);
    r89 = r6 * r29;
    r89 = r89 * r2;
    r89 = r89 * r4;
    r89 = r89 * r58;
    r36 = r6 * r49;
    r36 = r36 * r2;
    r36 = r36 * r5;
    r36 = r36 * r58;
    r58 = r6 * r5;
    r58 = r58 * r86;
    r58 = r58 * r57;
    r80 = r6 * r4;
    r80 = r80 * r86;
    r80 = r80 * r57;
    r80 = fmaf(r28, r80, r3 * r58);
    r58 = r6 * r5;
    r58 = r58 * r57;
    r58 = r58 * r64;
    r86 = r6 * r4;
    r86 = r86 * r57;
    r86 = r86 * r64;
    r86 = fmaf(r28, r86, r3 * r58);
    WriteSum4<float, float>((float *)inout_shared, r89, r36, r80, r86);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r86 = r6 * r4;
    r80 = r6 * r5;
    r36 = r6 * r5;
    r36 = r36 * r57;
    r36 = r36 * r3;
    r89 = r6 * r4;
    r89 = r89 * r57;
    r89 = r89 * r28;
    r89 = fmaf(r88, r89, r88 * r36);
    r36 = r6 * r5;
    r36 = r36 * r57;
    r36 = r36 * r3;
    r88 = r6 * r4;
    r88 = r88 * r57;
    r88 = r88 * r28;
    r88 = fmaf(r52, r88, r52 * r36);
    WriteSum4<float, float>((float *)inout_shared, r89, r88, r86, r80);
  };
  FlushSumShared<4, float>(out_calib_njtr, 4 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r80 = r29 * r55;
    r38 = 1.0 / r38;
    r38 = r31 * r38;
    r31 = r29 * r38;
    r80 = r80 * r55;
    r80 = r80 * r54;
    r80 = r80 * r31;
    r86 = r49 * r49;
    r86 = r86 * r55;
    r86 = r86 * r55;
    r86 = r86 * r54;
    r86 = r86 * r38;
    r31 = r28 * r31;
    r54 = r39 * r31;
    r88 = r49 * r3;
    r88 = r88 * r38;
    r38 = r53 * r88;
    r89 = fmaf(r70, r38, r70 * r54);
    r64 = r64 * r64;
    r36 = fmaf(r64, r38, r64 * r54);
    WriteSum4<float, float>((float *)inout_shared, r80, r86, r89, r36);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r89 = r2 * r2;
    r86 = r2 * r2;
    r86 = r86 * r64;
    r89 = r89 * r86;
    r80 = fmaf(r38, r89, r54 * r89);
    r52 = r2 * r2;
    r57 = r2 * r2;
    r57 = r57 * r89;
    r52 = r52 * r57;
    r52 = fmaf(r38, r52, r54 * r52);
    WriteSum4<float, float>((float *)inout_shared, r80, r52, r13, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           4 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = 0.00000000000000000e+00;
    r56 = r55 * r56;
    r52 = r31 * r56;
    r89 = r55 * r70;
    r89 = r89 * r31;
    r58 = r55 * r83;
    r58 = r58 * r31;
    WriteSum4<float, float>((float *)inout_shared, r13, r52, r89, r58);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r58 = r55 * r64;
    r58 = r58 * r31;
    r56 = r88 * r56;
    WriteSum4<float, float>((float *)inout_shared, r58, r85, r13, r56);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r70 = r55 * r70;
    r70 = r70 * r88;
    r56 = r55 * r83;
    r56 = r56 * r88;
    r64 = r55 * r64;
    r64 = r64 * r88;
    WriteSum4<float, float>((float *)inout_shared, r70, r56, r64, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           8 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r83 = fmaf(r83, r38, r83 * r54);
    r86 = fmaf(r86, r38, r86 * r54);
    WriteSum4<float, float>((float *)inout_shared, r71, r83, r36, r86);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           12 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r87, r77, r86, r80);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           16 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r57 = fmaf(r38, r57, r54 * r57);
    WriteSum4<float, float>((float *)inout_shared, r65, r41, r57, r26);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           20 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum4<float, float>((float *)inout_shared, r81, r74, r40, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           24 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeFixedPointResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *calib, unsigned int calib_num_alloc, SharedIndex *calib_indices,
    float *pixel, unsigned int pixel_num_alloc, float *point,
    unsigned int point_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr, float *out_pose_jac,
    unsigned int out_pose_jac_num_alloc, float *const out_pose_njtr,
    unsigned int out_pose_njtr_num_alloc, float *const out_pose_precond_diag,
    unsigned int out_pose_precond_diag_num_alloc,
    float *const out_pose_precond_tril,
    unsigned int out_pose_precond_tril_num_alloc, float *out_calib_jac,
    unsigned int out_calib_jac_num_alloc, float *const out_calib_njtr,
    unsigned int out_calib_njtr_num_alloc, float *const out_calib_precond_diag,
    unsigned int out_calib_precond_diag_num_alloc,
    float *const out_calib_precond_tril,
    unsigned int out_calib_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeFixedPointResJacFirstKernel<<<n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, calib, calib_num_alloc, calib_indices, pixel,
      pixel_num_alloc, point, point_num_alloc, out_res, out_res_num_alloc,
      out_rTr, out_pose_jac, out_pose_jac_num_alloc, out_pose_njtr,
      out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, out_calib_jac, out_calib_jac_num_alloc,
      out_calib_njtr, out_calib_njtr_num_alloc, out_calib_precond_diag,
      out_calib_precond_diag_num_alloc, out_calib_precond_tril,
      out_calib_precond_tril_num_alloc, problem_size);
}

} // namespace caspar