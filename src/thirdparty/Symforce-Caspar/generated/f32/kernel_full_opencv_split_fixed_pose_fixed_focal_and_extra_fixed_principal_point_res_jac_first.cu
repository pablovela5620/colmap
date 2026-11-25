#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    FullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel(
        float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *pose, unsigned int pose_num_alloc, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc, float *principal_point,
        unsigned int principal_point_num_alloc, float *pixel,
        unsigned int pixel_num_alloc, float *out_res,
        unsigned int out_res_num_alloc, float *const out_rTr,
        float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
        float *const out_point_precond_diag,
        unsigned int out_point_precond_diag_num_alloc,
        float *const out_point_precond_tril,
        unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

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
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(principal_point,
                                         0 * principal_point_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx4<1024, float, float, float4>(focal_and_extra,
                                         0 * focal_and_extra_num_alloc,
                                         global_thread_idx, r2, r3, r4, r5);
    ReadIdx4<1024, float, float, float4>(focal_and_extra,
                                         4 * focal_and_extra_num_alloc,
                                         global_thread_idx, r6, r7, r8, r9);
    ReadIdx3<1024, float, float, float4>(sensor_from_rig,
                                         4 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r10, r11, r12);
  };
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r13, r14, r15);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r16 = 2.00000000000000000e+00;
    ReadIdx4<1024, float, float, float4>(sensor_from_rig,
                                         0 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r17, r18, r19, r20);
    ReadIdx4<1024, float, float, float4>(pose, 0 * pose_num_alloc,
                                         global_thread_idx, r21, r22, r23, r24);
    r25 = fmaf(r17, r24, r20 * r21);
    r26 = r19 * r22;
    r27 = -1.00000000000000000e+00;
    r25 = fmaf(r27, r26, r25);
    r25 = fmaf(r18, r23, r25);
    r26 = r16 * r25;
    r28 = r17 * r23;
    r28 = fmaf(r27, r28, r20 * r22);
    r28 = fmaf(r18, r24, r28);
    r28 = fmaf(r19, r21, r28);
    r26 = r26 * r28;
    r29 = fmaf(r17, r22, r20 * r23);
    r30 = r18 * r21;
    r29 = fmaf(r27, r30, r29);
    r29 = fmaf(r19, r24, r29);
    r30 = r16 * r29;
    r31 = fmaf(r18, r22, r17 * r21);
    r31 = fmaf(r19, r23, r31);
    r31 = fmaf(r27, r31, r20 * r24);
    r30 = fmaf(r31, r30, r26);
    r11 = fmaf(r13, r30, r11);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r24, r32, r33);
    r34 = r17 * r18;
    r34 = r34 * r16;
    r35 = r19 * r20;
    r35 = fmaf(r16, r35, r34);
    r36 = -2.00000000000000000e+00;
    r37 = r17 * r17;
    r37 = r36 * r37;
    r38 = 1.00000000000000000e+00;
    r39 = r19 * r19;
    r39 = fmaf(r36, r39, r38);
    r40 = r37 + r39;
    r41 = r18 * r19;
    r41 = r41 * r16;
    r42 = r17 * r20;
    r42 = fmaf(r36, r42, r41);
    r43 = r16 * r29;
    r43 = r43 * r28;
    r44 = r25 * r31;
    r45 = fmaf(r36, r44, r43);
    r46 = r29 * r29;
    r46 = r36 * r46;
    r47 = r38 + r46;
    r48 = r25 * r25;
    r48 = r48 * r36;
    r47 = r47 + r48;
    r11 = fmaf(r24, r35, r11);
    r11 = fmaf(r32, r40, r11);
    r11 = fmaf(r33, r42, r11);
    r11 = fmaf(r15, r45, r11);
    r11 = fmaf(r14, r47, r11);
    r42 = r11 * r11;
    r40 = 9.99999999999999955e-07;
    r35 = r16 * r29;
    r35 = r35 * r25;
    r25 = r36 * r28;
    r25 = fmaf(r31, r25, r35);
    r12 = fmaf(r13, r25, r12);
    r49 = r17 * r19;
    r49 = r49 * r16;
    r50 = r18 * r20;
    r51 = fmaf(r36, r50, r49);
    r52 = r18 * r18;
    r52 = r52 * r36;
    r53 = r38 + r52;
    r53 = r53 + r37;
    r37 = r17 * r20;
    r37 = fmaf(r16, r37, r41);
    r44 = fmaf(r16, r44, r43);
    r43 = r28 * r28;
    r43 = r36 * r43;
    r41 = r38 + r43;
    r41 = r41 + r48;
    r12 = fmaf(r24, r51, r12);
    r12 = fmaf(r33, r53, r12);
    r12 = fmaf(r32, r37, r12);
    r12 = fmaf(r14, r44, r12);
    r12 = fmaf(r15, r41, r12);
    r37 = copysign(1.0, r12);
    r37 = fmaf(r40, r37, r12);
    r40 = r37 * r37;
    r12 = 1.0 / r40;
    r42 = r42 * r12;
    r43 = r38 + r43;
    r43 = r43 + r46;
    r13 = fmaf(r13, r43, r10);
    r10 = r29 * r36;
    r10 = fmaf(r31, r10, r26);
    r26 = r16 * r28;
    r26 = fmaf(r31, r26, r35);
    r50 = fmaf(r16, r50, r49);
    r49 = r19 * r20;
    r49 = fmaf(r36, r49, r34);
    r39 = r52 + r39;
    r13 = fmaf(r14, r10, r13);
    r13 = fmaf(r15, r26, r13);
    r13 = fmaf(r33, r50, r13);
    r13 = fmaf(r32, r49, r13);
    r13 = fmaf(r24, r39, r13);
    r39 = r13 * r13;
    r24 = 3.00000000000000000e+00;
    r39 = r39 * r24;
    r39 = fmaf(r12, r39, r42);
    r49 = r13 * r13;
    r49 = r49 * r12;
    r42 = r49 + r42;
    r32 = fmaf(r9, r42, r38);
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         8 * focal_and_extra_num_alloc,
                                         global_thread_idx, r50, r33);
    r15 = r42 * r42;
    r14 = r33 * r42;
    r32 = fmaf(r15, r14, r32);
    r32 = fmaf(r50, r15, r32);
    r14 = 1.0 / r32;
    r38 = fmaf(r4, r42, r38);
    r52 = r8 * r42;
    r38 = fmaf(r15, r52, r38);
    r38 = fmaf(r5, r15, r38);
    r52 = 1.0 / r37;
    r34 = r38 * r52;
    r35 = r14 * r34;
    r39 = fmaf(r13, r35, r7 * r39);
    r31 = r6 * r13;
    r46 = r16 * r12;
    r53 = r11 * r46;
    r39 = fmaf(r53, r31, r39);
    r39 = fmaf(r2, r39, r0);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r0, r31);
    r39 = fmaf(r0, r27, r39);
    r0 = r11 * r11;
    r0 = r0 * r24;
    r0 = fmaf(r12, r0, r49);
    r49 = r7 * r53;
    r0 = fmaf(r13, r49, r6 * r0);
    r0 = fmaf(r11, r35, r0);
    r0 = fmaf(r3, r0, r1);
    r0 = fmaf(r31, r27, r0);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r39, r0);
    r31 = fmaf(r39, r39, r0 * r0);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r31 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r31 = r3 * r27;
    r1 = r30 * r11;
    r51 = 6.00000000000000000e+00;
    r1 = r1 * r51;
    r48 = r11 * r11;
    r40 = r37 * r40;
    r40 = 1.0 / r40;
    r37 = -6.00000000000000000e+00;
    r54 = r25 * r37;
    r48 = r48 * r40;
    r48 = fmaf(r54, r48, r12 * r1);
    r1 = r43 * r13;
    r55 = r36 * r13;
    r56 = r13 * r40;
    r55 = r55 * r56;
    r1 = fmaf(r25, r55, r46 * r1);
    r48 = r48 + r1;
    r57 = r7 * r25;
    r58 = -4.00000000000000000e+00;
    r58 = r11 * r58;
    r58 = r58 * r56;
    r57 = fmaf(r58, r57, r6 * r48);
    r48 = r7 * r13;
    r48 = r48 * r30;
    r57 = fmaf(r46, r48, r57);
    r59 = r36 * r25;
    r59 = r59 * r11;
    r59 = r59 * r11;
    r59 = fmaf(r40, r59, r30 * r53);
    r1 = r1 + r59;
    r60 = r5 * r16;
    r60 = r60 * r42;
    r60 = fmaf(r1, r60, r4 * r1);
    r61 = r8 * r1;
    r15 = r24 * r15;
    r60 = fmaf(r15, r61, r60);
    r61 = r11 * r60;
    r61 = r61 * r52;
    r57 = fmaf(r14, r61, r57);
    r24 = r27 * r25;
    r24 = r24 * r11;
    r24 = r24 * r38;
    r24 = r24 * r12;
    r57 = fmaf(r14, r24, r57);
    r62 = r50 * r16;
    r62 = r62 * r42;
    r62 = fmaf(r1, r62, r9 * r1);
    r63 = r33 * r15;
    r62 = fmaf(r1, r63, r62);
    r64 = r11 * r62;
    r32 = r32 * r32;
    r32 = 1.0 / r32;
    r32 = r27 * r32;
    r32 = r32 * r34;
    r57 = fmaf(r32, r64, r57);
    r57 = fmaf(r43, r49, r57);
    r57 = fmaf(r30, r35, r57);
    r31 = r31 * r0;
    r64 = r2 * r27;
    r24 = r43 * r13;
    r24 = r24 * r51;
    r61 = r13 * r56;
    r61 = fmaf(r54, r61, r12 * r24);
    r61 = r61 + r59;
    r59 = r27 * r25;
    r59 = r59 * r13;
    r59 = r59 * r38;
    r59 = r59 * r12;
    r59 = fmaf(r14, r59, r7 * r61);
    r61 = r6 * r58;
    r24 = r13 * r62;
    r59 = fmaf(r32, r24, r59);
    r54 = r6 * r13;
    r54 = r54 * r30;
    r59 = fmaf(r46, r54, r59);
    r48 = r6 * r43;
    r59 = fmaf(r53, r48, r59);
    r34 = r13 * r60;
    r34 = r34 * r52;
    r59 = fmaf(r14, r34, r59);
    r59 = fmaf(r25, r61, r59);
    r59 = fmaf(r43, r35, r59);
    r64 = r64 * r39;
    r64 = fmaf(r59, r64, r57 * r31);
    r31 = r2 * r27;
    r34 = r10 * r13;
    r34 = r34 * r51;
    r48 = r44 * r13;
    r48 = r48 * r37;
    r48 = fmaf(r56, r48, r12 * r34);
    r34 = r36 * r44;
    r34 = r34 * r11;
    r34 = r34 * r11;
    r34 = fmaf(r47, r53, r40 * r34);
    r48 = r48 + r34;
    r48 = fmaf(r44, r61, r7 * r48);
    r54 = r10 * r13;
    r54 = fmaf(r44, r55, r46 * r54);
    r34 = r34 + r54;
    r24 = r5 * r16;
    r24 = r24 * r42;
    r24 = fmaf(r34, r24, r4 * r34);
    r65 = r8 * r34;
    r24 = fmaf(r15, r65, r24);
    r65 = r13 * r24;
    r65 = r65 * r52;
    r48 = fmaf(r14, r65, r48);
    r66 = r27 * r44;
    r66 = r66 * r13;
    r66 = r66 * r38;
    r66 = r66 * r12;
    r48 = fmaf(r14, r66, r48);
    r67 = r50 * r16;
    r67 = r67 * r42;
    r67 = fmaf(r34, r67, r9 * r34);
    r67 = fmaf(r34, r63, r67);
    r68 = r13 * r67;
    r48 = fmaf(r32, r68, r48);
    r69 = r6 * r10;
    r48 = fmaf(r53, r69, r48);
    r70 = r6 * r13;
    r70 = r70 * r47;
    r48 = fmaf(r46, r70, r48);
    r48 = fmaf(r10, r35, r48);
    r31 = r31 * r39;
    r70 = r3 * r27;
    r69 = r44 * r11;
    r69 = r69 * r11;
    r69 = r69 * r37;
    r68 = r47 * r11;
    r68 = r68 * r51;
    r68 = fmaf(r12, r68, r40 * r69);
    r68 = r68 + r54;
    r54 = r7 * r44;
    r54 = fmaf(r58, r54, r6 * r68);
    r68 = r11 * r67;
    r54 = fmaf(r32, r68, r54);
    r69 = r27 * r44;
    r69 = r69 * r11;
    r69 = r69 * r38;
    r69 = r69 * r12;
    r54 = fmaf(r14, r69, r54);
    r66 = r7 * r13;
    r66 = r66 * r47;
    r54 = fmaf(r46, r66, r54);
    r65 = r11 * r24;
    r65 = r65 * r52;
    r54 = fmaf(r14, r65, r54);
    r54 = fmaf(r10, r49, r54);
    r54 = fmaf(r47, r35, r54);
    r70 = r70 * r0;
    r70 = fmaf(r54, r70, r48 * r31);
    r31 = r2 * r27;
    r65 = r41 * r13;
    r65 = r65 * r37;
    r66 = r26 * r13;
    r66 = r66 * r51;
    r66 = fmaf(r12, r66, r56 * r65);
    r65 = r36 * r41;
    r65 = r65 * r11;
    r65 = r65 * r11;
    r65 = fmaf(r40, r65, r45 * r53);
    r66 = r66 + r65;
    r69 = r50 * r16;
    r68 = r26 * r13;
    r68 = fmaf(r46, r68, r41 * r55);
    r65 = r65 + r68;
    r69 = r69 * r42;
    r9 = fmaf(r9, r65, r65 * r69);
    r9 = fmaf(r65, r63, r9);
    r32 = r9 * r32;
    r66 = fmaf(r13, r32, r7 * r66);
    r9 = r6 * r13;
    r9 = r9 * r45;
    r66 = fmaf(r46, r9, r66);
    r63 = r27 * r41;
    r63 = r63 * r13;
    r63 = r63 * r38;
    r63 = r63 * r12;
    r66 = fmaf(r14, r63, r66);
    r69 = r5 * r16;
    r69 = r69 * r42;
    r4 = fmaf(r4, r65, r65 * r69);
    r69 = r8 * r65;
    r4 = fmaf(r15, r69, r4);
    r69 = r13 * r4;
    r69 = r69 * r52;
    r66 = fmaf(r14, r69, r66);
    r15 = r6 * r26;
    r66 = fmaf(r53, r15, r66);
    r66 = fmaf(r41, r61, r66);
    r66 = fmaf(r26, r35, r66);
    r31 = r31 * r39;
    r39 = r3 * r27;
    r15 = r45 * r11;
    r15 = r15 * r51;
    r51 = r41 * r11;
    r51 = r51 * r11;
    r51 = r51 * r37;
    r51 = fmaf(r40, r51, r12 * r15);
    r51 = r51 + r68;
    r68 = r27 * r41;
    r68 = r68 * r11;
    r68 = r68 * r38;
    r68 = r68 * r12;
    r68 = fmaf(r14, r68, r6 * r51);
    r51 = r7 * r13;
    r51 = r51 * r45;
    r68 = fmaf(r46, r51, r68);
    r46 = r7 * r41;
    r68 = fmaf(r58, r46, r68);
    r58 = r11 * r4;
    r58 = r58 * r52;
    r68 = fmaf(r14, r58, r68);
    r68 = fmaf(r45, r35, r68);
    r68 = fmaf(r11, r32, r68);
    r68 = fmaf(r26, r49, r68);
    r39 = r39 * r0;
    r39 = fmaf(r68, r39, r66 * r31);
    WriteSum3<float, float>((float *)inout_shared, r64, r70, r39);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r39 = r3 * r3;
    r70 = r57 * r39;
    r64 = r2 * r2;
    r31 = r59 * r64;
    r59 = fmaf(r59, r31, r57 * r70);
    r57 = r48 * r48;
    r0 = r54 * r54;
    r0 = fmaf(r39, r0, r64 * r57);
    r57 = r68 * r68;
    r49 = r66 * r66;
    r49 = fmaf(r64, r49, r39 * r57);
    WriteSum3<float, float>((float *)inout_shared, r59, r0, r49);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r49 = fmaf(r54, r70, r48 * r31);
    r70 = fmaf(r68, r70, r66 * r31);
    r31 = r54 * r68;
    r0 = r48 * r66;
    r0 = fmaf(r64, r0, r39 * r31);
    WriteSum3<float, float>((float *)inout_shared, r49, r70, r0);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void FullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirst(
    float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc, float *pose,
    unsigned int pose_num_alloc, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc, float *principal_point,
    unsigned int principal_point_num_alloc, float *pixel,
    unsigned int pixel_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr,
    float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
    float *const out_point_precond_diag,
    unsigned int out_point_precond_diag_num_alloc,
    float *const out_point_precond_tril,
    unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  FullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel<<<
      n_blocks, 1024>>>(
      point, point_num_alloc, point_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, pose, pose_num_alloc, focal_and_extra,
      focal_and_extra_num_alloc, principal_point, principal_point_num_alloc,
      pixel, pixel_num_alloc, out_res, out_res_num_alloc, out_rTr,
      out_point_njtr, out_point_njtr_num_alloc, out_point_precond_diag,
      out_point_precond_diag_num_alloc, out_point_precond_tril,
      out_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar