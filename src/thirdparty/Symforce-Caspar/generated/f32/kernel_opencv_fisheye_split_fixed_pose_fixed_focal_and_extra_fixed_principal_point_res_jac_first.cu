#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
        float *pixel, unsigned int pixel_num_alloc, float *pose,
        unsigned int pose_num_alloc, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc, float *principal_point,
        unsigned int principal_point_num_alloc, float *out_res,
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
      r61, r62, r63, r64, r65, r66, r67, r68, r69;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(principal_point,
                                         0 * principal_point_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r2 = fmaf(r2, r4, r0);
    r0 = 9.99999999999999955e-07;
    ReadIdx3<1024, float, float, float4>(sensor_from_rig,
                                         4 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r5, r6, r7);
  };
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r8, r9, r10);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r11 = 1.00000000000000000e+00;
    r12 = -2.00000000000000000e+00;
    ReadIdx4<1024, float, float, float4>(sensor_from_rig,
                                         0 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r13, r14, r15, r16);
    ReadIdx4<1024, float, float, float4>(pose, 0 * pose_num_alloc,
                                         global_thread_idx, r17, r18, r19, r20);
    r21 = fmaf(r13, r18, r16 * r19);
    r22 = r14 * r17;
    r21 = fmaf(r4, r22, r21);
    r21 = fmaf(r15, r20, r21);
    r22 = r21 * r21;
    r22 = r12 * r22;
    r23 = r11 + r22;
    r24 = r13 * r19;
    r24 = fmaf(r4, r24, r16 * r18);
    r24 = fmaf(r14, r20, r24);
    r24 = fmaf(r15, r17, r24);
    r25 = r24 * r24;
    r25 = r12 * r25;
    r23 = r23 + r25;
    r5 = fmaf(r8, r23, r5);
    r26 = 2.00000000000000000e+00;
    r27 = r26 * r24;
    r28 = fmaf(r13, r20, r16 * r17);
    r29 = r15 * r18;
    r28 = fmaf(r4, r29, r28);
    r28 = fmaf(r14, r19, r28);
    r27 = r27 * r28;
    r29 = fmaf(r14, r18, r13 * r17);
    r29 = fmaf(r15, r19, r29);
    r29 = fmaf(r4, r29, r16 * r20);
    r20 = r12 * r29;
    r30 = fmaf(r21, r20, r27);
    r31 = r21 * r26;
    r31 = r31 * r28;
    r32 = r26 * r24;
    r32 = fmaf(r29, r32, r31);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r33, r34, r35);
    r36 = r13 * r15;
    r36 = r36 * r26;
    r37 = r14 * r16;
    r38 = fmaf(r26, r37, r36);
    r39 = r15 * r16;
    r40 = r13 * r14;
    r40 = r40 * r26;
    r39 = fmaf(r12, r39, r40);
    r41 = r15 * r15;
    r41 = r12 * r41;
    r42 = r14 * r14;
    r42 = fmaf(r12, r42, r11);
    r43 = r41 + r42;
    r5 = fmaf(r9, r30, r5);
    r5 = fmaf(r10, r32, r5);
    r5 = fmaf(r35, r38, r5);
    r5 = fmaf(r34, r39, r5);
    r5 = fmaf(r33, r43, r5);
    r43 = r5 * r5;
    r39 = fmaf(r5, r5, r0);
    r38 = r21 * r26;
    r38 = fmaf(r29, r38, r27);
    r6 = fmaf(r8, r38, r6);
    r27 = r15 * r16;
    r27 = fmaf(r26, r27, r40);
    r41 = r11 + r41;
    r40 = r13 * r13;
    r40 = r12 * r40;
    r41 = r41 + r40;
    r44 = r14 * r15;
    r44 = r44 * r26;
    r45 = r13 * r16;
    r45 = fmaf(r12, r45, r44);
    r46 = r21 * r26;
    r46 = r46 * r24;
    r47 = fmaf(r28, r20, r46);
    r22 = r11 + r22;
    r48 = r28 * r28;
    r48 = r12 * r48;
    r22 = r22 + r48;
    r6 = fmaf(r33, r27, r6);
    r6 = fmaf(r34, r41, r6);
    r6 = fmaf(r35, r45, r6);
    r6 = fmaf(r10, r47, r6);
    r6 = fmaf(r9, r22, r6);
    r20 = fmaf(r24, r20, r31);
    r8 = fmaf(r8, r20, r7);
    r37 = fmaf(r12, r37, r36);
    r42 = r40 + r42;
    r40 = r13 * r16;
    r40 = fmaf(r26, r40, r44);
    r44 = r26 * r28;
    r44 = fmaf(r29, r44, r46);
    r25 = r11 + r25;
    r25 = r25 + r48;
    r8 = fmaf(r33, r37, r8);
    r8 = fmaf(r35, r42, r8);
    r8 = fmaf(r34, r40, r8);
    r8 = fmaf(r9, r44, r8);
    r8 = fmaf(r10, r25, r8);
    r39 = fmaf(r6, r6, r39);
    r39 = fmaf(r8, r8, r39);
    r10 = 1.0 / r39;
    r43 = fmaf(r10, r43, r0);
    r9 = r6 * r6;
    r43 = fmaf(r10, r9, r43);
    r9 = sqrtf(r43);
    r40 = rsqrtf(r39);
    r34 = r8 * r40;
    r0 = copysignf(r0, r34);
    r34 = r0 + r34;
    r0 = atan2f(r9, r34);
    r42 = r0 * r0;
    ReadIdx4<1024, float, float, float4>(focal_and_extra,
                                         0 * focal_and_extra_num_alloc,
                                         global_thread_idx, r35, r37, r33, r48);
    r46 = r0 * r0;
    r29 = r0 * r0;
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         4 * focal_and_extra_num_alloc,
                                         global_thread_idx, r12, r36);
    r36 = r36 * r0;
    r36 = r36 * r0;
    r12 = r12 + r36;
    r29 = fmaf(r12, r29, r48);
    r46 = fmaf(r29, r46, r33);
    r42 = fmaf(r46, r42, r11);
    r11 = r0 * r42;
    r33 = rsqrtf(r43);
    r48 = r40 * r33;
    r7 = r35 * r5;
    r31 = r48 * r7;
    r2 = fmaf(r11, r31, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r11 * r48;
    r45 = r37 * r6;
    r3 = fmaf(r45, r1, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r1 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r1 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r1 = r4 * r3;
    r41 = r26 * r38;
    r41 = r41 * r6;
    r27 = r26 * r23;
    r49 = r26 * r38;
    r49 = fmaf(r6, r49, r5 * r27);
    r27 = r26 * r20;
    r49 = fmaf(r8, r27, r49);
    r27 = r6 * r6;
    r50 = r39 * r39;
    r51 = 1.0 / r50;
    r51 = r4 * r51;
    r27 = r27 * r51;
    r41 = fmaf(r49, r27, r10 * r41);
    r52 = r26 * r23;
    r52 = r52 * r5;
    r41 = fmaf(r10, r52, r41);
    r53 = r5 * r5;
    r53 = r53 * r51;
    r41 = fmaf(r49, r53, r41);
    r52 = r41 * r45;
    r51 = r43 * r43;
    r51 = r43 * r51;
    r51 = rsqrtf(r51);
    r51 = r40 * r51;
    r54 = -5.00000000000000000e-01;
    r55 = r54 * r11;
    r51 = r51 * r55;
    r56 = r42 * r48;
    r57 = r34 * r34;
    r43 = r57 + r43;
    r43 = 1.0 / r43;
    r43 = r43 * r57;
    r56 = r56 * r43;
    r56 = r56 * r45;
    r9 = r4 * r9;
    r57 = 1.0 / r57;
    r9 = r9 * r57;
    r57 = r8 * r54;
    r50 = r39 * r50;
    r50 = rsqrtf(r50);
    r57 = r57 * r49;
    r57 = fmaf(r20, r40, r50 * r57);
    r39 = 5.00000000000000000e-01;
    r39 = r39 * r33;
    r34 = 1.0 / r34;
    r39 = r39 * r34;
    r57 = fmaf(r41, r39, r57 * r9);
    r52 = fmaf(r57, r56, r51 * r52);
    r34 = r37 * r38;
    r34 = r34 * r11;
    r52 = fmaf(r48, r34, r52);
    r58 = r46 * r57;
    r59 = r26 * r0;
    r59 = r59 * r43;
    r60 = r0 * r0;
    r61 = r0 * r0;
    r62 = r59 * r36;
    r63 = r12 * r57;
    r63 = fmaf(r59, r63, r57 * r62);
    r64 = r29 * r57;
    r64 = fmaf(r59, r64, r63 * r61);
    r60 = fmaf(r64, r60, r59 * r58);
    r58 = r0 * r60;
    r58 = r58 * r48;
    r52 = fmaf(r45, r58, r52);
    r64 = r49 * r45;
    r33 = r33 * r50;
    r33 = r33 * r55;
    r52 = fmaf(r33, r64, r52);
    r64 = r4 * r2;
    r58 = r41 * r7;
    r34 = r42 * r57;
    r34 = r34 * r43;
    r34 = fmaf(r31, r34, r51 * r58);
    r58 = r7 * r33;
    r55 = r0 * r60;
    r34 = fmaf(r31, r55, r34);
    r61 = r35 * r23;
    r61 = r61 * r11;
    r34 = fmaf(r48, r61, r34);
    r34 = fmaf(r49, r58, r34);
    r64 = fmaf(r34, r64, r52 * r1);
    r1 = r4 * r3;
    r61 = r0 * r0;
    r55 = r0 * r0;
    r63 = r8 * r54;
    r65 = r26 * r22;
    r66 = r26 * r44;
    r66 = fmaf(r8, r66, r6 * r65);
    r65 = r26 * r30;
    r66 = fmaf(r5, r65, r66);
    r63 = r63 * r66;
    r63 = fmaf(r50, r63, r44 * r40);
    r65 = r26 * r22;
    r65 = r65 * r6;
    r65 = fmaf(r66, r27, r10 * r65);
    r67 = r26 * r30;
    r67 = r67 * r5;
    r65 = fmaf(r10, r67, r65);
    r65 = fmaf(r66, r53, r65);
    r63 = fmaf(r65, r39, r63 * r9);
    r67 = r63 * r59;
    r36 = fmaf(r12, r67, r67 * r36);
    r55 = fmaf(r29, r67, r36 * r55);
    r67 = fmaf(r46, r67, r55 * r61);
    r61 = r0 * r67;
    r61 = r61 * r48;
    r55 = r37 * r22;
    r55 = r55 * r11;
    r55 = fmaf(r48, r55, r45 * r61);
    r65 = r65 * r51;
    r61 = r66 * r45;
    r55 = fmaf(r33, r61, r55);
    r55 = fmaf(r45, r65, r55);
    r55 = fmaf(r63, r56, r55);
    r61 = r4 * r2;
    r65 = fmaf(r7, r65, r66 * r58);
    r36 = r0 * r67;
    r65 = fmaf(r31, r36, r65);
    r68 = r35 * r30;
    r68 = r68 * r11;
    r65 = fmaf(r48, r68, r65);
    r69 = r42 * r63;
    r69 = r69 * r43;
    r65 = fmaf(r31, r69, r65);
    r61 = fmaf(r65, r61, r55 * r1);
    r1 = r4 * r3;
    r69 = r26 * r32;
    r68 = r26 * r25;
    r68 = fmaf(r8, r68, r5 * r69);
    r69 = r26 * r47;
    r68 = fmaf(r6, r69, r68);
    r69 = r26 * r32;
    r69 = r69 * r5;
    r69 = fmaf(r10, r69, r68 * r27);
    r27 = r26 * r47;
    r27 = r27 * r6;
    r69 = fmaf(r10, r27, r69);
    r69 = fmaf(r68, r53, r69);
    r53 = r69 * r45;
    r27 = r8 * r54;
    r27 = r27 * r68;
    r40 = fmaf(r25, r40, r50 * r27);
    r39 = fmaf(r69, r39, r40 * r9);
    r56 = fmaf(r39, r56, r51 * r53);
    r53 = r68 * r45;
    r56 = fmaf(r33, r53, r56);
    r33 = r37 * r47;
    r33 = r33 * r11;
    r56 = fmaf(r48, r33, r56);
    r9 = r0 * r0;
    r40 = r29 * r39;
    r27 = r0 * r0;
    r50 = r12 * r39;
    r62 = fmaf(r39, r62, r59 * r50);
    r27 = fmaf(r62, r27, r59 * r40);
    r40 = r46 * r39;
    r40 = fmaf(r59, r40, r27 * r9);
    r9 = r0 * r40;
    r9 = r9 * r48;
    r56 = fmaf(r45, r9, r56);
    r9 = r4 * r2;
    r33 = r0 * r40;
    r58 = fmaf(r68, r58, r31 * r33);
    r33 = r69 * r7;
    r58 = fmaf(r51, r33, r58);
    r51 = r35 * r32;
    r51 = r51 * r11;
    r58 = fmaf(r48, r51, r58);
    r53 = r42 * r39;
    r53 = r53 * r43;
    r58 = fmaf(r31, r53, r58);
    r9 = fmaf(r58, r9, r56 * r1);
    WriteSum3<float, float>((float *)inout_shared, r64, r61, r9);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r9 = fmaf(r34, r34, r52 * r52);
    r61 = fmaf(r65, r65, r55 * r55);
    r64 = fmaf(r58, r58, r56 * r56);
    WriteSum3<float, float>((float *)inout_shared, r9, r61, r64);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r64 = fmaf(r34, r65, r52 * r55);
    r52 = fmaf(r52, r56, r34 * r58);
    r56 = fmaf(r55, r56, r65 * r58);
    WriteSum3<float, float>((float *)inout_shared, r64, r52, r56);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
    float *pixel, unsigned int pixel_num_alloc, float *pose,
    unsigned int pose_num_alloc, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc, float *principal_point,
    unsigned int principal_point_num_alloc, float *out_res,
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
  OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel<<<
      n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, point, point_num_alloc,
      point_indices, pixel, pixel_num_alloc, pose, pose_num_alloc,
      focal_and_extra, focal_and_extra_num_alloc, principal_point,
      principal_point_num_alloc, out_res, out_res_num_alloc, out_rTr,
      out_point_njtr, out_point_njtr_num_alloc, out_point_precond_diag,
      out_point_precond_diag_num_alloc, out_point_precond_tril,
      out_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar