#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_opencv_fisheye_fixed_pose_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpencvFisheyeFixedPoseFixedPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *calib, unsigned int calib_num_alloc, SharedIndex *calib_indices,
        float *pixel, unsigned int pixel_num_alloc, float *pose,
        unsigned int pose_num_alloc, float *point, unsigned int point_num_alloc,
        float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
        float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
        float *const out_calib_precond_diag,
        unsigned int out_calib_precond_diag_num_alloc,
        float *const out_calib_precond_tril,
        unsigned int out_calib_precond_tril_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

  __shared__ SharedIndex calib_indices_loc[1024];
  calib_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? calib_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ float out_rTr_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46;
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
    ReadIdx4<1024, float, float, float4>(sensor_from_rig,
                                         0 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r15, r16, r17, r18);
    ReadIdx4<1024, float, float, float4>(pose, 0 * pose_num_alloc,
                                         global_thread_idx, r19, r20, r21, r22);
    r23 = fmaf(r15, r20, r18 * r21);
    r24 = r16 * r19;
    r23 = fmaf(r6, r24, r23);
    r23 = fmaf(r17, r22, r23);
    r24 = r23 * r23;
    r24 = r14 * r24;
    r25 = r13 + r24;
    r26 = r15 * r21;
    r26 = fmaf(r6, r26, r18 * r20);
    r26 = fmaf(r16, r22, r26);
    r26 = fmaf(r17, r19, r26);
    r27 = r14 * r26;
    r27 = r27 * r26;
    r25 = r25 + r27;
    r25 = fmaf(r10, r25, r7);
    r7 = fmaf(r15, r22, r18 * r19);
    r28 = r17 * r20;
    r7 = fmaf(r6, r28, r7);
    r7 = fmaf(r16, r21, r7);
    r28 = 2.00000000000000000e+00;
    r29 = r28 * r26;
    r30 = r7 * r29;
    r31 = fmaf(r16, r20, r15 * r19);
    r31 = fmaf(r17, r21, r31);
    r31 = fmaf(r6, r31, r18 * r22);
    r22 = r14 * r31;
    r32 = fmaf(r23, r22, r30);
    r33 = r23 * r28;
    r33 = r33 * r7;
    r34 = fmaf(r31, r29, r33);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r35, r36, r37);
    r38 = r15 * r17;
    r38 = r38 * r28;
    r39 = r16 * r18;
    r40 = fmaf(r28, r39, r38);
    r41 = r17 * r18;
    r42 = r15 * r16;
    r42 = r42 * r28;
    r41 = fmaf(r14, r41, r42);
    r43 = r17 * r17;
    r43 = r14 * r43;
    r44 = r16 * r16;
    r44 = fmaf(r14, r44, r13);
    r45 = r43 + r44;
    r25 = fmaf(r11, r32, r25);
    r25 = fmaf(r12, r34, r25);
    r25 = fmaf(r37, r40, r25);
    r25 = fmaf(r36, r41, r25);
    r25 = fmaf(r35, r45, r25);
    r45 = r25 * r25;
    r41 = fmaf(r25, r25, r2);
    r40 = r23 * r28;
    r40 = fmaf(r31, r40, r30);
    r40 = fmaf(r10, r40, r8);
    r8 = r17 * r18;
    r8 = fmaf(r28, r8, r42);
    r43 = r13 + r43;
    r42 = r15 * r15;
    r42 = r14 * r42;
    r43 = r43 + r42;
    r30 = r16 * r17;
    r30 = r30 * r28;
    r34 = r15 * r18;
    r34 = fmaf(r14, r34, r30);
    r29 = r23 * r29;
    r32 = fmaf(r7, r22, r29);
    r24 = r13 + r24;
    r46 = r7 * r7;
    r46 = r14 * r46;
    r24 = r24 + r46;
    r40 = fmaf(r35, r8, r40);
    r40 = fmaf(r36, r43, r40);
    r40 = fmaf(r37, r34, r40);
    r40 = fmaf(r12, r32, r40);
    r40 = fmaf(r11, r24, r40);
    r22 = fmaf(r26, r22, r33);
    r22 = fmaf(r10, r22, r9);
    r39 = fmaf(r14, r39, r38);
    r44 = r42 + r44;
    r42 = r15 * r18;
    r42 = fmaf(r28, r42, r30);
    r30 = r28 * r7;
    r30 = fmaf(r31, r30, r29);
    r27 = r13 + r27;
    r27 = r27 + r46;
    r22 = fmaf(r35, r39, r22);
    r22 = fmaf(r37, r44, r22);
    r22 = fmaf(r36, r42, r22);
    r22 = fmaf(r11, r30, r22);
    r22 = fmaf(r12, r27, r22);
    r41 = fmaf(r40, r40, r41);
    r41 = fmaf(r22, r22, r41);
    r27 = 1.0 / r41;
    r45 = fmaf(r27, r45, r2);
    r12 = r40 * r40;
    r45 = fmaf(r27, r12, r45);
    r12 = sqrtf(r45);
    r41 = rsqrtf(r41);
    r22 = r22 * r41;
    r2 = copysignf(r2, r22);
    r22 = r2 + r22;
    r22 = atan2f(r12, r22);
    r12 = r22 * r22;
  };
  LoadShared<4, float, float>(calib, 0 * calib_num_alloc, calib_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       calib_indices_loc[threadIdx.x].target, r2, r30, r11,
                       r42);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r1 = fmaf(r1, r12, r0);
    r1 = fmaf(r1, r12, r42);
    r1 = fmaf(r1, r12, r11);
    r1 = fmaf(r1, r12, r13);
    r11 = r22 * r1;
    r42 = rsqrtf(r45);
    r41 = r42 * r41;
    r42 = r2 * r25;
    r11 = r11 * r41;
    r4 = fmaf(r42, r11, r4);
    r5 = fmaf(r5, r6, r3);
    r3 = r22 * r1;
    r11 = r30 * r40;
    r3 = r3 * r41;
    r5 = fmaf(r11, r3, r5);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r4, r5);
    r3 = fmaf(r5, r5, r4 * r4);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r3 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r3 = r25 * r22;
    r0 = r6 * r41;
    r3 = r3 * r1;
    r3 = r3 * r4;
    r3 = r3 * r0;
    r36 = r40 * r22;
    r44 = r5 * r0;
    r36 = r36 * r1;
    r36 = r36 * r44;
    r37 = r22 * r12;
    r44 = r11 * r44;
    r39 = r4 * r42;
    r39 = r39 * r0;
    r0 = fmaf(r37, r39, r37 * r44);
    r35 = r12 * r12;
    r46 = r22 * r35;
    r29 = fmaf(r46, r39, r46 * r44);
    WriteSum4<float, float>((float *)inout_shared, r3, r36, r0, r29);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r4 = r6 * r4;
    r5 = r6 * r5;
    r6 = r37 * r37;
    r29 = r22 * r6;
    r0 = fmaf(r29, r39, r29 * r44);
    r36 = r35 * r35;
    r3 = r22 * r36;
    r39 = fmaf(r3, r39, r3 * r44);
    WriteSum4<float, float>((float *)inout_shared, r0, r39, r4, r5);
  };
  FlushSumShared<4, float>(out_calib_njtr, 4 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r5 = r25 * r25;
    r45 = 1.0 / r45;
    r45 = r27 * r45;
    r12 = r12 * r45;
    r27 = r1 * r1;
    r12 = r12 * r27;
    r5 = r5 * r12;
    r27 = r40 * r40;
    r27 = r27 * r12;
    r12 = r25 * r45;
    r12 = r12 * r42;
    r2 = r2 * r12;
    r45 = r40 * r45;
    r45 = r45 * r11;
    r30 = r30 * r45;
    r4 = fmaf(r6, r30, r6 * r2);
    r39 = r46 * r46;
    r0 = fmaf(r39, r30, r39 * r2);
    WriteSum4<float, float>((float *)inout_shared, r5, r27, r4, r0);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r4 = r29 * r29;
    r4 = fmaf(r4, r30, r4 * r2);
    r27 = r3 * r3;
    r27 = fmaf(r30, r27, r2 * r27);
    WriteSum4<float, float>((float *)inout_shared, r4, r27, r13, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           4 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = 0.00000000000000000e+00;
    r27 = r1 * r35;
    r27 = r27 * r12;
    r5 = r1 * r6;
    r5 = r5 * r12;
    r44 = r1 * r36;
    r44 = r44 * r12;
    WriteSum4<float, float>((float *)inout_shared, r13, r27, r5, r44);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r44 = r1 * r39;
    r44 = r44 * r12;
    r12 = r25 * r22;
    r12 = r12 * r1;
    r12 = r12 * r41;
    r35 = r1 * r35;
    r35 = r35 * r45;
    WriteSum4<float, float>((float *)inout_shared, r44, r12, r13, r35);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r35 = r1 * r6;
    r35 = r35 * r45;
    r12 = r1 * r36;
    r12 = r12 * r45;
    r39 = r1 * r39;
    r39 = r39 * r45;
    WriteSum4<float, float>((float *)inout_shared, r35, r12, r39, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           8 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r39 = r40 * r22;
    r39 = r39 * r1;
    r39 = r39 * r41;
    r12 = fmaf(r36, r30, r36 * r2);
    r6 = r6 * r6;
    r6 = fmaf(r6, r30, r6 * r2);
    WriteSum4<float, float>((float *)inout_shared, r39, r12, r0, r6);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           12 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r0 = r37 * r41;
    r0 = r0 * r42;
    r37 = r37 * r41;
    r37 = r37 * r11;
    WriteSum4<float, float>((float *)inout_shared, r0, r37, r6, r4);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           16 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r4 = r46 * r41;
    r4 = r4 * r42;
    r46 = r46 * r41;
    r46 = r46 * r11;
    r6 = r29 * r41;
    r6 = r6 * r42;
    r36 = r36 * r36;
    r36 = fmaf(r30, r36, r2 * r36);
    WriteSum4<float, float>((float *)inout_shared, r4, r46, r36, r6);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           20 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r29 = r29 * r41;
    r29 = r29 * r11;
    r6 = r3 * r41;
    r6 = r6 * r42;
    r41 = r3 * r41;
    r41 = r41 * r11;
    WriteSum4<float, float>((float *)inout_shared, r29, r6, r41, r13);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           24 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void OpencvFisheyeFixedPoseFixedPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *calib, unsigned int calib_num_alloc, SharedIndex *calib_indices,
    float *pixel, unsigned int pixel_num_alloc, float *pose,
    unsigned int pose_num_alloc, float *point, unsigned int point_num_alloc,
    float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
    float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
    float *const out_calib_precond_diag,
    unsigned int out_calib_precond_diag_num_alloc,
    float *const out_calib_precond_tril,
    unsigned int out_calib_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpencvFisheyeFixedPoseFixedPointResJacFirstKernel<<<n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, calib, calib_num_alloc,
      calib_indices, pixel, pixel_num_alloc, pose, pose_num_alloc, point,
      point_num_alloc, out_res, out_res_num_alloc, out_rTr, out_calib_njtr,
      out_calib_njtr_num_alloc, out_calib_precond_diag,
      out_calib_precond_diag_num_alloc, out_calib_precond_tril,
      out_calib_precond_tril_num_alloc, problem_size);
}

} // namespace caspar