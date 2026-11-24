#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_pinhole_rig_split_fixed_focal_fixed_principal_point_fixed_point_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeRigSplitFixedFocalFixedPrincipalPointFixedPointJtjnjtrDirectKernel(
        float *pose_njtr, unsigned int pose_njtr_num_alloc,
        SharedIndex *pose_njtr_indices, float *pose_jac,
        unsigned int pose_jac_num_alloc, float *sensor_from_rig_njtr,
        unsigned int sensor_from_rig_njtr_num_alloc,
        SharedIndex *sensor_from_rig_njtr_indices, float *sensor_from_rig_jac,
        unsigned int sensor_from_rig_jac_num_alloc, float *const out_pose_njtr,
        unsigned int out_pose_njtr_num_alloc,
        float *const out_sensor_from_rig_njtr,
        unsigned int out_sensor_from_rig_njtr_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

  __shared__ SharedIndex pose_njtr_indices_loc[1024];
  pose_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? pose_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ SharedIndex sensor_from_rig_njtr_indices_loc[1024];
  sensor_from_rig_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? sensor_from_rig_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(pose_jac, 0 * pose_jac_num_alloc,
                                         global_thread_idx, r0, r1, r2, r3);
  };
  LoadShared<2, float, float>(
      sensor_from_rig_njtr, 4 * sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       sensor_from_rig_njtr_indices_loc[threadIdx.x].target, r4,
                       r5);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(sensor_from_rig_jac,
                                         8 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r6, r7);
  };
  LoadShared<4, float, float>(
      sensor_from_rig_njtr, 0 * sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_njtr_indices_loc[threadIdx.x].target, r8,
                       r9, r10, r11);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         0 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r12, r13, r14, r15);
    r16 = fmaf(r8, r12, r5 * r6);
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         4 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r17, r18, r19, r20);
    r16 = fmaf(r10, r17, r16);
    r16 = fmaf(r9, r14, r16);
    r16 = fmaf(r11, r19, r16);
    r9 = fmaf(r9, r15, r5 * r7);
    r9 = fmaf(r10, r18, r9);
    r9 = fmaf(r8, r13, r9);
    r9 = fmaf(r4, r20, r9);
    r4 = fmaf(r1, r9, r0 * r16);
    r8 = fmaf(r3, r9, r2 * r16);
    ReadIdx4<1024, float, float, float4>(pose_jac, 4 * pose_jac_num_alloc,
                                         global_thread_idx, r10, r5, r11, r21);
    r22 = fmaf(r5, r9, r10 * r16);
    r23 = fmaf(r21, r9, r11 * r16);
    WriteSum4<float, float>((float *)inout_shared, r4, r8, r22, r23);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(pose_jac, 8 * pose_jac_num_alloc,
                                         global_thread_idx, r23, r22, r8, r4);
    r24 = fmaf(r22, r9, r23 * r16);
    r16 = fmaf(r8, r16, r4 * r9);
    WriteSum2<float, float>((float *)inout_shared, r24, r16);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_njtr_indices_loc, (float *)inout_shared);
  LoadShared<2, float, float>(pose_njtr, 4 * pose_njtr_num_alloc,
                              pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       pose_njtr_indices_loc[threadIdx.x].target, r16, r24);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r23 = fmaf(r16, r23, r24 * r8);
  };
  LoadShared<4, float, float>(pose_njtr, 0 * pose_njtr_num_alloc,
                              pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_njtr_indices_loc[threadIdx.x].target, r8, r9, r25,
                       r26);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r23 = fmaf(r25, r10, r23);
    r23 = fmaf(r26, r11, r23);
    r23 = fmaf(r8, r0, r23);
    r23 = fmaf(r9, r2, r23);
    r21 = fmaf(r26, r21, r24 * r4);
    r21 = fmaf(r25, r5, r21);
    r21 = fmaf(r8, r1, r21);
    r21 = fmaf(r9, r3, r21);
    r21 = fmaf(r16, r22, r21);
    r13 = fmaf(r13, r21, r12 * r23);
    r15 = fmaf(r15, r21, r14 * r23);
    r18 = fmaf(r18, r21, r17 * r23);
    r19 = r19 * r23;
    WriteSum4<float, float>((float *)inout_shared, r13, r15, r18, r19);
  };
  FlushSumShared<4, float>(
      out_sensor_from_rig_njtr, 0 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r20 = r20 * r21;
    r23 = fmaf(r6, r23, r7 * r21);
    WriteSum2<float, float>((float *)inout_shared, r20, r23);
  };
  FlushSumShared<2, float>(
      out_sensor_from_rig_njtr, 4 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
}

void PinholeRigSplitFixedFocalFixedPrincipalPointFixedPointJtjnjtrDirect(
    float *pose_njtr, unsigned int pose_njtr_num_alloc,
    SharedIndex *pose_njtr_indices, float *pose_jac,
    unsigned int pose_jac_num_alloc, float *sensor_from_rig_njtr,
    unsigned int sensor_from_rig_njtr_num_alloc,
    SharedIndex *sensor_from_rig_njtr_indices, float *sensor_from_rig_jac,
    unsigned int sensor_from_rig_jac_num_alloc, float *const out_pose_njtr,
    unsigned int out_pose_njtr_num_alloc, float *const out_sensor_from_rig_njtr,
    unsigned int out_sensor_from_rig_njtr_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  PinholeRigSplitFixedFocalFixedPrincipalPointFixedPointJtjnjtrDirectKernel<<<
      n_blocks, 1024>>>(pose_njtr, pose_njtr_num_alloc, pose_njtr_indices,
                        pose_jac, pose_jac_num_alloc, sensor_from_rig_njtr,
                        sensor_from_rig_njtr_num_alloc,
                        sensor_from_rig_njtr_indices, sensor_from_rig_jac,
                        sensor_from_rig_jac_num_alloc, out_pose_njtr,
                        out_pose_njtr_num_alloc, out_sensor_from_rig_njtr,
                        out_sensor_from_rig_njtr_num_alloc, problem_size);
}

} // namespace caspar