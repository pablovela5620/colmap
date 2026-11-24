#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_pinhole_rig_split_fixed_pose_fixed_principal_point_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeRigSplitFixedPoseFixedPrincipalPointJtjnjtrDirectKernel(
        float *sensor_from_rig_njtr,
        unsigned int sensor_from_rig_njtr_num_alloc,
        SharedIndex *sensor_from_rig_njtr_indices, float *sensor_from_rig_jac,
        unsigned int sensor_from_rig_jac_num_alloc, float *focal_njtr,
        unsigned int focal_njtr_num_alloc, SharedIndex *focal_njtr_indices,
        float *focal_jac, unsigned int focal_jac_num_alloc, float *point_njtr,
        unsigned int point_njtr_num_alloc, SharedIndex *point_njtr_indices,
        float *point_jac, unsigned int point_jac_num_alloc,
        float *const out_sensor_from_rig_njtr,
        unsigned int out_sensor_from_rig_njtr_num_alloc,
        float *const out_focal_njtr, unsigned int out_focal_njtr_num_alloc,
        float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

  __shared__ SharedIndex sensor_from_rig_njtr_indices_loc[1024];
  sensor_from_rig_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? sensor_from_rig_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ SharedIndex focal_njtr_indices_loc[1024];
  focal_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? focal_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ SharedIndex point_njtr_indices_loc[1024];
  point_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? point_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         0 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r0, r1, r2, r3);
  };
  LoadShared<2, float, float>(focal_njtr, 0 * focal_njtr_num_alloc,
                              focal_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_njtr_indices_loc[threadIdx.x].target, r4, r5);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(focal_jac, 0 * focal_jac_num_alloc,
                                         global_thread_idx, r6, r7);
    r5 = r5 * r7;
  };
  LoadShared<3, float, float>(point_njtr, 0 * point_njtr_num_alloc,
                              point_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_njtr_indices_loc[threadIdx.x].target, r8, r9, r10);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(point_jac, 4 * point_jac_num_alloc,
                                         global_thread_idx, r11, r12);
    ReadIdx4<1024, float, float, float4>(point_jac, 0 * point_jac_num_alloc,
                                         global_thread_idx, r13, r14, r15, r16);
    r17 = fmaf(r9, r16, r10 * r12);
    r17 = fmaf(r8, r14, r17);
    r18 = r5 + r17;
    r4 = r4 * r6;
    r9 = fmaf(r9, r15, r10 * r11);
    r9 = fmaf(r8, r13, r9);
    r8 = r4 + r9;
    r10 = fmaf(r0, r8, r1 * r18);
    r19 = fmaf(r2, r8, r3 * r18);
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         4 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r20, r21, r22, r23);
    r24 = fmaf(r20, r8, r21 * r18);
    r25 = r22 * r8;
    WriteSum4<float, float>((float *)inout_shared, r10, r19, r24, r25);
  };
  FlushSumShared<4, float>(
      out_sensor_from_rig_njtr, 0 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r25 = r23 * r18;
    ReadIdx2<1024, float, float, float2>(sensor_from_rig_jac,
                                         8 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r24, r19);
    r8 = fmaf(r24, r8, r19 * r18);
    WriteSum2<float, float>((float *)inout_shared, r25, r8);
  };
  FlushSumShared<2, float>(
      out_sensor_from_rig_njtr, 4 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  LoadShared<2, float, float>(
      sensor_from_rig_njtr, 4 * sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       sensor_from_rig_njtr_indices_loc[threadIdx.x].target, r8,
                       r25);
  };
  __syncthreads();
  LoadShared<4, float, float>(
      sensor_from_rig_njtr, 0 * sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_njtr_indices_loc[threadIdx.x].target,
                       r18, r10, r26, r27);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r0 = fmaf(r18, r0, r25 * r24);
    r0 = fmaf(r26, r20, r0);
    r0 = fmaf(r10, r2, r0);
    r0 = fmaf(r27, r22, r0);
    r9 = r0 + r9;
    r9 = r6 * r9;
    r3 = fmaf(r10, r3, r25 * r19);
    r3 = fmaf(r26, r21, r3);
    r3 = fmaf(r18, r1, r3);
    r3 = fmaf(r8, r23, r3);
    r17 = r3 + r17;
    r17 = r7 * r17;
    WriteSum2<float, float>((float *)inout_shared, r9, r17);
  };
  FlushSumShared<2, float>(out_focal_njtr, 0 * out_focal_njtr_num_alloc,
                           focal_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r0 = r4 + r0;
    r3 = r5 + r3;
    r14 = fmaf(r14, r3, r13 * r0);
    r16 = fmaf(r16, r3, r15 * r0);
    r3 = fmaf(r12, r3, r11 * r0);
    WriteSum3<float, float>((float *)inout_shared, r14, r16, r3);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_njtr_indices_loc, (float *)inout_shared);
}

void PinholeRigSplitFixedPoseFixedPrincipalPointJtjnjtrDirect(
    float *sensor_from_rig_njtr, unsigned int sensor_from_rig_njtr_num_alloc,
    SharedIndex *sensor_from_rig_njtr_indices, float *sensor_from_rig_jac,
    unsigned int sensor_from_rig_jac_num_alloc, float *focal_njtr,
    unsigned int focal_njtr_num_alloc, SharedIndex *focal_njtr_indices,
    float *focal_jac, unsigned int focal_jac_num_alloc, float *point_njtr,
    unsigned int point_njtr_num_alloc, SharedIndex *point_njtr_indices,
    float *point_jac, unsigned int point_jac_num_alloc,
    float *const out_sensor_from_rig_njtr,
    unsigned int out_sensor_from_rig_njtr_num_alloc,
    float *const out_focal_njtr, unsigned int out_focal_njtr_num_alloc,
    float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  PinholeRigSplitFixedPoseFixedPrincipalPointJtjnjtrDirectKernel<<<n_blocks,
                                                                   1024>>>(
      sensor_from_rig_njtr, sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices, sensor_from_rig_jac,
      sensor_from_rig_jac_num_alloc, focal_njtr, focal_njtr_num_alloc,
      focal_njtr_indices, focal_jac, focal_jac_num_alloc, point_njtr,
      point_njtr_num_alloc, point_njtr_indices, point_jac, point_jac_num_alloc,
      out_sensor_from_rig_njtr, out_sensor_from_rig_njtr_num_alloc,
      out_focal_njtr, out_focal_njtr_num_alloc, out_point_njtr,
      out_point_njtr_num_alloc, problem_size);
}

} // namespace caspar