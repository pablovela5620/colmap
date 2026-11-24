#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_rig_split_fixed_pose_fixed_principal_point_fixed_point_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointJtjnjtrDirectKernel(
        float *sensor_from_rig_njtr,
        unsigned int sensor_from_rig_njtr_num_alloc,
        SharedIndex *sensor_from_rig_njtr_indices, float *sensor_from_rig_jac,
        unsigned int sensor_from_rig_jac_num_alloc, float *focal_and_extra_njtr,
        unsigned int focal_and_extra_njtr_num_alloc,
        SharedIndex *focal_and_extra_njtr_indices, float *focal_and_extra_jac,
        unsigned int focal_and_extra_jac_num_alloc,
        float *const out_sensor_from_rig_njtr,
        unsigned int out_sensor_from_rig_njtr_num_alloc,
        float *const out_focal_and_extra_njtr,
        unsigned int out_focal_and_extra_njtr_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

  __shared__ SharedIndex sensor_from_rig_njtr_indices_loc[1024];
  sensor_from_rig_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? sensor_from_rig_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ SharedIndex focal_and_extra_njtr_indices_loc[1024];
  focal_and_extra_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? focal_and_extra_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         0 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r0, r1, r2, r3);
  };
  LoadShared<2, float, float>(
      focal_and_extra_njtr, 0 * focal_and_extra_njtr_num_alloc,
      focal_and_extra_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_and_extra_njtr_indices_loc[threadIdx.x].target, r4,
                       r5);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(focal_and_extra_jac,
                                         0 * focal_and_extra_jac_num_alloc,
                                         global_thread_idx, r6, r7, r8, r9);
    r10 = fmaf(r5, r9, r4 * r7);
    r5 = fmaf(r5, r8, r4 * r6);
    r4 = fmaf(r0, r5, r1 * r10);
    r11 = fmaf(r2, r5, r3 * r10);
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         4 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r12, r13, r14, r15);
    r16 = fmaf(r12, r5, r13 * r10);
    r17 = fmaf(r14, r5, r15 * r10);
    WriteSum4<float, float>((float *)inout_shared, r4, r11, r16, r17);
  };
  FlushSumShared<4, float>(
      out_sensor_from_rig_njtr, 0 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig_jac,
                                         8 * sensor_from_rig_jac_num_alloc,
                                         global_thread_idx, r17, r16, r11, r4);
    r18 = fmaf(r17, r5, r16 * r10);
    r10 = fmaf(r4, r10, r11 * r5);
    WriteSum2<float, float>((float *)inout_shared, r18, r10);
  };
  FlushSumShared<2, float>(
      out_sensor_from_rig_njtr, 4 * out_sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  LoadShared<2, float, float>(
      sensor_from_rig_njtr, 4 * sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       sensor_from_rig_njtr_indices_loc[threadIdx.x].target,
                       r10, r18);
  };
  __syncthreads();
  LoadShared<4, float, float>(
      sensor_from_rig_njtr, 0 * sensor_from_rig_njtr_num_alloc,
      sensor_from_rig_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_njtr_indices_loc[threadIdx.x].target, r5,
                       r19, r20, r21);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r3 = fmaf(r19, r3, r18 * r4);
    r3 = fmaf(r20, r13, r3);
    r3 = fmaf(r5, r1, r3);
    r3 = fmaf(r10, r16, r3);
    r3 = fmaf(r21, r15, r3);
    r0 = fmaf(r5, r0, r18 * r11);
    r0 = fmaf(r20, r12, r0);
    r0 = fmaf(r19, r2, r0);
    r0 = fmaf(r21, r14, r0);
    r0 = fmaf(r10, r17, r0);
    r6 = fmaf(r6, r0, r7 * r3);
    r0 = fmaf(r8, r0, r9 * r3);
    WriteSum2<float, float>((float *)inout_shared, r6, r0);
  };
  FlushSumShared<2, float>(
      out_focal_and_extra_njtr, 0 * out_focal_and_extra_njtr_num_alloc,
      focal_and_extra_njtr_indices_loc, (float *)inout_shared);
}

void SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointJtjnjtrDirect(
    float *sensor_from_rig_njtr, unsigned int sensor_from_rig_njtr_num_alloc,
    SharedIndex *sensor_from_rig_njtr_indices, float *sensor_from_rig_jac,
    unsigned int sensor_from_rig_jac_num_alloc, float *focal_and_extra_njtr,
    unsigned int focal_and_extra_njtr_num_alloc,
    SharedIndex *focal_and_extra_njtr_indices, float *focal_and_extra_jac,
    unsigned int focal_and_extra_jac_num_alloc,
    float *const out_sensor_from_rig_njtr,
    unsigned int out_sensor_from_rig_njtr_num_alloc,
    float *const out_focal_and_extra_njtr,
    unsigned int out_focal_and_extra_njtr_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointJtjnjtrDirectKernel<<<
      n_blocks, 1024>>>(sensor_from_rig_njtr, sensor_from_rig_njtr_num_alloc,
                        sensor_from_rig_njtr_indices, sensor_from_rig_jac,
                        sensor_from_rig_jac_num_alloc, focal_and_extra_njtr,
                        focal_and_extra_njtr_num_alloc,
                        focal_and_extra_njtr_indices, focal_and_extra_jac,
                        focal_and_extra_jac_num_alloc, out_sensor_from_rig_njtr,
                        out_sensor_from_rig_njtr_num_alloc,
                        out_focal_and_extra_njtr,
                        out_focal_and_extra_njtr_num_alloc, problem_size);
}

} // namespace caspar