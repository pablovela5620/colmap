#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_OpenCVFisheyeCalib_alpha_numerator_denominator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    OpenCVFisheyeCalibAlphaNumeratorDenominatorKernel(
        float *OpenCVFisheyeCalib_p_kp1,
        unsigned int OpenCVFisheyeCalib_p_kp1_num_alloc,
        float *OpenCVFisheyeCalib_r_k,
        unsigned int OpenCVFisheyeCalib_r_k_num_alloc,
        float *OpenCVFisheyeCalib_w,
        unsigned int OpenCVFisheyeCalib_w_num_alloc,
        float *const OpenCVFisheyeCalib_total_ag,
        float *const OpenCVFisheyeCalib_total_ac, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[128];

  __shared__ float OpenCVFisheyeCalib_total_ag_local[1];

  __shared__ float OpenCVFisheyeCalib_total_ac_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(OpenCVFisheyeCalib_p_kp1,
                                         0 * OpenCVFisheyeCalib_p_kp1_num_alloc,
                                         global_thread_idx, r0, r1, r2, r3);
    ReadIdx4<1024, float, float, float4>(OpenCVFisheyeCalib_r_k,
                                         0 * OpenCVFisheyeCalib_r_k_num_alloc,
                                         global_thread_idx, r4, r5, r6, r7);
    r6 = fmaf(r2, r6, r3 * r7);
    ReadIdx4<1024, float, float, float4>(OpenCVFisheyeCalib_p_kp1,
                                         4 * OpenCVFisheyeCalib_p_kp1_num_alloc,
                                         global_thread_idx, r7, r8, r9, r10);
    ReadIdx4<1024, float, float, float4>(OpenCVFisheyeCalib_r_k,
                                         4 * OpenCVFisheyeCalib_r_k_num_alloc,
                                         global_thread_idx, r11, r12, r13, r14);
    r6 = fmaf(r7, r11, r6);
    r6 = fmaf(r0, r4, r6);
    r6 = fmaf(r1, r5, r6);
    r6 = fmaf(r9, r13, r6);
    r6 = fmaf(r8, r12, r6);
    r6 = fmaf(r10, r14, r6);
  };
  SumStore<float>(
      OpenCVFisheyeCalib_total_ag_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r6 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(OpenCVFisheyeCalib_w,
                                         0 * OpenCVFisheyeCalib_w_num_alloc,
                                         global_thread_idx, r6, r14, r12, r13);
    ReadIdx4<1024, float, float, float4>(OpenCVFisheyeCalib_w,
                                         4 * OpenCVFisheyeCalib_w_num_alloc,
                                         global_thread_idx, r5, r4, r11, r15);
    r15 = fmaf(r10, r15, r2 * r12);
    r15 = fmaf(r7, r5, r15);
    r15 = fmaf(r8, r4, r15);
    r15 = fmaf(r9, r11, r15);
    r15 = fmaf(r3, r13, r15);
    r15 = fmaf(r0, r6, r15);
    r15 = fmaf(r1, r14, r15);
  };
  SumStore<float>(
      OpenCVFisheyeCalib_total_ac_local, (float *)inout_shared, 0,
      global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r15 : static_cast<float>(0)));
  SumFlushFinal<float>(OpenCVFisheyeCalib_total_ag_local,
                       OpenCVFisheyeCalib_total_ag, 1);
  SumFlushFinal<float>(OpenCVFisheyeCalib_total_ac_local,
                       OpenCVFisheyeCalib_total_ac, 1);
}

void OpenCVFisheyeCalibAlphaNumeratorDenominator(
    float *OpenCVFisheyeCalib_p_kp1,
    unsigned int OpenCVFisheyeCalib_p_kp1_num_alloc,
    float *OpenCVFisheyeCalib_r_k,
    unsigned int OpenCVFisheyeCalib_r_k_num_alloc, float *OpenCVFisheyeCalib_w,
    unsigned int OpenCVFisheyeCalib_w_num_alloc,
    float *const OpenCVFisheyeCalib_total_ag,
    float *const OpenCVFisheyeCalib_total_ac, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  OpenCVFisheyeCalibAlphaNumeratorDenominatorKernel<<<n_blocks, 1024>>>(
      OpenCVFisheyeCalib_p_kp1, OpenCVFisheyeCalib_p_kp1_num_alloc,
      OpenCVFisheyeCalib_r_k, OpenCVFisheyeCalib_r_k_num_alloc,
      OpenCVFisheyeCalib_w, OpenCVFisheyeCalib_w_num_alloc,
      OpenCVFisheyeCalib_total_ag, OpenCVFisheyeCalib_total_ac, problem_size);
}

} // namespace caspar