#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_full_opencv_split_fixed_focal_and_extra_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    FullOpencvSplitFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
        float *principal_point, unsigned int principal_point_num_alloc,
        float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
        float *pixel, unsigned int pixel_num_alloc, float *out_res,
        unsigned int out_res_num_alloc, float *const out_rTr,
        float *out_pose_jac, unsigned int out_pose_jac_num_alloc,
        float *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
        float *const out_pose_precond_diag,
        unsigned int out_pose_precond_diag_num_alloc,
        float *const out_pose_precond_tril,
        unsigned int out_pose_precond_tril_num_alloc, float *out_point_jac,
        unsigned int out_point_jac_num_alloc, float *const out_point_njtr,
        unsigned int out_point_njtr_num_alloc,
        float *const out_point_precond_diag,
        unsigned int out_point_precond_diag_num_alloc,
        float *const out_point_precond_tril,
        unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

  __shared__ SharedIndex pose_indices_loc[1024];
  pose_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? pose_indices[global_thread_idx]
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
      r117;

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
  };
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r17, r18, r19,
                       r20);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig,
                                         0 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r21, r22, r23, r24);
    r25 = fmaf(r20, r21, r17 * r24);
    r26 = r18 * r23;
    r27 = -1.00000000000000000e+00;
    r25 = fmaf(r27, r26, r25);
    r25 = fmaf(r19, r22, r25);
    r26 = r16 * r25;
    r28 = r20 * r22;
    r29 = fmaf(r18, r24, r28);
    r30 = r17 * r23;
    r31 = r19 * r21;
    r29 = r29 + r30;
    r29 = fmaf(r27, r31, r29);
    r26 = r26 * r29;
    r32 = fmaf(r18, r21, r19 * r24);
    r33 = r17 * r22;
    r32 = fmaf(r27, r33, r32);
    r32 = fmaf(r20, r23, r32);
    r33 = r16 * r32;
    r34 = fmaf(r18, r22, r17 * r21);
    r34 = fmaf(r19, r23, r34);
    r34 = fmaf(r27, r34, r20 * r24);
    r33 = fmaf(r34, r33, r26);
    r11 = fmaf(r13, r33, r11);
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r35, r36, r37);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r38 = r21 * r22;
    r38 = r38 * r16;
    r39 = r23 * r24;
    r39 = fmaf(r16, r39, r38);
    r40 = r21 * r21;
    r41 = -2.00000000000000000e+00;
    r40 = r40 * r41;
    r42 = 1.00000000000000000e+00;
    r43 = r23 * r23;
    r43 = fmaf(r41, r43, r42);
    r44 = r40 + r43;
    r45 = r22 * r23;
    r45 = r45 * r16;
    r46 = r21 * r24;
    r46 = fmaf(r41, r46, r45);
    r47 = r16 * r32;
    r47 = r47 * r29;
    r48 = r41 * r34;
    r49 = fmaf(r25, r48, r47);
    r50 = r32 * r32;
    r50 = r50 * r41;
    r51 = r42 + r50;
    r52 = r25 * r25;
    r52 = r52 * r41;
    r51 = r51 + r52;
    r11 = fmaf(r35, r39, r11);
    r11 = fmaf(r36, r44, r11);
    r11 = fmaf(r37, r46, r11);
    r11 = fmaf(r15, r49, r11);
    r11 = fmaf(r14, r51, r11);
    r53 = r11 * r11;
    r54 = 9.99999999999999955e-07;
    r55 = r16 * r32;
    r55 = r55 * r25;
    r56 = fmaf(r29, r48, r55);
    r12 = fmaf(r13, r56, r12);
    r57 = r21 * r23;
    r57 = r57 * r16;
    r58 = r22 * r24;
    r58 = fmaf(r41, r58, r57);
    r59 = r22 * r22;
    r59 = r59 * r41;
    r60 = r42 + r59;
    r60 = r60 + r40;
    r40 = r21 * r24;
    r40 = fmaf(r16, r40, r45);
    r45 = r16 * r25;
    r45 = fmaf(r34, r45, r47);
    r47 = r41 * r29;
    r47 = r47 * r29;
    r61 = r42 + r47;
    r61 = r61 + r52;
    r12 = fmaf(r35, r58, r12);
    r12 = fmaf(r37, r60, r12);
    r12 = fmaf(r36, r40, r12);
    r12 = fmaf(r14, r45, r12);
    r12 = fmaf(r15, r61, r12);
    r52 = copysign(1.0, r12);
    r52 = fmaf(r54, r52, r12);
    r54 = r52 * r52;
    r12 = 1.0 / r54;
    r53 = r53 * r12;
    r47 = r42 + r47;
    r47 = r47 + r50;
    r10 = fmaf(r13, r47, r10);
    r26 = fmaf(r32, r48, r26);
    r50 = r16 * r29;
    r50 = fmaf(r34, r50, r55);
    r55 = r22 * r24;
    r55 = fmaf(r16, r55, r57);
    r57 = r23 * r24;
    r57 = fmaf(r41, r57, r38);
    r43 = r59 + r43;
    r10 = fmaf(r14, r26, r10);
    r10 = fmaf(r15, r50, r10);
    r10 = fmaf(r37, r55, r10);
    r10 = fmaf(r36, r57, r10);
    r10 = fmaf(r35, r43, r10);
    r35 = r10 * r10;
    r36 = 3.00000000000000000e+00;
    r35 = r35 * r36;
    r35 = fmaf(r12, r35, r53);
    r37 = r10 * r10;
    r37 = r37 * r12;
    r53 = r37 + r53;
    r59 = fmaf(r9, r53, r42);
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         8 * focal_and_extra_num_alloc,
                                         global_thread_idx, r38, r62);
    r63 = r53 * r53;
    r64 = r62 * r53;
    r59 = fmaf(r63, r64, r59);
    r59 = fmaf(r38, r63, r59);
    r64 = 1.0 / r59;
    r42 = fmaf(r4, r53, r42);
    r65 = r8 * r53;
    r42 = fmaf(r63, r65, r42);
    r42 = fmaf(r5, r63, r42);
    r65 = 1.0 / r52;
    r66 = r42 * r65;
    r67 = r64 * r66;
    r35 = fmaf(r10, r67, r7 * r35);
    r68 = r6 * r11;
    r69 = r16 * r12;
    r70 = r10 * r69;
    r35 = fmaf(r70, r68, r35);
    r35 = fmaf(r2, r35, r0);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r0, r68);
    r35 = fmaf(r0, r27, r35);
    r0 = r11 * r11;
    r0 = r0 * r36;
    r0 = fmaf(r12, r0, r37);
    r37 = r7 * r70;
    r0 = fmaf(r11, r37, r6 * r0);
    r0 = fmaf(r11, r67, r0);
    r0 = fmaf(r3, r0, r1);
    r0 = fmaf(r68, r27, r0);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r35, r0);
    r68 = fmaf(r35, r35, r0 * r0);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r68 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r68 = 6.00000000000000000e+00;
    r1 = r10 * r68;
    r71 = r16 * r34;
    r72 = r18 * r21;
    r73 = 5.00000000000000000e-01;
    r74 = r17 * r22;
    r75 = -5.00000000000000000e-01;
    r74 = fmaf(r75, r74, r73 * r72);
    r72 = r20 * r23;
    r74 = fmaf(r73, r72, r74);
    r76 = r24 * r73;
    r74 = fmaf(r19, r76, r74);
    r72 = r17 * r24;
    r77 = r20 * r21;
    r77 = fmaf(r75, r77, r75 * r72);
    r72 = r19 * r22;
    r77 = fmaf(r75, r72, r77);
    r78 = r18 * r23;
    r77 = fmaf(r73, r78, r77);
    r78 = r29 * r77;
    r71 = fmaf(r16, r78, r74 * r71);
    r72 = r16 * r25;
    r79 = r18 * r75;
    r80 = fmaf(r73, r31, r24 * r79);
    r80 = fmaf(r75, r28, r80);
    r80 = fmaf(r75, r30, r80);
    r81 = r16 * r32;
    r82 = r17 * r21;
    r83 = r19 * r23;
    r83 = fmaf(r75, r83, r75 * r82);
    r83 = fmaf(r20, r76, r83);
    r83 = fmaf(r22, r79, r83);
    r81 = r81 * r83;
    r72 = fmaf(r80, r72, r81);
    r71 = r71 + r72;
    r82 = r16 * r29;
    r82 = r82 * r83;
    r84 = r16 * r25;
    r84 = r84 * r74;
    r85 = r82 + r84;
    r86 = r32 * r41;
    r85 = fmaf(r77, r86, r85);
    r85 = fmaf(r80, r48, r85);
    r85 = fmaf(r14, r85, r15 * r71);
    r71 = r29 * r74;
    r86 = -4.00000000000000000e+00;
    r71 = r71 * r86;
    r87 = r32 * r80;
    r88 = r86 * r87;
    r89 = r71 + r88;
    r85 = fmaf(r13, r89, r85);
    r1 = r1 * r85;
    r89 = r10 * r10;
    r90 = r16 * r29;
    r90 = r90 * r80;
    r91 = r16 * r32;
    r91 = fmaf(r74, r91, r90);
    r92 = r16 * r25;
    r92 = r92 * r77;
    r93 = r16 * r34;
    r93 = r93 * r83;
    r94 = r92 + r93;
    r95 = r91 + r94;
    r74 = fmaf(r74, r48, r41 * r78);
    r74 = r74 + r72;
    r74 = fmaf(r13, r74, r14 * r95);
    r95 = r25 * r83;
    r95 = r95 * r86;
    r71 = r95 + r71;
    r74 = fmaf(r15, r71, r74);
    r71 = -6.00000000000000000e+00;
    r54 = r52 * r54;
    r54 = 1.0 / r54;
    r89 = r89 * r74;
    r89 = r89 * r71;
    r89 = fmaf(r54, r89, r12 * r1);
    r1 = r25 * r41;
    r52 = r83 * r48;
    r1 = fmaf(r77, r1, r52);
    r1 = r1 + r91;
    r88 = r95 + r88;
    r88 = fmaf(r14, r88, r15 * r1);
    r1 = r16 * r34;
    r1 = fmaf(r80, r1, r84);
    r84 = r16 * r32;
    r84 = fmaf(r77, r84, r82);
    r1 = r1 + r84;
    r88 = fmaf(r13, r1, r88);
    r1 = r11 * r88;
    r82 = r41 * r11;
    r95 = r11 * r54;
    r82 = r82 * r74;
    r82 = fmaf(r95, r82, r69 * r1);
    r89 = r89 + r82;
    r89 = fmaf(r85, r67, r7 * r89);
    r1 = r41 * r10;
    r1 = r1 * r10;
    r1 = r1 * r74;
    r1 = fmaf(r54, r1, r85 * r70);
    r82 = r82 + r1;
    r91 = r5 * r16;
    r91 = r91 * r53;
    r91 = fmaf(r82, r91, r4 * r82);
    r63 = r36 * r63;
    r36 = r8 * r63;
    r91 = fmaf(r82, r36, r91);
    r96 = r10 * r91;
    r96 = r96 * r65;
    r89 = fmaf(r64, r96, r89);
    r97 = r6 * r88;
    r89 = fmaf(r70, r97, r89);
    r98 = r38 * r16;
    r98 = r98 * r53;
    r98 = fmaf(r82, r98, r9 * r82);
    r99 = r62 * r82;
    r98 = fmaf(r63, r99, r98);
    r99 = r10 * r98;
    r59 = r59 * r59;
    r59 = 1.0 / r59;
    r59 = r27 * r59;
    r59 = r59 * r66;
    r89 = fmaf(r59, r99, r89);
    r66 = r27 * r10;
    r66 = r66 * r42;
    r66 = r66 * r74;
    r66 = r66 * r12;
    r89 = fmaf(r64, r66, r89);
    r100 = r10 * r86;
    r100 = r100 * r95;
    r101 = r6 * r100;
    r102 = r6 * r11;
    r102 = r102 * r85;
    r89 = fmaf(r69, r102, r89);
    r89 = fmaf(r74, r101, r89);
    r102 = r2 * r89;
    r66 = r11 * r88;
    r66 = r66 * r68;
    r99 = r11 * r71;
    r99 = r99 * r95;
    r66 = fmaf(r74, r99, r12 * r66);
    r66 = r66 + r1;
    r1 = r11 * r98;
    r1 = fmaf(r59, r1, r6 * r66);
    r66 = r11 * r91;
    r66 = r66 * r65;
    r1 = fmaf(r64, r66, r1);
    r97 = r27 * r11;
    r97 = r97 * r42;
    r97 = r97 * r74;
    r97 = r97 * r12;
    r1 = fmaf(r64, r97, r1);
    r96 = r7 * r74;
    r1 = fmaf(r100, r96, r1);
    r103 = r7 * r11;
    r103 = r103 * r85;
    r1 = fmaf(r69, r103, r1);
    r1 = fmaf(r88, r37, r1);
    r1 = fmaf(r88, r67, r1);
    r103 = r3 * r1;
    r96 = r10 * r68;
    r93 = r90 + r93;
    r90 = r16 * r32;
    r97 = r19 * r24;
    r66 = r17 * r22;
    r66 = fmaf(r73, r66, r75 * r97);
    r97 = r20 * r23;
    r66 = fmaf(r75, r97, r66);
    r66 = fmaf(r21, r79, r66);
    r90 = r90 * r66;
    r97 = r16 * r25;
    r85 = r20 * r21;
    r104 = r19 * r22;
    r104 = fmaf(r73, r104, r73 * r85);
    r104 = fmaf(r17, r76, r104);
    r104 = fmaf(r23, r79, r104);
    r97 = fmaf(r104, r97, r90);
    r93 = r93 + r97;
    r79 = r29 * r83;
    r79 = r79 * r86;
    r85 = r32 * r86;
    r85 = r85 * r104;
    r105 = r79 + r85;
    r105 = fmaf(r13, r105, r15 * r93);
    r93 = fmaf(r104, r48, r41 * r87);
    r106 = r16 * r25;
    r106 = r106 * r83;
    r107 = r16 * r29;
    r107 = fmaf(r66, r107, r106);
    r93 = r93 + r107;
    r105 = fmaf(r14, r93, r105);
    r96 = r96 * r105;
    r93 = r10 * r10;
    r108 = r41 * r29;
    r108 = fmaf(r80, r108, r52);
    r108 = r108 + r97;
    r97 = r16 * r29;
    r97 = r97 * r104;
    r109 = r16 * r34;
    r109 = fmaf(r66, r109, r97);
    r109 = r109 + r72;
    r109 = fmaf(r14, r109, r13 * r108);
    r108 = r25 * r66;
    r72 = r86 * r108;
    r79 = r79 + r72;
    r109 = fmaf(r15, r79, r109);
    r93 = r93 * r71;
    r93 = r93 * r109;
    r93 = fmaf(r54, r93, r12 * r96);
    r96 = r41 * r11;
    r96 = r96 * r109;
    r97 = r81 + r97;
    r81 = r25 * r41;
    r97 = fmaf(r80, r81, r97);
    r97 = fmaf(r66, r48, r97);
    r81 = r16 * r34;
    r87 = fmaf(r16, r87, r104 * r81);
    r87 = r87 + r107;
    r87 = fmaf(r13, r87, r15 * r97);
    r72 = r85 + r72;
    r87 = fmaf(r14, r72, r87);
    r72 = r11 * r87;
    r72 = fmaf(r69, r72, r95 * r96);
    r93 = r93 + r72;
    r96 = r5 * r16;
    r85 = r41 * r10;
    r85 = r85 * r10;
    r85 = r85 * r109;
    r85 = fmaf(r54, r85, r105 * r70);
    r72 = r72 + r85;
    r96 = r96 * r53;
    r96 = fmaf(r4, r72, r72 * r96);
    r96 = fmaf(r72, r36, r96);
    r97 = r10 * r96;
    r97 = r97 * r65;
    r97 = fmaf(r64, r97, r7 * r93);
    r93 = r6 * r11;
    r93 = r93 * r105;
    r97 = fmaf(r69, r93, r97);
    r81 = r6 * r87;
    r97 = fmaf(r70, r81, r97);
    r104 = r27 * r10;
    r104 = r104 * r42;
    r104 = r104 * r109;
    r104 = r104 * r12;
    r97 = fmaf(r64, r104, r97);
    r80 = r38 * r16;
    r80 = r80 * r53;
    r80 = fmaf(r9, r72, r72 * r80);
    r79 = r62 * r72;
    r80 = fmaf(r63, r79, r80);
    r80 = r80 * r59;
    r97 = fmaf(r109, r101, r97);
    r97 = fmaf(r10, r80, r97);
    r97 = fmaf(r105, r67, r97);
    r104 = r2 * r97;
    r81 = r11 * r68;
    r81 = r81 * r87;
    r81 = fmaf(r12, r81, r109 * r99);
    r81 = r81 + r85;
    r80 = fmaf(r11, r80, r6 * r81);
    r81 = r11 * r96;
    r81 = r81 * r65;
    r80 = fmaf(r64, r81, r80);
    r85 = r7 * r109;
    r80 = fmaf(r100, r85, r80);
    r93 = r7 * r11;
    r93 = r93 * r105;
    r80 = fmaf(r69, r93, r80);
    r105 = r27 * r11;
    r105 = r105 * r42;
    r105 = r105 * r109;
    r105 = r105 * r12;
    r80 = fmaf(r64, r105, r80);
    r80 = fmaf(r87, r37, r80);
    r80 = fmaf(r87, r67, r80);
    r105 = r3 * r80;
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r102, r103,
        r104, r105);
    r105 = r10 * r10;
    r104 = r25 * r86;
    r31 = fmaf(r75, r31, r18 * r76);
    r31 = fmaf(r73, r28, r31);
    r31 = fmaf(r73, r30, r31);
    r104 = r104 * r31;
    r78 = r86 * r78;
    r30 = r104 + r78;
    r73 = r16 * r32;
    r73 = r73 * r31;
    r106 = r106 + r73;
    r28 = r41 * r29;
    r106 = fmaf(r66, r28, r106);
    r106 = fmaf(r77, r48, r106);
    r106 = fmaf(r13, r106, r15 * r30);
    r30 = r16 * r34;
    r30 = fmaf(r16, r108, r31 * r30);
    r30 = r30 + r84;
    r106 = fmaf(r14, r30, r106);
    r105 = r105 * r71;
    r105 = r105 * r106;
    r30 = r10 * r68;
    r28 = r16 * r29;
    r28 = r28 * r31;
    r92 = r92 + r28;
    r75 = r32 * r41;
    r92 = fmaf(r66, r75, r92);
    r92 = r92 + r52;
    r83 = r32 * r83;
    r83 = r83 * r86;
    r78 = r83 + r78;
    r78 = fmaf(r13, r78, r14 * r92);
    r92 = r16 * r34;
    r92 = fmaf(r77, r92, r73);
    r92 = r92 + r107;
    r78 = fmaf(r15, r92, r78);
    r30 = r30 * r78;
    r30 = fmaf(r12, r30, r54 * r105);
    r105 = r41 * r11;
    r105 = r105 * r106;
    r28 = r90 + r28;
    r28 = r28 + r94;
    r48 = fmaf(r31, r48, r41 * r108);
    r48 = r48 + r84;
    r48 = fmaf(r15, r48, r13 * r28);
    r104 = r83 + r104;
    r48 = fmaf(r14, r104, r48);
    r104 = r11 * r48;
    r104 = fmaf(r69, r104, r95 * r105);
    r30 = r30 + r104;
    r105 = r6 * r11;
    r105 = r105 * r78;
    r105 = fmaf(r69, r105, r7 * r30);
    r30 = r6 * r48;
    r105 = fmaf(r70, r30, r105);
    r14 = r38 * r16;
    r83 = r41 * r10;
    r83 = r83 * r10;
    r83 = r83 * r106;
    r83 = fmaf(r78, r70, r54 * r83);
    r104 = r104 + r83;
    r14 = r14 * r53;
    r14 = fmaf(r9, r104, r104 * r14);
    r15 = r62 * r104;
    r14 = fmaf(r63, r15, r14);
    r15 = r10 * r14;
    r105 = fmaf(r59, r15, r105);
    r28 = r5 * r16;
    r28 = r28 * r53;
    r28 = fmaf(r4, r104, r104 * r28);
    r28 = fmaf(r104, r36, r28);
    r13 = r10 * r28;
    r13 = r13 * r65;
    r105 = fmaf(r64, r13, r105);
    r84 = r27 * r10;
    r84 = r84 * r42;
    r84 = r84 * r106;
    r84 = r84 * r12;
    r105 = fmaf(r64, r84, r105);
    r105 = fmaf(r106, r101, r105);
    r105 = fmaf(r78, r67, r105);
    r84 = r2 * r105;
    r13 = r11 * r68;
    r13 = r13 * r48;
    r13 = fmaf(r12, r13, r106 * r99);
    r13 = r13 + r83;
    r83 = r7 * r11;
    r83 = r83 * r78;
    r83 = fmaf(r69, r83, r6 * r13);
    r13 = r27 * r11;
    r13 = r13 * r42;
    r13 = r13 * r106;
    r13 = r13 * r12;
    r83 = fmaf(r64, r13, r83);
    r78 = r11 * r14;
    r83 = fmaf(r59, r78, r83);
    r15 = r7 * r106;
    r83 = fmaf(r100, r15, r83);
    r30 = r11 * r28;
    r30 = r30 * r65;
    r83 = fmaf(r64, r30, r83);
    r83 = fmaf(r48, r37, r83);
    r83 = fmaf(r48, r67, r83);
    r30 = r3 * r83;
    r15 = r58 * r10;
    r15 = r15 * r10;
    r15 = r15 * r71;
    r78 = r43 * r10;
    r78 = r78 * r68;
    r78 = fmaf(r12, r78, r54 * r15);
    r15 = r41 * r58;
    r15 = r15 * r11;
    r13 = r39 * r11;
    r13 = fmaf(r69, r13, r95 * r15);
    r78 = r78 + r13;
    r15 = r27 * r58;
    r15 = r15 * r10;
    r15 = r15 * r42;
    r15 = r15 * r12;
    r15 = fmaf(r64, r15, r7 * r78);
    r78 = r6 * r43;
    r78 = r78 * r11;
    r15 = fmaf(r69, r78, r15);
    r31 = r41 * r58;
    r31 = r31 * r10;
    r31 = r31 * r10;
    r31 = fmaf(r43, r70, r54 * r31);
    r13 = r13 + r31;
    r108 = r5 * r16;
    r108 = r108 * r53;
    r108 = fmaf(r13, r108, r4 * r13);
    r108 = fmaf(r13, r36, r108);
    r94 = r10 * r108;
    r94 = r94 * r65;
    r15 = fmaf(r64, r94, r15);
    r90 = r38 * r16;
    r90 = r90 * r53;
    r90 = fmaf(r13, r90, r9 * r13);
    r92 = r62 * r13;
    r90 = fmaf(r63, r92, r90);
    r92 = r10 * r90;
    r15 = fmaf(r59, r92, r15);
    r107 = r6 * r39;
    r15 = fmaf(r70, r107, r15);
    r15 = fmaf(r58, r101, r15);
    r15 = fmaf(r43, r67, r15);
    r107 = r2 * r15;
    r92 = r39 * r11;
    r92 = r92 * r68;
    r92 = fmaf(r12, r92, r58 * r99);
    r92 = r92 + r31;
    r31 = r11 * r108;
    r31 = r31 * r65;
    r31 = fmaf(r64, r31, r6 * r92);
    r92 = r11 * r90;
    r31 = fmaf(r59, r92, r31);
    r94 = r7 * r43;
    r94 = r94 * r11;
    r31 = fmaf(r69, r94, r31);
    r78 = r7 * r58;
    r31 = fmaf(r100, r78, r31);
    r73 = r27 * r58;
    r73 = r73 * r11;
    r73 = r73 * r42;
    r73 = r73 * r12;
    r31 = fmaf(r64, r73, r31);
    r31 = fmaf(r39, r37, r31);
    r31 = fmaf(r39, r67, r31);
    r73 = r3 * r31;
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r84, r30,
        r107, r73);
    r73 = r40 * r10;
    r73 = r73 * r10;
    r73 = r73 * r71;
    r107 = r57 * r10;
    r107 = r107 * r68;
    r107 = fmaf(r12, r107, r54 * r73);
    r73 = r41 * r40;
    r73 = r73 * r11;
    r30 = r44 * r11;
    r30 = fmaf(r69, r30, r95 * r73);
    r107 = r107 + r30;
    r73 = r6 * r57;
    r73 = r73 * r11;
    r73 = fmaf(r69, r73, r7 * r107);
    r107 = r6 * r44;
    r73 = fmaf(r70, r107, r73);
    r84 = r27 * r40;
    r84 = r84 * r10;
    r84 = r84 * r42;
    r84 = r84 * r12;
    r73 = fmaf(r64, r84, r73);
    r78 = r5 * r16;
    r94 = r41 * r40;
    r94 = r94 * r10;
    r94 = r94 * r10;
    r94 = fmaf(r57, r70, r54 * r94);
    r30 = r30 + r94;
    r78 = r78 * r53;
    r78 = fmaf(r4, r30, r30 * r78);
    r78 = fmaf(r30, r36, r78);
    r92 = r10 * r78;
    r92 = r92 * r65;
    r73 = fmaf(r64, r92, r73);
    r77 = r38 * r16;
    r77 = r77 * r53;
    r77 = fmaf(r9, r30, r30 * r77);
    r86 = r62 * r30;
    r77 = fmaf(r63, r86, r77);
    r86 = r10 * r77;
    r73 = fmaf(r59, r86, r73);
    r73 = fmaf(r40, r101, r73);
    r73 = fmaf(r57, r67, r73);
    r86 = r2 * r73;
    r92 = r44 * r11;
    r92 = r92 * r68;
    r92 = fmaf(r12, r92, r40 * r99);
    r92 = r92 + r94;
    r94 = r7 * r57;
    r94 = r94 * r11;
    r94 = fmaf(r69, r94, r6 * r92);
    r92 = r7 * r40;
    r94 = fmaf(r100, r92, r94);
    r84 = r11 * r77;
    r94 = fmaf(r59, r84, r94);
    r107 = r11 * r78;
    r107 = r107 * r65;
    r94 = fmaf(r64, r107, r94);
    r52 = r27 * r40;
    r52 = r52 * r11;
    r52 = r52 * r42;
    r52 = r52 * r12;
    r94 = fmaf(r64, r52, r94);
    r94 = fmaf(r44, r37, r94);
    r94 = fmaf(r44, r67, r94);
    r52 = r3 * r94;
    r107 = r55 * r10;
    r107 = r107 * r68;
    r84 = r60 * r10;
    r84 = r84 * r10;
    r84 = r84 * r71;
    r84 = fmaf(r54, r84, r12 * r107);
    r107 = r46 * r11;
    r92 = r41 * r60;
    r92 = r92 * r11;
    r92 = fmaf(r95, r92, r69 * r107);
    r84 = r84 + r92;
    r84 = fmaf(r60, r101, r7 * r84);
    r107 = r6 * r46;
    r84 = fmaf(r70, r107, r84);
    r75 = r41 * r60;
    r75 = r75 * r10;
    r75 = r75 * r10;
    r75 = fmaf(r54, r75, r55 * r70);
    r92 = r92 + r75;
    r66 = r38 * r16;
    r66 = r66 * r53;
    r66 = fmaf(r92, r66, r9 * r92);
    r76 = r62 * r92;
    r66 = fmaf(r63, r76, r66);
    r76 = r10 * r66;
    r84 = fmaf(r59, r76, r84);
    r103 = r27 * r60;
    r103 = r103 * r10;
    r103 = r103 * r42;
    r103 = r103 * r12;
    r84 = fmaf(r64, r103, r84);
    r102 = r5 * r16;
    r102 = r102 * r53;
    r102 = fmaf(r92, r102, r4 * r92);
    r102 = fmaf(r92, r36, r102);
    r93 = r10 * r102;
    r93 = r93 * r65;
    r84 = fmaf(r64, r93, r84);
    r85 = r6 * r55;
    r85 = r85 * r11;
    r84 = fmaf(r69, r85, r84);
    r84 = fmaf(r55, r67, r84);
    r85 = r2 * r84;
    r93 = r46 * r11;
    r93 = r93 * r68;
    r93 = fmaf(r60, r99, r12 * r93);
    r93 = r93 + r75;
    r75 = r7 * r60;
    r75 = fmaf(r100, r75, r6 * r93);
    r93 = r27 * r60;
    r93 = r93 * r11;
    r93 = r93 * r42;
    r93 = r93 * r12;
    r75 = fmaf(r64, r93, r75);
    r103 = r11 * r66;
    r75 = fmaf(r59, r103, r75);
    r76 = r11 * r102;
    r76 = r76 * r65;
    r75 = fmaf(r64, r76, r75);
    r107 = r7 * r55;
    r107 = r107 * r11;
    r75 = fmaf(r69, r107, r75);
    r75 = fmaf(r46, r37, r75);
    r75 = fmaf(r46, r67, r75);
    r107 = r3 * r75;
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r86, r52,
        r85, r107);
    r107 = r2 * r27;
    r107 = r107 * r35;
    r85 = r3 * r27;
    r85 = r85 * r0;
    r85 = fmaf(r1, r85, r89 * r107);
    r107 = r2 * r27;
    r107 = r107 * r35;
    r52 = r3 * r27;
    r52 = r52 * r0;
    r52 = fmaf(r80, r52, r97 * r107);
    r107 = r3 * r27;
    r107 = r107 * r0;
    r86 = r2 * r27;
    r86 = r86 * r35;
    r86 = fmaf(r105, r86, r83 * r107);
    r107 = r3 * r27;
    r107 = r107 * r0;
    r76 = r2 * r27;
    r76 = r76 * r35;
    r76 = fmaf(r15, r76, r31 * r107);
    WriteSum4<float, float>((float *)inout_shared, r85, r52, r86, r76);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r76 = r3 * r27;
    r76 = r76 * r0;
    r86 = r2 * r27;
    r86 = r86 * r35;
    r86 = fmaf(r73, r86, r94 * r76);
    r76 = r3 * r27;
    r76 = r76 * r0;
    r52 = r2 * r27;
    r52 = r52 * r35;
    r52 = fmaf(r84, r52, r75 * r76);
    WriteSum2<float, float>((float *)inout_shared, r86, r52);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r52 = r2 * r2;
    r86 = r89 * r52;
    r76 = r3 * r3;
    r85 = r1 * r76;
    r1 = fmaf(r1, r85, r89 * r86);
    r89 = r80 * r80;
    r107 = r97 * r97;
    r107 = fmaf(r52, r107, r76 * r89);
    r89 = r83 * r83;
    r103 = r105 * r105;
    r103 = fmaf(r52, r103, r76 * r89);
    r89 = r31 * r31;
    r93 = r15 * r15;
    r93 = fmaf(r52, r93, r76 * r89);
    WriteSum4<float, float>((float *)inout_shared, r1, r107, r103, r93);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r93 = r94 * r94;
    r103 = r73 * r73;
    r103 = fmaf(r52, r103, r76 * r93);
    r93 = r84 * r84;
    r107 = r75 * r75;
    r107 = fmaf(r76, r107, r52 * r93);
    WriteSum2<float, float>((float *)inout_shared, r103, r107);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r107 = fmaf(r80, r85, r97 * r86);
    r103 = fmaf(r83, r85, r105 * r86);
    r93 = fmaf(r15, r86, r31 * r85);
    r1 = fmaf(r94, r85, r73 * r86);
    WriteSum4<float, float>((float *)inout_shared, r107, r103, r93, r1);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r86 = fmaf(r84, r86, r75 * r85);
    r85 = r80 * r83;
    r1 = r97 * r105;
    r1 = fmaf(r52, r1, r76 * r85);
    r85 = r97 * r15;
    r93 = r80 * r31;
    r93 = fmaf(r76, r93, r52 * r85);
    r85 = r80 * r94;
    r103 = r97 * r73;
    r103 = fmaf(r52, r103, r76 * r85);
    WriteSum4<float, float>((float *)inout_shared, r86, r1, r93, r103);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r103 = r97 * r84;
    r93 = r80 * r75;
    r93 = fmaf(r76, r93, r52 * r103);
    r103 = r83 * r31;
    r1 = r105 * r15;
    r1 = fmaf(r52, r1, r76 * r103);
    r103 = r83 * r94;
    r86 = r105 * r73;
    r86 = fmaf(r52, r86, r76 * r103);
    r103 = r83 * r75;
    r85 = r105 * r84;
    r85 = fmaf(r52, r85, r76 * r103);
    WriteSum4<float, float>((float *)inout_shared, r93, r1, r86, r85);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r85 = r15 * r73;
    r86 = r31 * r94;
    r86 = fmaf(r76, r86, r52 * r85);
    r85 = r15 * r84;
    r1 = r31 * r75;
    r1 = fmaf(r76, r1, r52 * r85);
    r85 = r73 * r84;
    r93 = r94 * r75;
    r93 = fmaf(r76, r93, r52 * r85);
    WriteSum3<float, float>((float *)inout_shared, r86, r1, r93);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r93 = r47 * r10;
    r93 = r93 * r68;
    r1 = r56 * r10;
    r1 = r1 * r10;
    r1 = r1 * r71;
    r1 = fmaf(r54, r1, r12 * r93);
    r93 = r33 * r11;
    r86 = r41 * r56;
    r86 = r86 * r11;
    r86 = fmaf(r95, r86, r69 * r93);
    r1 = r1 + r86;
    r93 = r27 * r56;
    r93 = r93 * r10;
    r93 = r93 * r42;
    r93 = r93 * r12;
    r93 = fmaf(r64, r93, r7 * r1);
    r1 = r41 * r56;
    r1 = r1 * r10;
    r1 = r1 * r10;
    r1 = fmaf(r54, r1, r47 * r70);
    r86 = r86 + r1;
    r85 = r38 * r16;
    r85 = r85 * r53;
    r85 = fmaf(r86, r85, r9 * r86);
    r103 = r62 * r86;
    r85 = fmaf(r63, r103, r85);
    r103 = r10 * r85;
    r93 = fmaf(r59, r103, r93);
    r107 = r6 * r33;
    r93 = fmaf(r70, r107, r93);
    r89 = r6 * r47;
    r89 = r89 * r11;
    r93 = fmaf(r69, r89, r93);
    r81 = r5 * r16;
    r81 = r81 * r53;
    r81 = fmaf(r86, r81, r4 * r86);
    r81 = fmaf(r86, r36, r81);
    r79 = r10 * r81;
    r79 = r79 * r65;
    r93 = fmaf(r64, r79, r93);
    r93 = fmaf(r56, r101, r93);
    r93 = fmaf(r47, r67, r93);
    r79 = r2 * r93;
    r89 = r33 * r11;
    r89 = r89 * r68;
    r89 = fmaf(r56, r99, r12 * r89);
    r89 = r89 + r1;
    r1 = r7 * r56;
    r1 = fmaf(r100, r1, r6 * r89);
    r89 = r7 * r47;
    r89 = r89 * r11;
    r1 = fmaf(r69, r89, r1);
    r107 = r11 * r81;
    r107 = r107 * r65;
    r1 = fmaf(r64, r107, r1);
    r103 = r27 * r56;
    r103 = r103 * r11;
    r103 = r103 * r42;
    r103 = r103 * r12;
    r1 = fmaf(r64, r103, r1);
    r110 = r11 * r85;
    r1 = fmaf(r59, r110, r1);
    r1 = fmaf(r33, r37, r1);
    r1 = fmaf(r33, r67, r1);
    r110 = r3 * r1;
    r103 = r26 * r10;
    r103 = r103 * r68;
    r107 = r45 * r10;
    r107 = r107 * r10;
    r107 = r107 * r71;
    r107 = fmaf(r54, r107, r12 * r103);
    r103 = r41 * r45;
    r103 = r103 * r11;
    r89 = r51 * r11;
    r89 = fmaf(r69, r89, r95 * r103);
    r107 = r107 + r89;
    r107 = fmaf(r45, r101, r7 * r107);
    r103 = r41 * r45;
    r103 = r103 * r10;
    r103 = r103 * r10;
    r103 = fmaf(r54, r103, r26 * r70);
    r89 = r89 + r103;
    r111 = r5 * r16;
    r111 = r111 * r53;
    r111 = fmaf(r89, r111, r4 * r89);
    r111 = fmaf(r89, r36, r111);
    r112 = r10 * r111;
    r112 = r112 * r65;
    r107 = fmaf(r64, r112, r107);
    r113 = r27 * r45;
    r113 = r113 * r10;
    r113 = r113 * r42;
    r113 = r113 * r12;
    r107 = fmaf(r64, r113, r107);
    r114 = r38 * r16;
    r114 = r114 * r53;
    r114 = fmaf(r89, r114, r9 * r89);
    r115 = r62 * r89;
    r114 = fmaf(r63, r115, r114);
    r115 = r10 * r114;
    r107 = fmaf(r59, r115, r107);
    r116 = r6 * r26;
    r116 = r116 * r11;
    r107 = fmaf(r69, r116, r107);
    r117 = r6 * r51;
    r107 = fmaf(r70, r117, r107);
    r107 = fmaf(r26, r67, r107);
    r117 = r2 * r107;
    r116 = r51 * r11;
    r116 = r116 * r68;
    r116 = fmaf(r12, r116, r45 * r99);
    r116 = r116 + r103;
    r103 = r7 * r45;
    r103 = fmaf(r100, r103, r6 * r116);
    r116 = r7 * r26;
    r116 = r116 * r11;
    r103 = fmaf(r69, r116, r103);
    r115 = r11 * r114;
    r103 = fmaf(r59, r115, r103);
    r113 = r27 * r45;
    r113 = r113 * r11;
    r113 = r113 * r42;
    r113 = r113 * r12;
    r103 = fmaf(r64, r113, r103);
    r112 = r11 * r111;
    r112 = r112 * r65;
    r103 = fmaf(r64, r112, r103);
    r103 = fmaf(r51, r67, r103);
    r103 = fmaf(r51, r37, r103);
    r112 = r3 * r103;
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r79,
        r110, r117, r112);
    r112 = r61 * r10;
    r112 = r112 * r10;
    r112 = r112 * r71;
    r71 = r50 * r10;
    r71 = r71 * r68;
    r71 = fmaf(r12, r71, r54 * r112);
    r112 = r49 * r11;
    r117 = r41 * r61;
    r117 = r117 * r11;
    r117 = fmaf(r95, r117, r69 * r112);
    r71 = r71 + r117;
    r112 = r38 * r16;
    r95 = r41 * r61;
    r95 = r95 * r10;
    r95 = r95 * r10;
    r95 = fmaf(r50, r70, r54 * r95);
    r117 = r117 + r95;
    r112 = r112 * r53;
    r9 = fmaf(r9, r117, r117 * r112);
    r112 = r62 * r117;
    r9 = fmaf(r63, r112, r9);
    r112 = r10 * r9;
    r112 = fmaf(r59, r112, r7 * r71);
    r71 = r6 * r49;
    r112 = fmaf(r70, r71, r112);
    r70 = r27 * r61;
    r70 = r70 * r10;
    r70 = r70 * r42;
    r70 = r70 * r12;
    r112 = fmaf(r64, r70, r112);
    r63 = r5 * r16;
    r63 = r63 * r53;
    r4 = fmaf(r4, r117, r117 * r63);
    r4 = fmaf(r117, r36, r4);
    r36 = r10 * r4;
    r36 = r36 * r65;
    r112 = fmaf(r64, r36, r112);
    r63 = r6 * r50;
    r63 = r63 * r11;
    r112 = fmaf(r69, r63, r112);
    r112 = fmaf(r61, r101, r112);
    r112 = fmaf(r50, r67, r112);
    r63 = r2 * r112;
    r36 = r49 * r11;
    r36 = r36 * r68;
    r99 = fmaf(r61, r99, r12 * r36);
    r99 = r99 + r95;
    r95 = r27 * r61;
    r95 = r95 * r11;
    r95 = r95 * r42;
    r95 = r95 * r12;
    r95 = fmaf(r64, r95, r6 * r99);
    r99 = r11 * r9;
    r95 = fmaf(r59, r99, r95);
    r59 = r7 * r61;
    r95 = fmaf(r100, r59, r95);
    r100 = r11 * r4;
    r100 = r100 * r65;
    r95 = fmaf(r64, r100, r95);
    r64 = r7 * r50;
    r64 = r64 * r11;
    r95 = fmaf(r69, r64, r95);
    r95 = fmaf(r49, r37, r95);
    r95 = fmaf(r49, r67, r95);
    r64 = r3 * r95;
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r63, r64);
    r64 = r3 * r27;
    r64 = r64 * r0;
    r63 = r2 * r27;
    r63 = r63 * r35;
    r63 = fmaf(r93, r63, r1 * r64);
    r64 = r2 * r27;
    r64 = r64 * r35;
    r100 = r3 * r27;
    r100 = r100 * r0;
    r100 = fmaf(r103, r100, r107 * r64);
    r64 = r2 * r27;
    r64 = r64 * r35;
    r35 = r3 * r27;
    r35 = r35 * r0;
    r35 = fmaf(r95, r35, r112 * r64);
    WriteSum3<float, float>((float *)inout_shared, r63, r100, r35);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r35 = r1 * r1;
    r100 = r93 * r93;
    r100 = fmaf(r52, r100, r76 * r35);
    r35 = r107 * r107;
    r63 = r103 * r103;
    r63 = fmaf(r76, r63, r52 * r35);
    r35 = r95 * r95;
    r64 = r112 * r112;
    r64 = fmaf(r52, r64, r76 * r35);
    WriteSum3<float, float>((float *)inout_shared, r100, r63, r64);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r64 = r93 * r107;
    r63 = r1 * r103;
    r63 = fmaf(r76, r63, r52 * r64);
    r64 = r93 * r112;
    r100 = r1 * r95;
    r100 = fmaf(r76, r100, r52 * r64);
    r64 = r103 * r95;
    r35 = r107 * r112;
    r35 = fmaf(r52, r35, r76 * r64);
    WriteSum3<float, float>((float *)inout_shared, r63, r100, r35);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void FullOpencvSplitFixedFocalAndExtraFixedPrincipalPointResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
    float *principal_point, unsigned int principal_point_num_alloc,
    float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
    float *pixel, unsigned int pixel_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr, float *out_pose_jac,
    unsigned int out_pose_jac_num_alloc, float *const out_pose_njtr,
    unsigned int out_pose_njtr_num_alloc, float *const out_pose_precond_diag,
    unsigned int out_pose_precond_diag_num_alloc,
    float *const out_pose_precond_tril,
    unsigned int out_pose_precond_tril_num_alloc, float *out_point_jac,
    unsigned int out_point_jac_num_alloc, float *const out_point_njtr,
    unsigned int out_point_njtr_num_alloc, float *const out_point_precond_diag,
    unsigned int out_point_precond_diag_num_alloc,
    float *const out_point_precond_tril,
    unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  FullOpencvSplitFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel<<<
      n_blocks, 1024>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, focal_and_extra, focal_and_extra_num_alloc,
      principal_point, principal_point_num_alloc, point, point_num_alloc,
      point_indices, pixel, pixel_num_alloc, out_res, out_res_num_alloc,
      out_rTr, out_pose_jac, out_pose_jac_num_alloc, out_pose_njtr,
      out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, out_point_jac, out_point_jac_num_alloc,
      out_point_njtr, out_point_njtr_num_alloc, out_point_precond_diag,
      out_point_precond_diag_num_alloc, out_point_precond_tril,
      out_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar