#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
        float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
        float *principal_point, unsigned int principal_point_num_alloc,
        float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
        float *out_sensor_from_rig_jac,
        unsigned int out_sensor_from_rig_jac_num_alloc,
        float *const out_sensor_from_rig_njtr,
        unsigned int out_sensor_from_rig_njtr_num_alloc,
        float *const out_sensor_from_rig_precond_diag,
        unsigned int out_sensor_from_rig_precond_diag_num_alloc,
        float *const out_sensor_from_rig_precond_tril,
        unsigned int out_sensor_from_rig_precond_tril_num_alloc,
        float *out_point_jac, unsigned int out_point_jac_num_alloc,
        float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
        float *const out_point_precond_diag,
        unsigned int out_point_precond_diag_num_alloc,
        float *const out_point_precond_tril,
        unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

  __shared__ SharedIndex sensor_from_rig_indices_loc[1024];
  sensor_from_rig_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? sensor_from_rig_indices[global_thread_idx]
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
      r117, r118, r119;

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
  };
  LoadShared<3, float, float>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r10,
                       r11, r12);
  };
  __syncthreads();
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
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r17,
                       r18, r19, r20);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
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
    r29 = r18 * r24;
    r30 = r19 * r21;
    r28 = r28 + r29;
    r28 = r28 + r30;
    r26 = r26 * r28;
    r31 = fmaf(r17, r22, r20 * r23);
    r32 = r18 * r21;
    r31 = fmaf(r27, r32, r31);
    r31 = fmaf(r19, r24, r31);
    r32 = r16 * r31;
    r33 = fmaf(r18, r22, r17 * r21);
    r33 = fmaf(r19, r23, r33);
    r33 = fmaf(r27, r33, r20 * r24);
    r32 = fmaf(r33, r32, r26);
    r11 = fmaf(r13, r32, r11);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r34, r35, r36);
    r37 = r17 * r18;
    r37 = r37 * r16;
    r38 = r19 * r20;
    r38 = r38 * r16;
    r39 = r37 + r38;
    r40 = r17 * r17;
    r41 = -2.00000000000000000e+00;
    r40 = r40 * r41;
    r42 = 1.00000000000000000e+00;
    r43 = r19 * r19;
    r43 = fmaf(r41, r43, r42);
    r44 = r40 + r43;
    r45 = r18 * r19;
    r45 = r45 * r16;
    r46 = r17 * r20;
    r46 = r46 * r41;
    r47 = r45 + r46;
    r48 = r16 * r31;
    r48 = r48 * r28;
    r49 = r41 * r33;
    r50 = fmaf(r25, r49, r48);
    r51 = r31 * r31;
    r51 = r41 * r51;
    r52 = r42 + r51;
    r53 = r25 * r25;
    r53 = r41 * r53;
    r52 = r52 + r53;
    r11 = fmaf(r34, r39, r11);
    r11 = fmaf(r35, r44, r11);
    r11 = fmaf(r36, r47, r11);
    r11 = fmaf(r15, r50, r11);
    r11 = fmaf(r14, r52, r11);
    r44 = r11 * r11;
    r54 = 9.99999999999999955e-07;
    r55 = r16 * r31;
    r55 = r55 * r25;
    r56 = fmaf(r28, r49, r55);
    r12 = fmaf(r13, r56, r12);
    r57 = r17 * r19;
    r57 = r57 * r16;
    r58 = r18 * r20;
    r58 = r58 * r41;
    r59 = r57 + r58;
    r60 = r18 * r18;
    r60 = r60 * r41;
    r61 = r42 + r60;
    r61 = r61 + r40;
    r40 = r17 * r20;
    r40 = r40 * r16;
    r45 = r45 + r40;
    r62 = r16 * r25;
    r62 = fmaf(r33, r62, r48);
    r48 = r28 * r28;
    r48 = r41 * r48;
    r63 = r42 + r48;
    r63 = r63 + r53;
    r12 = fmaf(r34, r59, r12);
    r12 = fmaf(r36, r61, r12);
    r12 = fmaf(r35, r45, r12);
    r12 = fmaf(r14, r62, r12);
    r12 = fmaf(r15, r63, r12);
    r61 = copysign(1.0, r12);
    r61 = fmaf(r54, r61, r12);
    r54 = r61 * r61;
    r12 = 1.0 / r54;
    r44 = r44 * r12;
    r48 = r42 + r48;
    r48 = r48 + r51;
    r10 = fmaf(r13, r48, r10);
    r26 = fmaf(r31, r49, r26);
    r51 = r16 * r28;
    r51 = fmaf(r33, r51, r55);
    r55 = r18 * r20;
    r55 = r55 * r16;
    r57 = r57 + r55;
    r53 = r19 * r20;
    r53 = r53 * r41;
    r37 = r53 + r37;
    r43 = r60 + r43;
    r10 = fmaf(r14, r26, r10);
    r10 = fmaf(r15, r51, r10);
    r10 = fmaf(r36, r57, r10);
    r10 = fmaf(r35, r37, r10);
    r10 = fmaf(r34, r43, r10);
    r43 = r10 * r10;
    r60 = 3.00000000000000000e+00;
    r43 = r43 * r60;
    r43 = fmaf(r12, r43, r44);
    r64 = r10 * r10;
    r64 = r64 * r12;
    r44 = r64 + r44;
    r65 = fmaf(r9, r44, r42);
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         8 * focal_and_extra_num_alloc,
                                         global_thread_idx, r66, r67);
    r68 = r44 * r44;
    r69 = r67 * r44;
    r65 = fmaf(r68, r69, r65);
    r65 = fmaf(r66, r68, r65);
    r69 = 1.0 / r65;
    r70 = r10 * r69;
    r42 = fmaf(r4, r44, r42);
    r71 = r8 * r44;
    r42 = fmaf(r68, r71, r42);
    r42 = fmaf(r5, r68, r42);
    r71 = 1.0 / r61;
    r72 = r42 * r71;
    r70 = fmaf(r72, r70, r7 * r43);
    r43 = r6 * r10;
    r73 = r16 * r12;
    r74 = r11 * r73;
    r70 = fmaf(r74, r43, r70);
    r70 = fmaf(r2, r70, r0);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r0, r43);
    r70 = fmaf(r0, r27, r70);
    r0 = r11 * r11;
    r0 = r0 * r60;
    r0 = fmaf(r12, r0, r64);
    r64 = r7 * r16;
    r64 = r64 * r12;
    r64 = r64 * r11;
    r0 = fmaf(r10, r64, r6 * r0);
    r75 = r11 * r69;
    r0 = fmaf(r72, r75, r0);
    r0 = fmaf(r3, r0, r1);
    r0 = fmaf(r43, r27, r0);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r70, r0);
    r43 = fmaf(r70, r70, r0 * r0);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r43 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r43 = r16 * r28;
    r1 = r18 * r23;
    r75 = 5.00000000000000000e-01;
    r76 = -5.00000000000000000e-01;
    r77 = r17 * r76;
    r78 = r24 * r77;
    r1 = fmaf(r75, r1, r78);
    r79 = r20 * r21;
    r80 = r19 * r22;
    r80 = r80 * r76;
    r79 = fmaf(r76, r79, r80);
    r1 = r1 + r79;
    r81 = r16 * r33;
    r82 = r19 * r24;
    r83 = r22 * r77;
    r82 = fmaf(r75, r82, r83);
    r84 = r20 * r23;
    r85 = r18 * r21;
    r85 = r85 * r76;
    r84 = fmaf(r76, r84, r85);
    r82 = r82 + r84;
    r81 = fmaf(r82, r81, r1 * r43);
    r43 = r16 * r31;
    r86 = r19 * r23;
    r86 = r86 * r75;
    r87 = fmaf(r21, r77, r86);
    r88 = r18 * r22;
    r89 = r20 * r75;
    r90 = r24 * r89;
    r88 = fmaf(r75, r88, r90);
    r87 = r87 + r88;
    r91 = r16 * r25;
    r92 = r76 * r30;
    r93 = fmaf(r22, r89, r92);
    r77 = r23 * r77;
    r94 = fmaf(r76, r29, r77);
    r93 = r93 + r94;
    r91 = fmaf(r93, r91, r87 * r43);
    r81 = r81 + r91;
    r57 = fmaf(r35, r57, r15 * r81);
    r81 = r17 * r18;
    r81 = r81 * r41;
    r38 = r38 + r81;
    r43 = r31 * r93;
    r95 = -4.00000000000000000e+00;
    r43 = r43 * r95;
    r96 = r28 * r82;
    r96 = r96 * r95;
    r97 = r43 + r96;
    r98 = r31 * r41;
    r98 = fmaf(r93, r49, r1 * r98);
    r99 = r16 * r28;
    r100 = r16 * r25;
    r100 = fmaf(r82, r100, r87 * r99);
    r98 = r98 + r100;
    r57 = fmaf(r36, r38, r57);
    r57 = fmaf(r13, r97, r57);
    r57 = fmaf(r14, r98, r57);
    r98 = r10 * r57;
    r97 = 6.00000000000000000e+00;
    r98 = r98 * r97;
    r38 = r16 * r25;
    r99 = r16 * r33;
    r99 = fmaf(r87, r99, r1 * r38);
    r38 = r16 * r28;
    r101 = r16 * r31;
    r101 = fmaf(r82, r101, r93 * r38);
    r99 = r99 + r101;
    r38 = r41 * r28;
    r82 = fmaf(r82, r49, r1 * r38);
    r82 = r82 + r91;
    r82 = fmaf(r13, r82, r14 * r99);
    r99 = r19 * r19;
    r91 = r17 * r17;
    r91 = r91 * r27;
    r38 = r99 + r91;
    r102 = r20 * r20;
    r103 = r18 * r18;
    r103 = r103 * r27;
    r104 = r102 + r103;
    r105 = r38 + r104;
    r106 = r18 * r19;
    r106 = r106 * r41;
    r46 = r46 + r106;
    r107 = r25 * r87;
    r107 = r107 * r95;
    r96 = r96 + r107;
    r82 = fmaf(r35, r105, r82);
    r82 = fmaf(r36, r46, r82);
    r82 = fmaf(r15, r96, r82);
    r96 = r10 * r82;
    r46 = -6.00000000000000000e+00;
    r54 = r61 * r54;
    r54 = 1.0 / r54;
    r61 = r10 * r54;
    r96 = r96 * r46;
    r96 = fmaf(r61, r96, r12 * r98);
    r98 = r41 * r11;
    r98 = r98 * r11;
    r98 = r98 * r82;
    r107 = r43 + r107;
    r43 = r25 * r41;
    r87 = fmaf(r87, r49, r1 * r43);
    r87 = r87 + r101;
    r87 = fmaf(r15, r87, r14 * r107);
    r103 = r99 + r103;
    r99 = r17 * r17;
    r107 = r20 * r20;
    r107 = r107 * r27;
    r101 = r99 + r107;
    r103 = r103 + r101;
    r43 = r16 * r31;
    r105 = r16 * r33;
    r105 = fmaf(r93, r105, r1 * r43);
    r105 = r105 + r100;
    r87 = fmaf(r36, r103, r87);
    r87 = fmaf(r35, r47, r87);
    r87 = fmaf(r13, r105, r87);
    r98 = fmaf(r87, r74, r54 * r98);
    r96 = r96 + r98;
    r105 = r57 * r69;
    r105 = fmaf(r72, r105, r7 * r96);
    r96 = r6 * r10;
    r96 = r96 * r11;
    r96 = r96 * r95;
    r96 = r96 * r54;
    r47 = r27 * r42;
    r47 = r47 * r82;
    r47 = r47 * r12;
    r47 = r47 * r69;
    r103 = r10 * r57;
    r100 = r41 * r10;
    r100 = r100 * r82;
    r100 = fmaf(r61, r100, r73 * r103);
    r98 = r98 + r100;
    r103 = r5 * r16;
    r103 = r103 * r44;
    r103 = fmaf(r98, r103, r4 * r98);
    r43 = r8 * r98;
    r60 = r60 * r68;
    r103 = fmaf(r60, r43, r103);
    r43 = r10 * r103;
    r43 = r43 * r71;
    r105 = fmaf(r69, r43, r105);
    r93 = r6 * r10;
    r93 = r93 * r87;
    r105 = fmaf(r73, r93, r105);
    r1 = r6 * r57;
    r105 = fmaf(r74, r1, r105);
    r65 = r65 * r65;
    r65 = 1.0 / r65;
    r65 = r27 * r65;
    r65 = r65 * r72;
    r108 = r10 * r65;
    r109 = r66 * r16;
    r109 = r109 * r44;
    r109 = fmaf(r98, r109, r9 * r98);
    r110 = r67 * r60;
    r109 = fmaf(r98, r110, r109);
    r105 = fmaf(r82, r96, r105);
    r105 = fmaf(r10, r47, r105);
    r105 = fmaf(r109, r108, r105);
    r1 = r2 * r105;
    r93 = r11 * r11;
    r93 = r93 * r82;
    r93 = r93 * r46;
    r43 = r11 * r97;
    r43 = r43 * r87;
    r43 = fmaf(r12, r43, r54 * r93);
    r43 = r43 + r100;
    r47 = fmaf(r11, r47, r6 * r43);
    r43 = r7 * r82;
    r100 = r11 * r95;
    r100 = r100 * r61;
    r47 = fmaf(r100, r43, r47);
    r93 = r7 * r10;
    r93 = r93 * r87;
    r47 = fmaf(r73, r93, r47);
    r111 = r87 * r69;
    r47 = fmaf(r72, r111, r47);
    r112 = r11 * r103;
    r112 = r112 * r71;
    r47 = fmaf(r69, r112, r47);
    r113 = r11 * r109;
    r47 = fmaf(r65, r113, r47);
    r47 = fmaf(r57, r64, r47);
    r113 = r3 * r47;
    r112 = r10 * r97;
    r111 = r16 * r28;
    r93 = r20 * r22;
    r93 = r93 * r76;
    r30 = fmaf(r75, r30, r93);
    r30 = r30 + r94;
    r94 = r16 * r33;
    r43 = r17 * r21;
    r43 = r43 * r75;
    r86 = r86 + r43;
    r114 = r18 * r22;
    r86 = fmaf(r76, r114, r86);
    r86 = r86 + r90;
    r94 = fmaf(r86, r94, r30 * r111);
    r111 = r16 * r31;
    r90 = r19 * r24;
    r90 = r90 * r76;
    r85 = r85 + r90;
    r85 = r85 + r83;
    r85 = fmaf(r23, r89, r85);
    r83 = r16 * r25;
    r114 = r17 * r24;
    r115 = r18 * r23;
    r115 = r115 * r76;
    r114 = fmaf(r75, r114, r115);
    r114 = r114 + r79;
    r83 = fmaf(r114, r83, r85 * r111);
    r94 = r94 + r83;
    r111 = r17 * r19;
    r111 = r111 * r41;
    r58 = r58 + r111;
    r58 = fmaf(r34, r58, r15 * r94);
    r94 = r19 * r19;
    r94 = r94 * r27;
    r99 = r99 + r94;
    r99 = r99 + r104;
    r104 = r31 * r95;
    r104 = r104 * r114;
    r79 = r28 * r95;
    r79 = r79 * r86;
    r116 = r104 + r79;
    r117 = r31 * r41;
    r117 = fmaf(r114, r49, r30 * r117);
    r118 = r16 * r25;
    r119 = r16 * r28;
    r119 = fmaf(r85, r119, r86 * r118);
    r117 = r117 + r119;
    r58 = fmaf(r36, r99, r58);
    r58 = fmaf(r13, r116, r58);
    r58 = fmaf(r14, r117, r58);
    r112 = r112 * r58;
    r117 = r10 * r61;
    r116 = r16 * r25;
    r99 = r16 * r33;
    r99 = fmaf(r85, r99, r30 * r116);
    r116 = r16 * r31;
    r118 = r16 * r28;
    r118 = fmaf(r114, r118, r86 * r116);
    r99 = r99 + r118;
    r116 = r41 * r28;
    r86 = fmaf(r86, r49, r30 * r116);
    r86 = r86 + r83;
    r86 = fmaf(r13, r86, r14 * r99);
    r99 = r18 * r18;
    r94 = r99 + r94;
    r101 = r101 + r94;
    r83 = r25 * r95;
    r83 = r83 * r85;
    r79 = r83 + r79;
    r86 = fmaf(r36, r59, r86);
    r86 = fmaf(r34, r101, r86);
    r86 = fmaf(r15, r79, r86);
    r79 = r46 * r86;
    r117 = fmaf(r79, r117, r12 * r112);
    r112 = r41 * r11;
    r112 = r112 * r11;
    r112 = r112 * r86;
    r101 = r25 * r41;
    r85 = fmaf(r85, r49, r30 * r101);
    r85 = r85 + r118;
    r39 = fmaf(r36, r39, r15 * r85);
    r106 = r40 + r106;
    r40 = r16 * r31;
    r36 = r16 * r33;
    r36 = fmaf(r114, r36, r30 * r40);
    r36 = r36 + r119;
    r104 = r83 + r104;
    r39 = fmaf(r34, r106, r39);
    r39 = fmaf(r13, r36, r39);
    r39 = fmaf(r14, r104, r39);
    r112 = fmaf(r39, r74, r54 * r112);
    r117 = r117 + r112;
    r104 = r6 * r10;
    r104 = r104 * r39;
    r104 = fmaf(r73, r104, r7 * r117);
    r117 = r10 * r58;
    r36 = r41 * r10;
    r36 = r36 * r86;
    r36 = fmaf(r61, r36, r73 * r117);
    r112 = r112 + r36;
    r117 = r5 * r16;
    r117 = r117 * r44;
    r117 = fmaf(r112, r117, r4 * r112);
    r106 = r8 * r112;
    r117 = fmaf(r60, r106, r117);
    r106 = r10 * r117;
    r106 = r106 * r71;
    r104 = fmaf(r69, r106, r104);
    r83 = r58 * r69;
    r104 = fmaf(r72, r83, r104);
    r119 = r6 * r58;
    r104 = fmaf(r74, r119, r104);
    r40 = r27 * r10;
    r40 = r40 * r42;
    r40 = r40 * r86;
    r40 = r40 * r12;
    r104 = fmaf(r69, r40, r104);
    r114 = r66 * r16;
    r114 = r114 * r44;
    r114 = fmaf(r112, r114, r9 * r112);
    r114 = fmaf(r112, r110, r114);
    r104 = fmaf(r86, r96, r104);
    r104 = fmaf(r114, r108, r104);
    r40 = r2 * r104;
    r119 = r11 * r11;
    r119 = r119 * r54;
    r83 = r11 * r97;
    r83 = r83 * r39;
    r83 = fmaf(r12, r83, r79 * r119);
    r83 = r83 + r36;
    r36 = r7 * r10;
    r36 = r36 * r39;
    r36 = fmaf(r73, r36, r6 * r83);
    r83 = r39 * r69;
    r36 = fmaf(r72, r83, r36);
    r119 = r7 * r86;
    r36 = fmaf(r100, r119, r36);
    r79 = r27 * r11;
    r79 = r79 * r42;
    r79 = r79 * r86;
    r79 = r79 * r12;
    r36 = fmaf(r69, r79, r36);
    r106 = r11 * r114;
    r36 = fmaf(r65, r106, r36);
    r30 = r11 * r117;
    r30 = r30 * r71;
    r36 = fmaf(r69, r30, r36);
    r36 = fmaf(r58, r64, r36);
    r30 = r3 * r36;
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 0 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r1, r113, r40, r30);
    r30 = r10 * r46;
    r40 = r25 * r95;
    r77 = r93 + r77;
    r77 = r77 + r92;
    r77 = fmaf(r75, r29, r77);
    r40 = r40 * r77;
    r29 = r28 * r95;
    r115 = r80 + r115;
    r115 = r115 + r78;
    r115 = fmaf(r21, r89, r115);
    r29 = r29 * r115;
    r89 = r40 + r29;
    r78 = r16 * r25;
    r80 = r17 * r22;
    r80 = fmaf(r75, r80, r90);
    r80 = r80 + r84;
    r84 = r16 * r33;
    r84 = fmaf(r77, r84, r80 * r78);
    r78 = r16 * r28;
    r90 = r19 * r23;
    r90 = fmaf(r76, r90, r43);
    r90 = r90 + r88;
    r88 = r16 * r31;
    r88 = fmaf(r115, r88, r90 * r78);
    r84 = r84 + r88;
    r84 = fmaf(r14, r84, r15 * r89);
    r111 = r55 + r111;
    r55 = r41 * r28;
    r55 = fmaf(r115, r49, r80 * r55);
    r89 = r16 * r25;
    r78 = r16 * r31;
    r78 = fmaf(r77, r78, r90 * r89);
    r55 = r55 + r78;
    r84 = fmaf(r35, r111, r84);
    r84 = fmaf(r34, r45, r84);
    r84 = fmaf(r13, r55, r84);
    r30 = r30 * r84;
    r55 = r10 * r97;
    r45 = r31 * r41;
    r45 = fmaf(r90, r49, r80 * r45);
    r111 = r16 * r28;
    r89 = r16 * r25;
    r89 = fmaf(r115, r89, r77 * r111);
    r45 = r45 + r89;
    r95 = r31 * r95;
    r95 = r95 * r90;
    r29 = r29 + r95;
    r29 = fmaf(r13, r29, r14 * r45);
    r107 = r99 + r107;
    r107 = r107 + r38;
    r38 = r16 * r28;
    r99 = r16 * r33;
    r99 = fmaf(r115, r99, r80 * r38);
    r99 = r99 + r78;
    r29 = fmaf(r34, r37, r29);
    r29 = fmaf(r35, r107, r29);
    r29 = fmaf(r15, r99, r29);
    r55 = r55 * r29;
    r55 = fmaf(r12, r55, r61 * r30);
    r30 = r41 * r11;
    r30 = r30 * r11;
    r30 = r30 * r84;
    r95 = r40 + r95;
    r40 = r16 * r31;
    r99 = r16 * r33;
    r99 = fmaf(r90, r99, r80 * r40);
    r99 = r99 + r89;
    r99 = fmaf(r13, r99, r14 * r95);
    r13 = r25 * r41;
    r49 = fmaf(r77, r49, r80 * r13);
    r49 = r49 + r88;
    r81 = r53 + r81;
    r91 = r102 + r91;
    r91 = r91 + r94;
    r99 = fmaf(r15, r49, r99);
    r99 = fmaf(r35, r81, r99);
    r99 = fmaf(r34, r91, r99);
    r30 = fmaf(r99, r74, r54 * r30);
    r55 = r55 + r30;
    r91 = r27 * r10;
    r91 = r91 * r42;
    r91 = r91 * r84;
    r91 = r91 * r12;
    r91 = fmaf(r69, r91, r7 * r55);
    r55 = r29 * r69;
    r91 = fmaf(r72, r55, r91);
    r34 = r6 * r29;
    r91 = fmaf(r74, r34, r91);
    r81 = r66 * r16;
    r35 = r41 * r10;
    r35 = r35 * r84;
    r49 = r10 * r29;
    r49 = fmaf(r73, r49, r61 * r35);
    r30 = r30 + r49;
    r81 = r81 * r44;
    r81 = fmaf(r9, r30, r30 * r81);
    r81 = fmaf(r30, r110, r81);
    r35 = r5 * r16;
    r35 = r35 * r44;
    r35 = fmaf(r4, r30, r30 * r35);
    r15 = r8 * r30;
    r35 = fmaf(r60, r15, r35);
    r15 = r10 * r35;
    r15 = r15 * r71;
    r91 = fmaf(r69, r15, r91);
    r94 = r6 * r10;
    r94 = r94 * r99;
    r91 = fmaf(r73, r94, r91);
    r91 = fmaf(r84, r96, r91);
    r91 = fmaf(r81, r108, r91);
    r94 = r2 * r91;
    r15 = r11 * r11;
    r15 = r15 * r46;
    r15 = r15 * r84;
    r34 = r11 * r97;
    r34 = r34 * r99;
    r34 = fmaf(r12, r34, r54 * r15);
    r34 = r34 + r49;
    r49 = r99 * r69;
    r49 = fmaf(r72, r49, r6 * r34);
    r34 = r11 * r35;
    r34 = r34 * r71;
    r49 = fmaf(r69, r34, r49);
    r15 = r11 * r81;
    r49 = fmaf(r65, r15, r49);
    r55 = r7 * r84;
    r49 = fmaf(r100, r55, r49);
    r102 = r27 * r11;
    r102 = r102 * r42;
    r102 = r102 * r84;
    r102 = r102 * r12;
    r49 = fmaf(r69, r102, r49);
    r53 = r7 * r10;
    r53 = r53 * r99;
    r49 = fmaf(r73, r53, r49);
    r49 = fmaf(r29, r64, r49);
    r53 = r3 * r49;
    r102 = r9 * r10;
    r55 = r97 * r12;
    r55 = r55 * r68;
    r68 = r67 * r55;
    r102 = fmaf(r10, r68, r73 * r102);
    r15 = r66 * r44;
    r34 = 4.00000000000000000e+00;
    r15 = r15 * r34;
    r15 = r15 * r12;
    r102 = fmaf(r10, r15, r102);
    r88 = fmaf(r102, r108, r6 * r74);
    r77 = r7 * r10;
    r77 = r77 * r97;
    r88 = fmaf(r12, r77, r88);
    r13 = r4 * r10;
    r80 = r5 * r10;
    r80 = r80 * r44;
    r80 = r80 * r34;
    r80 = fmaf(r12, r80, r73 * r13);
    r13 = r8 * r10;
    r80 = fmaf(r55, r13, r80);
    r13 = r10 * r80;
    r13 = r13 * r71;
    r88 = fmaf(r69, r13, r88);
    r95 = r69 * r72;
    r88 = r88 + r95;
    r13 = r2 * r88;
    r77 = r11 * r102;
    r14 = r11 * r80;
    r14 = r14 * r71;
    r14 = fmaf(r69, r14, r65 * r77);
    r77 = r6 * r10;
    r77 = fmaf(r73, r77, r64);
    r14 = r14 + r77;
    r89 = r3 * r14;
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 4 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r94, r53, r13, r89);
    r68 = fmaf(r11, r68, r9 * r74);
    r68 = fmaf(r11, r15, r68);
    r15 = r8 * r11;
    r15 = fmaf(r55, r15, r4 * r74);
    r55 = r5 * r11;
    r55 = r55 * r44;
    r55 = r55 * r34;
    r15 = fmaf(r12, r55, r15);
    r55 = r10 * r15;
    r55 = r55 * r71;
    r55 = fmaf(r69, r55, r68 * r108);
    r55 = r55 + r77;
    r77 = r2 * r55;
    r34 = r11 * r15;
    r34 = r34 * r71;
    r34 = fmaf(r69, r34, r95);
    r95 = r11 * r68;
    r34 = fmaf(r65, r95, r34);
    r89 = r6 * r11;
    r89 = r89 * r97;
    r34 = fmaf(r12, r89, r34);
    r13 = r7 * r10;
    r34 = fmaf(r73, r13, r34);
    r13 = r3 * r34;
    r89 = r41 * r11;
    r89 = r89 * r11;
    r89 = r89 * r54;
    r95 = r10 * r46;
    r95 = fmaf(r61, r95, r89);
    r95 = fmaf(r7, r95, r96);
    r53 = r27 * r10;
    r53 = r53 * r42;
    r53 = r53 * r12;
    r95 = fmaf(r69, r53, r95);
    r94 = r66 * r16;
    r40 = r41 * r10;
    r40 = r40 * r61;
    r89 = r40 + r89;
    r94 = r94 * r44;
    r94 = fmaf(r9, r89, r89 * r94);
    r94 = fmaf(r89, r110, r94);
    r90 = r5 * r16;
    r90 = r90 * r44;
    r90 = fmaf(r4, r89, r89 * r90);
    r107 = r8 * r89;
    r90 = fmaf(r60, r107, r90);
    r107 = r10 * r90;
    r107 = r107 * r71;
    r95 = fmaf(r69, r107, r95);
    r95 = fmaf(r94, r108, r95);
    r107 = r2 * r95;
    r53 = r11 * r11;
    r53 = r53 * r46;
    r53 = fmaf(r54, r53, r40);
    r40 = r11 * r90;
    r40 = r40 * r71;
    r40 = fmaf(r69, r40, r6 * r53);
    r53 = r11 * r94;
    r40 = fmaf(r65, r53, r40);
    r37 = r27 * r11;
    r37 = r37 * r42;
    r37 = r37 * r12;
    r40 = fmaf(r69, r37, r40);
    r40 = fmaf(r7, r100, r40);
    r37 = r3 * r40;
    WriteIdx4<1024, float, float, float4>(
        out_sensor_from_rig_jac, 8 * out_sensor_from_rig_jac_num_alloc,
        global_thread_idx, r77, r13, r107, r37);
    r37 = r2 * r27;
    r37 = r37 * r70;
    r107 = r3 * r27;
    r107 = r107 * r0;
    r107 = fmaf(r47, r107, r105 * r37);
    r37 = r2 * r27;
    r37 = r37 * r70;
    r13 = r3 * r27;
    r13 = r13 * r0;
    r13 = fmaf(r36, r13, r104 * r37);
    r37 = r3 * r27;
    r37 = r37 * r0;
    r77 = r2 * r27;
    r77 = r77 * r70;
    r77 = fmaf(r91, r77, r49 * r37);
    r37 = r2 * r27;
    r37 = r37 * r70;
    r53 = r3 * r27;
    r53 = r53 * r0;
    r53 = fmaf(r14, r53, r88 * r37);
    WriteSum4<float, float>((float *)inout_shared, r107, r13, r77, r53);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r53 = r3 * r27;
    r53 = r53 * r0;
    r77 = r2 * r27;
    r77 = r77 * r70;
    r77 = fmaf(r55, r77, r34 * r53);
    r53 = r3 * r27;
    r53 = r53 * r0;
    r13 = r2 * r27;
    r13 = r13 * r70;
    r13 = fmaf(r95, r13, r40 * r53);
    WriteSum2<float, float>((float *)inout_shared, r77, r13);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = r3 * r3;
    r77 = r47 * r13;
    r53 = r2 * r2;
    r107 = r105 * r53;
    r105 = fmaf(r105, r107, r47 * r77);
    r47 = r36 * r36;
    r37 = r104 * r104;
    r37 = fmaf(r53, r37, r13 * r47);
    r47 = r91 * r91;
    r78 = r49 * r49;
    r78 = fmaf(r13, r78, r53 * r47);
    r47 = r14 * r14;
    r38 = r88 * r88;
    r38 = fmaf(r53, r38, r13 * r47);
    WriteSum4<float, float>((float *)inout_shared, r105, r37, r78, r38);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r38 = r34 * r34;
    r78 = r55 * r55;
    r78 = fmaf(r53, r78, r13 * r38);
    r38 = r40 * r40;
    r37 = r95 * r95;
    r37 = fmaf(r53, r37, r13 * r38);
    WriteSum2<float, float>((float *)inout_shared, r78, r37);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r37 = fmaf(r36, r77, r104 * r107);
    r78 = fmaf(r91, r107, r49 * r77);
    r38 = fmaf(r88, r107, r14 * r77);
    r105 = fmaf(r34, r77, r55 * r107);
    WriteSum4<float, float>((float *)inout_shared, r37, r78, r38, r105);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r107 = fmaf(r95, r107, r40 * r77);
    r77 = r104 * r91;
    r105 = r36 * r49;
    r105 = fmaf(r13, r105, r53 * r77);
    r77 = r36 * r14;
    r38 = r104 * r88;
    r38 = fmaf(r53, r38, r13 * r77);
    r77 = r36 * r34;
    r78 = r104 * r55;
    r78 = fmaf(r53, r78, r13 * r77);
    WriteSum4<float, float>((float *)inout_shared, r107, r105, r38, r78);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r78 = r104 * r95;
    r38 = r36 * r40;
    r38 = fmaf(r13, r38, r53 * r78);
    r78 = r49 * r14;
    r105 = r91 * r88;
    r105 = fmaf(r53, r105, r13 * r78);
    r78 = r91 * r55;
    r107 = r49 * r34;
    r107 = fmaf(r13, r107, r53 * r78);
    r78 = r49 * r40;
    r77 = r91 * r95;
    r77 = fmaf(r53, r77, r13 * r78);
    WriteSum4<float, float>((float *)inout_shared, r38, r105, r107, r77);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r77 = r14 * r34;
    r107 = r88 * r55;
    r107 = fmaf(r53, r107, r13 * r77);
    r77 = r14 * r40;
    r105 = r88 * r95;
    r105 = fmaf(r53, r105, r13 * r77);
    r77 = r34 * r40;
    r38 = r55 * r95;
    r38 = fmaf(r53, r38, r13 * r77);
    WriteSum3<float, float>((float *)inout_shared, r107, r105, r38);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r38 = r48 * r10;
    r38 = r38 * r97;
    r105 = r56 * r10;
    r105 = r105 * r46;
    r105 = fmaf(r61, r105, r12 * r38);
    r38 = r41 * r56;
    r38 = r38 * r11;
    r38 = r38 * r11;
    r38 = fmaf(r54, r38, r32 * r74);
    r105 = r105 + r38;
    r107 = r27 * r56;
    r107 = r107 * r10;
    r107 = r107 * r42;
    r107 = r107 * r12;
    r107 = fmaf(r69, r107, r7 * r105);
    r105 = r48 * r10;
    r77 = r41 * r56;
    r77 = r77 * r10;
    r77 = fmaf(r61, r77, r73 * r105);
    r38 = r38 + r77;
    r105 = r66 * r16;
    r105 = r105 * r44;
    r105 = fmaf(r38, r105, r9 * r38);
    r105 = fmaf(r38, r110, r105);
    r78 = r6 * r10;
    r78 = r78 * r32;
    r107 = fmaf(r73, r78, r107);
    r37 = r6 * r48;
    r107 = fmaf(r74, r37, r107);
    r47 = r5 * r16;
    r47 = r47 * r44;
    r47 = fmaf(r38, r47, r4 * r38);
    r115 = r8 * r38;
    r47 = fmaf(r60, r115, r47);
    r115 = r10 * r47;
    r115 = r115 * r71;
    r107 = fmaf(r69, r115, r107);
    r45 = r48 * r69;
    r107 = fmaf(r72, r45, r107);
    r107 = fmaf(r56, r96, r107);
    r107 = fmaf(r105, r108, r107);
    r45 = r2 * r107;
    r115 = r32 * r11;
    r115 = r115 * r97;
    r37 = r56 * r11;
    r37 = r37 * r11;
    r37 = r37 * r46;
    r37 = fmaf(r54, r37, r12 * r115);
    r37 = r37 + r77;
    r77 = r7 * r56;
    r77 = fmaf(r100, r77, r6 * r37);
    r37 = r7 * r10;
    r37 = r37 * r32;
    r77 = fmaf(r73, r37, r77);
    r115 = r11 * r47;
    r115 = r115 * r71;
    r77 = fmaf(r69, r115, r77);
    r78 = r32 * r69;
    r77 = fmaf(r72, r78, r77);
    r111 = r27 * r56;
    r111 = r111 * r11;
    r111 = r111 * r42;
    r111 = r111 * r12;
    r77 = fmaf(r69, r111, r77);
    r43 = r11 * r105;
    r77 = fmaf(r65, r43, r77);
    r77 = fmaf(r48, r64, r77);
    r43 = r3 * r77;
    r111 = r26 * r10;
    r111 = r111 * r97;
    r78 = r62 * r10;
    r78 = r78 * r46;
    r78 = fmaf(r61, r78, r12 * r111);
    r111 = r41 * r62;
    r111 = r111 * r11;
    r111 = r111 * r11;
    r111 = fmaf(r52, r74, r54 * r111);
    r78 = r78 + r111;
    r78 = fmaf(r62, r96, r7 * r78);
    r115 = r26 * r10;
    r37 = r41 * r62;
    r37 = r37 * r10;
    r37 = fmaf(r61, r37, r73 * r115);
    r111 = r111 + r37;
    r115 = r5 * r16;
    r115 = r115 * r44;
    r115 = fmaf(r111, r115, r4 * r111);
    r76 = r8 * r111;
    r115 = fmaf(r60, r76, r115);
    r76 = r10 * r115;
    r76 = r76 * r71;
    r78 = fmaf(r69, r76, r78);
    r75 = r27 * r62;
    r75 = r75 * r10;
    r75 = r75 * r42;
    r75 = r75 * r12;
    r78 = fmaf(r69, r75, r78);
    r92 = r66 * r16;
    r92 = r92 * r44;
    r92 = fmaf(r111, r92, r9 * r111);
    r92 = fmaf(r111, r110, r92);
    r93 = r26 * r69;
    r78 = fmaf(r72, r93, r78);
    r113 = r6 * r26;
    r78 = fmaf(r74, r113, r78);
    r1 = r6 * r10;
    r1 = r1 * r52;
    r78 = fmaf(r73, r1, r78);
    r78 = fmaf(r92, r108, r78);
    r1 = r2 * r78;
    r113 = r62 * r11;
    r113 = r113 * r11;
    r113 = r113 * r46;
    r93 = r52 * r11;
    r93 = r93 * r97;
    r93 = fmaf(r12, r93, r54 * r113);
    r93 = r93 + r37;
    r37 = r7 * r62;
    r37 = fmaf(r100, r37, r6 * r93);
    r93 = r52 * r69;
    r37 = fmaf(r72, r93, r37);
    r113 = r11 * r92;
    r37 = fmaf(r65, r113, r37);
    r75 = r27 * r62;
    r75 = r75 * r11;
    r75 = r75 * r42;
    r75 = r75 * r12;
    r37 = fmaf(r69, r75, r37);
    r76 = r7 * r10;
    r76 = r76 * r52;
    r37 = fmaf(r73, r76, r37);
    r106 = r11 * r115;
    r106 = r106 * r71;
    r37 = fmaf(r69, r106, r37);
    r37 = fmaf(r26, r64, r37);
    r106 = r3 * r37;
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r45, r43,
        r1, r106);
    r106 = r63 * r10;
    r106 = r106 * r46;
    r1 = r51 * r10;
    r1 = r1 * r97;
    r1 = fmaf(r12, r1, r61 * r106);
    r106 = r41 * r63;
    r106 = r106 * r11;
    r106 = r106 * r11;
    r106 = fmaf(r54, r106, r50 * r74);
    r1 = r1 + r106;
    r43 = r66 * r16;
    r45 = r41 * r63;
    r45 = r45 * r10;
    r76 = r51 * r10;
    r76 = fmaf(r73, r76, r61 * r45);
    r106 = r106 + r76;
    r43 = r43 * r44;
    r43 = fmaf(r9, r106, r106 * r43);
    r43 = fmaf(r106, r110, r43);
    r108 = fmaf(r43, r108, r7 * r1);
    r1 = r6 * r10;
    r1 = r1 * r50;
    r108 = fmaf(r73, r1, r108);
    r110 = r27 * r63;
    r110 = r110 * r10;
    r110 = r110 * r42;
    r110 = r110 * r12;
    r108 = fmaf(r69, r110, r108);
    r45 = r51 * r69;
    r108 = fmaf(r72, r45, r108);
    r75 = r5 * r16;
    r75 = r75 * r44;
    r75 = fmaf(r4, r106, r106 * r75);
    r113 = r8 * r106;
    r75 = fmaf(r60, r113, r75);
    r113 = r10 * r75;
    r113 = r113 * r71;
    r108 = fmaf(r69, r113, r108);
    r60 = r6 * r51;
    r108 = fmaf(r74, r60, r108);
    r108 = fmaf(r63, r96, r108);
    r60 = r2 * r108;
    r113 = r50 * r11;
    r113 = r113 * r97;
    r45 = r63 * r11;
    r45 = r45 * r11;
    r45 = r45 * r46;
    r45 = fmaf(r54, r45, r12 * r113);
    r45 = r45 + r76;
    r76 = r27 * r63;
    r76 = r76 * r11;
    r76 = r76 * r42;
    r76 = r76 * r12;
    r76 = fmaf(r69, r76, r6 * r45);
    r45 = r7 * r10;
    r45 = r45 * r50;
    r76 = fmaf(r73, r45, r76);
    r73 = r50 * r69;
    r76 = fmaf(r72, r73, r76);
    r72 = r11 * r43;
    r76 = fmaf(r65, r72, r76);
    r65 = r7 * r63;
    r76 = fmaf(r100, r65, r76);
    r100 = r11 * r75;
    r100 = r100 * r71;
    r76 = fmaf(r69, r100, r76);
    r76 = fmaf(r51, r64, r76);
    r64 = r3 * r76;
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r60, r64);
    r64 = r3 * r27;
    r64 = r64 * r0;
    r60 = r2 * r27;
    r60 = r60 * r70;
    r60 = fmaf(r107, r60, r77 * r64);
    r64 = r2 * r27;
    r64 = r64 * r70;
    r100 = r3 * r27;
    r100 = r100 * r0;
    r100 = fmaf(r37, r100, r78 * r64);
    r64 = r2 * r27;
    r64 = r64 * r70;
    r70 = r3 * r27;
    r70 = r70 * r0;
    r70 = fmaf(r76, r70, r108 * r64);
    WriteSum3<float, float>((float *)inout_shared, r60, r100, r70);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r70 = r77 * r77;
    r100 = r107 * r107;
    r100 = fmaf(r53, r100, r13 * r70);
    r70 = r78 * r78;
    r60 = r37 * r37;
    r60 = fmaf(r13, r60, r53 * r70);
    r70 = r76 * r76;
    r64 = r108 * r108;
    r64 = fmaf(r53, r64, r13 * r70);
    WriteSum3<float, float>((float *)inout_shared, r100, r60, r64);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r64 = r107 * r78;
    r60 = r77 * r37;
    r60 = fmaf(r13, r60, r53 * r64);
    r64 = r107 * r108;
    r100 = r77 * r76;
    r100 = fmaf(r13, r100, r53 * r64);
    r64 = r37 * r76;
    r70 = r78 * r108;
    r70 = fmaf(r53, r70, r13 * r64);
    WriteSum3<float, float>((float *)inout_shared, r60, r100, r70);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
    float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
    float *principal_point, unsigned int principal_point_num_alloc,
    float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
    float *out_sensor_from_rig_jac,
    unsigned int out_sensor_from_rig_jac_num_alloc,
    float *const out_sensor_from_rig_njtr,
    unsigned int out_sensor_from_rig_njtr_num_alloc,
    float *const out_sensor_from_rig_precond_diag,
    unsigned int out_sensor_from_rig_precond_diag_num_alloc,
    float *const out_sensor_from_rig_precond_tril,
    unsigned int out_sensor_from_rig_precond_tril_num_alloc,
    float *out_point_jac, unsigned int out_point_jac_num_alloc,
    float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
    float *const out_point_precond_diag,
    unsigned int out_point_precond_diag_num_alloc,
    float *const out_point_precond_tril,
    unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel<<<
      n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, sensor_from_rig_indices,
      point, point_num_alloc, point_indices, pixel, pixel_num_alloc, pose,
      pose_num_alloc, focal_and_extra, focal_and_extra_num_alloc,
      principal_point, principal_point_num_alloc, out_res, out_res_num_alloc,
      out_rTr, out_sensor_from_rig_jac, out_sensor_from_rig_jac_num_alloc,
      out_sensor_from_rig_njtr, out_sensor_from_rig_njtr_num_alloc,
      out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, out_point_jac,
      out_point_jac_num_alloc, out_point_njtr, out_point_njtr_num_alloc,
      out_point_precond_diag, out_point_precond_diag_num_alloc,
      out_point_precond_tril, out_point_precond_tril_num_alloc, problem_size);
}

} // namespace caspar