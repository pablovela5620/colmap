#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *pixel,
        unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
        float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
        float *principal_point, unsigned int principal_point_num_alloc,
        float *point, unsigned int point_num_alloc, float *out_res,
        unsigned int out_res_num_alloc, float *const out_rTr,
        float *const out_sensor_from_rig_njtr,
        unsigned int out_sensor_from_rig_njtr_num_alloc,
        float *const out_sensor_from_rig_precond_diag,
        unsigned int out_sensor_from_rig_precond_diag_num_alloc,
        float *const out_sensor_from_rig_precond_tril,
        unsigned int out_sensor_from_rig_precond_tril_num_alloc,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ uint8_t inout_shared[16384];

  __shared__ SharedIndex sensor_from_rig_indices_loc[1024];
  sensor_from_rig_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? sensor_from_rig_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ float out_rTr_local[1];

  float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
      r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30,
      r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45,
      r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60,
      r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75,
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90,
      r91, r92, r93, r94, r95, r96, r97, r98, r99, r100, r101, r102, r103, r104,
      r105, r106, r107, r108, r109, r110, r111;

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
  if (global_thread_idx < problem_size) {
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r13, r14, r15);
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
    r32 = fmaf(r13, r32, r11);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r11, r34, r35);
    r36 = r17 * r18;
    r36 = r36 * r16;
    r37 = r19 * r20;
    r37 = r37 * r16;
    r38 = r36 + r37;
    r39 = r17 * r17;
    r40 = -2.00000000000000000e+00;
    r39 = r39 * r40;
    r41 = 1.00000000000000000e+00;
    r42 = r19 * r19;
    r42 = fmaf(r40, r42, r41);
    r43 = r39 + r42;
    r44 = r18 * r19;
    r44 = r44 * r16;
    r45 = r17 * r20;
    r45 = r45 * r40;
    r46 = r44 + r45;
    r47 = r16 * r31;
    r47 = r47 * r28;
    r48 = r40 * r33;
    r49 = fmaf(r25, r48, r47);
    r50 = r31 * r31;
    r50 = r40 * r50;
    r51 = r41 + r50;
    r52 = r25 * r25;
    r52 = r40 * r52;
    r51 = r51 + r52;
    r32 = fmaf(r11, r38, r32);
    r32 = fmaf(r34, r43, r32);
    r32 = fmaf(r35, r46, r32);
    r32 = fmaf(r15, r49, r32);
    r32 = fmaf(r14, r51, r32);
    r51 = r32 * r32;
    r49 = 9.99999999999999955e-07;
    r43 = r16 * r31;
    r43 = r43 * r25;
    r53 = fmaf(r28, r48, r43);
    r53 = fmaf(r13, r53, r12);
    r12 = r17 * r19;
    r12 = r12 * r16;
    r54 = r18 * r20;
    r54 = r54 * r40;
    r55 = r12 + r54;
    r56 = r18 * r18;
    r56 = r56 * r40;
    r57 = r41 + r56;
    r57 = r57 + r39;
    r39 = r17 * r20;
    r39 = r39 * r16;
    r44 = r44 + r39;
    r58 = r16 * r25;
    r58 = fmaf(r33, r58, r47);
    r47 = r28 * r28;
    r47 = r40 * r47;
    r59 = r41 + r47;
    r59 = r59 + r52;
    r53 = fmaf(r11, r55, r53);
    r53 = fmaf(r35, r57, r53);
    r53 = fmaf(r34, r44, r53);
    r53 = fmaf(r14, r58, r53);
    r53 = fmaf(r15, r59, r53);
    r59 = copysign(1.0, r53);
    r59 = fmaf(r49, r59, r53);
    r49 = r59 * r59;
    r53 = 1.0 / r49;
    r51 = r51 * r53;
    r47 = r41 + r47;
    r47 = r47 + r50;
    r47 = fmaf(r13, r47, r10);
    r26 = fmaf(r31, r48, r26);
    r10 = r16 * r28;
    r10 = fmaf(r33, r10, r43);
    r43 = r18 * r20;
    r43 = r43 * r16;
    r12 = r12 + r43;
    r50 = r19 * r20;
    r50 = r50 * r40;
    r36 = r50 + r36;
    r42 = r56 + r42;
    r47 = fmaf(r14, r26, r47);
    r47 = fmaf(r15, r10, r47);
    r47 = fmaf(r35, r12, r47);
    r47 = fmaf(r34, r36, r47);
    r47 = fmaf(r11, r42, r47);
    r42 = 3.00000000000000000e+00;
    r10 = r47 * r42;
    r26 = r47 * r53;
    r10 = fmaf(r26, r10, r51);
    r56 = r47 * r26;
    r51 = r56 + r51;
    r58 = fmaf(r9, r51, r41);
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         8 * focal_and_extra_num_alloc,
                                         global_thread_idx, r57, r52);
    r60 = r51 * r51;
    r61 = r52 * r51;
    r58 = fmaf(r60, r61, r58);
    r58 = fmaf(r57, r60, r58);
    r61 = 1.0 / r58;
    r62 = r47 * r61;
    r41 = fmaf(r4, r51, r41);
    r63 = r8 * r51;
    r41 = fmaf(r60, r63, r41);
    r41 = fmaf(r5, r60, r41);
    r63 = 1.0 / r59;
    r64 = r41 * r63;
    r62 = fmaf(r64, r62, r7 * r10);
    r10 = r6 * r32;
    r65 = r16 * r26;
    r62 = fmaf(r65, r10, r62);
    r62 = fmaf(r2, r62, r0);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r0, r10);
    r62 = fmaf(r0, r27, r62);
    r0 = r32 * r32;
    r0 = r0 * r42;
    r0 = fmaf(r53, r0, r56);
    r56 = r7 * r16;
    r56 = r56 * r53;
    r56 = r56 * r47;
    r0 = fmaf(r32, r56, r6 * r0);
    r66 = r32 * r61;
    r0 = fmaf(r64, r66, r0);
    r0 = fmaf(r3, r0, r1);
    r0 = fmaf(r10, r27, r0);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r62, r0);
    r10 = fmaf(r62, r62, r0 * r0);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r10 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r10 = r2 * r27;
    r1 = r16 * r28;
    r66 = r18 * r23;
    r67 = 5.00000000000000000e-01;
    r68 = -5.00000000000000000e-01;
    r69 = r17 * r68;
    r70 = r24 * r69;
    r66 = fmaf(r67, r66, r70);
    r71 = r20 * r21;
    r72 = r19 * r22;
    r72 = r72 * r68;
    r71 = fmaf(r68, r71, r72);
    r66 = r66 + r71;
    r73 = r16 * r33;
    r74 = r19 * r24;
    r75 = r22 * r69;
    r74 = fmaf(r67, r74, r75);
    r76 = r20 * r23;
    r77 = r18 * r21;
    r77 = r77 * r68;
    r76 = fmaf(r68, r76, r77);
    r74 = r74 + r76;
    r73 = fmaf(r74, r73, r66 * r1);
    r1 = r16 * r31;
    r78 = r19 * r23;
    r78 = r78 * r67;
    r79 = fmaf(r21, r69, r78);
    r80 = r18 * r22;
    r81 = r20 * r67;
    r82 = r24 * r81;
    r80 = fmaf(r67, r80, r82);
    r79 = r79 + r80;
    r83 = r16 * r25;
    r84 = r68 * r30;
    r85 = fmaf(r22, r81, r84);
    r69 = r23 * r69;
    r86 = fmaf(r68, r29, r69);
    r85 = r85 + r86;
    r83 = fmaf(r85, r83, r79 * r1);
    r73 = r73 + r83;
    r12 = fmaf(r34, r12, r15 * r73);
    r73 = r17 * r18;
    r73 = r73 * r40;
    r37 = r37 + r73;
    r1 = r31 * r85;
    r87 = -4.00000000000000000e+00;
    r1 = r1 * r87;
    r88 = r28 * r74;
    r88 = r88 * r87;
    r89 = r1 + r88;
    r90 = r31 * r40;
    r90 = fmaf(r85, r48, r66 * r90);
    r91 = r16 * r28;
    r92 = r16 * r25;
    r92 = fmaf(r74, r92, r79 * r91);
    r90 = r90 + r92;
    r12 = fmaf(r35, r37, r12);
    r12 = fmaf(r13, r89, r12);
    r12 = fmaf(r14, r90, r12);
    r90 = 6.00000000000000000e+00;
    r89 = r12 * r90;
    r37 = r47 * r47;
    r91 = r16 * r25;
    r93 = r16 * r33;
    r93 = fmaf(r79, r93, r66 * r91);
    r91 = r16 * r28;
    r94 = r16 * r31;
    r94 = fmaf(r74, r94, r85 * r91);
    r93 = r93 + r94;
    r91 = r40 * r28;
    r74 = fmaf(r74, r48, r66 * r91);
    r74 = r74 + r83;
    r74 = fmaf(r13, r74, r14 * r93);
    r93 = r19 * r19;
    r83 = r17 * r17;
    r83 = r83 * r27;
    r91 = r93 + r83;
    r95 = r20 * r20;
    r96 = r18 * r18;
    r96 = r96 * r27;
    r97 = r95 + r96;
    r98 = r91 + r97;
    r99 = r18 * r19;
    r99 = r99 * r40;
    r45 = r45 + r99;
    r100 = r25 * r79;
    r100 = r100 * r87;
    r88 = r88 + r100;
    r74 = fmaf(r34, r98, r74);
    r74 = fmaf(r35, r45, r74);
    r74 = fmaf(r15, r88, r74);
    r88 = -6.00000000000000000e+00;
    r49 = r59 * r49;
    r49 = 1.0 / r49;
    r37 = r37 * r74;
    r37 = r37 * r88;
    r37 = fmaf(r49, r37, r26 * r89);
    r89 = r40 * r32;
    r59 = r32 * r49;
    r89 = r89 * r74;
    r45 = r16 * r32;
    r100 = r1 + r100;
    r1 = r25 * r40;
    r79 = fmaf(r79, r48, r66 * r1);
    r79 = r79 + r94;
    r79 = fmaf(r15, r79, r14 * r100);
    r96 = r93 + r96;
    r93 = r17 * r17;
    r100 = r20 * r20;
    r100 = r100 * r27;
    r94 = r93 + r100;
    r96 = r96 + r94;
    r1 = r16 * r31;
    r98 = r16 * r33;
    r98 = fmaf(r85, r98, r66 * r1);
    r98 = r98 + r92;
    r79 = fmaf(r35, r96, r79);
    r79 = fmaf(r34, r46, r79);
    r79 = fmaf(r13, r98, r79);
    r45 = r45 * r79;
    r45 = fmaf(r53, r45, r59 * r89);
    r37 = r37 + r45;
    r89 = r12 * r61;
    r89 = fmaf(r64, r89, r7 * r37);
    r37 = r6 * r47;
    r37 = r37 * r32;
    r37 = r37 * r87;
    r37 = r37 * r49;
    r98 = r27 * r41;
    r98 = r98 * r74;
    r98 = r98 * r61;
    r46 = r40 * r47;
    r46 = r46 * r47;
    r46 = r46 * r74;
    r46 = fmaf(r49, r46, r12 * r65);
    r45 = r45 + r46;
    r96 = r5 * r16;
    r96 = r96 * r51;
    r96 = fmaf(r45, r96, r4 * r45);
    r92 = r8 * r45;
    r1 = r42 * r60;
    r96 = fmaf(r1, r92, r96);
    r92 = r47 * r96;
    r92 = r92 * r63;
    r89 = fmaf(r61, r92, r89);
    r85 = r6 * r79;
    r89 = fmaf(r65, r85, r89);
    r66 = r6 * r16;
    r66 = r66 * r32;
    r66 = r66 * r12;
    r89 = fmaf(r53, r66, r89);
    r101 = r57 * r16;
    r101 = r101 * r51;
    r101 = fmaf(r45, r101, r9 * r45);
    r102 = r52 * r1;
    r101 = fmaf(r45, r102, r101);
    r103 = r47 * r101;
    r58 = r58 * r58;
    r58 = 1.0 / r58;
    r58 = r27 * r58;
    r58 = r58 * r64;
    r89 = fmaf(r58, r103, r89);
    r89 = fmaf(r74, r37, r89);
    r89 = fmaf(r26, r98, r89);
    r10 = r10 * r62;
    r103 = r3 * r27;
    r66 = r32 * r74;
    r66 = r66 * r88;
    r85 = r32 * r90;
    r85 = r85 * r79;
    r85 = fmaf(r53, r85, r59 * r66);
    r85 = r85 + r46;
    r46 = r32 * r53;
    r46 = fmaf(r98, r46, r6 * r85);
    r85 = r7 * r74;
    r98 = r47 * r87;
    r98 = r98 * r59;
    r46 = fmaf(r98, r85, r46);
    r66 = r79 * r61;
    r46 = fmaf(r64, r66, r46);
    r92 = r7 * r16;
    r92 = r92 * r32;
    r92 = r92 * r12;
    r46 = fmaf(r53, r92, r46);
    r104 = r32 * r96;
    r104 = r104 * r63;
    r46 = fmaf(r61, r104, r46);
    r105 = r32 * r58;
    r46 = fmaf(r79, r56, r46);
    r46 = fmaf(r101, r105, r46);
    r103 = r103 * r0;
    r103 = fmaf(r46, r103, r89 * r10);
    r10 = r2 * r27;
    r104 = r16 * r28;
    r92 = r20 * r22;
    r92 = r92 * r68;
    r30 = fmaf(r67, r30, r92);
    r30 = r30 + r86;
    r86 = r16 * r33;
    r66 = r17 * r21;
    r66 = r66 * r67;
    r78 = r78 + r66;
    r85 = r18 * r22;
    r78 = fmaf(r68, r85, r78);
    r78 = r78 + r82;
    r86 = fmaf(r78, r86, r30 * r104);
    r104 = r16 * r31;
    r82 = r19 * r24;
    r82 = r82 * r68;
    r77 = r77 + r82;
    r77 = r77 + r75;
    r77 = fmaf(r23, r81, r77);
    r75 = r16 * r25;
    r85 = r17 * r24;
    r106 = r18 * r23;
    r106 = r106 * r68;
    r85 = fmaf(r67, r85, r106);
    r85 = r85 + r71;
    r75 = fmaf(r85, r75, r77 * r104);
    r86 = r86 + r75;
    r104 = r17 * r19;
    r104 = r104 * r40;
    r54 = r54 + r104;
    r54 = fmaf(r11, r54, r15 * r86);
    r86 = r19 * r19;
    r86 = r86 * r27;
    r93 = r93 + r86;
    r93 = r93 + r97;
    r97 = r31 * r87;
    r97 = r97 * r85;
    r71 = r28 * r87;
    r71 = r71 * r78;
    r107 = r97 + r71;
    r108 = r31 * r40;
    r108 = fmaf(r85, r48, r30 * r108);
    r109 = r16 * r25;
    r110 = r16 * r28;
    r110 = fmaf(r77, r110, r78 * r109);
    r108 = r108 + r110;
    r54 = fmaf(r35, r93, r54);
    r54 = fmaf(r13, r107, r54);
    r54 = fmaf(r14, r108, r54);
    r108 = r90 * r54;
    r107 = r47 * r47;
    r93 = r16 * r25;
    r109 = r16 * r33;
    r109 = fmaf(r77, r109, r30 * r93);
    r93 = r16 * r31;
    r111 = r16 * r28;
    r111 = fmaf(r85, r111, r78 * r93);
    r109 = r109 + r111;
    r93 = r40 * r28;
    r78 = fmaf(r78, r48, r30 * r93);
    r78 = r78 + r75;
    r78 = fmaf(r13, r78, r14 * r109);
    r109 = r18 * r18;
    r86 = r109 + r86;
    r94 = r94 + r86;
    r75 = r25 * r87;
    r75 = r75 * r77;
    r71 = r75 + r71;
    r78 = fmaf(r35, r55, r78);
    r78 = fmaf(r11, r94, r78);
    r78 = fmaf(r15, r71, r78);
    r71 = r88 * r78;
    r107 = r107 * r49;
    r107 = fmaf(r71, r107, r26 * r108);
    r108 = r40 * r32;
    r108 = r108 * r78;
    r94 = r16 * r32;
    r55 = r25 * r40;
    r77 = fmaf(r77, r48, r30 * r55);
    r77 = r77 + r111;
    r38 = fmaf(r35, r38, r15 * r77);
    r99 = r39 + r99;
    r39 = r16 * r31;
    r35 = r16 * r33;
    r35 = fmaf(r85, r35, r30 * r39);
    r35 = r35 + r110;
    r97 = r75 + r97;
    r38 = fmaf(r11, r99, r38);
    r38 = fmaf(r13, r35, r38);
    r38 = fmaf(r14, r97, r38);
    r94 = r94 * r38;
    r94 = fmaf(r53, r94, r59 * r108);
    r107 = r107 + r94;
    r108 = r6 * r38;
    r108 = fmaf(r65, r108, r7 * r107);
    r107 = r40 * r47;
    r107 = r107 * r47;
    r107 = r107 * r78;
    r107 = fmaf(r49, r107, r54 * r65);
    r94 = r94 + r107;
    r97 = r5 * r16;
    r97 = r97 * r51;
    r97 = fmaf(r94, r97, r4 * r94);
    r35 = r8 * r94;
    r97 = fmaf(r1, r35, r97);
    r35 = r47 * r97;
    r35 = r35 * r63;
    r108 = fmaf(r61, r35, r108);
    r99 = r54 * r61;
    r108 = fmaf(r64, r99, r108);
    r75 = r6 * r16;
    r75 = r75 * r32;
    r75 = r75 * r54;
    r108 = fmaf(r53, r75, r108);
    r110 = r27 * r41;
    r110 = r110 * r78;
    r110 = r110 * r61;
    r108 = fmaf(r26, r110, r108);
    r39 = r57 * r16;
    r39 = r39 * r51;
    r39 = fmaf(r94, r39, r9 * r94);
    r39 = fmaf(r94, r102, r39);
    r85 = r47 * r39;
    r108 = fmaf(r58, r85, r108);
    r108 = fmaf(r78, r37, r108);
    r10 = r10 * r62;
    r85 = r3 * r27;
    r110 = r32 * r59;
    r75 = r32 * r90;
    r75 = r75 * r38;
    r75 = fmaf(r53, r75, r71 * r110);
    r75 = r75 + r107;
    r75 = fmaf(r38, r56, r6 * r75);
    r107 = r38 * r61;
    r75 = fmaf(r64, r107, r75);
    r110 = r7 * r16;
    r110 = r110 * r32;
    r110 = r110 * r54;
    r75 = fmaf(r53, r110, r75);
    r71 = r7 * r78;
    r75 = fmaf(r98, r71, r75);
    r99 = r27 * r32;
    r99 = r99 * r41;
    r99 = r99 * r78;
    r99 = r99 * r53;
    r75 = fmaf(r61, r99, r75);
    r35 = r32 * r97;
    r35 = r35 * r63;
    r75 = fmaf(r61, r35, r75);
    r75 = fmaf(r39, r105, r75);
    r85 = r85 * r0;
    r85 = fmaf(r75, r85, r108 * r10);
    r10 = r3 * r27;
    r35 = r32 * r88;
    r99 = r25 * r87;
    r69 = r92 + r69;
    r69 = r69 + r84;
    r69 = fmaf(r67, r29, r69);
    r99 = r99 * r69;
    r29 = r28 * r87;
    r106 = r72 + r106;
    r106 = r106 + r70;
    r106 = fmaf(r21, r81, r106);
    r29 = r29 * r106;
    r81 = r99 + r29;
    r70 = r16 * r25;
    r72 = r17 * r22;
    r72 = fmaf(r67, r72, r82);
    r72 = r72 + r76;
    r76 = r16 * r33;
    r76 = fmaf(r69, r76, r72 * r70);
    r70 = r16 * r28;
    r82 = r19 * r23;
    r82 = fmaf(r68, r82, r66);
    r82 = r82 + r80;
    r80 = r16 * r31;
    r80 = fmaf(r106, r80, r82 * r70);
    r76 = r76 + r80;
    r76 = fmaf(r14, r76, r15 * r81);
    r104 = r43 + r104;
    r43 = r40 * r28;
    r43 = fmaf(r106, r48, r72 * r43);
    r81 = r16 * r25;
    r70 = r16 * r31;
    r70 = fmaf(r69, r70, r82 * r81);
    r43 = r43 + r70;
    r76 = fmaf(r34, r104, r76);
    r76 = fmaf(r11, r44, r76);
    r76 = fmaf(r13, r43, r76);
    r35 = r35 * r76;
    r43 = r32 * r90;
    r87 = r31 * r87;
    r87 = r87 * r82;
    r99 = r99 + r87;
    r44 = r16 * r31;
    r104 = r16 * r33;
    r104 = fmaf(r82, r104, r72 * r44);
    r44 = r16 * r28;
    r81 = r16 * r25;
    r81 = fmaf(r106, r81, r69 * r44);
    r104 = r104 + r81;
    r104 = fmaf(r13, r104, r14 * r99);
    r99 = r25 * r40;
    r69 = fmaf(r69, r48, r72 * r99);
    r69 = r69 + r80;
    r73 = r50 + r73;
    r83 = r95 + r83;
    r83 = r83 + r86;
    r104 = fmaf(r15, r69, r104);
    r104 = fmaf(r34, r73, r104);
    r104 = fmaf(r11, r83, r104);
    r43 = r43 * r104;
    r43 = fmaf(r53, r43, r59 * r35);
    r35 = r40 * r47;
    r35 = r35 * r47;
    r35 = r35 * r76;
    r83 = r31 * r40;
    r48 = fmaf(r82, r48, r72 * r83);
    r48 = r48 + r81;
    r29 = r87 + r29;
    r29 = fmaf(r13, r29, r14 * r48);
    r100 = r109 + r100;
    r100 = r100 + r91;
    r91 = r16 * r28;
    r109 = r16 * r33;
    r109 = fmaf(r106, r109, r72 * r91);
    r109 = r109 + r70;
    r29 = fmaf(r11, r36, r29);
    r29 = fmaf(r34, r100, r29);
    r29 = fmaf(r15, r109, r29);
    r35 = fmaf(r29, r65, r49 * r35);
    r43 = r43 + r35;
    r109 = r104 * r61;
    r109 = fmaf(r64, r109, r6 * r43);
    r43 = r5 * r16;
    r15 = r40 * r32;
    r15 = r15 * r76;
    r100 = r16 * r32;
    r100 = r100 * r104;
    r100 = fmaf(r53, r100, r59 * r15);
    r35 = r35 + r100;
    r43 = r43 * r51;
    r43 = fmaf(r4, r35, r35 * r43);
    r15 = r8 * r35;
    r43 = fmaf(r1, r15, r43);
    r15 = r32 * r43;
    r15 = r15 * r63;
    r109 = fmaf(r61, r15, r109);
    r34 = r57 * r16;
    r34 = r34 * r51;
    r34 = fmaf(r9, r35, r35 * r34);
    r34 = fmaf(r35, r102, r34);
    r36 = r7 * r16;
    r36 = r36 * r32;
    r36 = r36 * r29;
    r109 = fmaf(r53, r36, r109);
    r11 = r7 * r76;
    r109 = fmaf(r98, r11, r109);
    r70 = r27 * r32;
    r70 = r70 * r41;
    r70 = r70 * r76;
    r70 = r70 * r53;
    r109 = fmaf(r61, r70, r109);
    r109 = fmaf(r34, r105, r109);
    r109 = fmaf(r104, r56, r109);
    r10 = r10 * r0;
    r70 = r2 * r27;
    r11 = r47 * r47;
    r11 = r11 * r88;
    r11 = r11 * r76;
    r36 = r90 * r29;
    r36 = fmaf(r26, r36, r49 * r11);
    r36 = r36 + r100;
    r100 = r27 * r41;
    r100 = r100 * r76;
    r100 = r100 * r61;
    r100 = fmaf(r26, r100, r7 * r36);
    r36 = r29 * r61;
    r100 = fmaf(r64, r36, r100);
    r11 = r6 * r16;
    r11 = r11 * r32;
    r11 = r11 * r29;
    r100 = fmaf(r53, r11, r100);
    r15 = r47 * r34;
    r100 = fmaf(r58, r15, r100);
    r91 = r47 * r43;
    r91 = r91 * r63;
    r100 = fmaf(r61, r91, r100);
    r106 = r6 * r104;
    r100 = fmaf(r65, r106, r100);
    r100 = fmaf(r76, r37, r100);
    r70 = r70 * r62;
    r70 = fmaf(r100, r70, r109 * r10);
    r10 = r2 * r27;
    r106 = r6 * r16;
    r106 = r106 * r32;
    r91 = r52 * r90;
    r91 = r91 * r26;
    r91 = fmaf(r60, r91, r9 * r65);
    r15 = r57 * r51;
    r11 = 4.00000000000000000e+00;
    r15 = r15 * r11;
    r91 = fmaf(r26, r15, r91);
    r36 = r47 * r91;
    r36 = fmaf(r58, r36, r53 * r106);
    r106 = r7 * r90;
    r36 = fmaf(r26, r106, r36);
    r72 = r5 * r51;
    r72 = r72 * r11;
    r72 = fmaf(r26, r72, r4 * r65);
    r13 = r8 * r90;
    r13 = r13 * r26;
    r72 = fmaf(r60, r13, r72);
    r13 = r47 * r72;
    r13 = r13 * r63;
    r36 = fmaf(r61, r13, r36);
    r64 = r61 * r64;
    r36 = r36 + r64;
    r10 = r10 * r62;
    r13 = r3 * r27;
    r106 = r32 * r72;
    r106 = r106 * r63;
    r106 = fmaf(r61, r106, r91 * r105);
    r48 = r7 * r16;
    r48 = r48 * r32;
    r65 = fmaf(r6, r65, r53 * r48);
    r106 = r106 + r65;
    r13 = r13 * r0;
    r13 = fmaf(r106, r13, r36 * r10);
    WriteSum4<float, float>((float *)inout_shared, r103, r85, r70, r13);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r13 = r3 * r27;
    r64 = r56 + r64;
    r56 = r4 * r16;
    r56 = r56 * r32;
    r70 = r32 * r90;
    r70 = r70 * r53;
    r70 = r70 * r60;
    r56 = fmaf(r8, r70, r53 * r56);
    r60 = r5 * r32;
    r60 = r60 * r51;
    r60 = r60 * r11;
    r56 = fmaf(r53, r60, r56);
    r60 = r32 * r56;
    r60 = r60 * r63;
    r64 = fmaf(r61, r60, r64);
    r11 = r9 * r16;
    r11 = r11 * r32;
    r70 = fmaf(r52, r70, r53 * r11);
    r11 = r32 * r53;
    r70 = fmaf(r15, r11, r70);
    r11 = r6 * r32;
    r11 = r11 * r90;
    r64 = fmaf(r53, r11, r64);
    r64 = fmaf(r70, r105, r64);
    r13 = r13 * r0;
    r11 = r2 * r27;
    r60 = r47 * r70;
    r15 = r47 * r56;
    r15 = r15 * r63;
    r15 = fmaf(r61, r15, r58 * r60);
    r15 = r15 + r65;
    r11 = r11 * r62;
    r11 = fmaf(r15, r11, r64 * r13);
    r13 = r3 * r27;
    r65 = r40 * r47;
    r65 = r65 * r47;
    r65 = r65 * r49;
    r60 = r32 * r88;
    r60 = fmaf(r59, r60, r65);
    r85 = r5 * r16;
    r103 = r40 * r32;
    r103 = r103 * r59;
    r65 = r65 + r103;
    r85 = r85 * r51;
    r85 = fmaf(r4, r65, r65 * r85);
    r10 = r8 * r65;
    r85 = fmaf(r1, r10, r85);
    r10 = r32 * r85;
    r10 = r10 * r63;
    r10 = fmaf(r61, r10, r6 * r60);
    r60 = r57 * r16;
    r60 = r60 * r51;
    r60 = fmaf(r9, r65, r65 * r60);
    r60 = fmaf(r65, r102, r60);
    r102 = r27 * r32;
    r102 = r102 * r41;
    r102 = r102 * r53;
    r10 = fmaf(r61, r102, r10);
    r10 = fmaf(r7, r98, r10);
    r10 = fmaf(r60, r105, r10);
    r13 = r13 * r0;
    r0 = r2 * r27;
    r102 = r47 * r47;
    r102 = r102 * r88;
    r102 = fmaf(r49, r102, r103);
    r102 = fmaf(r7, r102, r37);
    r37 = r27 * r41;
    r37 = r37 * r61;
    r102 = fmaf(r26, r37, r102);
    r26 = r47 * r60;
    r102 = fmaf(r58, r26, r102);
    r58 = r47 * r85;
    r58 = r58 * r63;
    r102 = fmaf(r61, r58, r102);
    r0 = r0 * r62;
    r0 = fmaf(r102, r0, r10 * r13);
    WriteSum2<float, float>((float *)inout_shared, r11, r0);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r0 = r3 * r3;
    r11 = r46 * r0;
    r13 = r2 * r2;
    r62 = r89 * r13;
    r89 = fmaf(r89, r62, r46 * r11);
    r46 = r75 * r75;
    r58 = r108 * r108;
    r58 = fmaf(r13, r58, r0 * r46);
    r46 = r100 * r100;
    r26 = r109 * r109;
    r26 = fmaf(r0, r26, r13 * r46);
    r46 = r106 * r106;
    r37 = r36 * r36;
    r37 = fmaf(r13, r37, r0 * r46);
    WriteSum4<float, float>((float *)inout_shared, r89, r58, r26, r37);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r37 = r64 * r64;
    r26 = r15 * r15;
    r26 = fmaf(r13, r26, r0 * r37);
    r37 = r10 * r10;
    r58 = r102 * r102;
    r58 = fmaf(r13, r58, r0 * r37);
    WriteSum2<float, float>((float *)inout_shared, r26, r58);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r58 = fmaf(r75, r11, r108 * r62);
    r26 = fmaf(r100, r62, r109 * r11);
    r37 = fmaf(r36, r62, r106 * r11);
    r89 = fmaf(r64, r11, r15 * r62);
    WriteSum4<float, float>((float *)inout_shared, r58, r26, r37, r89);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r62 = fmaf(r102, r62, r10 * r11);
    r11 = r108 * r100;
    r89 = r75 * r109;
    r89 = fmaf(r0, r89, r13 * r11);
    r11 = r75 * r106;
    r37 = r108 * r36;
    r37 = fmaf(r13, r37, r0 * r11);
    r11 = r75 * r64;
    r26 = r108 * r15;
    r26 = fmaf(r13, r26, r0 * r11);
    WriteSum4<float, float>((float *)inout_shared, r62, r89, r37, r26);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r26 = r108 * r102;
    r37 = r75 * r10;
    r37 = fmaf(r0, r37, r13 * r26);
    r26 = r109 * r106;
    r89 = r100 * r36;
    r89 = fmaf(r13, r89, r0 * r26);
    r26 = r100 * r15;
    r62 = r109 * r64;
    r62 = fmaf(r0, r62, r13 * r26);
    r26 = r109 * r10;
    r11 = r100 * r102;
    r11 = fmaf(r13, r11, r0 * r26);
    WriteSum4<float, float>((float *)inout_shared, r37, r89, r62, r11);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r11 = r106 * r64;
    r62 = r36 * r15;
    r62 = fmaf(r13, r62, r0 * r11);
    r11 = r106 * r10;
    r89 = r36 * r102;
    r89 = fmaf(r13, r89, r0 * r11);
    r11 = r64 * r10;
    r37 = r15 * r102;
    r37 = fmaf(r13, r37, r0 * r11);
    WriteSum3<float, float>((float *)inout_shared, r62, r89, r37);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
    float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
    float *principal_point, unsigned int principal_point_num_alloc,
    float *point, unsigned int point_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr,
    float *const out_sensor_from_rig_njtr,
    unsigned int out_sensor_from_rig_njtr_num_alloc,
    float *const out_sensor_from_rig_precond_diag,
    unsigned int out_sensor_from_rig_precond_diag_num_alloc,
    float *const out_sensor_from_rig_precond_tril,
    unsigned int out_sensor_from_rig_precond_tril_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirstKernel<<<
      n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, sensor_from_rig_indices,
      pixel, pixel_num_alloc, pose, pose_num_alloc, focal_and_extra,
      focal_and_extra_num_alloc, principal_point, principal_point_num_alloc,
      point, point_num_alloc, out_res, out_res_num_alloc, out_rTr,
      out_sensor_from_rig_njtr, out_sensor_from_rig_njtr_num_alloc,
      out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, problem_size);
}

} // namespace caspar