#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        SharedIndex *sensor_from_rig_indices, float *pixel,
        unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
        float *focal, unsigned int focal_num_alloc, float *principal_point,
        unsigned int principal_point_num_alloc, float *point,
        unsigned int point_num_alloc, float *out_res,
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
      r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(principal_point,
                                         0 * principal_point_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r2 = fmaf(r2, r4, r0);
    r0 = 9.99999999999999955e-07;
  };
  LoadShared<3, float, float>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r5, r6,
                       r7);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r8, r9, r10);
  };
  LoadShared<4, float, float>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                              sensor_from_rig_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       sensor_from_rig_indices_loc[threadIdx.x].target, r11,
                       r12, r13, r14);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(pose, 0 * pose_num_alloc,
                                         global_thread_idx, r15, r16, r17, r18);
    r19 = fmaf(r11, r16, r14 * r17);
    r20 = r12 * r15;
    r19 = fmaf(r4, r20, r19);
    r19 = fmaf(r13, r18, r19);
    r20 = 2.00000000000000000e+00;
    r21 = fmaf(r11, r18, r14 * r15);
    r22 = r13 * r16;
    r21 = fmaf(r4, r22, r21);
    r21 = fmaf(r12, r17, r21);
    r22 = r20 * r21;
    r23 = r19 * r22;
    r24 = r11 * r17;
    r24 = fmaf(r4, r24, r14 * r16);
    r25 = r12 * r18;
    r26 = r13 * r15;
    r24 = r24 + r25;
    r24 = r24 + r26;
    r27 = -2.00000000000000000e+00;
    r28 = fmaf(r12, r16, r11 * r15);
    r28 = fmaf(r13, r17, r28);
    r28 = fmaf(r4, r28, r14 * r18);
    r29 = r27 * r28;
    r30 = fmaf(r24, r29, r23);
    r30 = fmaf(r8, r30, r7);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r7, r31, r32);
    r33 = r11 * r13;
    r33 = r33 * r20;
    r34 = r12 * r14;
    r34 = r34 * r27;
    r35 = r33 + r34;
    r36 = r11 * r11;
    r36 = r36 * r27;
    r37 = 1.00000000000000000e+00;
    r38 = r12 * r12;
    r38 = fmaf(r27, r38, r37);
    r39 = r36 + r38;
    r40 = r12 * r13;
    r40 = r40 * r20;
    r41 = r11 * r14;
    r41 = r41 * r20;
    r42 = r40 + r41;
    r43 = r20 * r19;
    r43 = r43 * r24;
    r44 = fmaf(r28, r22, r43);
    r45 = r24 * r24;
    r45 = r27 * r45;
    r46 = r37 + r45;
    r47 = r21 * r21;
    r47 = r47 * r27;
    r46 = r46 + r47;
    r30 = fmaf(r7, r35, r30);
    r30 = fmaf(r32, r39, r30);
    r30 = fmaf(r31, r42, r30);
    r30 = fmaf(r9, r44, r30);
    r30 = fmaf(r10, r46, r30);
    r46 = copysign(1.0, r30);
    r46 = fmaf(r0, r46, r30);
    r0 = 1.0 / r46;
    ReadIdx2<1024, float, float, float2>(focal, 0 * focal_num_alloc,
                                         global_thread_idx, r30, r44);
    r45 = r37 + r45;
    r39 = r19 * r19;
    r39 = r39 * r27;
    r45 = r45 + r39;
    r45 = fmaf(r8, r45, r5);
    r5 = r24 * r22;
    r48 = fmaf(r19, r29, r5);
    r49 = r20 * r24;
    r49 = fmaf(r28, r49, r23);
    r23 = r12 * r14;
    r23 = r23 * r20;
    r33 = r33 + r23;
    r50 = r13 * r14;
    r50 = r50 * r27;
    r51 = r11 * r12;
    r51 = r51 * r20;
    r52 = r50 + r51;
    r53 = r13 * r13;
    r53 = r53 * r27;
    r38 = r53 + r38;
    r45 = fmaf(r9, r48, r45);
    r45 = fmaf(r10, r49, r45);
    r45 = fmaf(r32, r33, r45);
    r45 = fmaf(r31, r52, r45);
    r45 = fmaf(r7, r38, r45);
    r38 = r30 * r45;
    r2 = fmaf(r0, r38, r2);
    r3 = fmaf(r3, r4, r1);
    r1 = r20 * r19;
    r1 = fmaf(r28, r1, r5);
    r1 = fmaf(r8, r1, r6);
    r6 = r13 * r14;
    r6 = r6 * r20;
    r51 = r51 + r6;
    r53 = r37 + r53;
    r53 = r53 + r36;
    r36 = r11 * r14;
    r36 = r36 * r27;
    r40 = r40 + r36;
    r43 = fmaf(r21, r29, r43);
    r39 = r37 + r39;
    r39 = r39 + r47;
    r1 = fmaf(r7, r51, r1);
    r1 = fmaf(r31, r53, r1);
    r1 = fmaf(r32, r40, r1);
    r1 = fmaf(r10, r43, r1);
    r1 = fmaf(r9, r39, r1);
    r39 = r44 * r1;
    r3 = fmaf(r0, r39, r3);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r2, r3);
    r43 = fmaf(r2, r2, r3 * r3);
  };
  SumStore<float>(
      out_rTr_local, (float *)inout_shared, 0, global_thread_idx < problem_size,
      (global_thread_idx < problem_size ? r43 : static_cast<float>(0)));
  if (global_thread_idx < problem_size) {
    r43 = r4 * r3;
    r53 = -4.00000000000000000e+00;
    r47 = r21 * r53;
    r37 = r13 * r17;
    r5 = 5.00000000000000000e-01;
    r37 = r37 * r5;
    r49 = -5.00000000000000000e-01;
    r48 = r11 * r49;
    r54 = fmaf(r15, r48, r37);
    r55 = r12 * r16;
    r56 = r14 * r5;
    r57 = r18 * r56;
    r55 = fmaf(r5, r55, r57);
    r54 = r54 + r55;
    r47 = r47 * r54;
    r58 = r49 * r26;
    r59 = fmaf(r16, r56, r58);
    r60 = r17 * r48;
    r61 = fmaf(r49, r25, r60);
    r59 = r59 + r61;
    r62 = r19 * r53;
    r63 = r59 * r62;
    r64 = r47 + r63;
    r65 = r21 * r27;
    r66 = r12 * r17;
    r67 = r18 * r48;
    r66 = fmaf(r5, r66, r67);
    r68 = r14 * r15;
    r69 = r13 * r16;
    r69 = r69 * r49;
    r68 = fmaf(r49, r68, r69);
    r66 = r66 + r68;
    r65 = fmaf(r54, r29, r66 * r65);
    r70 = r20 * r24;
    r71 = r20 * r19;
    r72 = r13 * r18;
    r48 = r16 * r48;
    r72 = fmaf(r5, r72, r48);
    r73 = r14 * r17;
    r74 = r12 * r15;
    r74 = r74 * r49;
    r73 = fmaf(r49, r73, r74);
    r72 = r72 + r73;
    r71 = fmaf(r72, r71, r59 * r70);
    r65 = r65 + r71;
    r65 = fmaf(r10, r65, r9 * r64);
    r64 = r11 * r11;
    r70 = r14 * r14;
    r70 = r70 * r4;
    r75 = r64 + r70;
    r76 = r13 * r13;
    r77 = r12 * r12;
    r77 = r77 * r4;
    r78 = r76 + r77;
    r79 = r75 + r78;
    r80 = r20 * r19;
    r81 = r20 * r28;
    r81 = fmaf(r59, r81, r66 * r80);
    r80 = r20 * r24;
    r80 = fmaf(r72, r22, r54 * r80);
    r81 = r81 + r80;
    r65 = fmaf(r32, r79, r65);
    r65 = fmaf(r31, r40, r65);
    r65 = fmaf(r8, r81, r65);
    r81 = r44 * r65;
    r40 = r20 * r28;
    r40 = fmaf(r66, r22, r54 * r40);
    r40 = r40 + r71;
    r71 = r27 * r24;
    r71 = fmaf(r72, r29, r66 * r71);
    r79 = r20 * r19;
    r79 = fmaf(r59, r22, r54 * r79);
    r71 = r71 + r79;
    r71 = fmaf(r8, r71, r9 * r40);
    r40 = r14 * r14;
    r54 = r11 * r11;
    r54 = r54 * r4;
    r82 = r40 + r54;
    r78 = r78 + r82;
    r83 = r12 * r13;
    r83 = r83 * r27;
    r36 = r36 + r83;
    r84 = r24 * r53;
    r84 = r84 * r72;
    r47 = r47 + r84;
    r71 = fmaf(r31, r78, r71);
    r71 = fmaf(r32, r36, r71);
    r71 = fmaf(r10, r47, r71);
    r47 = r46 * r46;
    r36 = 1.0 / r47;
    r78 = r4 * r36;
    r85 = r71 * r78;
    r85 = fmaf(r39, r85, r0 * r81);
    r81 = r4 * r2;
    r86 = r20 * r24;
    r87 = r20 * r28;
    r87 = fmaf(r72, r87, r66 * r86);
    r87 = r87 + r79;
    r33 = fmaf(r31, r33, r10 * r87);
    r87 = r11 * r12;
    r87 = r87 * r27;
    r6 = r6 + r87;
    r63 = r84 + r63;
    r84 = r19 * r27;
    r59 = fmaf(r59, r29, r66 * r84);
    r59 = r59 + r80;
    r33 = fmaf(r32, r6, r33);
    r33 = fmaf(r8, r63, r33);
    r33 = fmaf(r9, r59, r33);
    r59 = r30 * r33;
    r63 = r78 * r38;
    r59 = fmaf(r71, r63, r0 * r59);
    r81 = fmaf(r59, r81, r85 * r43);
    r43 = r4 * r2;
    r6 = r20 * r28;
    r80 = r13 * r18;
    r80 = r80 * r49;
    r74 = r74 + r80;
    r74 = r74 + r48;
    r74 = fmaf(r17, r56, r74);
    r48 = r14 * r16;
    r48 = r48 * r49;
    r26 = fmaf(r5, r26, r48);
    r26 = r26 + r61;
    r6 = fmaf(r26, r22, r74 * r6);
    r61 = r20 * r19;
    r84 = r11 * r15;
    r84 = r84 * r5;
    r37 = r37 + r84;
    r66 = r12 * r16;
    r37 = fmaf(r49, r66, r37);
    r37 = r37 + r57;
    r57 = r20 * r24;
    r66 = r11 * r18;
    r79 = r12 * r17;
    r79 = r79 * r49;
    r66 = fmaf(r5, r66, r79);
    r66 = r66 + r68;
    r57 = fmaf(r66, r57, r37 * r61);
    r6 = r6 + r57;
    r61 = r27 * r24;
    r61 = fmaf(r37, r29, r26 * r61);
    r68 = r20 * r19;
    r68 = fmaf(r66, r22, r74 * r68);
    r61 = r61 + r68;
    r61 = fmaf(r8, r61, r9 * r6);
    r6 = r12 * r12;
    r86 = r13 * r13;
    r86 = r86 * r4;
    r72 = r6 + r86;
    r75 = r75 + r72;
    r88 = r24 * r53;
    r88 = r88 * r37;
    r89 = r21 * r53;
    r89 = r89 * r74;
    r90 = r88 + r89;
    r61 = fmaf(r32, r35, r61);
    r61 = fmaf(r7, r75, r61);
    r61 = fmaf(r10, r90, r61);
    r90 = r20 * r24;
    r75 = r20 * r28;
    r75 = fmaf(r37, r75, r26 * r90);
    r75 = r75 + r68;
    r68 = r11 * r13;
    r68 = r68 * r27;
    r34 = r34 + r68;
    r34 = fmaf(r7, r34, r10 * r75);
    r40 = r64 + r40;
    r40 = r40 + r77;
    r40 = r40 + r86;
    r86 = r66 * r62;
    r88 = r88 + r86;
    r77 = r19 * r27;
    r77 = fmaf(r66, r29, r26 * r77);
    r64 = r20 * r24;
    r37 = fmaf(r37, r22, r74 * r64);
    r77 = r77 + r37;
    r34 = fmaf(r32, r40, r34);
    r34 = fmaf(r8, r88, r34);
    r34 = fmaf(r9, r77, r34);
    r77 = r30 * r34;
    r77 = fmaf(r0, r77, r61 * r63);
    r88 = r4 * r3;
    r40 = r61 * r78;
    r64 = r21 * r27;
    r74 = fmaf(r74, r29, r26 * r64);
    r74 = r74 + r57;
    r51 = fmaf(r32, r51, r10 * r74);
    r83 = r41 + r83;
    r41 = r20 * r19;
    r32 = r20 * r28;
    r32 = fmaf(r66, r32, r26 * r41);
    r32 = r32 + r37;
    r86 = r89 + r86;
    r51 = fmaf(r7, r83, r51);
    r51 = fmaf(r8, r32, r51);
    r51 = fmaf(r9, r86, r51);
    r86 = r44 * r51;
    r86 = fmaf(r0, r86, r39 * r40);
    r88 = fmaf(r86, r88, r77 * r43);
    r43 = r4 * r3;
    r40 = r21 * r53;
    r60 = r48 + r60;
    r60 = r60 + r58;
    r60 = fmaf(r5, r25, r60);
    r40 = r40 * r60;
    r25 = r13 * r17;
    r25 = fmaf(r49, r25, r84);
    r25 = r25 + r55;
    r62 = r25 * r62;
    r55 = r40 + r62;
    r84 = r20 * r19;
    r49 = r11 * r16;
    r49 = fmaf(r5, r49, r80);
    r49 = r49 + r73;
    r73 = r20 * r28;
    r73 = fmaf(r25, r73, r49 * r84);
    r84 = r20 * r24;
    r79 = r69 + r79;
    r79 = r79 + r67;
    r79 = fmaf(r15, r56, r79);
    r84 = fmaf(r79, r22, r60 * r84);
    r73 = r73 + r84;
    r73 = fmaf(r8, r73, r9 * r55);
    r55 = r21 * r27;
    r55 = fmaf(r60, r29, r49 * r55);
    r56 = r20 * r24;
    r67 = r20 * r19;
    r67 = fmaf(r79, r67, r25 * r56);
    r55 = r55 + r67;
    r87 = r50 + r87;
    r72 = r82 + r72;
    r73 = fmaf(r10, r55, r73);
    r73 = fmaf(r31, r87, r73);
    r73 = fmaf(r7, r72, r73);
    r72 = r44 * r73;
    r53 = r24 * r53;
    r53 = r53 * r79;
    r40 = r40 + r53;
    r87 = r20 * r28;
    r87 = fmaf(r49, r22, r60 * r87);
    r87 = r87 + r67;
    r87 = fmaf(r9, r87, r10 * r40);
    r68 = r23 + r68;
    r23 = r27 * r24;
    r23 = fmaf(r79, r29, r49 * r23);
    r40 = r20 * r19;
    r22 = fmaf(r25, r22, r60 * r40);
    r23 = r23 + r22;
    r87 = fmaf(r31, r68, r87);
    r87 = fmaf(r7, r42, r87);
    r87 = fmaf(r8, r23, r87);
    r23 = r87 * r78;
    r23 = fmaf(r39, r23, r0 * r72);
    r72 = r4 * r2;
    r42 = r19 * r27;
    r29 = fmaf(r25, r29, r49 * r42);
    r29 = r29 + r84;
    r62 = r53 + r62;
    r62 = fmaf(r8, r62, r9 * r29);
    r76 = r6 + r76;
    r76 = r76 + r70;
    r76 = r76 + r54;
    r54 = r20 * r24;
    r70 = r20 * r28;
    r70 = fmaf(r79, r70, r49 * r54);
    r70 = r70 + r22;
    r62 = fmaf(r7, r52, r62);
    r62 = fmaf(r31, r76, r62);
    r62 = fmaf(r10, r70, r62);
    r70 = r30 * r62;
    r70 = fmaf(r87, r63, r0 * r70);
    r72 = fmaf(r70, r72, r23 * r43);
    r43 = r30 * r4;
    r43 = r43 * r2;
    r43 = r43 * r0;
    WriteSum4<float, float>((float *)inout_shared, r81, r88, r72, r43);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_njtr,
                           0 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r43 = r44 * r4;
    r43 = r43 * r3;
    r43 = r43 * r0;
    r72 = r3 * r36;
    r88 = r2 * r36;
    r88 = fmaf(r38, r88, r39 * r72);
    WriteSum2<float, float>((float *)inout_shared, r43, r88);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_njtr,
                           4 * out_sensor_from_rig_njtr_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r88 = r30 * r30;
    r88 = r88 * r36;
    r43 = fmaf(r85, r85, r59 * r59);
    r72 = fmaf(r77, r77, r86 * r86);
    r81 = fmaf(r23, r23, r70 * r70);
    WriteSum4<float, float>((float *)inout_shared, r43, r72, r81, r88);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_diag,
                           0 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r88 = r44 * r44;
    r88 = r88 * r36;
    r81 = r30 * r45;
    r47 = r46 * r47;
    r46 = r46 * r47;
    r46 = 1.0 / r46;
    r81 = r81 * r46;
    r72 = r1 * r46;
    r43 = r44 * r39;
    r72 = fmaf(r43, r72, r38 * r81);
    WriteSum2<float, float>((float *)inout_shared, r88, r72);
  };
  FlushSumShared<2, float>(out_sensor_from_rig_precond_diag,
                           4 * out_sensor_from_rig_precond_diag_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r72 = fmaf(r85, r86, r59 * r77);
    r88 = fmaf(r85, r23, r59 * r70);
    r81 = r30 * r59;
    r81 = r81 * r0;
    r10 = r44 * r85;
    r10 = r10 * r0;
    WriteSum4<float, float>((float *)inout_shared, r72, r88, r81, r10);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           0 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r10 = fmaf(r86, r23, r77 * r70);
    r81 = r30 * r77;
    r81 = r81 * r0;
    r88 = r44 * r86;
    r88 = r88 * r0;
    r72 = r85 * r78;
    r59 = fmaf(r59, r63, r39 * r72);
    WriteSum4<float, float>((float *)inout_shared, r59, r10, r81, r88);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           4 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r88 = r30 * r70;
    r88 = r88 * r0;
    r81 = r44 * r23;
    r81 = r81 * r0;
    r0 = r86 * r78;
    r77 = fmaf(r77, r63, r39 * r0);
    r0 = r23 * r78;
    r63 = fmaf(r70, r63, r39 * r0);
    WriteSum4<float, float>((float *)inout_shared, r77, r88, r81, r63);
  };
  FlushSumShared<4, float>(out_sensor_from_rig_precond_tril,
                           8 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r63 = 0.00000000000000000e+00;
    r38 = r30 * r38;
    r47 = 1.0 / r47;
    r47 = r4 * r47;
    r38 = r38 * r47;
    r43 = r47 * r43;
    WriteSum3<float, float>((float *)inout_shared, r63, r38, r43);
  };
  FlushSumShared<3, float>(out_sensor_from_rig_precond_tril,
                           12 * out_sensor_from_rig_precond_tril_num_alloc,
                           sensor_from_rig_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    SharedIndex *sensor_from_rig_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
    float *focal, unsigned int focal_num_alloc, float *principal_point,
    unsigned int principal_point_num_alloc, float *point,
    unsigned int point_num_alloc, float *out_res,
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
  PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPointResJacFirstKernel<<<
      n_blocks, 1024>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, sensor_from_rig_indices,
      pixel, pixel_num_alloc, pose, pose_num_alloc, focal, focal_num_alloc,
      principal_point, principal_point_num_alloc, point, point_num_alloc,
      out_res, out_res_num_alloc, out_rTr, out_sensor_from_rig_njtr,
      out_sensor_from_rig_njtr_num_alloc, out_sensor_from_rig_precond_diag,
      out_sensor_from_rig_precond_diag_num_alloc,
      out_sensor_from_rig_precond_tril,
      out_sensor_from_rig_precond_tril_num_alloc, problem_size);
}

} // namespace caspar