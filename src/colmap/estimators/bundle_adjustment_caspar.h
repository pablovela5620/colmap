// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/bundle_adjustment.h"

#include <array>
#include <cstddef>
#include <vector>
#ifdef CASPAR_ENABLED
#ifdef CASPAR_USE_DOUBLE
#include "thirdparty/Symforce-Caspar/generated/f64/solver.h"
#else
#include "thirdparty/Symforce-Caspar/generated/f32/solver.h"
#endif
#endif

namespace colmap {

#ifdef CASPAR_USE_DOUBLE
typedef double StorageType;
#else
typedef float StorageType;
#endif

// 2^4 - 1: all combinations with at least one variable param.
#define CASPAR_NUM_VARIANTS 15
enum class FactorVariant {
  // r=0
  BASE,
  // r=1
  FIXED_POSE,
  FIXED_FOCAL_AND_EXTRA,
  FIXED_PRINCIPAL_POINT,
  FIXED_POINT,
  // r=2
  FIXED_POSE_FIXED_FOCAL_AND_EXTRA,
  FIXED_POSE_FIXED_PRINCIPAL_POINT,
  FIXED_POSE_FIXED_POINT,
  FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT,  // calibrated camera
  FIXED_FOCAL_AND_EXTRA_FIXED_POINT,
  FIXED_PRINCIPAL_POINT_FIXED_POINT,
  // r=3
  FIXED_POSE_FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT,
  FIXED_POSE_FIXED_FOCAL_AND_EXTRA_FIXED_POINT,
  FIXED_POSE_FIXED_PRINCIPAL_POINT_FIXED_POINT,
  FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT_FIXED_POINT,
};

// Rig factors (tunable sensor_from_rig, refine_sensor_from_rig=true):
// index = 4 * calib state + 2 * (pose fixed) + (point fixed), with calib state
// 0 = merged calib tunable, 1 = focal and extra tunable (principal point
// fixed), 2 = calibration fixed. The order is the registration order in
// Symforce-Caspar/caspar_generate.py (register_rig_variants).
#define CASPAR_NUM_RIG_VARIANTS 12
enum class RigCalibState { MERGED = 0, FOCAL_AND_EXTRA = 1, FIXED = 2 };
inline int RigVariantIndex(RigCalibState calib, bool pose_var, bool point_var) {
  return 4 * static_cast<int>(calib) + (pose_var ? 0 : 2) +
         (point_var ? 0 : 1);
}

struct VariantData {
  std::vector<unsigned int> pose_indices;
  std::vector<unsigned int> sensor_from_rig_indices;  // rig factors only
  std::vector<StorageType> sensor_from_rig_data;  // 7 floats per factor
  std::vector<unsigned int> focal_and_extra_indices;
  std::vector<unsigned int> principal_point_indices;
  std::vector<unsigned int> point_indices;

  std::vector<StorageType> const_poses;  // 7 floats per factor
  std::vector<StorageType>
      const_focal_and_extra;  // FocalAndExtraSize() per factor
  std::vector<StorageType>
      const_principal_point;              // PrincipalPointSize() per factor
  std::vector<StorageType> const_points;  // 3 floats per factor

  std::vector<StorageType> pixels;  // 2 floats per factor
  size_t num_factors = 0;
};

struct ModelData {
  std::vector<StorageType>
      focal_and_extra_data;  // FocalAndExtraSize() entries per camera
  std::vector<StorageType>
      principal_point_data;  // PrincipalPointSize() per camera
  std::array<VariantData, CASPAR_NUM_VARIANTS>
      variants{};  // Indexed by FactorVariant
  std::array<VariantData, CASPAR_NUM_RIG_VARIANTS>
      rig_variants{};  // Indexed by RigVariantIndex
};

// Solver parameters mirroring caspar::SolverParams, stored as double to
// round-trip through OptionManager regardless of the float/double build.
// Also includes GPU index selection option
struct CasparBundleAdjustmentOptions {
  int solver_iter_max = 200;
  int pcg_iter_max = 20;
  double diag_init = 1.0;
  double diag_min = 1e-12;
  double diag_scaling_up = 2.0;
  double diag_scaling_down = 0.333333;
  double diag_exit_value = 1e3;
  double score_exit_value = 0.0;
  double pcg_rel_error_exit = 1e-4;
  // Negative value disables the corresponding early-exit criterion.
  double pcg_rel_score_exit = -1.0;
  double pcg_rel_decrease_min = -1.0;
  double solver_rel_decrease_min = 1.0;
  // Eliminate the 3D points inside the solver's PCG (reduced camera system) and stop the PCG on the Q criterion
  // with reduced_pcg_eta in (0, 1) after at most reduced_pcg_iter_max (>= 1) iterations; pcg_iter_max and
  // pcg_rel_error_exit then do not apply, and pcg_rel_decrease_min / pcg_rel_score_exit must stay -1.
  // false = the full-system PCG.
  bool reduced_camera_system = false;
  int reduced_pcg_iter_max = 500;
  double reduced_pcg_eta = 0.1;
  std::string gpu_index = "-1";
  bool collect_iteration_data = false;
};

std::unique_ptr<BundleAdjuster> CreateDefaultCasparBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction);

#ifdef CASPAR_ENABLED
struct CasparBundleAdjustmentSummary : public BundleAdjustmentSummary {
  static std::shared_ptr<CasparBundleAdjustmentSummary> Create(
      const caspar::SolveResult& caspar_summary);
  int iteration_count = 0;
  double initial_score = 0.0;
  std::vector<caspar::IterationData> iterations;
};
#endif
}  // namespace colmap
