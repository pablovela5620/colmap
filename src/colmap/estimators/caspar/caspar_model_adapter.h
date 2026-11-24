// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#ifdef CASPAR_ENABLED

#include "colmap/estimators/bundle_adjustment_caspar.h"
#include "colmap/scene/camera.h"
#include "colmap/sensor/models.h"
#include "colmap/util/logging.h"

#include <memory>
#include <vector>

#ifdef CASPAR_USE_DOUBLE
#include "thirdparty/Symforce-Caspar/generated/f64/solver.h"
#else
#include "thirdparty/Symforce-Caspar/generated/f32/solver.h"
#endif

namespace colmap {

struct CasparSolverSizing {
  // Pose pools are per-model to prevent cross-model factor batching.
  size_t num_simple_radial_poses = 0;
  size_t num_pinhole_poses = 0;
  size_t num_opencv_fisheye_poses = 0;
  size_t num_points = 0;

  // SimpleRadial: num_calibs is shared by the merged Calib pool and the split
  // FocalAndExtra / PrincipalPoint pools, one entry per camera.
  // Merged variants (both intrinsic groups tunable): 4 counts below.
  // Split variants (at least one group fixed): 11 counts below.
  size_t num_simple_radial_calibs = 0;
  size_t num_simple_radial = 0;
  size_t num_simple_radial_fixed_pose = 0;
  size_t num_simple_radial_fixed_point = 0;
  size_t num_simple_radial_fixed_pose_fixed_point = 0;
  size_t num_simple_radial_split_fixed_focal_and_extra = 0;
  size_t num_simple_radial_split_fixed_principal_point = 0;
  size_t num_simple_radial_split_fixed_pose_fixed_focal_and_extra = 0;
  size_t num_simple_radial_split_fixed_pose_fixed_principal_point = 0;
  size_t num_simple_radial_split_fixed_focal_and_extra_fixed_principal_point =
      0;
  size_t num_simple_radial_split_fixed_focal_and_extra_fixed_point = 0;
  size_t num_simple_radial_split_fixed_principal_point_fixed_point = 0;
  size_t
      num_simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point =
          0;
  size_t num_simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_point =
      0;
  size_t num_simple_radial_split_fixed_pose_fixed_principal_point_fixed_point =
      0;
  size_t
      num_simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_point =
          0;

  // Pinhole: same layout as SimpleRadial above.
  size_t num_pinhole_calibs = 0;
  size_t num_pinhole = 0;
  size_t num_pinhole_fixed_pose = 0;
  size_t num_pinhole_fixed_point = 0;
  size_t num_pinhole_fixed_pose_fixed_point = 0;
  size_t num_pinhole_split_fixed_focal = 0;
  size_t num_pinhole_split_fixed_principal_point = 0;
  size_t num_pinhole_split_fixed_pose_fixed_focal = 0;
  size_t num_pinhole_split_fixed_pose_fixed_principal_point = 0;
  size_t num_pinhole_split_fixed_focal_fixed_principal_point = 0;
  size_t num_pinhole_split_fixed_focal_fixed_point = 0;
  size_t num_pinhole_split_fixed_principal_point_fixed_point = 0;
  size_t num_pinhole_split_fixed_pose_fixed_focal_fixed_principal_point = 0;
  size_t num_pinhole_split_fixed_pose_fixed_focal_fixed_point = 0;
  size_t num_pinhole_split_fixed_pose_fixed_principal_point_fixed_point = 0;
  size_t num_pinhole_split_fixed_focal_fixed_principal_point_fixed_point = 0;

  // OpenCVFisheye: same layout as SimpleRadial/Pinhole above.
  size_t num_opencv_fisheye_calibs = 0;
  size_t num_opencv_fisheye = 0;
  size_t num_opencv_fisheye_fixed_pose = 0;
  size_t num_opencv_fisheye_fixed_point = 0;
  size_t num_opencv_fisheye_fixed_pose_fixed_point = 0;
  size_t num_opencv_fisheye_split_fixed_focal_and_extra = 0;
  size_t num_opencv_fisheye_split_fixed_principal_point = 0;
  size_t num_opencv_fisheye_split_fixed_pose_fixed_focal_and_extra = 0;
  size_t num_opencv_fisheye_split_fixed_pose_fixed_principal_point = 0;
  size_t num_opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point =
      0;
  size_t num_opencv_fisheye_split_fixed_focal_and_extra_fixed_point = 0;
  size_t num_opencv_fisheye_split_fixed_principal_point_fixed_point = 0;
  size_t
      num_opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point =
          0;
  size_t num_opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_point =
      0;
  size_t num_opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_point =
      0;
  size_t
      num_opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_point =
          0;

  // Rig factors (tunable sensor_from_rig): one SensorFromRig node per
  // non-reference sensor, counts indexed by RigVariantIndex. FULL_OPENCV has
  // only the fixed-calibration entries (8..11).
  size_t num_simple_radial_sensor_from_rigs = 0;
  size_t num_pinhole_sensor_from_rigs = 0;
  size_t num_opencv_fisheye_sensor_from_rigs = 0;
  size_t num_full_opencv_sensor_from_rigs = 0;
  std::array<size_t, CASPAR_NUM_RIG_VARIANTS> num_simple_radial_rig{};
  std::array<size_t, CASPAR_NUM_RIG_VARIANTS> num_pinhole_rig{};
  std::array<size_t, CASPAR_NUM_RIG_VARIANTS> num_opencv_fisheye_rig{};
  std::array<size_t, CASPAR_NUM_RIG_VARIANTS> num_full_opencv_rig{};

  size_t num_full_opencv_poses = 0;
  size_t num_full_opencv_split_fixed_focal_and_extra_fixed_principal_point = 0;
  size_t
      num_full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point =
          0;
};

// One implementation per camera model.

class ICasparModelAdapter {
 public:
  virtual ~ICasparModelAdapter() = default;

  virtual CameraModelId ModelId() const = 0;

  // Number of floats in the focal_and_extra/focal and principal_point
  // node arrays per camera.
  virtual size_t FocalAndExtraSize() const = 0;
  virtual size_t PrincipalPointSize() const = 0;
  // Number of floats in the merged Calib node per camera
  // (= FocalAndExtraSize() + PrincipalPointSize()).
  virtual size_t CalibSize() const = 0;

  virtual void SetCalibNodes(caspar::GraphSolver& solver,
                             StorageType* data,
                             size_t n) const = 0;
  virtual void GetCalibNodes(caspar::GraphSolver& solver,
                             StorageType* data,
                             size_t n) const = 0;

  virtual void FillSizing(CasparSolverSizing& sz,
                          const ModelData& md,
                          size_t num_calibs) const = 0;

  // Append focal_and_extra / focal / principal_point params from a
  // camera into a flat output vector.
  virtual void ExtractFocalAndExtra(const Camera& camera,
                                    std::vector<StorageType>& out) const = 0;
  virtual void ExtractPrincipalPoint(const Camera& camera,
                                     std::vector<StorageType>& out) const = 0;

  virtual void WriteFocalAndExtra(Camera& camera,
                                  const StorageType* focal_and_extra_data,
                                  size_t idx) const = 0;
  virtual void WritePrincipalPoint(Camera& camera,
                                   const StorageType* principal_point_data,
                                   size_t idx) const = 0;

  virtual void SetPoseNodes(caspar::GraphSolver& solver,
                            StorageType* data,
                            size_t n) const = 0;
  virtual void GetPoseNodes(caspar::GraphSolver& solver,
                            StorageType* data,
                            size_t n) const = 0;

  virtual void SetFocalAndExtraNodes(caspar::GraphSolver& solver,
                                     StorageType* data,
                                     size_t n) const = 0;
  virtual void GetFocalAndExtraNodes(caspar::GraphSolver& solver,
                                     StorageType* data,
                                     size_t n) const = 0;
  virtual void SetPrincipalPointNodes(caspar::GraphSolver& solver,
                                      StorageType* data,
                                      size_t n) const = 0;
  virtual void GetPrincipalPointNodes(caspar::GraphSolver& solver,
                                      StorageType* data,
                                      size_t n) const = 0;

  virtual void SetVariantFactors(caspar::GraphSolver& solver,
                                 FactorVariant variant,
                                 const VariantData& data) const = 0;

  // Rig factors (tunable sensor_from_rig). A model supports the calibration
  // states it has generated rig factors for.
  virtual bool SupportsRigCalibState(RigCalibState state) const = 0;
  virtual void SetSensorFromRigNodes(caspar::GraphSolver& solver,
                                     StorageType* data,
                                     size_t n) const = 0;
  virtual void GetSensorFromRigNodes(caspar::GraphSolver& solver,
                                     StorageType* data,
                                     size_t n) const = 0;
  virtual void SetRigVariantFactors(caspar::GraphSolver& solver,
                                    int rig_variant,
                                    const VariantData& data) const = 0;
  virtual void FillRigSizing(CasparSolverSizing& sz,
                             const ModelData& md,
                             size_t num_sensor_from_rigs) const = 0;
};

// The rig factors' setters, one case per RigVariantIndex. Factor F's tunable
// arguments take indices (Set<F><Arg>IndicesFromHost), its constant ones data
// (Set<F><Arg>DataFromStackedHost); FAE is the model's focal group name.
#define CASPAR_RIG_POSE_VAR(F) \
  s.Set##F##PoseIndicesFromHost(d.pose_indices.data(), n);
#define CASPAR_RIG_POSE_FIX(F) \
  s.Set##F##PoseDataFromStackedHost(d.const_poses.data(), 0, n);
#define CASPAR_RIG_POINT_VAR(F) \
  s.Set##F##PointIndicesFromHost(d.point_indices.data(), n);
#define CASPAR_RIG_POINT_FIX(F) \
  s.Set##F##PointDataFromStackedHost(d.const_points.data(), 0, n);
#define CASPAR_RIG_CALIB_MERGED(F, FAE) \
  s.Set##F##CalibIndicesFromHost(d.focal_and_extra_indices.data(), n);
#define CASPAR_RIG_CALIB_SPLIT(F, FAE)                                      \
  s.Set##F##FAE##IndicesFromHost(d.focal_and_extra_indices.data(), n);      \
  s.Set##F##PrincipalPointDataFromStackedHost(d.const_principal_point.data(), \
                                              0, n);
#define CASPAR_RIG_CALIB_FIXED(F, FAE)                                        \
  s.Set##F##FAE##DataFromStackedHost(d.const_focal_and_extra.data(), 0, n);   \
  s.Set##F##PrincipalPointDataFromStackedHost(d.const_principal_point.data(), \
                                              0, n);
#define CASPAR_RIG_CASE(IDX, F, FAE, CALIB, POSE, POINT)                     \
  case IDX:                                                                  \
    s.Set##F##Num(n);                                                        \
    s.Set##F##SensorFromRigIndicesFromHost(d.sensor_from_rig_indices.data(), \
                                           n);                               \
    CASPAR_RIG_CALIB_##CALIB(F, FAE) CASPAR_RIG_POSE_##POSE(F)               \
        CASPAR_RIG_POINT_##POINT(F)                                          \
            s.Set##F##PixelDataFromStackedHost(d.pixels.data(), 0, n);       \
    break;
#define CASPAR_RIG_CASES_MERGED(M)                                       \
  CASPAR_RIG_CASE(0, M##Rig, , MERGED, VAR, VAR)                         \
  CASPAR_RIG_CASE(1, M##RigFixedPoint, , MERGED, VAR, FIX)               \
  CASPAR_RIG_CASE(2, M##RigFixedPose, , MERGED, FIX, VAR)                \
  CASPAR_RIG_CASE(3, M##RigFixedPoseFixedPoint, , MERGED, FIX, FIX)
#define CASPAR_RIG_CASES_FOCAL_AND_EXTRA(M, FAE)                             \
  CASPAR_RIG_CASE(4, M##RigSplitFixedPrincipalPoint, FAE, SPLIT, VAR, VAR)   \
  CASPAR_RIG_CASE(                                                           \
      5, M##RigSplitFixedPrincipalPointFixedPoint, FAE, SPLIT, VAR, FIX)     \
  CASPAR_RIG_CASE(                                                           \
      6, M##RigSplitFixedPoseFixedPrincipalPoint, FAE, SPLIT, FIX, VAR)      \
  CASPAR_RIG_CASE(7,                                                         \
                  M##RigSplitFixedPoseFixedPrincipalPointFixedPoint,         \
                  FAE,                                                       \
                  SPLIT,                                                     \
                  FIX,                                                       \
                  FIX)
#define CASPAR_RIG_CASES_FIXED(M, FAE)                                        \
  CASPAR_RIG_CASE(                                                            \
      8, M##RigSplitFixed##FAE##FixedPrincipalPoint, FAE, FIXED, VAR, VAR)    \
  CASPAR_RIG_CASE(9,                                                          \
                  M##RigSplitFixed##FAE##FixedPrincipalPointFixedPoint,       \
                  FAE,                                                        \
                  FIXED,                                                      \
                  VAR,                                                        \
                  FIX)                                                        \
  CASPAR_RIG_CASE(10,                                                         \
                  M##RigSplitFixedPoseFixed##FAE##FixedPrincipalPoint,        \
                  FAE,                                                        \
                  FIXED,                                                      \
                  FIX,                                                        \
                  VAR)                                                        \
  CASPAR_RIG_CASE(                                                            \
      11,                                                                     \
      M##RigSplitFixedPoseFixed##FAE##FixedPrincipalPointFixedPoint,          \
      FAE,                                                                    \
      FIXED,                                                                  \
      FIX,                                                                    \
      FIX)

// The rig members of one adapter class: P is the node-type prefix (e.g.
// OpenCVFisheye), SZ the CasparSolverSizing member stem, SUPPORTED_EXPR the
// calib states with generated rig factors, CASES their setter cases.
#define CASPAR_RIG_ADAPTER_MEMBERS(P, SZ, SUPPORTED_EXPR, CASES)           \
  bool SupportsRigCalibState(RigCalibState state) const override {         \
    return SUPPORTED_EXPR;                                                 \
  }                                                                        \
  void SetSensorFromRigNodes(                                              \
      caspar::GraphSolver& s, StorageType* data, size_t n) const override {  \
    s.Set##P##SensorFromRigNodesFromStackedHost(data, 0, n);               \
  }                                                                        \
  void GetSensorFromRigNodes(                                              \
      caspar::GraphSolver& s, StorageType* data, size_t n) const override {  \
    s.Get##P##SensorFromRigNodesToStackedHost(data, 0, n);                 \
  }                                                                        \
  void SetRigVariantFactors(caspar::GraphSolver& s,                        \
                            int rig_variant,                               \
                            const VariantData& d) const override {         \
    const size_t n = d.num_factors;                                        \
    switch (rig_variant) {                                                 \
      CASES                                                                \
      default:                                                             \
        LOG(FATAL_THROW) << "No CASPAR rig factor " << rig_variant         \
                         << " for " #P;                                    \
    }                                                                      \
  }                                                                        \
  void FillRigSizing(CasparSolverSizing& sz,                               \
                     const ModelData& md,                                  \
                     size_t num_sensor_from_rigs) const override {         \
    sz.num_##SZ##_sensor_from_rigs = num_sensor_from_rigs;                 \
    for (int v = 0; v < CASPAR_NUM_RIG_VARIANTS; ++v) {                    \
      sz.num_##SZ##_rig[v] = md.rig_variants[v].num_factors;               \
    }                                                                      \
  }


// SimpleRadial implementation

class SimpleRadialAdapter : public ICasparModelAdapter {
 public:
  CASPAR_RIG_ADAPTER_MEMBERS(
      SimpleRadial,
      simple_radial,
      true,
      CASPAR_RIG_CASES_MERGED(SimpleRadial)
          CASPAR_RIG_CASES_FOCAL_AND_EXTRA(SimpleRadial, FocalAndExtra)
              CASPAR_RIG_CASES_FIXED(SimpleRadial, FocalAndExtra))

  CameraModelId ModelId() const override {
    return CameraModelId::kSimpleRadial;
  }
  // SimpleRadial: params = [f, cx, cy, k]
  // focal_and_extra = [f, k]  (non-contiguous in params array)
  // principal_point      = [cx, cy]
  // merged calib         = [f, k, cx, cy]
  size_t FocalAndExtraSize() const override { return 2; }
  size_t PrincipalPointSize() const override { return 2; }
  size_t CalibSize() const override {
    return FocalAndExtraSize() + PrincipalPointSize();
  }

  void FillSizing(CasparSolverSizing& sz,
                  const ModelData& md,
                  size_t num_calibs) const override {
    sz.num_simple_radial_calibs = num_calibs;
    for (int v = 0; v < CASPAR_NUM_VARIANTS; ++v) {
      const size_t n = md.variants[v].num_factors;
      switch (static_cast<FactorVariant>(v)) {
        // Merged variants: both focal_and_extra and principal_point are
        // tunable.
        case FactorVariant::BASE:
          sz.num_simple_radial = n;
          break;
        case FactorVariant::FIXED_POSE:
          sz.num_simple_radial_fixed_pose = n;
          break;
        case FactorVariant::FIXED_POINT:
          sz.num_simple_radial_fixed_point = n;
          break;
        case FactorVariant::FIXED_POSE_FIXED_POINT:
          sz.num_simple_radial_fixed_pose_fixed_point = n;
          break;
        // Split variants: at least one intrinsic group is fixed.
        case FactorVariant::FIXED_FOCAL_AND_EXTRA:
          sz.num_simple_radial_split_fixed_focal_and_extra = n;
          break;
        case FactorVariant::FIXED_PRINCIPAL_POINT:
          sz.num_simple_radial_split_fixed_principal_point = n;
          break;
        case FactorVariant::FIXED_POSE_FIXED_FOCAL_AND_EXTRA:
          sz.num_simple_radial_split_fixed_pose_fixed_focal_and_extra = n;
          break;
        case FactorVariant::FIXED_POSE_FIXED_PRINCIPAL_POINT:
          sz.num_simple_radial_split_fixed_pose_fixed_principal_point = n;
          break;
        case FactorVariant::FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT:
          sz.num_simple_radial_split_fixed_focal_and_extra_fixed_principal_point =
              n;
          break;
        case FactorVariant::FIXED_FOCAL_AND_EXTRA_FIXED_POINT:
          sz.num_simple_radial_split_fixed_focal_and_extra_fixed_point = n;
          break;
        case FactorVariant::FIXED_PRINCIPAL_POINT_FIXED_POINT:
          sz.num_simple_radial_split_fixed_principal_point_fixed_point = n;
          break;
        case FactorVariant::
            FIXED_POSE_FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT:
          sz.num_simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point =
              n;
          break;
        case FactorVariant::FIXED_POSE_FIXED_FOCAL_AND_EXTRA_FIXED_POINT:
          sz.num_simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_point =
              n;
          break;
        case FactorVariant::FIXED_POSE_FIXED_PRINCIPAL_POINT_FIXED_POINT:
          sz.num_simple_radial_split_fixed_pose_fixed_principal_point_fixed_point =
              n;
          break;
        case FactorVariant::
            FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT_FIXED_POINT:
          sz.num_simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_point =
              n;
          break;
      }
    }
  }

  void ExtractFocalAndExtra(const Camera& camera,
                            std::vector<StorageType>& out) const override {
    out.push_back(static_cast<StorageType>(camera.params[0]));  // f
    out.push_back(static_cast<StorageType>(camera.params[3]));  // k
  }

  void ExtractPrincipalPoint(const Camera& camera,
                             std::vector<StorageType>& out) const override {
    out.push_back(static_cast<StorageType>(camera.params[1]));  // cx
    out.push_back(static_cast<StorageType>(camera.params[2]));  // cy
  }

  void WriteFocalAndExtra(Camera& camera,
                          const StorageType* data,
                          size_t idx) const override {
    camera.params[0] =
        static_cast<double>(data[idx * FocalAndExtraSize() + 0]);  // f
    camera.params[3] =
        static_cast<double>(data[idx * FocalAndExtraSize() + 1]);  // k
  }

  void WritePrincipalPoint(Camera& camera,
                           const StorageType* data,
                           size_t idx) const override {
    camera.params[1] =
        static_cast<double>(data[idx * PrincipalPointSize() + 0]);  // cx
    camera.params[2] =
        static_cast<double>(data[idx * PrincipalPointSize() + 1]);  // cy
  }

  void SetPoseNodes(caspar::GraphSolver& s,
                    StorageType* data,
                    size_t n) const override {
    s.SetSimpleRadialPoseNodesFromStackedHost(data, 0, n);
  }

  void GetPoseNodes(caspar::GraphSolver& s,
                    StorageType* data,
                    size_t n) const override {
    s.GetSimpleRadialPoseNodesToStackedHost(data, 0, n);
  }

  void SetFocalAndExtraNodes(caspar::GraphSolver& s,
                             StorageType* data,
                             size_t n) const override {
    s.SetSimpleRadialFocalAndExtraNodesFromStackedHost(data, 0, n);
  }

  void GetFocalAndExtraNodes(caspar::GraphSolver& s,
                             StorageType* data,
                             size_t n) const override {
    s.GetSimpleRadialFocalAndExtraNodesToStackedHost(data, 0, n);
  }

  void SetPrincipalPointNodes(caspar::GraphSolver& s,
                              StorageType* data,
                              size_t n) const override {
    s.SetSimpleRadialPrincipalPointNodesFromStackedHost(data, 0, n);
  }

  void GetPrincipalPointNodes(caspar::GraphSolver& s,
                              StorageType* data,
                              size_t n) const override {
    s.GetSimpleRadialPrincipalPointNodesToStackedHost(data, 0, n);
  }

  void SetCalibNodes(caspar::GraphSolver& s,
                     StorageType* data,
                     size_t n) const override {
    s.SetSimpleRadialCalibNodesFromStackedHost(data, 0, n);
  }

  void GetCalibNodes(caspar::GraphSolver& s,
                     StorageType* data,
                     size_t n) const override {
    s.GetSimpleRadialCalibNodesToStackedHost(data, 0, n);
  }

  void SetVariantFactors(caspar::GraphSolver& s,
                         FactorVariant variant,
                         const VariantData& d) const override {
    const size_t n = d.num_factors;
    switch (variant) {
      // Merged variants: the calib index is the same as
      // focal_and_extra_index, so no VariantData changes are needed for
      // these cases.
      case FactorVariant::BASE:
        s.SetSimpleRadialNum(n);
        s.SetSimpleRadialPoseIndicesFromHost(d.pose_indices.data(), n);
        s.SetSimpleRadialSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetSimpleRadialCalibIndicesFromHost(d.focal_and_extra_indices.data(),
                                              n);
        s.SetSimpleRadialPointIndicesFromHost(d.point_indices.data(), n);
        s.SetSimpleRadialPixelDataFromStackedHost(d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE:
        s.SetSimpleRadialFixedPoseNum(n);
        s.SetSimpleRadialFixedPoseSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetSimpleRadialFixedPoseCalibIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetSimpleRadialFixedPosePointIndicesFromHost(d.point_indices.data(),
                                                       n);
        s.SetSimpleRadialFixedPosePoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetSimpleRadialFixedPosePixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_FOCAL_AND_EXTRA:
        s.SetSimpleRadialSplitFixedFocalAndExtraNum(n);
        s.SetSimpleRadialSplitFixedFocalAndExtraPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetSimpleRadialSplitFixedFocalAndExtraSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetSimpleRadialSplitFixedFocalAndExtraPrincipalPointIndicesFromHost(
            d.principal_point_indices.data(), n);
        s.SetSimpleRadialSplitFixedFocalAndExtraPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFocalAndExtraDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetSimpleRadialSplitFixedFocalAndExtraPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_PRINCIPAL_POINT:
        s.SetSimpleRadialSplitFixedPrincipalPointNum(n);
        s.SetSimpleRadialSplitFixedPrincipalPointPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetSimpleRadialSplitFixedPrincipalPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetSimpleRadialSplitFixedPrincipalPointFocalAndExtraIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetSimpleRadialSplitFixedPrincipalPointPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetSimpleRadialSplitFixedPrincipalPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetSimpleRadialSplitFixedPrincipalPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POINT:
        s.SetSimpleRadialFixedPointNum(n);
        s.SetSimpleRadialFixedPointPoseIndicesFromHost(d.pose_indices.data(),
                                                       n);
        s.SetSimpleRadialFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetSimpleRadialFixedPointCalibIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetSimpleRadialFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetSimpleRadialFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE_FIXED_FOCAL_AND_EXTRA:
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraNum(n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraPrincipalPointIndicesFromHost(
            d.principal_point_indices.data(), n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFocalAndExtraDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE_FIXED_PRINCIPAL_POINT:
        s.SetSimpleRadialSplitFixedPoseFixedPrincipalPointNum(n);
        s.SetSimpleRadialSplitFixedPoseFixedPrincipalPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedPrincipalPointFocalAndExtraIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetSimpleRadialSplitFixedPoseFixedPrincipalPointPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetSimpleRadialSplitFixedPoseFixedPrincipalPointPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedPrincipalPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedPrincipalPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE_FIXED_POINT:
        s.SetSimpleRadialFixedPoseFixedPointNum(n);
        s.SetSimpleRadialFixedPoseFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetSimpleRadialFixedPoseFixedPointCalibIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetSimpleRadialFixedPoseFixedPointPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetSimpleRadialFixedPoseFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetSimpleRadialFixedPoseFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT:
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointNum(n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_FOCAL_AND_EXTRA_FIXED_POINT:
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPointNum(n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPointPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPointPrincipalPointIndicesFromHost(
            d.principal_point_indices.data(), n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPointFocalAndExtraDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_PRINCIPAL_POINT_FIXED_POINT:
        s.SetSimpleRadialSplitFixedPrincipalPointFixedPointNum(n);
        s.SetSimpleRadialSplitFixedPrincipalPointFixedPointPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetSimpleRadialSplitFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetSimpleRadialSplitFixedPrincipalPointFixedPointFocalAndExtraIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetSimpleRadialSplitFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetSimpleRadialSplitFixedPrincipalPointFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetSimpleRadialSplitFixedPrincipalPointFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::
          FIXED_POSE_FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT:
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointNum(
            n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE_FIXED_FOCAL_AND_EXTRA_FIXED_POINT:
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointNum(n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointPrincipalPointIndicesFromHost(
            d.principal_point_indices.data(), n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointFocalAndExtraDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE_FIXED_PRINCIPAL_POINT_FIXED_POINT:
        s.SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointNum(n);
        s.SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointFocalAndExtraIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::
          FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT_FIXED_POINT:
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointNum(
            n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
    }
  }
};

// FullOpenCV implementation.
//
// FULL_OPENCV has twelve parameters, so (like THIN_PRISM_FISHEYE in upstream
// PR #4657) only fixed-intrinsics, fixed-sensor rig factors are generated:
// pose+point BA and points-only BA, with the calibration passed as constant
// sequential data. Any other variant fails explicitly instead of silently
// skipping observations.
class FullOpenCVAdapter : public ICasparModelAdapter {
 public:
  // Fixed calibration only, like the non-rig FULL_OPENCV factors.
  CASPAR_RIG_ADAPTER_MEMBERS(FullOpenCV,
                             full_opencv,
                             state == RigCalibState::FIXED,
                             CASPAR_RIG_CASES_FIXED(FullOpencv, FocalAndExtra))

  CameraModelId ModelId() const override { return CameraModelId::kFullOpenCV; }

  // COLMAP params: [fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6]
  // CASPAR split constants:
  //   focal_and_extra = [fx, fy, k1, k2, p1, p2, k3, k4, k5, k6]
  //   principal_point = [cx, cy]
  size_t FocalAndExtraSize() const override { return 10; }
  size_t PrincipalPointSize() const override { return 2; }
  size_t CalibSize() const override {
    return FocalAndExtraSize() + PrincipalPointSize();
  }

  void FillSizing(CasparSolverSizing& sz,
                  const ModelData& md,
                  size_t) const override {
    for (int v = 0; v < CASPAR_NUM_VARIANTS; ++v) {
      const size_t n = md.variants[v].num_factors;
      if (n == 0) {
        continue;
      }
      switch (static_cast<FactorVariant>(v)) {
        case FactorVariant::FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT:
          sz.num_full_opencv_split_fixed_focal_and_extra_fixed_principal_point =
              n;
          break;
        case FactorVariant::
            FIXED_POSE_FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT:
          sz.num_full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point =
              n;
          break;
        default:
          UnsupportedVariant();
      }
    }
  }

  void ExtractFocalAndExtra(const Camera& camera,
                            std::vector<StorageType>& out) const override {
    out.push_back(static_cast<StorageType>(camera.params[0]));   // fx
    out.push_back(static_cast<StorageType>(camera.params[1]));   // fy
    out.push_back(static_cast<StorageType>(camera.params[4]));   // k1
    out.push_back(static_cast<StorageType>(camera.params[5]));   // k2
    out.push_back(static_cast<StorageType>(camera.params[6]));   // p1
    out.push_back(static_cast<StorageType>(camera.params[7]));   // p2
    out.push_back(static_cast<StorageType>(camera.params[8]));   // k3
    out.push_back(static_cast<StorageType>(camera.params[9]));   // k4
    out.push_back(static_cast<StorageType>(camera.params[10]));  // k5
    out.push_back(static_cast<StorageType>(camera.params[11]));  // k6
  }

  void ExtractPrincipalPoint(const Camera& camera,
                             std::vector<StorageType>& out) const override {
    out.push_back(static_cast<StorageType>(camera.params[2]));  // cx
    out.push_back(static_cast<StorageType>(camera.params[3]));  // cy
  }

  void WriteFocalAndExtra(Camera&, const StorageType*, size_t) const override {
    UnsupportedIntrinsicsWrite();
  }

  void WritePrincipalPoint(Camera&, const StorageType*, size_t) const override {
    UnsupportedIntrinsicsWrite();
  }

  void SetPoseNodes(caspar::GraphSolver& s,
                    StorageType* data,
                    size_t n) const override {
    s.SetFullOpenCVPoseNodesFromStackedHost(data, 0, n);
  }
  void GetPoseNodes(caspar::GraphSolver& s,
                    StorageType* data,
                    size_t n) const override {
    s.GetFullOpenCVPoseNodesToStackedHost(data, 0, n);
  }
  void SetFocalAndExtraNodes(caspar::GraphSolver&,
                             StorageType*,
                             size_t) const override {}
  void GetFocalAndExtraNodes(caspar::GraphSolver&,
                             StorageType*,
                             size_t) const override {}
  void SetPrincipalPointNodes(caspar::GraphSolver&,
                              StorageType*,
                              size_t) const override {}
  void GetPrincipalPointNodes(caspar::GraphSolver&,
                              StorageType*,
                              size_t) const override {}
  void SetCalibNodes(caspar::GraphSolver&, StorageType*, size_t) const override {
  }
  void GetCalibNodes(caspar::GraphSolver&, StorageType*, size_t) const override {
  }

  void SetVariantFactors(caspar::GraphSolver& s,
                         FactorVariant variant,
                         const VariantData& d) const override {
    const size_t n = d.num_factors;
    switch (variant) {
      case FactorVariant::FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT:
        s.SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointNum(n);
        s.SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::
          FIXED_POSE_FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT:
        s.SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointNum(n);
        s.SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      default:
        UnsupportedVariant();
    }
  }

 private:
  static void UnsupportedVariant() {
    LOG(FATAL_THROW)
        << "FULL_OPENCV is supported by CASPAR only for fixed intrinsics and "
           "fixed sensor_from_rig, with variable points3D and fixed or "
           "variable rig_from_world poses.";
  }
  static void UnsupportedIntrinsicsWrite() {
    LOG(FATAL_THROW) << "Writing FULL_OPENCV intrinsics from CASPAR is "
                        "unsupported; run with fixed intrinsics.";
  }
};

// Pinhole implementation

class PinholeAdapter : public ICasparModelAdapter {
 public:
  CASPAR_RIG_ADAPTER_MEMBERS(Pinhole,
                             pinhole,
                             true,
                             CASPAR_RIG_CASES_MERGED(Pinhole)
                                 CASPAR_RIG_CASES_FOCAL_AND_EXTRA(Pinhole, Focal)
                                     CASPAR_RIG_CASES_FIXED(Pinhole, Focal))

  CameraModelId ModelId() const override { return CameraModelId::kPinhole; }
  // Pinhole: params = [fx, fy, cx, cy]
  // focal           = [fx, fy]
  // principal_point = [cx, cy]
  // merged calib    = [fx, fy, cx, cy]
  size_t FocalAndExtraSize() const override { return 2; }
  size_t PrincipalPointSize() const override { return 2; }
  size_t CalibSize() const override {
    return FocalAndExtraSize() + PrincipalPointSize();
  }

  void FillSizing(CasparSolverSizing& sz,
                  const ModelData& md,
                  size_t num_calibs) const override {
    sz.num_pinhole_calibs = num_calibs;
    for (int v = 0; v < CASPAR_NUM_VARIANTS; ++v) {
      const size_t n = md.variants[v].num_factors;
      switch (static_cast<FactorVariant>(v)) {
        // Merged variants: both focal and principal_point are tunable.
        case FactorVariant::BASE:
          sz.num_pinhole = n;
          break;
        case FactorVariant::FIXED_POSE:
          sz.num_pinhole_fixed_pose = n;
          break;
        case FactorVariant::FIXED_POINT:
          sz.num_pinhole_fixed_point = n;
          break;
        case FactorVariant::FIXED_POSE_FIXED_POINT:
          sz.num_pinhole_fixed_pose_fixed_point = n;
          break;
        // Split variants: at least one intrinsic group is fixed.
        case FactorVariant::FIXED_FOCAL_AND_EXTRA:
          sz.num_pinhole_split_fixed_focal = n;
          break;
        case FactorVariant::FIXED_PRINCIPAL_POINT:
          sz.num_pinhole_split_fixed_principal_point = n;
          break;
        case FactorVariant::FIXED_POSE_FIXED_FOCAL_AND_EXTRA:
          sz.num_pinhole_split_fixed_pose_fixed_focal = n;
          break;
        case FactorVariant::FIXED_POSE_FIXED_PRINCIPAL_POINT:
          sz.num_pinhole_split_fixed_pose_fixed_principal_point = n;
          break;
        case FactorVariant::FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT:
          sz.num_pinhole_split_fixed_focal_fixed_principal_point = n;
          break;
        case FactorVariant::FIXED_FOCAL_AND_EXTRA_FIXED_POINT:
          sz.num_pinhole_split_fixed_focal_fixed_point = n;
          break;
        case FactorVariant::FIXED_PRINCIPAL_POINT_FIXED_POINT:
          sz.num_pinhole_split_fixed_principal_point_fixed_point = n;
          break;
        case FactorVariant::
            FIXED_POSE_FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT:
          sz.num_pinhole_split_fixed_pose_fixed_focal_fixed_principal_point = n;
          break;
        case FactorVariant::FIXED_POSE_FIXED_FOCAL_AND_EXTRA_FIXED_POINT:
          sz.num_pinhole_split_fixed_pose_fixed_focal_fixed_point = n;
          break;
        case FactorVariant::FIXED_POSE_FIXED_PRINCIPAL_POINT_FIXED_POINT:
          sz.num_pinhole_split_fixed_pose_fixed_principal_point_fixed_point = n;
          break;
        case FactorVariant::
            FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT_FIXED_POINT:
          sz.num_pinhole_split_fixed_focal_fixed_principal_point_fixed_point =
              n;
          break;
      }
    }
  }

  void ExtractFocalAndExtra(const Camera& camera,
                            std::vector<StorageType>& out) const override {
    out.push_back(static_cast<StorageType>(camera.params[0]));  // fx
    out.push_back(static_cast<StorageType>(camera.params[1]));  // fy
  }

  void ExtractPrincipalPoint(const Camera& camera,
                             std::vector<StorageType>& out) const override {
    out.push_back(static_cast<StorageType>(camera.params[2]));  // cx
    out.push_back(static_cast<StorageType>(camera.params[3]));  // cy
  }

  void WriteFocalAndExtra(Camera& camera,
                          const StorageType* data,
                          size_t idx) const override {
    camera.params[0] =
        static_cast<double>(data[idx * FocalAndExtraSize() + 0]);  // fx
    camera.params[1] =
        static_cast<double>(data[idx * FocalAndExtraSize() + 1]);  // fy
  }

  void WritePrincipalPoint(Camera& camera,
                           const StorageType* data,
                           size_t idx) const override {
    camera.params[2] =
        static_cast<double>(data[idx * PrincipalPointSize() + 0]);  // cx
    camera.params[3] =
        static_cast<double>(data[idx * PrincipalPointSize() + 1]);  // cy
  }

  void SetPoseNodes(caspar::GraphSolver& s,
                    StorageType* data,
                    size_t n) const override {
    s.SetPinholePoseNodesFromStackedHost(data, 0, n);
  }

  void GetPoseNodes(caspar::GraphSolver& s,
                    StorageType* data,
                    size_t n) const override {
    s.GetPinholePoseNodesToStackedHost(data, 0, n);
  }

  void SetFocalAndExtraNodes(caspar::GraphSolver& s,
                             StorageType* data,
                             size_t n) const override {
    s.SetPinholeFocalNodesFromStackedHost(data, 0, n);
  }

  void GetFocalAndExtraNodes(caspar::GraphSolver& s,
                             StorageType* data,
                             size_t n) const override {
    s.GetPinholeFocalNodesToStackedHost(data, 0, n);
  }

  void SetPrincipalPointNodes(caspar::GraphSolver& s,
                              StorageType* data,
                              size_t n) const override {
    s.SetPinholePrincipalPointNodesFromStackedHost(data, 0, n);
  }

  void GetPrincipalPointNodes(caspar::GraphSolver& s,
                              StorageType* data,
                              size_t n) const override {
    s.GetPinholePrincipalPointNodesToStackedHost(data, 0, n);
  }

  void SetCalibNodes(caspar::GraphSolver& s,
                     StorageType* data,
                     size_t n) const override {
    s.SetPinholeCalibNodesFromStackedHost(data, 0, n);
  }

  void GetCalibNodes(caspar::GraphSolver& s,
                     StorageType* data,
                     size_t n) const override {
    s.GetPinholeCalibNodesToStackedHost(data, 0, n);
  }

  void SetVariantFactors(caspar::GraphSolver& s,
                         FactorVariant variant,
                         const VariantData& d) const override {
    const size_t n = d.num_factors;
    switch (variant) {
      // Merged variants: the calib index is the same as focal_index,
      // so no VariantData changes are needed for these cases.
      case FactorVariant::BASE:
        s.SetPinholeNum(n);
        s.SetPinholePoseIndicesFromHost(d.pose_indices.data(), n);
        s.SetPinholeSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetPinholeCalibIndicesFromHost(d.focal_and_extra_indices.data(), n);
        s.SetPinholePointIndicesFromHost(d.point_indices.data(), n);
        s.SetPinholePixelDataFromStackedHost(d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE:
        s.SetPinholeFixedPoseNum(n);
        s.SetPinholeFixedPoseSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetPinholeFixedPoseCalibIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetPinholeFixedPosePointIndicesFromHost(d.point_indices.data(), n);
        s.SetPinholeFixedPosePoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetPinholeFixedPosePixelDataFromStackedHost(d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_FOCAL_AND_EXTRA:
        s.SetPinholeSplitFixedFocalNum(n);
        s.SetPinholeSplitFixedFocalPoseIndicesFromHost(d.pose_indices.data(),
                                                       n);
        s.SetPinholeSplitFixedFocalSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetPinholeSplitFixedFocalPrincipalPointIndicesFromHost(
            d.principal_point_indices.data(), n);
        s.SetPinholeSplitFixedFocalPointIndicesFromHost(d.point_indices.data(),
                                                        n);
        s.SetPinholeSplitFixedFocalFocalDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetPinholeSplitFixedFocalPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_PRINCIPAL_POINT:
        s.SetPinholeSplitFixedPrincipalPointNum(n);
        s.SetPinholeSplitFixedPrincipalPointPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetPinholeSplitFixedPrincipalPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetPinholeSplitFixedPrincipalPointFocalIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetPinholeSplitFixedPrincipalPointPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetPinholeSplitFixedPrincipalPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetPinholeSplitFixedPrincipalPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POINT:
        s.SetPinholeFixedPointNum(n);
        s.SetPinholeFixedPointPoseIndicesFromHost(d.pose_indices.data(), n);
        s.SetPinholeFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetPinholeFixedPointCalibIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetPinholeFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetPinholeFixedPointPixelDataFromStackedHost(d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE_FIXED_FOCAL_AND_EXTRA:
        s.SetPinholeSplitFixedPoseFixedFocalNum(n);
        s.SetPinholeSplitFixedPoseFixedFocalSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedFocalPrincipalPointIndicesFromHost(
            d.principal_point_indices.data(), n);
        s.SetPinholeSplitFixedPoseFixedFocalPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetPinholeSplitFixedPoseFixedFocalPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedFocalFocalDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedFocalPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE_FIXED_PRINCIPAL_POINT:
        s.SetPinholeSplitFixedPoseFixedPrincipalPointNum(n);
        s.SetPinholeSplitFixedPoseFixedPrincipalPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedPrincipalPointFocalIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetPinholeSplitFixedPoseFixedPrincipalPointPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetPinholeSplitFixedPoseFixedPrincipalPointPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedPrincipalPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedPrincipalPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE_FIXED_POINT:
        s.SetPinholeFixedPoseFixedPointNum(n);
        s.SetPinholeFixedPoseFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetPinholeFixedPoseFixedPointCalibIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetPinholeFixedPoseFixedPointPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetPinholeFixedPoseFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetPinholeFixedPoseFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT:
        s.SetPinholeSplitFixedFocalFixedPrincipalPointNum(n);
        s.SetPinholeSplitFixedFocalFixedPrincipalPointPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetPinholeSplitFixedFocalFixedPrincipalPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetPinholeSplitFixedFocalFixedPrincipalPointPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetPinholeSplitFixedFocalFixedPrincipalPointFocalDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetPinholeSplitFixedFocalFixedPrincipalPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetPinholeSplitFixedFocalFixedPrincipalPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_FOCAL_AND_EXTRA_FIXED_POINT:
        s.SetPinholeSplitFixedFocalFixedPointNum(n);
        s.SetPinholeSplitFixedFocalFixedPointPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetPinholeSplitFixedFocalFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetPinholeSplitFixedFocalFixedPointPrincipalPointIndicesFromHost(
            d.principal_point_indices.data(), n);
        s.SetPinholeSplitFixedFocalFixedPointFocalDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetPinholeSplitFixedFocalFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetPinholeSplitFixedFocalFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_PRINCIPAL_POINT_FIXED_POINT:
        s.SetPinholeSplitFixedPrincipalPointFixedPointNum(n);
        s.SetPinholeSplitFixedPrincipalPointFixedPointPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetPinholeSplitFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetPinholeSplitFixedPrincipalPointFixedPointFocalIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetPinholeSplitFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetPinholeSplitFixedPrincipalPointFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetPinholeSplitFixedPrincipalPointFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::
          FIXED_POSE_FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT:
        s.SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointNum(n);
        s.SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointFocalDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE_FIXED_FOCAL_AND_EXTRA_FIXED_POINT:
        s.SetPinholeSplitFixedPoseFixedFocalFixedPointNum(n);
        s.SetPinholeSplitFixedPoseFixedFocalFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedFocalFixedPointPrincipalPointIndicesFromHost(
            d.principal_point_indices.data(), n);
        s.SetPinholeSplitFixedPoseFixedFocalFixedPointPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedFocalFixedPointFocalDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedFocalFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedFocalFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE_FIXED_PRINCIPAL_POINT_FIXED_POINT:
        s.SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointNum(n);
        s.SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointFocalIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::
          FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT_FIXED_POINT:
        s.SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointNum(n);
        s.SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointFocalDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
    }
  }
};

// OpenCVFisheye implementation

class OpenCVFisheyeAdapter : public ICasparModelAdapter {
 public:
  CASPAR_RIG_ADAPTER_MEMBERS(
      OpenCVFisheye,
      opencv_fisheye,
      true,
      CASPAR_RIG_CASES_MERGED(OpencvFisheye)
          CASPAR_RIG_CASES_FOCAL_AND_EXTRA(OpencvFisheye, FocalAndExtra)
              CASPAR_RIG_CASES_FIXED(OpencvFisheye, FocalAndExtra))

  CameraModelId ModelId() const override {
    return CameraModelId::kOpenCVFisheye;
  }
  // OPENCV_FISHEYE: params = [fx, fy, cx, cy, k1, k2, k3, k4]
  // focal_and_extra = [fx, fy, k1, k2, k3, k4]  (non-contiguous in params)
  // principal_point = [cx, cy]
  // merged calib    = [fx, fy, k1, k2, k3, k4, cx, cy]
  // Same arity as OPENCV (2 focal + 2 principal point + 4 extra), i.e. the
  // largest merged Calib node Caspar is known to fit in 48 KB of shared
  // memory.
  size_t FocalAndExtraSize() const override { return 6; }
  size_t PrincipalPointSize() const override { return 2; }
  size_t CalibSize() const override {
    return FocalAndExtraSize() + PrincipalPointSize();
  }

  void FillSizing(CasparSolverSizing& sz,
                  const ModelData& md,
                  size_t num_calibs) const override {
    sz.num_opencv_fisheye_calibs = num_calibs;
    for (int v = 0; v < CASPAR_NUM_VARIANTS; ++v) {
      const size_t n = md.variants[v].num_factors;
      switch (static_cast<FactorVariant>(v)) {
        // Merged variants: both focal_and_extra and principal_point are
        // tunable.
        case FactorVariant::BASE:
          sz.num_opencv_fisheye = n;
          break;
        case FactorVariant::FIXED_POSE:
          sz.num_opencv_fisheye_fixed_pose = n;
          break;
        case FactorVariant::FIXED_POINT:
          sz.num_opencv_fisheye_fixed_point = n;
          break;
        case FactorVariant::FIXED_POSE_FIXED_POINT:
          sz.num_opencv_fisheye_fixed_pose_fixed_point = n;
          break;
        // Split variants: at least one intrinsic group is fixed.
        case FactorVariant::FIXED_FOCAL_AND_EXTRA:
          sz.num_opencv_fisheye_split_fixed_focal_and_extra = n;
          break;
        case FactorVariant::FIXED_PRINCIPAL_POINT:
          sz.num_opencv_fisheye_split_fixed_principal_point = n;
          break;
        case FactorVariant::FIXED_POSE_FIXED_FOCAL_AND_EXTRA:
          sz.num_opencv_fisheye_split_fixed_pose_fixed_focal_and_extra = n;
          break;
        case FactorVariant::FIXED_POSE_FIXED_PRINCIPAL_POINT:
          sz.num_opencv_fisheye_split_fixed_pose_fixed_principal_point = n;
          break;
        case FactorVariant::FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT:
          sz.num_opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point =
              n;
          break;
        case FactorVariant::FIXED_FOCAL_AND_EXTRA_FIXED_POINT:
          sz.num_opencv_fisheye_split_fixed_focal_and_extra_fixed_point = n;
          break;
        case FactorVariant::FIXED_PRINCIPAL_POINT_FIXED_POINT:
          sz.num_opencv_fisheye_split_fixed_principal_point_fixed_point = n;
          break;
        case FactorVariant::
            FIXED_POSE_FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT:
          sz.num_opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point =
              n;
          break;
        case FactorVariant::FIXED_POSE_FIXED_FOCAL_AND_EXTRA_FIXED_POINT:
          sz.num_opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_point =
              n;
          break;
        case FactorVariant::FIXED_POSE_FIXED_PRINCIPAL_POINT_FIXED_POINT:
          sz.num_opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_point =
              n;
          break;
        case FactorVariant::
            FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT_FIXED_POINT:
          sz.num_opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_point =
              n;
          break;
      }
    }
  }

  void ExtractFocalAndExtra(const Camera& camera,
                            std::vector<StorageType>& out) const override {
    out.push_back(static_cast<StorageType>(camera.params[0]));  // fx
    out.push_back(static_cast<StorageType>(camera.params[1]));  // fy
    out.push_back(static_cast<StorageType>(camera.params[4]));  // k1
    out.push_back(static_cast<StorageType>(camera.params[5]));  // k2
    out.push_back(static_cast<StorageType>(camera.params[6]));  // k3
    out.push_back(static_cast<StorageType>(camera.params[7]));  // k4
  }

  void ExtractPrincipalPoint(const Camera& camera,
                             std::vector<StorageType>& out) const override {
    out.push_back(static_cast<StorageType>(camera.params[2]));  // cx
    out.push_back(static_cast<StorageType>(camera.params[3]));  // cy
  }

  void WriteFocalAndExtra(Camera& camera,
                          const StorageType* data,
                          size_t idx) const override {
    const size_t base = idx * FocalAndExtraSize();
    camera.params[0] = static_cast<double>(data[base + 0]);  // fx
    camera.params[1] = static_cast<double>(data[base + 1]);  // fy
    camera.params[4] = static_cast<double>(data[base + 2]);  // k1
    camera.params[5] = static_cast<double>(data[base + 3]);  // k2
    camera.params[6] = static_cast<double>(data[base + 4]);  // k3
    camera.params[7] = static_cast<double>(data[base + 5]);  // k4
  }

  void WritePrincipalPoint(Camera& camera,
                           const StorageType* data,
                           size_t idx) const override {
    camera.params[2] =
        static_cast<double>(data[idx * PrincipalPointSize() + 0]);  // cx
    camera.params[3] =
        static_cast<double>(data[idx * PrincipalPointSize() + 1]);  // cy
  }

  void SetPoseNodes(caspar::GraphSolver& s,
                    StorageType* data,
                    size_t n) const override {
    s.SetOpenCVFisheyePoseNodesFromStackedHost(data, 0, n);
  }

  void GetPoseNodes(caspar::GraphSolver& s,
                    StorageType* data,
                    size_t n) const override {
    s.GetOpenCVFisheyePoseNodesToStackedHost(data, 0, n);
  }

  void SetFocalAndExtraNodes(caspar::GraphSolver& s,
                             StorageType* data,
                             size_t n) const override {
    s.SetOpenCVFisheyeFocalAndExtraNodesFromStackedHost(data, 0, n);
  }

  void GetFocalAndExtraNodes(caspar::GraphSolver& s,
                             StorageType* data,
                             size_t n) const override {
    s.GetOpenCVFisheyeFocalAndExtraNodesToStackedHost(data, 0, n);
  }

  void SetPrincipalPointNodes(caspar::GraphSolver& s,
                              StorageType* data,
                              size_t n) const override {
    s.SetOpenCVFisheyePrincipalPointNodesFromStackedHost(data, 0, n);
  }

  void GetPrincipalPointNodes(caspar::GraphSolver& s,
                              StorageType* data,
                              size_t n) const override {
    s.GetOpenCVFisheyePrincipalPointNodesToStackedHost(data, 0, n);
  }

  void SetCalibNodes(caspar::GraphSolver& s,
                     StorageType* data,
                     size_t n) const override {
    s.SetOpenCVFisheyeCalibNodesFromStackedHost(data, 0, n);
  }

  void GetCalibNodes(caspar::GraphSolver& s,
                     StorageType* data,
                     size_t n) const override {
    s.GetOpenCVFisheyeCalibNodesToStackedHost(data, 0, n);
  }

  void SetVariantFactors(caspar::GraphSolver& s,
                         FactorVariant variant,
                         const VariantData& d) const override {
    const size_t n = d.num_factors;
    switch (variant) {
      // Merged variants: the calib index is the same as
      // focal_and_extra_index, so no VariantData changes are needed for
      // these cases.
      case FactorVariant::BASE:
        s.SetOpencvFisheyeNum(n);
        s.SetOpencvFisheyePoseIndicesFromHost(d.pose_indices.data(), n);
        s.SetOpencvFisheyeSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetOpencvFisheyeCalibIndicesFromHost(d.focal_and_extra_indices.data(),
                                              n);
        s.SetOpencvFisheyePointIndicesFromHost(d.point_indices.data(), n);
        s.SetOpencvFisheyePixelDataFromStackedHost(d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE:
        s.SetOpencvFisheyeFixedPoseNum(n);
        s.SetOpencvFisheyeFixedPoseSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetOpencvFisheyeFixedPoseCalibIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetOpencvFisheyeFixedPosePointIndicesFromHost(d.point_indices.data(),
                                                       n);
        s.SetOpencvFisheyeFixedPosePoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetOpencvFisheyeFixedPosePixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_FOCAL_AND_EXTRA:
        s.SetOpencvFisheyeSplitFixedFocalAndExtraNum(n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraPrincipalPointIndicesFromHost(
            d.principal_point_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFocalAndExtraDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_PRINCIPAL_POINT:
        s.SetOpencvFisheyeSplitFixedPrincipalPointNum(n);
        s.SetOpencvFisheyeSplitFixedPrincipalPointPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedPrincipalPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPrincipalPointFocalAndExtraIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedPrincipalPointPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedPrincipalPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPrincipalPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POINT:
        s.SetOpencvFisheyeFixedPointNum(n);
        s.SetOpencvFisheyeFixedPointPoseIndicesFromHost(d.pose_indices.data(),
                                                       n);
        s.SetOpencvFisheyeFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetOpencvFisheyeFixedPointCalibIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetOpencvFisheyeFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetOpencvFisheyeFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE_FIXED_FOCAL_AND_EXTRA:
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraNum(n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraPrincipalPointIndicesFromHost(
            d.principal_point_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFocalAndExtraDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE_FIXED_PRINCIPAL_POINT:
        s.SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointNum(n);
        s.SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFocalAndExtraIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE_FIXED_POINT:
        s.SetOpencvFisheyeFixedPoseFixedPointNum(n);
        s.SetOpencvFisheyeFixedPoseFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetOpencvFisheyeFixedPoseFixedPointCalibIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetOpencvFisheyeFixedPoseFixedPointPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetOpencvFisheyeFixedPoseFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetOpencvFisheyeFixedPoseFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT:
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointNum(n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_FOCAL_AND_EXTRA_FIXED_POINT:
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointNum(n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointPrincipalPointIndicesFromHost(
            d.principal_point_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointFocalAndExtraDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_PRINCIPAL_POINT_FIXED_POINT:
        s.SetOpencvFisheyeSplitFixedPrincipalPointFixedPointNum(n);
        s.SetOpencvFisheyeSplitFixedPrincipalPointFixedPointPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPrincipalPointFixedPointFocalAndExtraIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPrincipalPointFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPrincipalPointFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::
          FIXED_POSE_FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT:
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointNum(
            n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
            d.point_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE_FIXED_FOCAL_AND_EXTRA_FIXED_POINT:
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointNum(n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointPrincipalPointIndicesFromHost(
            d.principal_point_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointFocalAndExtraDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::FIXED_POSE_FIXED_PRINCIPAL_POINT_FIXED_POINT:
        s.SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointNum(n);
        s.SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointFocalAndExtraIndicesFromHost(
            d.focal_and_extra_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointPoseDataFromStackedHost(
            d.const_poses.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
      case FactorVariant::
          FIXED_FOCAL_AND_EXTRA_FIXED_PRINCIPAL_POINT_FIXED_POINT:
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointNum(
            n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPoseIndicesFromHost(
            d.pose_indices.data(), n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
            d.sensor_from_rig_data.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedHost(
            d.const_focal_and_extra.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
            d.const_principal_point.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedHost(
            d.const_points.data(), 0, n);
        s.SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedHost(
            d.pixels.data(), 0, n);
        break;
    }
  }
};

inline std::unique_ptr<ICasparModelAdapter> CreateCasparAdapter(
    const CameraModelId model_id) {
  switch (model_id) {
    case CameraModelId::kSimpleRadial:
      return std::make_unique<SimpleRadialAdapter>();
    case CameraModelId::kPinhole:
      return std::make_unique<PinholeAdapter>();
    case CameraModelId::kFullOpenCV:
      return std::make_unique<FullOpenCVAdapter>();
    case CameraModelId::kOpenCVFisheye:
      return std::make_unique<OpenCVFisheyeAdapter>();
    default:
      return nullptr;
  }
}

// WARNING: Argument order is opaque and bug-prone and will change in a future
// Caspar release. Order:
//   1. Node type counts, alphabetical by type name
//   2. Factor counts, in registration order from caspar_generate.py:
//        simple_radial (4) → pinhole (4) → opencv_fisheye (4) →
//        simple_radial_split (11) → pinhole_split (11) →
//        opencv_fisheye_split (11)
// Both orders were read off the generated GraphSolver constructor signature in
// Symforce-Caspar/generated/f32/solver.h rather than inferred; OpenCVFisheye*
// sorts BEFORE Pinhole*, so every pre-existing node-count argument shifts by
// four positions.
inline caspar::GraphSolver CreateSolver(
    const caspar::SolverParams<StorageType>& params,
    const CasparSolverSizing& sz,
    size_t device_id = 0) {
  return caspar::GraphSolver(
      params,
      // Node type counts (alphabetical):
      //   FullOpenCVPose, FullOpenCVSensorFromRig,
      //   OpenCVFisheyeCalib, OpenCVFisheyeFocalAndExtra,
      //   OpenCVFisheyePose, OpenCVFisheyePrincipalPoint,
      //   OpenCVFisheyeSensorFromRig,
      //   PinholeCalib, PinholeFocal, PinholePose,
      //   PinholePrincipalPoint, PinholeSensorFromRig, Point,
      //   SimpleRadialCalib, SimpleRadialFocalAndExtra,
      //   SimpleRadialPose, SimpleRadialPrincipalPoint,
      //   SimpleRadialSensorFromRig
      sz.num_full_opencv_poses,      // FullOpenCVPose
      sz.num_full_opencv_sensor_from_rigs,  // FullOpenCVSensorFromRig
      sz.num_opencv_fisheye_calibs,  // OpenCVFisheyeCalib     (merged pool)
      sz.num_opencv_fisheye_calibs,  // OpenCVFisheyeFocalAndExtra
                                     // (split pool)
      sz.num_opencv_fisheye_poses,   // OpenCVFisheyePose
      sz.num_opencv_fisheye_calibs,  // OpenCVFisheyePrincipalPoint
                                     // (split pool)
      sz.num_opencv_fisheye_sensor_from_rigs,  // OpenCVFisheyeSensorFromRig
      sz.num_pinhole_calibs,        // PinholeCalib        (merged pool)
      sz.num_pinhole_calibs,        // PinholeFocal         (split pool)
      sz.num_pinhole_poses,         // PinholePose
      sz.num_pinhole_calibs,        // PinholePrincipalPoint (split pool)
      sz.num_pinhole_sensor_from_rigs,  // PinholeSensorFromRig
      sz.num_points,                // Point
      sz.num_simple_radial_calibs,  // SimpleRadialCalib              (merged
                                    // pool)
      sz.num_simple_radial_calibs,  // SimpleRadialFocalAndExtra  (split
                                    // pool)
      sz.num_simple_radial_poses,   // SimpleRadialPose
      sz.num_simple_radial_calibs,  // SimpleRadialPrincipalPoint      (split
                                    // pool)
      sz.num_simple_radial_sensor_from_rigs,  // SimpleRadialSensorFromRig
      // simple_radial factor counts (r=0..2 over {pose, point}):
      sz.num_simple_radial,                         // {}
      sz.num_simple_radial_fixed_pose,              // {pose}
      sz.num_simple_radial_fixed_point,             // {point}
      sz.num_simple_radial_fixed_pose_fixed_point,  // {pose, point}
      // pinhole factor counts (same order):
      sz.num_pinhole,                         // {}
      sz.num_pinhole_fixed_pose,              // {pose}
      sz.num_pinhole_fixed_point,             // {point}
      sz.num_pinhole_fixed_pose_fixed_point,  // {pose, point}
      // opencv_fisheye factor counts (same order):
      sz.num_opencv_fisheye,                         // {}
      sz.num_opencv_fisheye_fixed_pose,              // {pose}
      sz.num_opencv_fisheye_fixed_point,             // {point}
      sz.num_opencv_fisheye_fixed_pose_fixed_point,  // {pose, point}
      // simple_radial_split factor counts (11 variants, must_fix_one_of):
      sz.num_simple_radial_split_fixed_focal_and_extra,             // r=1 {fae}
      sz.num_simple_radial_split_fixed_principal_point,             // r=1 {pp}
      sz.num_simple_radial_split_fixed_pose_fixed_focal_and_extra,  // r=2
                                                                    // {pose,fad}
      sz.num_simple_radial_split_fixed_pose_fixed_principal_point,  // r=2
                                                                    // {pose,pp}
      sz.num_simple_radial_split_fixed_focal_and_extra_fixed_principal_point,  // r=2 {fae,pp}
      sz.num_simple_radial_split_fixed_focal_and_extra_fixed_point,  // r=2
                                                                     // {fae,pt}
      sz.num_simple_radial_split_fixed_principal_point_fixed_point,  // r=2
                                                                     // {pp,pt}
      sz.num_simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point,  // r=3
      sz.num_simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_point,  // r=3
      sz.num_simple_radial_split_fixed_pose_fixed_principal_point_fixed_point,  // r=3
      sz.num_simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_point,  // r=3
      // pinhole_split factor counts (same 11-variant order):
      sz.num_pinhole_split_fixed_focal,                        // r=1 {f}
      sz.num_pinhole_split_fixed_principal_point,              // r=1 {pp}
      sz.num_pinhole_split_fixed_pose_fixed_focal,             // r=2 {pose,f}
      sz.num_pinhole_split_fixed_pose_fixed_principal_point,   // r=2 {pose,pp}
      sz.num_pinhole_split_fixed_focal_fixed_principal_point,  // r=2 {f,pp}
      sz.num_pinhole_split_fixed_focal_fixed_point,            // r=2 {f,pt}
      sz.num_pinhole_split_fixed_principal_point_fixed_point,  // r=2 {pp,pt}
      sz.num_pinhole_split_fixed_pose_fixed_focal_fixed_principal_point,  // r=3
      sz.num_pinhole_split_fixed_pose_fixed_focal_fixed_point,            // r=3
      sz.num_pinhole_split_fixed_pose_fixed_principal_point_fixed_point,  // r=3
      sz.num_pinhole_split_fixed_focal_fixed_principal_point_fixed_point,  // r=3
      // opencv_fisheye_split factor counts (same 11-variant order;
      // focal_and_extra naming because OPENCV_FISHEYE bundles focal + extra
      // params like SIMPLE_RADIAL does):
      sz.num_opencv_fisheye_split_fixed_focal_and_extra,             // r=1 {fae}
      sz.num_opencv_fisheye_split_fixed_principal_point,             // r=1 {pp}
      sz.num_opencv_fisheye_split_fixed_pose_fixed_focal_and_extra,  // r=2
      sz.num_opencv_fisheye_split_fixed_pose_fixed_principal_point,  // r=2
      sz.num_opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point,  // r=2
      sz.num_opencv_fisheye_split_fixed_focal_and_extra_fixed_point,  // r=2
      sz.num_opencv_fisheye_split_fixed_principal_point_fixed_point,  // r=2
      sz.num_opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point,  // r=3
      sz.num_opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_point,  // r=3
      sz.num_opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_point,  // r=3
      sz.num_opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_point,  // r=3
      // full_opencv fixed-calibration factors (registered last):
      sz.num_full_opencv_split_fixed_focal_and_extra_fixed_principal_point,
      sz.num_full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point,
      // Rig factors (registered last): merged x {simple_radial, pinhole,
      // opencv_fisheye}, then split x the same three, then full_opencv;
      // each in RigVariantIndex order.
      sz.num_simple_radial_rig[0], sz.num_simple_radial_rig[1],
      sz.num_simple_radial_rig[2], sz.num_simple_radial_rig[3],
      sz.num_pinhole_rig[0], sz.num_pinhole_rig[1], sz.num_pinhole_rig[2],
      sz.num_pinhole_rig[3],
      sz.num_opencv_fisheye_rig[0], sz.num_opencv_fisheye_rig[1],
      sz.num_opencv_fisheye_rig[2], sz.num_opencv_fisheye_rig[3],
      sz.num_simple_radial_rig[4], sz.num_simple_radial_rig[5],
      sz.num_simple_radial_rig[6], sz.num_simple_radial_rig[7],
      sz.num_simple_radial_rig[8], sz.num_simple_radial_rig[9],
      sz.num_simple_radial_rig[10], sz.num_simple_radial_rig[11],
      sz.num_pinhole_rig[4], sz.num_pinhole_rig[5], sz.num_pinhole_rig[6],
      sz.num_pinhole_rig[7], sz.num_pinhole_rig[8], sz.num_pinhole_rig[9],
      sz.num_pinhole_rig[10], sz.num_pinhole_rig[11],
      sz.num_opencv_fisheye_rig[4], sz.num_opencv_fisheye_rig[5],
      sz.num_opencv_fisheye_rig[6], sz.num_opencv_fisheye_rig[7],
      sz.num_opencv_fisheye_rig[8], sz.num_opencv_fisheye_rig[9],
      sz.num_opencv_fisheye_rig[10], sz.num_opencv_fisheye_rig[11],
      sz.num_full_opencv_rig[8], sz.num_full_opencv_rig[9],
      sz.num_full_opencv_rig[10], sz.num_full_opencv_rig[11],
      device_id);
}

}  // namespace colmap

#endif  // CASPAR_ENABLED
