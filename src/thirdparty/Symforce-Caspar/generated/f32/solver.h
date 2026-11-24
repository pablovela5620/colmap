#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include <vector>

#include "shared_indices.h"
#include "solver_params.h"

namespace caspar {

enum class ExitReason {
  MAX_ITERATIONS,
  CONVERGED_SCORE_THRESHOLD,
  CONVERGED_DIAG_EXIT
};

struct IterationData {
  int solver_iter;
  int pcg_iter;
  double score_current;
  double score_best;
  double step_quality;
  double diag;
  double dt_inc;
  double dt_tot;
  bool step_accepted;
};

struct SolveResult {
  double initial_score;
  double final_score;
  int iteration_count;
  double runtime;
  ExitReason exit_reason;
  std::vector<IterationData> iterations;
};

class GraphSolver {
public:
  /**
   * Base constructor.
   *
   * @param params: The params to use for the solver
   * @param FullOpenCVPose_num_max the maximum number of FullOpenCVPoses
   * @param FullOpenCVSensorFromRig_num_max the maximum number of
   * FullOpenCVSensorFromRigs
   * @param OpenCVFisheyeCalib_num_max the maximum number of OpenCVFisheyeCalibs
   * @param OpenCVFisheyeFocalAndExtra_num_max the maximum number of
   * OpenCVFisheyeFocalAndExtras
   * @param OpenCVFisheyePose_num_max the maximum number of OpenCVFisheyePoses
   * @param OpenCVFisheyePrincipalPoint_num_max the maximum number of
   * OpenCVFisheyePrincipalPoints
   * @param OpenCVFisheyeSensorFromRig_num_max the maximum number of
   * OpenCVFisheyeSensorFromRigs
   * @param PinholeCalib_num_max the maximum number of PinholeCalibs
   * @param PinholeFocal_num_max the maximum number of PinholeFocals
   * @param PinholePose_num_max the maximum number of PinholePoses
   * @param PinholePrincipalPoint_num_max the maximum number of
   * PinholePrincipalPoints
   * @param PinholeSensorFromRig_num_max the maximum number of
   * PinholeSensorFromRigs
   * @param Point_num_max the maximum number of Points
   * @param SimpleRadialCalib_num_max the maximum number of SimpleRadialCalibs
   * @param SimpleRadialFocalAndExtra_num_max the maximum number of
   * SimpleRadialFocalAndExtras
   * @param SimpleRadialPose_num_max the maximum number of SimpleRadialPoses
   * @param SimpleRadialPrincipalPoint_num_max the maximum number of
   * SimpleRadialPrincipalPoints
   * @param SimpleRadialSensorFromRig_num_max the maximum number of
   * SimpleRadialSensorFromRigs
   * @param simple_radial_num_max the maximum number of simple_radials
   * @param simple_radial_fixed_pose_num_max the maximum number of
   * simple_radial_fixed_poses
   * @param simple_radial_fixed_point_num_max the maximum number of
   * simple_radial_fixed_points
   * @param simple_radial_fixed_pose_fixed_point_num_max the maximum number of
   * simple_radial_fixed_pose_fixed_points
   * @param pinhole_num_max the maximum number of pinholes
   * @param pinhole_fixed_pose_num_max the maximum number of pinhole_fixed_poses
   * @param pinhole_fixed_point_num_max the maximum number of
   * pinhole_fixed_points
   * @param pinhole_fixed_pose_fixed_point_num_max the maximum number of
   * pinhole_fixed_pose_fixed_points
   * @param opencv_fisheye_num_max the maximum number of opencv_fisheyes
   * @param opencv_fisheye_fixed_pose_num_max the maximum number of
   * opencv_fisheye_fixed_poses
   * @param opencv_fisheye_fixed_point_num_max the maximum number of
   * opencv_fisheye_fixed_points
   * @param opencv_fisheye_fixed_pose_fixed_point_num_max the maximum number of
   * opencv_fisheye_fixed_pose_fixed_points
   * @param simple_radial_split_fixed_focal_and_extra_num_max the maximum number
   * of simple_radial_split_fixed_focal_and_extras
   * @param simple_radial_split_fixed_principal_point_num_max the maximum number
   * of simple_radial_split_fixed_principal_points
   * @param simple_radial_split_fixed_pose_fixed_focal_and_extra_num_max the
   * maximum number of simple_radial_split_fixed_pose_fixed_focal_and_extras
   * @param simple_radial_split_fixed_pose_fixed_principal_point_num_max the
   * maximum number of simple_radial_split_fixed_pose_fixed_principal_points
   * @param
   * simple_radial_split_fixed_focal_and_extra_fixed_principal_point_num_max the
   * maximum number of
   * simple_radial_split_fixed_focal_and_extra_fixed_principal_points
   * @param simple_radial_split_fixed_focal_and_extra_fixed_point_num_max the
   * maximum number of simple_radial_split_fixed_focal_and_extra_fixed_points
   * @param simple_radial_split_fixed_principal_point_fixed_point_num_max the
   * maximum number of simple_radial_split_fixed_principal_point_fixed_points
   * @param
   * simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max
   * the maximum number of
   * simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_points
   * @param
   * simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_point_num_max
   * the maximum number of
   * simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_points
   * @param
   * simple_radial_split_fixed_pose_fixed_principal_point_fixed_point_num_max
   * the maximum number of
   * simple_radial_split_fixed_pose_fixed_principal_point_fixed_points
   * @param
   * simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max
   * the maximum number of
   * simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_points
   * @param pinhole_split_fixed_focal_num_max the maximum number of
   * pinhole_split_fixed_focals
   * @param pinhole_split_fixed_principal_point_num_max the maximum number of
   * pinhole_split_fixed_principal_points
   * @param pinhole_split_fixed_pose_fixed_focal_num_max the maximum number of
   * pinhole_split_fixed_pose_fixed_focals
   * @param pinhole_split_fixed_pose_fixed_principal_point_num_max the maximum
   * number of pinhole_split_fixed_pose_fixed_principal_points
   * @param pinhole_split_fixed_focal_fixed_principal_point_num_max the maximum
   * number of pinhole_split_fixed_focal_fixed_principal_points
   * @param pinhole_split_fixed_focal_fixed_point_num_max the maximum number of
   * pinhole_split_fixed_focal_fixed_points
   * @param pinhole_split_fixed_principal_point_fixed_point_num_max the maximum
   * number of pinhole_split_fixed_principal_point_fixed_points
   * @param pinhole_split_fixed_pose_fixed_focal_fixed_principal_point_num_max
   * the maximum number of
   * pinhole_split_fixed_pose_fixed_focal_fixed_principal_points
   * @param pinhole_split_fixed_pose_fixed_focal_fixed_point_num_max the maximum
   * number of pinhole_split_fixed_pose_fixed_focal_fixed_points
   * @param pinhole_split_fixed_pose_fixed_principal_point_fixed_point_num_max
   * the maximum number of
   * pinhole_split_fixed_pose_fixed_principal_point_fixed_points
   * @param pinhole_split_fixed_focal_fixed_principal_point_fixed_point_num_max
   * the maximum number of
   * pinhole_split_fixed_focal_fixed_principal_point_fixed_points
   * @param opencv_fisheye_split_fixed_focal_and_extra_num_max the maximum
   * number of opencv_fisheye_split_fixed_focal_and_extras
   * @param opencv_fisheye_split_fixed_principal_point_num_max the maximum
   * number of opencv_fisheye_split_fixed_principal_points
   * @param opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_num_max the
   * maximum number of opencv_fisheye_split_fixed_pose_fixed_focal_and_extras
   * @param opencv_fisheye_split_fixed_pose_fixed_principal_point_num_max the
   * maximum number of opencv_fisheye_split_fixed_pose_fixed_principal_points
   * @param
   * opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_num_max
   * the maximum number of
   * opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_points
   * @param opencv_fisheye_split_fixed_focal_and_extra_fixed_point_num_max the
   * maximum number of opencv_fisheye_split_fixed_focal_and_extra_fixed_points
   * @param opencv_fisheye_split_fixed_principal_point_fixed_point_num_max the
   * maximum number of opencv_fisheye_split_fixed_principal_point_fixed_points
   * @param
   * opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max
   * the maximum number of
   * opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_points
   * @param
   * opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_point_num_max
   * the maximum number of
   * opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_points
   * @param
   * opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_point_num_max
   * the maximum number of
   * opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_points
   * @param
   * opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max
   * the maximum number of
   * opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_points
   * @param
   * full_opencv_split_fixed_focal_and_extra_fixed_principal_point_num_max the
   * maximum number of
   * full_opencv_split_fixed_focal_and_extra_fixed_principal_points
   * @param
   * full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max
   * the maximum number of
   * full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_points
   * @param simple_radial_rig_num_max the maximum number of simple_radial_rigs
   * @param simple_radial_rig_fixed_point_num_max the maximum number of
   * simple_radial_rig_fixed_points
   * @param simple_radial_rig_fixed_pose_num_max the maximum number of
   * simple_radial_rig_fixed_poses
   * @param simple_radial_rig_fixed_pose_fixed_point_num_max the maximum number
   * of simple_radial_rig_fixed_pose_fixed_points
   * @param pinhole_rig_num_max the maximum number of pinhole_rigs
   * @param pinhole_rig_fixed_point_num_max the maximum number of
   * pinhole_rig_fixed_points
   * @param pinhole_rig_fixed_pose_num_max the maximum number of
   * pinhole_rig_fixed_poses
   * @param pinhole_rig_fixed_pose_fixed_point_num_max the maximum number of
   * pinhole_rig_fixed_pose_fixed_points
   * @param opencv_fisheye_rig_num_max the maximum number of opencv_fisheye_rigs
   * @param opencv_fisheye_rig_fixed_point_num_max the maximum number of
   * opencv_fisheye_rig_fixed_points
   * @param opencv_fisheye_rig_fixed_pose_num_max the maximum number of
   * opencv_fisheye_rig_fixed_poses
   * @param opencv_fisheye_rig_fixed_pose_fixed_point_num_max the maximum number
   * of opencv_fisheye_rig_fixed_pose_fixed_points
   * @param simple_radial_rig_split_fixed_principal_point_num_max the maximum
   * number of simple_radial_rig_split_fixed_principal_points
   * @param simple_radial_rig_split_fixed_principal_point_fixed_point_num_max
   * the maximum number of
   * simple_radial_rig_split_fixed_principal_point_fixed_points
   * @param simple_radial_rig_split_fixed_pose_fixed_principal_point_num_max the
   * maximum number of simple_radial_rig_split_fixed_pose_fixed_principal_points
   * @param
   * simple_radial_rig_split_fixed_pose_fixed_principal_point_fixed_point_num_max
   * the maximum number of
   * simple_radial_rig_split_fixed_pose_fixed_principal_point_fixed_points
   * @param
   * simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_num_max
   * the maximum number of
   * simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_points
   * @param
   * simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max
   * the maximum number of
   * simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_points
   * @param
   * simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max
   * the maximum number of
   * simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_points
   * @param
   * simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max
   * the maximum number of
   * simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_points
   * @param pinhole_rig_split_fixed_principal_point_num_max the maximum number
   * of pinhole_rig_split_fixed_principal_points
   * @param pinhole_rig_split_fixed_principal_point_fixed_point_num_max the
   * maximum number of pinhole_rig_split_fixed_principal_point_fixed_points
   * @param pinhole_rig_split_fixed_pose_fixed_principal_point_num_max the
   * maximum number of pinhole_rig_split_fixed_pose_fixed_principal_points
   * @param
   * pinhole_rig_split_fixed_pose_fixed_principal_point_fixed_point_num_max the
   * maximum number of
   * pinhole_rig_split_fixed_pose_fixed_principal_point_fixed_points
   * @param pinhole_rig_split_fixed_focal_fixed_principal_point_num_max the
   * maximum number of pinhole_rig_split_fixed_focal_fixed_principal_points
   * @param
   * pinhole_rig_split_fixed_focal_fixed_principal_point_fixed_point_num_max the
   * maximum number of
   * pinhole_rig_split_fixed_focal_fixed_principal_point_fixed_points
   * @param
   * pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_num_max the
   * maximum number of
   * pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_points
   * @param
   * pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_fixed_point_num_max
   * the maximum number of
   * pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_fixed_points
   * @param opencv_fisheye_rig_split_fixed_principal_point_num_max the maximum
   * number of opencv_fisheye_rig_split_fixed_principal_points
   * @param opencv_fisheye_rig_split_fixed_principal_point_fixed_point_num_max
   * the maximum number of
   * opencv_fisheye_rig_split_fixed_principal_point_fixed_points
   * @param opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_num_max
   * the maximum number of
   * opencv_fisheye_rig_split_fixed_pose_fixed_principal_points
   * @param
   * opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_fixed_point_num_max
   * the maximum number of
   * opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_fixed_points
   * @param
   * opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_num_max
   * the maximum number of
   * opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_points
   * @param
   * opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max
   * the maximum number of
   * opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_points
   * @param
   * opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max
   * the maximum number of
   * opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_points
   * @param
   * opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max
   * the maximum number of
   * opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_points
   * @param
   * full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_num_max
   * the maximum number of
   * full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_points
   * @param
   * full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max
   * the maximum number of
   * full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_points
   * @param
   * full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max
   * the maximum number of
   * full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_points
   * @param
   * full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max
   * the maximum number of
   * full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_points
   */
  GraphSolver(
      const SolverParams<double> &params, size_t FullOpenCVPose_num_max,
      size_t FullOpenCVSensorFromRig_num_max, size_t OpenCVFisheyeCalib_num_max,
      size_t OpenCVFisheyeFocalAndExtra_num_max,
      size_t OpenCVFisheyePose_num_max,
      size_t OpenCVFisheyePrincipalPoint_num_max,
      size_t OpenCVFisheyeSensorFromRig_num_max, size_t PinholeCalib_num_max,
      size_t PinholeFocal_num_max, size_t PinholePose_num_max,
      size_t PinholePrincipalPoint_num_max, size_t PinholeSensorFromRig_num_max,
      size_t Point_num_max, size_t SimpleRadialCalib_num_max,
      size_t SimpleRadialFocalAndExtra_num_max, size_t SimpleRadialPose_num_max,
      size_t SimpleRadialPrincipalPoint_num_max,
      size_t SimpleRadialSensorFromRig_num_max, size_t simple_radial_num_max,
      size_t simple_radial_fixed_pose_num_max,
      size_t simple_radial_fixed_point_num_max,
      size_t simple_radial_fixed_pose_fixed_point_num_max,
      size_t pinhole_num_max, size_t pinhole_fixed_pose_num_max,
      size_t pinhole_fixed_point_num_max,
      size_t pinhole_fixed_pose_fixed_point_num_max,
      size_t opencv_fisheye_num_max, size_t opencv_fisheye_fixed_pose_num_max,
      size_t opencv_fisheye_fixed_point_num_max,
      size_t opencv_fisheye_fixed_pose_fixed_point_num_max,
      size_t simple_radial_split_fixed_focal_and_extra_num_max,
      size_t simple_radial_split_fixed_principal_point_num_max,
      size_t simple_radial_split_fixed_pose_fixed_focal_and_extra_num_max,
      size_t simple_radial_split_fixed_pose_fixed_principal_point_num_max,
      size_t
          simple_radial_split_fixed_focal_and_extra_fixed_principal_point_num_max,
      size_t simple_radial_split_fixed_focal_and_extra_fixed_point_num_max,
      size_t simple_radial_split_fixed_principal_point_fixed_point_num_max,
      size_t
          simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max,
      size_t
          simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_point_num_max,
      size_t
          simple_radial_split_fixed_pose_fixed_principal_point_fixed_point_num_max,
      size_t
          simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max,
      size_t pinhole_split_fixed_focal_num_max,
      size_t pinhole_split_fixed_principal_point_num_max,
      size_t pinhole_split_fixed_pose_fixed_focal_num_max,
      size_t pinhole_split_fixed_pose_fixed_principal_point_num_max,
      size_t pinhole_split_fixed_focal_fixed_principal_point_num_max,
      size_t pinhole_split_fixed_focal_fixed_point_num_max,
      size_t pinhole_split_fixed_principal_point_fixed_point_num_max,
      size_t pinhole_split_fixed_pose_fixed_focal_fixed_principal_point_num_max,
      size_t pinhole_split_fixed_pose_fixed_focal_fixed_point_num_max,
      size_t pinhole_split_fixed_pose_fixed_principal_point_fixed_point_num_max,
      size_t
          pinhole_split_fixed_focal_fixed_principal_point_fixed_point_num_max,
      size_t opencv_fisheye_split_fixed_focal_and_extra_num_max,
      size_t opencv_fisheye_split_fixed_principal_point_num_max,
      size_t opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_num_max,
      size_t opencv_fisheye_split_fixed_pose_fixed_principal_point_num_max,
      size_t
          opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_num_max,
      size_t opencv_fisheye_split_fixed_focal_and_extra_fixed_point_num_max,
      size_t opencv_fisheye_split_fixed_principal_point_fixed_point_num_max,
      size_t
          opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max,
      size_t
          opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_point_num_max,
      size_t
          opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_point_num_max,
      size_t
          opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max,
      size_t
          full_opencv_split_fixed_focal_and_extra_fixed_principal_point_num_max,
      size_t
          full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max,
      size_t simple_radial_rig_num_max,
      size_t simple_radial_rig_fixed_point_num_max,
      size_t simple_radial_rig_fixed_pose_num_max,
      size_t simple_radial_rig_fixed_pose_fixed_point_num_max,
      size_t pinhole_rig_num_max, size_t pinhole_rig_fixed_point_num_max,
      size_t pinhole_rig_fixed_pose_num_max,
      size_t pinhole_rig_fixed_pose_fixed_point_num_max,
      size_t opencv_fisheye_rig_num_max,
      size_t opencv_fisheye_rig_fixed_point_num_max,
      size_t opencv_fisheye_rig_fixed_pose_num_max,
      size_t opencv_fisheye_rig_fixed_pose_fixed_point_num_max,
      size_t simple_radial_rig_split_fixed_principal_point_num_max,
      size_t simple_radial_rig_split_fixed_principal_point_fixed_point_num_max,
      size_t simple_radial_rig_split_fixed_pose_fixed_principal_point_num_max,
      size_t
          simple_radial_rig_split_fixed_pose_fixed_principal_point_fixed_point_num_max,
      size_t
          simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_num_max,
      size_t
          simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max,
      size_t
          simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max,
      size_t
          simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max,
      size_t pinhole_rig_split_fixed_principal_point_num_max,
      size_t pinhole_rig_split_fixed_principal_point_fixed_point_num_max,
      size_t pinhole_rig_split_fixed_pose_fixed_principal_point_num_max,
      size_t
          pinhole_rig_split_fixed_pose_fixed_principal_point_fixed_point_num_max,
      size_t pinhole_rig_split_fixed_focal_fixed_principal_point_num_max,
      size_t
          pinhole_rig_split_fixed_focal_fixed_principal_point_fixed_point_num_max,
      size_t
          pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_num_max,
      size_t
          pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_fixed_point_num_max,
      size_t opencv_fisheye_rig_split_fixed_principal_point_num_max,
      size_t opencv_fisheye_rig_split_fixed_principal_point_fixed_point_num_max,
      size_t opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_num_max,
      size_t
          opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_fixed_point_num_max,
      size_t
          opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_num_max,
      size_t
          opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max,
      size_t
          opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max,
      size_t
          opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max,
      size_t
          full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_num_max,
      size_t
          full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max,
      size_t
          full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max,
      size_t
          full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max,
      int device_id = 0);

  // This class is managing cuda memory and cannot be copied.
  GraphSolver(const GraphSolver &) = delete;
  GraphSolver &operator=(const GraphSolver &) = delete;

  GraphSolver(GraphSolver &&) = default;
  GraphSolver &operator=(GraphSolver &&) = default;

  ~GraphSolver();

  /**
   * Set the solver parameters.
   */
  void set_params(const SolverParams<double> &params);

  /**
   * Run the solver.
   */
  SolveResult solve(bool print_progress = false, bool verbose_logging = false);

  /**
   * Finish the indices.
   *
   * This function has to be called after all indices are set and before the
   * solve function is called.
   */
  void finish_indices();

  /**
   * Get the number of allocated bytes.
   */
  size_t get_allocation_size();

  /**
   * Set the current value for the FullOpenCVPose nodes from the stacked host
   * data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetFullOpenCVPoseNodesFromStackedHost(const float *const data,
                                             size_t offset, size_t num);

  /**
   * Set the current value for the FullOpenCVPose nodes from the stacked device
   * data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetFullOpenCVPoseNodesFromStackedDevice(const float *const data,
                                               size_t offset, size_t num);

  /**
   * Read the current value for the FullOpenCVPose nodes into the stacked output
   * host data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetFullOpenCVPoseNodesToStackedHost(float *const data, size_t offset,
                                           size_t num);

  /**
   * Read the current value for the FullOpenCVPose nodes into the stacked output
   * device data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetFullOpenCVPoseNodesToStackedDevice(float *const data, size_t offset,
                                             size_t num);

  /**
   * Set the current number of active nodes of type FullOpenCVPose.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetFullOpenCVPoseNum(size_t num);

  /**
   * Set the current value for the FullOpenCVSensorFromRig nodes from the
   * stacked host data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetFullOpenCVSensorFromRigNodesFromStackedHost(const float *const data,
                                                      size_t offset,
                                                      size_t num);

  /**
   * Set the current value for the FullOpenCVSensorFromRig nodes from the
   * stacked device data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetFullOpenCVSensorFromRigNodesFromStackedDevice(const float *const data,
                                                        size_t offset,
                                                        size_t num);

  /**
   * Read the current value for the FullOpenCVSensorFromRig nodes into the
   * stacked output host data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetFullOpenCVSensorFromRigNodesToStackedHost(float *const data,
                                                    size_t offset, size_t num);

  /**
   * Read the current value for the FullOpenCVSensorFromRig nodes into the
   * stacked output device data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetFullOpenCVSensorFromRigNodesToStackedDevice(float *const data,
                                                      size_t offset,
                                                      size_t num);

  /**
   * Set the current number of active nodes of type FullOpenCVSensorFromRig.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetFullOpenCVSensorFromRigNum(size_t num);

  /**
   * Set the current value for the OpenCVFisheyeCalib nodes from the stacked
   * host data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetOpenCVFisheyeCalibNodesFromStackedHost(const float *const data,
                                                 size_t offset, size_t num);

  /**
   * Set the current value for the OpenCVFisheyeCalib nodes from the stacked
   * device data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetOpenCVFisheyeCalibNodesFromStackedDevice(const float *const data,
                                                   size_t offset, size_t num);

  /**
   * Read the current value for the OpenCVFisheyeCalib nodes into the stacked
   * output host data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetOpenCVFisheyeCalibNodesToStackedHost(float *const data, size_t offset,
                                               size_t num);

  /**
   * Read the current value for the OpenCVFisheyeCalib nodes into the stacked
   * output device data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetOpenCVFisheyeCalibNodesToStackedDevice(float *const data,
                                                 size_t offset, size_t num);

  /**
   * Set the current number of active nodes of type OpenCVFisheyeCalib.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpenCVFisheyeCalibNum(size_t num);

  /**
   * Set the current value for the OpenCVFisheyeFocalAndExtra nodes from the
   * stacked host data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void
  SetOpenCVFisheyeFocalAndExtraNodesFromStackedHost(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the current value for the OpenCVFisheyeFocalAndExtra nodes from the
   * stacked device data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetOpenCVFisheyeFocalAndExtraNodesFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Read the current value for the OpenCVFisheyeFocalAndExtra nodes into the
   * stacked output host data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetOpenCVFisheyeFocalAndExtraNodesToStackedHost(float *const data,
                                                       size_t offset,
                                                       size_t num);

  /**
   * Read the current value for the OpenCVFisheyeFocalAndExtra nodes into the
   * stacked output device data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetOpenCVFisheyeFocalAndExtraNodesToStackedDevice(float *const data,
                                                         size_t offset,
                                                         size_t num);

  /**
   * Set the current number of active nodes of type OpenCVFisheyeFocalAndExtra.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpenCVFisheyeFocalAndExtraNum(size_t num);

  /**
   * Set the current value for the OpenCVFisheyePose nodes from the stacked host
   * data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetOpenCVFisheyePoseNodesFromStackedHost(const float *const data,
                                                size_t offset, size_t num);

  /**
   * Set the current value for the OpenCVFisheyePose nodes from the stacked
   * device data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetOpenCVFisheyePoseNodesFromStackedDevice(const float *const data,
                                                  size_t offset, size_t num);

  /**
   * Read the current value for the OpenCVFisheyePose nodes into the stacked
   * output host data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetOpenCVFisheyePoseNodesToStackedHost(float *const data, size_t offset,
                                              size_t num);

  /**
   * Read the current value for the OpenCVFisheyePose nodes into the stacked
   * output device data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetOpenCVFisheyePoseNodesToStackedDevice(float *const data,
                                                size_t offset, size_t num);

  /**
   * Set the current number of active nodes of type OpenCVFisheyePose.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpenCVFisheyePoseNum(size_t num);

  /**
   * Set the current value for the OpenCVFisheyePrincipalPoint nodes from the
   * stacked host data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void
  SetOpenCVFisheyePrincipalPointNodesFromStackedHost(const float *const data,
                                                     size_t offset, size_t num);

  /**
   * Set the current value for the OpenCVFisheyePrincipalPoint nodes from the
   * stacked device data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetOpenCVFisheyePrincipalPointNodesFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Read the current value for the OpenCVFisheyePrincipalPoint nodes into the
   * stacked output host data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetOpenCVFisheyePrincipalPointNodesToStackedHost(float *const data,
                                                        size_t offset,
                                                        size_t num);

  /**
   * Read the current value for the OpenCVFisheyePrincipalPoint nodes into the
   * stacked output device data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetOpenCVFisheyePrincipalPointNodesToStackedDevice(float *const data,
                                                          size_t offset,
                                                          size_t num);

  /**
   * Set the current number of active nodes of type OpenCVFisheyePrincipalPoint.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpenCVFisheyePrincipalPointNum(size_t num);

  /**
   * Set the current value for the OpenCVFisheyeSensorFromRig nodes from the
   * stacked host data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void
  SetOpenCVFisheyeSensorFromRigNodesFromStackedHost(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the current value for the OpenCVFisheyeSensorFromRig nodes from the
   * stacked device data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetOpenCVFisheyeSensorFromRigNodesFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Read the current value for the OpenCVFisheyeSensorFromRig nodes into the
   * stacked output host data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetOpenCVFisheyeSensorFromRigNodesToStackedHost(float *const data,
                                                       size_t offset,
                                                       size_t num);

  /**
   * Read the current value for the OpenCVFisheyeSensorFromRig nodes into the
   * stacked output device data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetOpenCVFisheyeSensorFromRigNodesToStackedDevice(float *const data,
                                                         size_t offset,
                                                         size_t num);

  /**
   * Set the current number of active nodes of type OpenCVFisheyeSensorFromRig.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpenCVFisheyeSensorFromRigNum(size_t num);

  /**
   * Set the current value for the PinholeCalib nodes from the stacked host
   * data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetPinholeCalibNodesFromStackedHost(const float *const data,
                                           size_t offset, size_t num);

  /**
   * Set the current value for the PinholeCalib nodes from the stacked device
   * data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetPinholeCalibNodesFromStackedDevice(const float *const data,
                                             size_t offset, size_t num);

  /**
   * Read the current value for the PinholeCalib nodes into the stacked output
   * host data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetPinholeCalibNodesToStackedHost(float *const data, size_t offset,
                                         size_t num);

  /**
   * Read the current value for the PinholeCalib nodes into the stacked output
   * device data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetPinholeCalibNodesToStackedDevice(float *const data, size_t offset,
                                           size_t num);

  /**
   * Set the current number of active nodes of type PinholeCalib.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeCalibNum(size_t num);

  /**
   * Set the current value for the PinholeFocal nodes from the stacked host
   * data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetPinholeFocalNodesFromStackedHost(const float *const data,
                                           size_t offset, size_t num);

  /**
   * Set the current value for the PinholeFocal nodes from the stacked device
   * data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetPinholeFocalNodesFromStackedDevice(const float *const data,
                                             size_t offset, size_t num);

  /**
   * Read the current value for the PinholeFocal nodes into the stacked output
   * host data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetPinholeFocalNodesToStackedHost(float *const data, size_t offset,
                                         size_t num);

  /**
   * Read the current value for the PinholeFocal nodes into the stacked output
   * device data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetPinholeFocalNodesToStackedDevice(float *const data, size_t offset,
                                           size_t num);

  /**
   * Set the current number of active nodes of type PinholeFocal.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeFocalNum(size_t num);

  /**
   * Set the current value for the PinholePose nodes from the stacked host data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetPinholePoseNodesFromStackedHost(const float *const data,
                                          size_t offset, size_t num);

  /**
   * Set the current value for the PinholePose nodes from the stacked device
   * data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetPinholePoseNodesFromStackedDevice(const float *const data,
                                            size_t offset, size_t num);

  /**
   * Read the current value for the PinholePose nodes into the stacked output
   * host data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetPinholePoseNodesToStackedHost(float *const data, size_t offset,
                                        size_t num);

  /**
   * Read the current value for the PinholePose nodes into the stacked output
   * device data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetPinholePoseNodesToStackedDevice(float *const data, size_t offset,
                                          size_t num);

  /**
   * Set the current number of active nodes of type PinholePose.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholePoseNum(size_t num);

  /**
   * Set the current value for the PinholePrincipalPoint nodes from the stacked
   * host data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetPinholePrincipalPointNodesFromStackedHost(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the current value for the PinholePrincipalPoint nodes from the stacked
   * device data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetPinholePrincipalPointNodesFromStackedDevice(const float *const data,
                                                      size_t offset,
                                                      size_t num);

  /**
   * Read the current value for the PinholePrincipalPoint nodes into the stacked
   * output host data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetPinholePrincipalPointNodesToStackedHost(float *const data,
                                                  size_t offset, size_t num);

  /**
   * Read the current value for the PinholePrincipalPoint nodes into the stacked
   * output device data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetPinholePrincipalPointNodesToStackedDevice(float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the current number of active nodes of type PinholePrincipalPoint.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholePrincipalPointNum(size_t num);

  /**
   * Set the current value for the PinholeSensorFromRig nodes from the stacked
   * host data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetPinholeSensorFromRigNodesFromStackedHost(const float *const data,
                                                   size_t offset, size_t num);

  /**
   * Set the current value for the PinholeSensorFromRig nodes from the stacked
   * device data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetPinholeSensorFromRigNodesFromStackedDevice(const float *const data,
                                                     size_t offset, size_t num);

  /**
   * Read the current value for the PinholeSensorFromRig nodes into the stacked
   * output host data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetPinholeSensorFromRigNodesToStackedHost(float *const data,
                                                 size_t offset, size_t num);

  /**
   * Read the current value for the PinholeSensorFromRig nodes into the stacked
   * output device data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetPinholeSensorFromRigNodesToStackedDevice(float *const data,
                                                   size_t offset, size_t num);

  /**
   * Set the current number of active nodes of type PinholeSensorFromRig.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeSensorFromRigNum(size_t num);

  /**
   * Set the current value for the Point nodes from the stacked host data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetPointNodesFromStackedHost(const float *const data, size_t offset,
                                    size_t num);

  /**
   * Set the current value for the Point nodes from the stacked device data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetPointNodesFromStackedDevice(const float *const data, size_t offset,
                                      size_t num);

  /**
   * Read the current value for the Point nodes into the stacked output host
   * data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetPointNodesToStackedHost(float *const data, size_t offset, size_t num);

  /**
   * Read the current value for the Point nodes into the stacked output device
   * data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetPointNodesToStackedDevice(float *const data, size_t offset,
                                    size_t num);

  /**
   * Set the current number of active nodes of type Point.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPointNum(size_t num);

  /**
   * Set the current value for the SimpleRadialCalib nodes from the stacked host
   * data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetSimpleRadialCalibNodesFromStackedHost(const float *const data,
                                                size_t offset, size_t num);

  /**
   * Set the current value for the SimpleRadialCalib nodes from the stacked
   * device data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetSimpleRadialCalibNodesFromStackedDevice(const float *const data,
                                                  size_t offset, size_t num);

  /**
   * Read the current value for the SimpleRadialCalib nodes into the stacked
   * output host data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetSimpleRadialCalibNodesToStackedHost(float *const data, size_t offset,
                                              size_t num);

  /**
   * Read the current value for the SimpleRadialCalib nodes into the stacked
   * output device data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetSimpleRadialCalibNodesToStackedDevice(float *const data,
                                                size_t offset, size_t num);

  /**
   * Set the current number of active nodes of type SimpleRadialCalib.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialCalibNum(size_t num);

  /**
   * Set the current value for the SimpleRadialFocalAndExtra nodes from the
   * stacked host data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetSimpleRadialFocalAndExtraNodesFromStackedHost(const float *const data,
                                                        size_t offset,
                                                        size_t num);

  /**
   * Set the current value for the SimpleRadialFocalAndExtra nodes from the
   * stacked device data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void
  SetSimpleRadialFocalAndExtraNodesFromStackedDevice(const float *const data,
                                                     size_t offset, size_t num);

  /**
   * Read the current value for the SimpleRadialFocalAndExtra nodes into the
   * stacked output host data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetSimpleRadialFocalAndExtraNodesToStackedHost(float *const data,
                                                      size_t offset,
                                                      size_t num);

  /**
   * Read the current value for the SimpleRadialFocalAndExtra nodes into the
   * stacked output device data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetSimpleRadialFocalAndExtraNodesToStackedDevice(float *const data,
                                                        size_t offset,
                                                        size_t num);

  /**
   * Set the current number of active nodes of type SimpleRadialFocalAndExtra.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialFocalAndExtraNum(size_t num);

  /**
   * Set the current value for the SimpleRadialPose nodes from the stacked host
   * data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetSimpleRadialPoseNodesFromStackedHost(const float *const data,
                                               size_t offset, size_t num);

  /**
   * Set the current value for the SimpleRadialPose nodes from the stacked
   * device data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetSimpleRadialPoseNodesFromStackedDevice(const float *const data,
                                                 size_t offset, size_t num);

  /**
   * Read the current value for the SimpleRadialPose nodes into the stacked
   * output host data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetSimpleRadialPoseNodesToStackedHost(float *const data, size_t offset,
                                             size_t num);

  /**
   * Read the current value for the SimpleRadialPose nodes into the stacked
   * output device data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetSimpleRadialPoseNodesToStackedDevice(float *const data, size_t offset,
                                               size_t num);

  /**
   * Set the current number of active nodes of type SimpleRadialPose.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialPoseNum(size_t num);

  /**
   * Set the current value for the SimpleRadialPrincipalPoint nodes from the
   * stacked host data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void
  SetSimpleRadialPrincipalPointNodesFromStackedHost(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the current value for the SimpleRadialPrincipalPoint nodes from the
   * stacked device data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetSimpleRadialPrincipalPointNodesFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Read the current value for the SimpleRadialPrincipalPoint nodes into the
   * stacked output host data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetSimpleRadialPrincipalPointNodesToStackedHost(float *const data,
                                                       size_t offset,
                                                       size_t num);

  /**
   * Read the current value for the SimpleRadialPrincipalPoint nodes into the
   * stacked output device data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetSimpleRadialPrincipalPointNodesToStackedDevice(float *const data,
                                                         size_t offset,
                                                         size_t num);

  /**
   * Set the current number of active nodes of type SimpleRadialPrincipalPoint.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialPrincipalPointNum(size_t num);

  /**
   * Set the current value for the SimpleRadialSensorFromRig nodes from the
   * stacked host data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void SetSimpleRadialSensorFromRigNodesFromStackedHost(const float *const data,
                                                        size_t offset,
                                                        size_t num);

  /**
   * Set the current value for the SimpleRadialSensorFromRig nodes from the
   * stacked device data.
   *
   * The offset can be used to start writing at a specific index.
   */
  void
  SetSimpleRadialSensorFromRigNodesFromStackedDevice(const float *const data,
                                                     size_t offset, size_t num);

  /**
   * Read the current value for the SimpleRadialSensorFromRig nodes into the
   * stacked output host data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetSimpleRadialSensorFromRigNodesToStackedHost(float *const data,
                                                      size_t offset,
                                                      size_t num);

  /**
   * Read the current value for the SimpleRadialSensorFromRig nodes into the
   * stacked output device data.
   *
   * The offset can be used to start reading from a specific index.
   */
  void GetSimpleRadialSensorFromRigNodesToStackedDevice(float *const data,
                                                        size_t offset,
                                                        size_t num);

  /**
   * Set the current number of active nodes of type SimpleRadialSensorFromRig.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialSensorFromRigNum(size_t num);

  /**
   * Set the indices for the pose argument for the SimpleRadial factor from
   * host.
   */
  void SetSimpleRadialPoseIndicesFromHost(const unsigned int *const indices,
                                          size_t num);

  /**
   * Set the indices for the pose argument for the SimpleRadial factor from
   * device.
   */
  void SetSimpleRadialPoseIndicesFromDevice(const unsigned int *const indices,
                                            size_t num);

  /**
   * Set the indices for the calib argument for the SimpleRadial factor from
   * host.
   */
  void SetSimpleRadialCalibIndicesFromHost(const unsigned int *const indices,
                                           size_t num);

  /**
   * Set the indices for the calib argument for the SimpleRadial factor from
   * device.
   */
  void SetSimpleRadialCalibIndicesFromDevice(const unsigned int *const indices,
                                             size_t num);

  /**
   * Set the indices for the point argument for the SimpleRadial factor from
   * host.
   */
  void SetSimpleRadialPointIndicesFromHost(const unsigned int *const indices,
                                           size_t num);

  /**
   * Set the indices for the point argument for the SimpleRadial factor from
   * device.
   */
  void SetSimpleRadialPointIndicesFromDevice(const unsigned int *const indices,
                                             size_t num);

  /**
   * Set the values for the sensor_from_rig consts SimpleRadial factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSensorFromRigDataFromStackedHost(const float *const data,
                                                       size_t offset,
                                                       size_t num);

  /**
   * Set the values for the sensor_from_rig consts SimpleRadial factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSensorFromRigDataFromStackedDevice(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadial factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialPixelDataFromStackedHost(const float *const data,
                                               size_t offset, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadial factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialPixelDataFromStackedDevice(const float *const data,
                                                 size_t offset, size_t num);

  /**
   * Set the current number of SimpleRadial factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialNum(size_t num);

  /**
   * Set the indices for the calib argument for the SimpleRadialFixedPose factor
   * from host.
   */
  void SetSimpleRadialFixedPoseCalibIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the SimpleRadialFixedPose factor
   * from device.
   */
  void SetSimpleRadialFixedPoseCalibIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the SimpleRadialFixedPose factor
   * from host.
   */
  void SetSimpleRadialFixedPosePointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the SimpleRadialFixedPose factor
   * from device.
   */
  void SetSimpleRadialFixedPosePointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts SimpleRadialFixedPose factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialFixedPoseSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts SimpleRadialFixedPose factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialFixedPoseSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialFixedPose factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialFixedPosePixelDataFromStackedHost(const float *const data,
                                                        size_t offset,
                                                        size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialFixedPose factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialFixedPosePixelDataFromStackedDevice(const float *const data,
                                                     size_t offset, size_t num);

  /**
   * Set the values for the pose consts SimpleRadialFixedPose factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialFixedPosePoseDataFromStackedHost(const float *const data,
                                                       size_t offset,
                                                       size_t num);

  /**
   * Set the values for the pose consts SimpleRadialFixedPose factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialFixedPosePoseDataFromStackedDevice(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the current number of SimpleRadialFixedPose factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialFixedPoseNum(size_t num);

  /**
   * Set the indices for the pose argument for the SimpleRadialFixedPoint factor
   * from host.
   */
  void SetSimpleRadialFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the SimpleRadialFixedPoint factor
   * from device.
   */
  void SetSimpleRadialFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the SimpleRadialFixedPoint
   * factor from host.
   */
  void SetSimpleRadialFixedPointCalibIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the SimpleRadialFixedPoint
   * factor from device.
   */
  void SetSimpleRadialFixedPointCalibIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts SimpleRadialFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts SimpleRadialFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialFixedPointPixelDataFromStackedHost(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts SimpleRadialFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialFixedPointPointDataFromStackedHost(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the values for the point consts SimpleRadialFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of SimpleRadialFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialFixedPointNum(size_t num);

  /**
   * Set the indices for the calib argument for the
   * SimpleRadialFixedPoseFixedPoint factor from host.
   */
  void SetSimpleRadialFixedPoseFixedPointCalibIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the
   * SimpleRadialFixedPoseFixedPoint factor from device.
   */
  void SetSimpleRadialFixedPoseFixedPointCalibIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialFixedPoseFixedPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialFixedPoseFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialFixedPoseFixedPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialFixedPoseFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialFixedPoseFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialFixedPoseFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialFixedPoseFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialFixedPoseFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts SimpleRadialFixedPoseFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialFixedPoseFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts SimpleRadialFixedPoseFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialFixedPoseFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts SimpleRadialFixedPoseFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialFixedPoseFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts SimpleRadialFixedPoseFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialFixedPoseFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of SimpleRadialFixedPoseFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialFixedPoseFixedPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the Pinhole factor from host.
   */
  void SetPinholePoseIndicesFromHost(const unsigned int *const indices,
                                     size_t num);

  /**
   * Set the indices for the pose argument for the Pinhole factor from device.
   */
  void SetPinholePoseIndicesFromDevice(const unsigned int *const indices,
                                       size_t num);

  /**
   * Set the indices for the calib argument for the Pinhole factor from host.
   */
  void SetPinholeCalibIndicesFromHost(const unsigned int *const indices,
                                      size_t num);

  /**
   * Set the indices for the calib argument for the Pinhole factor from device.
   */
  void SetPinholeCalibIndicesFromDevice(const unsigned int *const indices,
                                        size_t num);

  /**
   * Set the indices for the point argument for the Pinhole factor from host.
   */
  void SetPinholePointIndicesFromHost(const unsigned int *const indices,
                                      size_t num);

  /**
   * Set the indices for the point argument for the Pinhole factor from device.
   */
  void SetPinholePointIndicesFromDevice(const unsigned int *const indices,
                                        size_t num);

  /**
   * Set the values for the sensor_from_rig consts Pinhole factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSensorFromRigDataFromStackedHost(const float *const data,
                                                  size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts Pinhole factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSensorFromRigDataFromStackedDevice(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the values for the pixel consts Pinhole factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholePixelDataFromStackedHost(const float *const data,
                                          size_t offset, size_t num);

  /**
   * Set the values for the pixel consts Pinhole factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholePixelDataFromStackedDevice(const float *const data,
                                            size_t offset, size_t num);

  /**
   * Set the current number of Pinhole factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeNum(size_t num);

  /**
   * Set the indices for the calib argument for the PinholeFixedPose factor from
   * host.
   */
  void
  SetPinholeFixedPoseCalibIndicesFromHost(const unsigned int *const indices,
                                          size_t num);

  /**
   * Set the indices for the calib argument for the PinholeFixedPose factor from
   * device.
   */
  void
  SetPinholeFixedPoseCalibIndicesFromDevice(const unsigned int *const indices,
                                            size_t num);

  /**
   * Set the indices for the point argument for the PinholeFixedPose factor from
   * host.
   */
  void
  SetPinholeFixedPosePointIndicesFromHost(const unsigned int *const indices,
                                          size_t num);

  /**
   * Set the indices for the point argument for the PinholeFixedPose factor from
   * device.
   */
  void
  SetPinholeFixedPosePointIndicesFromDevice(const unsigned int *const indices,
                                            size_t num);

  /**
   * Set the values for the sensor_from_rig consts PinholeFixedPose factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPoseSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts PinholeFixedPose factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPoseSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts PinholeFixedPose factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPosePixelDataFromStackedHost(const float *const data,
                                                   size_t offset, size_t num);

  /**
   * Set the values for the pixel consts PinholeFixedPose factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPosePixelDataFromStackedDevice(const float *const data,
                                                     size_t offset, size_t num);

  /**
   * Set the values for the pose consts PinholeFixedPose factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPosePoseDataFromStackedHost(const float *const data,
                                                  size_t offset, size_t num);

  /**
   * Set the values for the pose consts PinholeFixedPose factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPosePoseDataFromStackedDevice(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the current number of PinholeFixedPose factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeFixedPoseNum(size_t num);

  /**
   * Set the indices for the pose argument for the PinholeFixedPoint factor from
   * host.
   */
  void
  SetPinholeFixedPointPoseIndicesFromHost(const unsigned int *const indices,
                                          size_t num);

  /**
   * Set the indices for the pose argument for the PinholeFixedPoint factor from
   * device.
   */
  void
  SetPinholeFixedPointPoseIndicesFromDevice(const unsigned int *const indices,
                                            size_t num);

  /**
   * Set the indices for the calib argument for the PinholeFixedPoint factor
   * from host.
   */
  void
  SetPinholeFixedPointCalibIndicesFromHost(const unsigned int *const indices,
                                           size_t num);

  /**
   * Set the indices for the calib argument for the PinholeFixedPoint factor
   * from device.
   */
  void
  SetPinholeFixedPointCalibIndicesFromDevice(const unsigned int *const indices,
                                             size_t num);

  /**
   * Set the values for the sensor_from_rig consts PinholeFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts PinholeFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts PinholeFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPointPixelDataFromStackedHost(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the values for the pixel consts PinholeFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPointPixelDataFromStackedDevice(const float *const data,
                                                      size_t offset,
                                                      size_t num);

  /**
   * Set the values for the point consts PinholeFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPointPointDataFromStackedHost(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the values for the point consts PinholeFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPointPointDataFromStackedDevice(const float *const data,
                                                      size_t offset,
                                                      size_t num);

  /**
   * Set the current number of PinholeFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeFixedPointNum(size_t num);

  /**
   * Set the indices for the calib argument for the PinholeFixedPoseFixedPoint
   * factor from host.
   */
  void SetPinholeFixedPoseFixedPointCalibIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the PinholeFixedPoseFixedPoint
   * factor from device.
   */
  void SetPinholeFixedPoseFixedPointCalibIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts PinholeFixedPoseFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPoseFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts PinholeFixedPoseFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPoseFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts PinholeFixedPoseFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPoseFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts PinholeFixedPoseFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPoseFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts PinholeFixedPoseFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPoseFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts PinholeFixedPoseFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPoseFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts PinholeFixedPoseFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPoseFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts PinholeFixedPoseFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeFixedPoseFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of PinholeFixedPoseFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeFixedPoseFixedPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the OpencvFisheye factor from
   * host.
   */
  void SetOpencvFisheyePoseIndicesFromHost(const unsigned int *const indices,
                                           size_t num);

  /**
   * Set the indices for the pose argument for the OpencvFisheye factor from
   * device.
   */
  void SetOpencvFisheyePoseIndicesFromDevice(const unsigned int *const indices,
                                             size_t num);

  /**
   * Set the indices for the calib argument for the OpencvFisheye factor from
   * host.
   */
  void SetOpencvFisheyeCalibIndicesFromHost(const unsigned int *const indices,
                                            size_t num);

  /**
   * Set the indices for the calib argument for the OpencvFisheye factor from
   * device.
   */
  void SetOpencvFisheyeCalibIndicesFromDevice(const unsigned int *const indices,
                                              size_t num);

  /**
   * Set the indices for the point argument for the OpencvFisheye factor from
   * host.
   */
  void SetOpencvFisheyePointIndicesFromHost(const unsigned int *const indices,
                                            size_t num);

  /**
   * Set the indices for the point argument for the OpencvFisheye factor from
   * device.
   */
  void SetOpencvFisheyePointIndicesFromDevice(const unsigned int *const indices,
                                              size_t num);

  /**
   * Set the values for the sensor_from_rig consts OpencvFisheye factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeSensorFromRigDataFromStackedHost(const float *const data,
                                                        size_t offset,
                                                        size_t num);

  /**
   * Set the values for the sensor_from_rig consts OpencvFisheye factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSensorFromRigDataFromStackedDevice(const float *const data,
                                                     size_t offset, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheye factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyePixelDataFromStackedHost(const float *const data,
                                                size_t offset, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheye factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyePixelDataFromStackedDevice(const float *const data,
                                                  size_t offset, size_t num);

  /**
   * Set the current number of OpencvFisheye factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeNum(size_t num);

  /**
   * Set the indices for the calib argument for the OpencvFisheyeFixedPose
   * factor from host.
   */
  void SetOpencvFisheyeFixedPoseCalibIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the OpencvFisheyeFixedPose
   * factor from device.
   */
  void SetOpencvFisheyeFixedPoseCalibIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the OpencvFisheyeFixedPose
   * factor from host.
   */
  void SetOpencvFisheyeFixedPosePointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the OpencvFisheyeFixedPose
   * factor from device.
   */
  void SetOpencvFisheyeFixedPosePointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts OpencvFisheyeFixedPose factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeFixedPoseSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts OpencvFisheyeFixedPose factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeFixedPoseSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeFixedPose factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeFixedPosePixelDataFromStackedHost(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeFixedPose factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeFixedPosePixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts OpencvFisheyeFixedPose factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeFixedPosePoseDataFromStackedHost(const float *const data,
                                                        size_t offset,
                                                        size_t num);

  /**
   * Set the values for the pose consts OpencvFisheyeFixedPose factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeFixedPosePoseDataFromStackedDevice(const float *const data,
                                                     size_t offset, size_t num);

  /**
   * Set the current number of OpencvFisheyeFixedPose factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeFixedPoseNum(size_t num);

  /**
   * Set the indices for the pose argument for the OpencvFisheyeFixedPoint
   * factor from host.
   */
  void SetOpencvFisheyeFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the OpencvFisheyeFixedPoint
   * factor from device.
   */
  void SetOpencvFisheyeFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the OpencvFisheyeFixedPoint
   * factor from host.
   */
  void SetOpencvFisheyeFixedPointCalibIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the OpencvFisheyeFixedPoint
   * factor from device.
   */
  void SetOpencvFisheyeFixedPointCalibIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts OpencvFisheyeFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts OpencvFisheyeFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeFixedPointPixelDataFromStackedHost(const float *const data,
                                                     size_t offset, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts OpencvFisheyeFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeFixedPointPointDataFromStackedHost(const float *const data,
                                                     size_t offset, size_t num);

  /**
   * Set the values for the point consts OpencvFisheyeFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of OpencvFisheyeFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeFixedPointNum(size_t num);

  /**
   * Set the indices for the calib argument for the
   * OpencvFisheyeFixedPoseFixedPoint factor from host.
   */
  void SetOpencvFisheyeFixedPoseFixedPointCalibIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the
   * OpencvFisheyeFixedPoseFixedPoint factor from device.
   */
  void SetOpencvFisheyeFixedPoseFixedPointCalibIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeFixedPoseFixedPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeFixedPoseFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeFixedPoseFixedPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeFixedPoseFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeFixedPoseFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeFixedPoseFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeFixedPoseFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeFixedPoseFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts OpencvFisheyeFixedPoseFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeFixedPoseFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts OpencvFisheyeFixedPoseFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeFixedPoseFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts OpencvFisheyeFixedPoseFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeFixedPoseFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts OpencvFisheyeFixedPoseFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeFixedPoseFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of OpencvFisheyeFixedPoseFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeFixedPoseFixedPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialSplitFixedFocalAndExtra factor from host.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialSplitFixedFocalAndExtra factor from device.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * SimpleRadialSplitFixedFocalAndExtra factor from host.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraPrincipalPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * SimpleRadialSplitFixedFocalAndExtra factor from device.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraPrincipalPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialSplitFixedFocalAndExtra factor from host.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialSplitFixedFocalAndExtra factor from device.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedFocalAndExtra factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedFocalAndExtra factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialSplitFixedFocalAndExtra
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialSplitFixedFocalAndExtra
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialSplitFixedFocalAndExtra factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialSplitFixedFocalAndExtra factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of SimpleRadialSplitFixedFocalAndExtra factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialSplitFixedPrincipalPoint factor from host.
   */
  void SetSimpleRadialSplitFixedPrincipalPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialSplitFixedPrincipalPoint factor from device.
   */
  void SetSimpleRadialSplitFixedPrincipalPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * SimpleRadialSplitFixedPrincipalPoint factor from host.
   */
  void SetSimpleRadialSplitFixedPrincipalPointFocalAndExtraIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * SimpleRadialSplitFixedPrincipalPoint factor from device.
   */
  void SetSimpleRadialSplitFixedPrincipalPointFocalAndExtraIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialSplitFixedPrincipalPoint factor from host.
   */
  void SetSimpleRadialSplitFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialSplitFixedPrincipalPoint factor from device.
   */
  void SetSimpleRadialSplitFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSplitFixedPrincipalPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedPrincipalPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPrincipalPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialSplitFixedPrincipalPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSplitFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialSplitFixedPrincipalPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSplitFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialSplitFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSplitFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialSplitFixedPrincipalPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of SimpleRadialSplitFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialSplitFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * SimpleRadialSplitFixedPoseFixedFocalAndExtra factor from host.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraPrincipalPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * SimpleRadialSplitFixedPoseFixedFocalAndExtra factor from device.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraPrincipalPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialSplitFixedPoseFixedFocalAndExtra factor from host.
   */
  void SetSimpleRadialSplitFixedPoseFixedFocalAndExtraPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialSplitFixedPoseFixedFocalAndExtra factor from device.
   */
  void SetSimpleRadialSplitFixedPoseFixedFocalAndExtraPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtra factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtra factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtra factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSplitFixedPoseFixedFocalAndExtraPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtra factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtra factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSplitFixedPoseFixedFocalAndExtraPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtra factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSplitFixedPoseFixedFocalAndExtraPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtra factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtra factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of SimpleRadialSplitFixedPoseFixedFocalAndExtra
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialSplitFixedPoseFixedFocalAndExtraNum(size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * SimpleRadialSplitFixedPoseFixedPrincipalPoint factor from host.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointFocalAndExtraIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * SimpleRadialSplitFixedPoseFixedPrincipalPoint factor from device.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointFocalAndExtraIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialSplitFixedPoseFixedPrincipalPoint factor from host.
   */
  void SetSimpleRadialSplitFixedPoseFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialSplitFixedPoseFixedPrincipalPoint factor from device.
   */
  void SetSimpleRadialSplitFixedPoseFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSplitFixedPoseFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSplitFixedPoseFixedPrincipalPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of SimpleRadialSplitFixedPoseFixedPrincipalPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialSplitFixedPoseFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPoint factor from host.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPoint factor from device.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPoint factor from host.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPoint factor from device.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialSplitFixedFocalAndExtraFixedPoint factor from host.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialSplitFixedFocalAndExtraFixedPoint factor from device.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * SimpleRadialSplitFixedFocalAndExtraFixedPoint factor from host.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPointPrincipalPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * SimpleRadialSplitFixedFocalAndExtraFixedPoint factor from device.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPointPrincipalPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of SimpleRadialSplitFixedFocalAndExtraFixedPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraFixedPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialSplitFixedPrincipalPointFixedPoint factor from host.
   */
  void SetSimpleRadialSplitFixedPrincipalPointFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialSplitFixedPrincipalPointFixedPoint factor from device.
   */
  void SetSimpleRadialSplitFixedPrincipalPointFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * SimpleRadialSplitFixedPrincipalPointFixedPoint factor from host.
   */
  void
  SetSimpleRadialSplitFixedPrincipalPointFixedPointFocalAndExtraIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * SimpleRadialSplitFixedPrincipalPointFixedPoint factor from device.
   */
  void
  SetSimpleRadialSplitFixedPrincipalPointFixedPointFocalAndExtraIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedPrincipalPointFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPrincipalPointFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedPrincipalPointFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialSplitFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialSplitFixedPrincipalPointFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialSplitFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialSplitFixedPrincipalPointFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of SimpleRadialSplitFixedPrincipalPointFixedPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialSplitFixedPrincipalPointFixedPointNum(size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * host.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * device.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointNum(
      size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPoint factor from host.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointPrincipalPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPoint factor from device.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointPrincipalPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointNum(size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPoint factor from host.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointFocalAndExtraIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPoint factor from device.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointFocalAndExtraIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void
  SetSimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from host.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from device.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointNum(
      size_t num);

  /**
   * Set the indices for the pose argument for the PinholeSplitFixedFocal factor
   * from host.
   */
  void SetPinholeSplitFixedFocalPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the PinholeSplitFixedFocal factor
   * from device.
   */
  void SetPinholeSplitFixedFocalPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * PinholeSplitFixedFocal factor from host.
   */
  void SetPinholeSplitFixedFocalPrincipalPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * PinholeSplitFixedFocal factor from device.
   */
  void SetPinholeSplitFixedFocalPrincipalPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the PinholeSplitFixedFocal
   * factor from host.
   */
  void SetPinholeSplitFixedFocalPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the PinholeSplitFixedFocal
   * factor from device.
   */
  void SetPinholeSplitFixedFocalPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts PinholeSplitFixedFocal factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedFocalSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts PinholeSplitFixedFocal factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedFocalSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts PinholeSplitFixedFocal factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedFocalPixelDataFromStackedHost(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the values for the pixel consts PinholeSplitFixedFocal factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedFocalPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts PinholeSplitFixedFocal factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedFocalFocalDataFromStackedHost(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the values for the focal consts PinholeSplitFixedFocal factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedFocalFocalDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of PinholeSplitFixedFocal factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeSplitFixedFocalNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeSplitFixedPrincipalPoint factor from host.
   */
  void SetPinholeSplitFixedPrincipalPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeSplitFixedPrincipalPoint factor from device.
   */
  void SetPinholeSplitFixedPrincipalPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal argument for the
   * PinholeSplitFixedPrincipalPoint factor from host.
   */
  void SetPinholeSplitFixedPrincipalPointFocalIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal argument for the
   * PinholeSplitFixedPrincipalPoint factor from device.
   */
  void SetPinholeSplitFixedPrincipalPointFocalIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeSplitFixedPrincipalPoint factor from host.
   */
  void SetPinholeSplitFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeSplitFixedPrincipalPoint factor from device.
   */
  void SetPinholeSplitFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPrincipalPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedPrincipalPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPrincipalPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts PinholeSplitFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts PinholeSplitFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeSplitFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeSplitFixedPrincipalPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of PinholeSplitFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeSplitFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * PinholeSplitFixedPoseFixedFocal factor from host.
   */
  void SetPinholeSplitFixedPoseFixedFocalPrincipalPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * PinholeSplitFixedPoseFixedFocal factor from device.
   */
  void SetPinholeSplitFixedPoseFixedFocalPrincipalPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeSplitFixedPoseFixedFocal factor from host.
   */
  void SetPinholeSplitFixedPoseFixedFocalPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeSplitFixedPoseFixedFocal factor from device.
   */
  void SetPinholeSplitFixedPoseFixedFocalPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedPoseFixedFocal factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedFocalSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedPoseFixedFocal factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedFocalSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts PinholeSplitFixedPoseFixedFocal factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedFocalPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts PinholeSplitFixedPoseFixedFocal factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedFocalPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts PinholeSplitFixedPoseFixedFocal factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedFocalPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts PinholeSplitFixedPoseFixedFocal factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedFocalPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts PinholeSplitFixedPoseFixedFocal factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedFocalFocalDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts PinholeSplitFixedPoseFixedFocal factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedFocalFocalDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of PinholeSplitFixedPoseFixedFocal factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeSplitFixedPoseFixedFocalNum(size_t num);

  /**
   * Set the indices for the focal argument for the
   * PinholeSplitFixedPoseFixedPrincipalPoint factor from host.
   */
  void SetPinholeSplitFixedPoseFixedPrincipalPointFocalIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal argument for the
   * PinholeSplitFixedPoseFixedPrincipalPoint factor from device.
   */
  void SetPinholeSplitFixedPoseFixedPrincipalPointFocalIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeSplitFixedPoseFixedPrincipalPoint factor from host.
   */
  void SetPinholeSplitFixedPoseFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeSplitFixedPoseFixedPrincipalPoint factor from device.
   */
  void SetPinholeSplitFixedPoseFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedPoseFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedPrincipalPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedPoseFixedPrincipalPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedPrincipalPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeSplitFixedPoseFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeSplitFixedPoseFixedPrincipalPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts PinholeSplitFixedPoseFixedPrincipalPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedPrincipalPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts PinholeSplitFixedPoseFixedPrincipalPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedPrincipalPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeSplitFixedPoseFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeSplitFixedPoseFixedPrincipalPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of PinholeSplitFixedPoseFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeSplitFixedPoseFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeSplitFixedFocalFixedPrincipalPoint factor from host.
   */
  void SetPinholeSplitFixedFocalFixedPrincipalPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeSplitFixedFocalFixedPrincipalPoint factor from device.
   */
  void SetPinholeSplitFixedFocalFixedPrincipalPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeSplitFixedFocalFixedPrincipalPoint factor from host.
   */
  void SetPinholeSplitFixedFocalFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeSplitFixedFocalFixedPrincipalPoint factor from device.
   */
  void SetPinholeSplitFixedFocalFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedFocalFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedFocalFixedPrincipalPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedFocalFixedPrincipalPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedFocalFixedPrincipalPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeSplitFixedFocalFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedFocalFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeSplitFixedFocalFixedPrincipalPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedFocalFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts
   * PinholeSplitFixedFocalFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedFocalFixedPrincipalPointFocalDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts
   * PinholeSplitFixedFocalFixedPrincipalPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedFocalFixedPrincipalPointFocalDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeSplitFixedFocalFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedFocalFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeSplitFixedFocalFixedPrincipalPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedFocalFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of PinholeSplitFixedFocalFixedPrincipalPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeSplitFixedFocalFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeSplitFixedFocalFixedPoint factor from host.
   */
  void SetPinholeSplitFixedFocalFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeSplitFixedFocalFixedPoint factor from device.
   */
  void SetPinholeSplitFixedFocalFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * PinholeSplitFixedFocalFixedPoint factor from host.
   */
  void SetPinholeSplitFixedFocalFixedPointPrincipalPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * PinholeSplitFixedFocalFixedPoint factor from device.
   */
  void SetPinholeSplitFixedFocalFixedPointPrincipalPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedFocalFixedPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedFocalFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedFocalFixedPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedFocalFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts PinholeSplitFixedFocalFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedFocalFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts PinholeSplitFixedFocalFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedFocalFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts PinholeSplitFixedFocalFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedFocalFixedPointFocalDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts PinholeSplitFixedFocalFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedFocalFixedPointFocalDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts PinholeSplitFixedFocalFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedFocalFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts PinholeSplitFixedFocalFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedFocalFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of PinholeSplitFixedFocalFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeSplitFixedFocalFixedPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeSplitFixedPrincipalPointFixedPoint factor from host.
   */
  void SetPinholeSplitFixedPrincipalPointFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeSplitFixedPrincipalPointFixedPoint factor from device.
   */
  void SetPinholeSplitFixedPrincipalPointFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal argument for the
   * PinholeSplitFixedPrincipalPointFixedPoint factor from host.
   */
  void SetPinholeSplitFixedPrincipalPointFixedPointFocalIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal argument for the
   * PinholeSplitFixedPrincipalPointFixedPoint factor from device.
   */
  void SetPinholeSplitFixedPrincipalPointFixedPointFocalIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedPrincipalPointFixedPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedPrincipalPointFixedPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPrincipalPointFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeSplitFixedPrincipalPointFixedPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeSplitFixedPrincipalPointFixedPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeSplitFixedPrincipalPointFixedPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeSplitFixedPrincipalPointFixedPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * PinholeSplitFixedPrincipalPointFixedPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * PinholeSplitFixedPrincipalPointFixedPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of PinholeSplitFixedPrincipalPointFixedPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeSplitFixedPrincipalPointFixedPointNum(size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeSplitFixedPoseFixedFocalFixedPrincipalPoint factor from host.
   */
  void
  SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeSplitFixedPoseFixedFocalFixedPrincipalPoint factor from device.
   */
  void
  SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * PinholeSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * PinholeSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts
   * PinholeSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointFocalDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts
   * PinholeSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointFocalDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * PinholeSplitFixedPoseFixedFocalFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeSplitFixedPoseFixedFocalFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * PinholeSplitFixedPoseFixedFocalFixedPoint factor from host.
   */
  void
  SetPinholeSplitFixedPoseFixedFocalFixedPointPrincipalPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * PinholeSplitFixedPoseFixedFocalFixedPoint factor from device.
   */
  void
  SetPinholeSplitFixedPoseFixedFocalFixedPointPrincipalPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedPoseFixedFocalFixedPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedFocalFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedPoseFixedFocalFixedPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedFocalFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeSplitFixedPoseFixedFocalFixedPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedFocalFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeSplitFixedPoseFixedFocalFixedPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedFocalFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * PinholeSplitFixedPoseFixedFocalFixedPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedFocalFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * PinholeSplitFixedPoseFixedFocalFixedPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedFocalFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts
   * PinholeSplitFixedPoseFixedFocalFixedPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedFocalFixedPointFocalDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts
   * PinholeSplitFixedPoseFixedFocalFixedPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedFocalFixedPointFocalDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * PinholeSplitFixedPoseFixedFocalFixedPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedFocalFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * PinholeSplitFixedPoseFixedFocalFixedPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeSplitFixedPoseFixedFocalFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of PinholeSplitFixedPoseFixedFocalFixedPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeSplitFixedPoseFixedFocalFixedPointNum(size_t num);

  /**
   * Set the indices for the focal argument for the
   * PinholeSplitFixedPoseFixedPrincipalPointFixedPoint factor from host.
   */
  void
  SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointFocalIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal argument for the
   * PinholeSplitFixedPoseFixedPrincipalPointFixedPoint factor from device.
   */
  void
  SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointFocalIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * PinholeSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * PinholeSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * PinholeSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * PinholeSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * PinholeSplitFixedPoseFixedPrincipalPointFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeSplitFixedPoseFixedPrincipalPointFixedPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeSplitFixedFocalFixedPrincipalPointFixedPoint factor from host.
   */
  void
  SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeSplitFixedFocalFixedPrincipalPointFixedPoint factor from device.
   */
  void
  SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * PinholeSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts
   * PinholeSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointFocalDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts
   * PinholeSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointFocalDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * PinholeSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * PinholeSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * PinholeSplitFixedFocalFixedPrincipalPointFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeSplitFixedFocalFixedPrincipalPointFixedPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeSplitFixedFocalAndExtra factor from host.
   */
  void SetOpencvFisheyeSplitFixedFocalAndExtraPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeSplitFixedFocalAndExtra factor from device.
   */
  void SetOpencvFisheyeSplitFixedFocalAndExtraPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * OpencvFisheyeSplitFixedFocalAndExtra factor from host.
   */
  void SetOpencvFisheyeSplitFixedFocalAndExtraPrincipalPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * OpencvFisheyeSplitFixedFocalAndExtra factor from device.
   */
  void SetOpencvFisheyeSplitFixedFocalAndExtraPrincipalPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeSplitFixedFocalAndExtra factor from host.
   */
  void SetOpencvFisheyeSplitFixedFocalAndExtraPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeSplitFixedFocalAndExtra factor from device.
   */
  void SetOpencvFisheyeSplitFixedFocalAndExtraPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedFocalAndExtra factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeSplitFixedFocalAndExtraSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedFocalAndExtra factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeSplitFixedFocalAndExtra
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeSplitFixedFocalAndExtraPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeSplitFixedFocalAndExtra
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeSplitFixedFocalAndExtraPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeSplitFixedFocalAndExtra factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeSplitFixedFocalAndExtraFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeSplitFixedFocalAndExtra factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of OpencvFisheyeSplitFixedFocalAndExtra factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeSplitFixedFocalAndExtraNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeSplitFixedPrincipalPoint factor from host.
   */
  void SetOpencvFisheyeSplitFixedPrincipalPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeSplitFixedPrincipalPoint factor from device.
   */
  void SetOpencvFisheyeSplitFixedPrincipalPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * OpencvFisheyeSplitFixedPrincipalPoint factor from host.
   */
  void SetOpencvFisheyeSplitFixedPrincipalPointFocalAndExtraIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * OpencvFisheyeSplitFixedPrincipalPoint factor from device.
   */
  void SetOpencvFisheyeSplitFixedPrincipalPointFocalAndExtraIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeSplitFixedPrincipalPoint factor from host.
   */
  void SetOpencvFisheyeSplitFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeSplitFixedPrincipalPoint factor from device.
   */
  void SetOpencvFisheyeSplitFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeSplitFixedPrincipalPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedPrincipalPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPrincipalPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeSplitFixedPrincipalPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeSplitFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeSplitFixedPrincipalPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeSplitFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeSplitFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeSplitFixedPrincipalPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of OpencvFisheyeSplitFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeSplitFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtra factor from host.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraPrincipalPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtra factor from device.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraPrincipalPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtra factor from host.
   */
  void SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtra factor from device.
   */
  void SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtra factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtra factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtra factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtra factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtra factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtra factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtra factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtra factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of OpencvFisheyeSplitFixedPoseFixedFocalAndExtra
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraNum(size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPoint factor from host.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFocalAndExtraIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPoint factor from device.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFocalAndExtraIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPoint factor from host.
   */
  void SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPoint factor from device.
   */
  void SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of OpencvFisheyeSplitFixedPoseFixedPrincipalPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPoint factor from host.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPoint factor from device.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPoint factor from host.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPoint factor from device.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPoint factor from host.
   */
  void SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPoint factor from device.
   */
  void SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPoint factor from host.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointPrincipalPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPoint factor from device.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointPrincipalPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of OpencvFisheyeSplitFixedFocalAndExtraFixedPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeSplitFixedFocalAndExtraFixedPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeSplitFixedPrincipalPointFixedPoint factor from host.
   */
  void SetOpencvFisheyeSplitFixedPrincipalPointFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeSplitFixedPrincipalPointFixedPoint factor from device.
   */
  void SetOpencvFisheyeSplitFixedPrincipalPointFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * OpencvFisheyeSplitFixedPrincipalPointFixedPoint factor from host.
   */
  void
  SetOpencvFisheyeSplitFixedPrincipalPointFixedPointFocalAndExtraIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * OpencvFisheyeSplitFixedPrincipalPointFixedPoint factor from device.
   */
  void
  SetOpencvFisheyeSplitFixedPrincipalPointFixedPointFocalAndExtraIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedPrincipalPointFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPrincipalPointFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedPrincipalPointFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeSplitFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeSplitFixedPrincipalPointFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeSplitFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeSplitFixedPrincipalPointFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of OpencvFisheyeSplitFixedPrincipalPointFixedPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeSplitFixedPrincipalPointFixedPointNum(size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from host.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from device.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointNum(
      size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPoint factor from host.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointPrincipalPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the principal_point argument for the
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPoint factor from device.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointPrincipalPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * OpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedFocalAndExtraFixedPointNum(size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPoint factor from host.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointFocalAndExtraIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * device.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointFocalAndExtraIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * OpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void
  SetOpencvFisheyeSplitFixedPoseFixedPrincipalPointFixedPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from host.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from device.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * OpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeSplitFixedFocalAndExtraFixedPrincipalPointFixedPointNum(
      size_t num);

  /**
   * Set the indices for the pose argument for the
   * FullOpencvSplitFixedFocalAndExtraFixedPrincipalPoint factor from host.
   */
  void
  SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * FullOpencvSplitFixedFocalAndExtraFixedPrincipalPoint factor from device.
   */
  void
  SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * FullOpencvSplitFixedFocalAndExtraFixedPrincipalPoint factor from host.
   */
  void
  SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * FullOpencvSplitFixedFocalAndExtraFixedPrincipalPoint factor from device.
   */
  void
  SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * FullOpencvSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * FullOpencvSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * FullOpencvSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * FullOpencvSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * FullOpencvSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * FullOpencvSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * FullOpencvSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * FullOpencvSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * FullOpencvSplitFixedFocalAndExtraFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetFullOpencvSplitFixedFocalAndExtraFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the point argument for the
   * FullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * host.
   */
  void
  SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * FullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * device.
   */
  void
  SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * FullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the sensor_from_rig consts
   * FullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointSensorFromRigDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * FullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * FullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * FullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * FullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * FullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * FullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * FullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * FullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * FullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetFullOpencvSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointNum(
      size_t num);

  /**
   * Set the indices for the pose argument for the SimpleRadialRig factor from
   * host.
   */
  void SetSimpleRadialRigPoseIndicesFromHost(const unsigned int *const indices,
                                             size_t num);

  /**
   * Set the indices for the pose argument for the SimpleRadialRig factor from
   * device.
   */
  void
  SetSimpleRadialRigPoseIndicesFromDevice(const unsigned int *const indices,
                                          size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the SimpleRadialRig
   * factor from host.
   */
  void SetSimpleRadialRigSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the SimpleRadialRig
   * factor from device.
   */
  void SetSimpleRadialRigSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the SimpleRadialRig factor from
   * host.
   */
  void SetSimpleRadialRigCalibIndicesFromHost(const unsigned int *const indices,
                                              size_t num);

  /**
   * Set the indices for the calib argument for the SimpleRadialRig factor from
   * device.
   */
  void
  SetSimpleRadialRigCalibIndicesFromDevice(const unsigned int *const indices,
                                           size_t num);

  /**
   * Set the indices for the point argument for the SimpleRadialRig factor from
   * host.
   */
  void SetSimpleRadialRigPointIndicesFromHost(const unsigned int *const indices,
                                              size_t num);

  /**
   * Set the indices for the point argument for the SimpleRadialRig factor from
   * device.
   */
  void
  SetSimpleRadialRigPointIndicesFromDevice(const unsigned int *const indices,
                                           size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialRig factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialRigPixelDataFromStackedHost(const float *const data,
                                                  size_t offset, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialRig factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialRigPixelDataFromStackedDevice(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the current number of SimpleRadialRig factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialRigNum(size_t num);

  /**
   * Set the indices for the pose argument for the SimpleRadialRigFixedPoint
   * factor from host.
   */
  void SetSimpleRadialRigFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the SimpleRadialRigFixedPoint
   * factor from device.
   */
  void SetSimpleRadialRigFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigFixedPoint factor from host.
   */
  void SetSimpleRadialRigFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigFixedPoint factor from device.
   */
  void SetSimpleRadialRigFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the SimpleRadialRigFixedPoint
   * factor from host.
   */
  void SetSimpleRadialRigFixedPointCalibIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the SimpleRadialRigFixedPoint
   * factor from device.
   */
  void SetSimpleRadialRigFixedPointCalibIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialRigFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialRigFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialRigFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialRigFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts SimpleRadialRigFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialRigFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts SimpleRadialRigFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialRigFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of SimpleRadialRigFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialRigFixedPointNum(size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigFixedPose factor from host.
   */
  void SetSimpleRadialRigFixedPoseSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigFixedPose factor from device.
   */
  void SetSimpleRadialRigFixedPoseSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the SimpleRadialRigFixedPose
   * factor from host.
   */
  void SetSimpleRadialRigFixedPoseCalibIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the SimpleRadialRigFixedPose
   * factor from device.
   */
  void SetSimpleRadialRigFixedPoseCalibIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the SimpleRadialRigFixedPose
   * factor from host.
   */
  void SetSimpleRadialRigFixedPosePointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the SimpleRadialRigFixedPose
   * factor from device.
   */
  void SetSimpleRadialRigFixedPosePointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialRigFixedPose factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialRigFixedPosePixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialRigFixedPose factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialRigFixedPosePixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts SimpleRadialRigFixedPose factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigFixedPosePoseDataFromStackedHost(const float *const data,
                                                     size_t offset, size_t num);

  /**
   * Set the values for the pose consts SimpleRadialRigFixedPose factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialRigFixedPosePoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of SimpleRadialRigFixedPose factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialRigFixedPoseNum(size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigFixedPoseFixedPoint factor from host.
   */
  void SetSimpleRadialRigFixedPoseFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigFixedPoseFixedPoint factor from device.
   */
  void SetSimpleRadialRigFixedPoseFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the
   * SimpleRadialRigFixedPoseFixedPoint factor from host.
   */
  void SetSimpleRadialRigFixedPoseFixedPointCalibIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the
   * SimpleRadialRigFixedPoseFixedPoint factor from device.
   */
  void SetSimpleRadialRigFixedPoseFixedPointCalibIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialRigFixedPoseFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialRigFixedPoseFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialRigFixedPoseFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialRigFixedPoseFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts SimpleRadialRigFixedPoseFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialRigFixedPoseFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts SimpleRadialRigFixedPoseFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialRigFixedPoseFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts SimpleRadialRigFixedPoseFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialRigFixedPoseFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts SimpleRadialRigFixedPoseFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialRigFixedPoseFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of SimpleRadialRigFixedPoseFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialRigFixedPoseFixedPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the PinholeRig factor from host.
   */
  void SetPinholeRigPoseIndicesFromHost(const unsigned int *const indices,
                                        size_t num);

  /**
   * Set the indices for the pose argument for the PinholeRig factor from
   * device.
   */
  void SetPinholeRigPoseIndicesFromDevice(const unsigned int *const indices,
                                          size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the PinholeRig factor
   * from host.
   */
  void
  SetPinholeRigSensorFromRigIndicesFromHost(const unsigned int *const indices,
                                            size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the PinholeRig factor
   * from device.
   */
  void
  SetPinholeRigSensorFromRigIndicesFromDevice(const unsigned int *const indices,
                                              size_t num);

  /**
   * Set the indices for the calib argument for the PinholeRig factor from host.
   */
  void SetPinholeRigCalibIndicesFromHost(const unsigned int *const indices,
                                         size_t num);

  /**
   * Set the indices for the calib argument for the PinholeRig factor from
   * device.
   */
  void SetPinholeRigCalibIndicesFromDevice(const unsigned int *const indices,
                                           size_t num);

  /**
   * Set the indices for the point argument for the PinholeRig factor from host.
   */
  void SetPinholeRigPointIndicesFromHost(const unsigned int *const indices,
                                         size_t num);

  /**
   * Set the indices for the point argument for the PinholeRig factor from
   * device.
   */
  void SetPinholeRigPointIndicesFromDevice(const unsigned int *const indices,
                                           size_t num);

  /**
   * Set the values for the pixel consts PinholeRig factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigPixelDataFromStackedHost(const float *const data,
                                             size_t offset, size_t num);

  /**
   * Set the values for the pixel consts PinholeRig factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigPixelDataFromStackedDevice(const float *const data,
                                               size_t offset, size_t num);

  /**
   * Set the current number of PinholeRig factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeRigNum(size_t num);

  /**
   * Set the indices for the pose argument for the PinholeRigFixedPoint factor
   * from host.
   */
  void
  SetPinholeRigFixedPointPoseIndicesFromHost(const unsigned int *const indices,
                                             size_t num);

  /**
   * Set the indices for the pose argument for the PinholeRigFixedPoint factor
   * from device.
   */
  void SetPinholeRigFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigFixedPoint factor from host.
   */
  void SetPinholeRigFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigFixedPoint factor from device.
   */
  void SetPinholeRigFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the PinholeRigFixedPoint factor
   * from host.
   */
  void
  SetPinholeRigFixedPointCalibIndicesFromHost(const unsigned int *const indices,
                                              size_t num);

  /**
   * Set the indices for the calib argument for the PinholeRigFixedPoint factor
   * from device.
   */
  void SetPinholeRigFixedPointCalibIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts PinholeRigFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigFixedPointPixelDataFromStackedHost(const float *const data,
                                                       size_t offset,
                                                       size_t num);

  /**
   * Set the values for the pixel consts PinholeRigFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigFixedPointPixelDataFromStackedDevice(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the values for the point consts PinholeRigFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigFixedPointPointDataFromStackedHost(const float *const data,
                                                       size_t offset,
                                                       size_t num);

  /**
   * Set the values for the point consts PinholeRigFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigFixedPointPointDataFromStackedDevice(const float *const data,
                                                    size_t offset, size_t num);

  /**
   * Set the current number of PinholeRigFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeRigFixedPointNum(size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigFixedPose factor from host.
   */
  void SetPinholeRigFixedPoseSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigFixedPose factor from device.
   */
  void SetPinholeRigFixedPoseSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the PinholeRigFixedPose factor
   * from host.
   */
  void
  SetPinholeRigFixedPoseCalibIndicesFromHost(const unsigned int *const indices,
                                             size_t num);

  /**
   * Set the indices for the calib argument for the PinholeRigFixedPose factor
   * from device.
   */
  void SetPinholeRigFixedPoseCalibIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the PinholeRigFixedPose factor
   * from host.
   */
  void
  SetPinholeRigFixedPosePointIndicesFromHost(const unsigned int *const indices,
                                             size_t num);

  /**
   * Set the indices for the point argument for the PinholeRigFixedPose factor
   * from device.
   */
  void SetPinholeRigFixedPosePointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts PinholeRigFixedPose factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigFixedPosePixelDataFromStackedHost(const float *const data,
                                                      size_t offset,
                                                      size_t num);

  /**
   * Set the values for the pixel consts PinholeRigFixedPose factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigFixedPosePixelDataFromStackedDevice(const float *const data,
                                                        size_t offset,
                                                        size_t num);

  /**
   * Set the values for the pose consts PinholeRigFixedPose factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigFixedPosePoseDataFromStackedHost(const float *const data,
                                                     size_t offset, size_t num);

  /**
   * Set the values for the pose consts PinholeRigFixedPose factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigFixedPosePoseDataFromStackedDevice(const float *const data,
                                                       size_t offset,
                                                       size_t num);

  /**
   * Set the current number of PinholeRigFixedPose factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeRigFixedPoseNum(size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigFixedPoseFixedPoint factor from host.
   */
  void SetPinholeRigFixedPoseFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigFixedPoseFixedPoint factor from device.
   */
  void SetPinholeRigFixedPoseFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the
   * PinholeRigFixedPoseFixedPoint factor from host.
   */
  void SetPinholeRigFixedPoseFixedPointCalibIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the
   * PinholeRigFixedPoseFixedPoint factor from device.
   */
  void SetPinholeRigFixedPoseFixedPointCalibIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts PinholeRigFixedPoseFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigFixedPoseFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts PinholeRigFixedPoseFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigFixedPoseFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts PinholeRigFixedPoseFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigFixedPoseFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts PinholeRigFixedPoseFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigFixedPoseFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts PinholeRigFixedPoseFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigFixedPoseFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts PinholeRigFixedPoseFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigFixedPoseFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of PinholeRigFixedPoseFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeRigFixedPoseFixedPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the OpencvFisheyeRig factor from
   * host.
   */
  void SetOpencvFisheyeRigPoseIndicesFromHost(const unsigned int *const indices,
                                              size_t num);

  /**
   * Set the indices for the pose argument for the OpencvFisheyeRig factor from
   * device.
   */
  void
  SetOpencvFisheyeRigPoseIndicesFromDevice(const unsigned int *const indices,
                                           size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the OpencvFisheyeRig
   * factor from host.
   */
  void SetOpencvFisheyeRigSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the OpencvFisheyeRig
   * factor from device.
   */
  void SetOpencvFisheyeRigSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the OpencvFisheyeRig factor from
   * host.
   */
  void
  SetOpencvFisheyeRigCalibIndicesFromHost(const unsigned int *const indices,
                                          size_t num);

  /**
   * Set the indices for the calib argument for the OpencvFisheyeRig factor from
   * device.
   */
  void
  SetOpencvFisheyeRigCalibIndicesFromDevice(const unsigned int *const indices,
                                            size_t num);

  /**
   * Set the indices for the point argument for the OpencvFisheyeRig factor from
   * host.
   */
  void
  SetOpencvFisheyeRigPointIndicesFromHost(const unsigned int *const indices,
                                          size_t num);

  /**
   * Set the indices for the point argument for the OpencvFisheyeRig factor from
   * device.
   */
  void
  SetOpencvFisheyeRigPointIndicesFromDevice(const unsigned int *const indices,
                                            size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeRig factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigPixelDataFromStackedHost(const float *const data,
                                                   size_t offset, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeRig factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigPixelDataFromStackedDevice(const float *const data,
                                                     size_t offset, size_t num);

  /**
   * Set the current number of OpencvFisheyeRig factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeRigNum(size_t num);

  /**
   * Set the indices for the pose argument for the OpencvFisheyeRigFixedPoint
   * factor from host.
   */
  void SetOpencvFisheyeRigFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the OpencvFisheyeRigFixedPoint
   * factor from device.
   */
  void SetOpencvFisheyeRigFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigFixedPoint factor from host.
   */
  void SetOpencvFisheyeRigFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigFixedPoint factor from device.
   */
  void SetOpencvFisheyeRigFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the OpencvFisheyeRigFixedPoint
   * factor from host.
   */
  void SetOpencvFisheyeRigFixedPointCalibIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the OpencvFisheyeRigFixedPoint
   * factor from device.
   */
  void SetOpencvFisheyeRigFixedPointCalibIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeRigFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeRigFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts OpencvFisheyeRigFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts OpencvFisheyeRigFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of OpencvFisheyeRigFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeRigFixedPointNum(size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigFixedPose factor from host.
   */
  void SetOpencvFisheyeRigFixedPoseSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigFixedPose factor from device.
   */
  void SetOpencvFisheyeRigFixedPoseSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the OpencvFisheyeRigFixedPose
   * factor from host.
   */
  void SetOpencvFisheyeRigFixedPoseCalibIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the OpencvFisheyeRigFixedPose
   * factor from device.
   */
  void SetOpencvFisheyeRigFixedPoseCalibIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the OpencvFisheyeRigFixedPose
   * factor from host.
   */
  void SetOpencvFisheyeRigFixedPosePointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the OpencvFisheyeRigFixedPose
   * factor from device.
   */
  void SetOpencvFisheyeRigFixedPosePointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeRigFixedPose factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigFixedPosePixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeRigFixedPose factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigFixedPosePixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts OpencvFisheyeRigFixedPose factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigFixedPosePoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts OpencvFisheyeRigFixedPose factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigFixedPosePoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of OpencvFisheyeRigFixedPose factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeRigFixedPoseNum(size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigFixedPoseFixedPoint factor from host.
   */
  void SetOpencvFisheyeRigFixedPoseFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigFixedPoseFixedPoint factor from device.
   */
  void SetOpencvFisheyeRigFixedPoseFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the
   * OpencvFisheyeRigFixedPoseFixedPoint factor from host.
   */
  void SetOpencvFisheyeRigFixedPoseFixedPointCalibIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the calib argument for the
   * OpencvFisheyeRigFixedPoseFixedPoint factor from device.
   */
  void SetOpencvFisheyeRigFixedPoseFixedPointCalibIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeRigFixedPoseFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigFixedPoseFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts OpencvFisheyeRigFixedPoseFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigFixedPoseFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts OpencvFisheyeRigFixedPoseFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigFixedPoseFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts OpencvFisheyeRigFixedPoseFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigFixedPoseFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts OpencvFisheyeRigFixedPoseFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigFixedPoseFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts OpencvFisheyeRigFixedPoseFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigFixedPoseFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of OpencvFisheyeRigFixedPoseFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeRigFixedPoseFixedPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialRigSplitFixedPrincipalPoint factor from host.
   */
  void SetSimpleRadialRigSplitFixedPrincipalPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialRigSplitFixedPrincipalPoint factor from device.
   */
  void SetSimpleRadialRigSplitFixedPrincipalPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigSplitFixedPrincipalPoint factor from host.
   */
  void SetSimpleRadialRigSplitFixedPrincipalPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigSplitFixedPrincipalPoint factor from device.
   */
  void SetSimpleRadialRigSplitFixedPrincipalPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * SimpleRadialRigSplitFixedPrincipalPoint factor from host.
   */
  void SetSimpleRadialRigSplitFixedPrincipalPointFocalAndExtraIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * SimpleRadialRigSplitFixedPrincipalPoint factor from device.
   */
  void SetSimpleRadialRigSplitFixedPrincipalPointFocalAndExtraIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialRigSplitFixedPrincipalPoint factor from host.
   */
  void SetSimpleRadialRigSplitFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialRigSplitFixedPrincipalPoint factor from device.
   */
  void SetSimpleRadialRigSplitFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialRigSplitFixedPrincipalPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialRigSplitFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts SimpleRadialRigSplitFixedPrincipalPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetSimpleRadialRigSplitFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialRigSplitFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialRigSplitFixedPrincipalPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of SimpleRadialRigSplitFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialRigSplitFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialRigSplitFixedPrincipalPointFixedPoint factor from host.
   */
  void SetSimpleRadialRigSplitFixedPrincipalPointFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialRigSplitFixedPrincipalPointFixedPoint factor from device.
   */
  void
  SetSimpleRadialRigSplitFixedPrincipalPointFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigSplitFixedPrincipalPointFixedPoint factor from host.
   */
  void
  SetSimpleRadialRigSplitFixedPrincipalPointFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigSplitFixedPrincipalPointFixedPoint factor from device.
   */
  void
  SetSimpleRadialRigSplitFixedPrincipalPointFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * SimpleRadialRigSplitFixedPrincipalPointFixedPoint factor from host.
   */
  void
  SetSimpleRadialRigSplitFixedPrincipalPointFixedPointFocalAndExtraIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * SimpleRadialRigSplitFixedPrincipalPointFixedPoint factor from device.
   */
  void
  SetSimpleRadialRigSplitFixedPrincipalPointFixedPointFocalAndExtraIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialRigSplitFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialRigSplitFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialRigSplitFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialRigSplitFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialRigSplitFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialRigSplitFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of SimpleRadialRigSplitFixedPrincipalPointFixedPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialRigSplitFixedPrincipalPointFixedPointNum(size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPoint factor from host.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPoint factor from device.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPoint factor from host.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointFocalAndExtraIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPoint factor from device.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointFocalAndExtraIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPoint factor from host.
   */
  void SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPoint factor from device.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of SimpleRadialRigSplitFixedPoseFixedPrincipalPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * host.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * device.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * host.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointFocalAndExtraIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * device.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointFocalAndExtraIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * SimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedPrincipalPointFixedPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from host.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * device.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from host.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * device.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from host.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * device.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from host.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from device.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from host.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from device.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * SimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void
  SetSimpleRadialRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointNum(
      size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from host.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from device.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from host.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from device.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointNum(
      size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from host.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from device.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * SimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void
  SetSimpleRadialRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointNum(
      size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeRigSplitFixedPrincipalPoint factor from host.
   */
  void SetPinholeRigSplitFixedPrincipalPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeRigSplitFixedPrincipalPoint factor from device.
   */
  void SetPinholeRigSplitFixedPrincipalPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigSplitFixedPrincipalPoint factor from host.
   */
  void SetPinholeRigSplitFixedPrincipalPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigSplitFixedPrincipalPoint factor from device.
   */
  void SetPinholeRigSplitFixedPrincipalPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal argument for the
   * PinholeRigSplitFixedPrincipalPoint factor from host.
   */
  void SetPinholeRigSplitFixedPrincipalPointFocalIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal argument for the
   * PinholeRigSplitFixedPrincipalPoint factor from device.
   */
  void SetPinholeRigSplitFixedPrincipalPointFocalIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeRigSplitFixedPrincipalPoint factor from host.
   */
  void SetPinholeRigSplitFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeRigSplitFixedPrincipalPoint factor from device.
   */
  void SetPinholeRigSplitFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts PinholeRigSplitFixedPrincipalPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigSplitFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts PinholeRigSplitFixedPrincipalPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigSplitFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeRigSplitFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigSplitFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeRigSplitFixedPrincipalPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigSplitFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of PinholeRigSplitFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeRigSplitFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeRigSplitFixedPrincipalPointFixedPoint factor from host.
   */
  void SetPinholeRigSplitFixedPrincipalPointFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeRigSplitFixedPrincipalPointFixedPoint factor from device.
   */
  void SetPinholeRigSplitFixedPrincipalPointFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigSplitFixedPrincipalPointFixedPoint factor from host.
   */
  void
  SetPinholeRigSplitFixedPrincipalPointFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigSplitFixedPrincipalPointFixedPoint factor from device.
   */
  void
  SetPinholeRigSplitFixedPrincipalPointFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal argument for the
   * PinholeRigSplitFixedPrincipalPointFixedPoint factor from host.
   */
  void SetPinholeRigSplitFixedPrincipalPointFixedPointFocalIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal argument for the
   * PinholeRigSplitFixedPrincipalPointFixedPoint factor from device.
   */
  void SetPinholeRigSplitFixedPrincipalPointFixedPointFocalIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeRigSplitFixedPrincipalPointFixedPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigSplitFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeRigSplitFixedPrincipalPointFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeRigSplitFixedPrincipalPointFixedPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeRigSplitFixedPrincipalPointFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * PinholeRigSplitFixedPrincipalPointFixedPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigSplitFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * PinholeRigSplitFixedPrincipalPointFixedPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of PinholeRigSplitFixedPrincipalPointFixedPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeRigSplitFixedPrincipalPointFixedPointNum(size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigSplitFixedPoseFixedPrincipalPoint factor from host.
   */
  void
  SetPinholeRigSplitFixedPoseFixedPrincipalPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigSplitFixedPoseFixedPrincipalPoint factor from device.
   */
  void
  SetPinholeRigSplitFixedPoseFixedPrincipalPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal argument for the
   * PinholeRigSplitFixedPoseFixedPrincipalPoint factor from host.
   */
  void SetPinholeRigSplitFixedPoseFixedPrincipalPointFocalIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal argument for the
   * PinholeRigSplitFixedPoseFixedPrincipalPoint factor from device.
   */
  void SetPinholeRigSplitFixedPoseFixedPrincipalPointFocalIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeRigSplitFixedPoseFixedPrincipalPoint factor from host.
   */
  void SetPinholeRigSplitFixedPoseFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeRigSplitFixedPoseFixedPrincipalPoint factor from device.
   */
  void SetPinholeRigSplitFixedPoseFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeRigSplitFixedPoseFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigSplitFixedPoseFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeRigSplitFixedPoseFixedPrincipalPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigSplitFixedPoseFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * PinholeRigSplitFixedPoseFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigSplitFixedPoseFixedPrincipalPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * PinholeRigSplitFixedPoseFixedPrincipalPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigSplitFixedPoseFixedPrincipalPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeRigSplitFixedPoseFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeRigSplitFixedPoseFixedPrincipalPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of PinholeRigSplitFixedPoseFixedPrincipalPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeRigSplitFixedPoseFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from host.
   */
  void
  SetPinholeRigSplitFixedPoseFixedPrincipalPointFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from device.
   */
  void
  SetPinholeRigSplitFixedPoseFixedPrincipalPointFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal argument for the
   * PinholeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from host.
   */
  void
  SetPinholeRigSplitFixedPoseFixedPrincipalPointFixedPointFocalIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal argument for the
   * PinholeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from device.
   */
  void
  SetPinholeRigSplitFixedPoseFixedPrincipalPointFixedPointFocalIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * PinholeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedPrincipalPointFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * PinholeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedPrincipalPointFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * PinholeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * PinholeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * PinholeRigSplitFixedPoseFixedPrincipalPointFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeRigSplitFixedPoseFixedPrincipalPointFixedPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeRigSplitFixedFocalFixedPrincipalPoint factor from host.
   */
  void SetPinholeRigSplitFixedFocalFixedPrincipalPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeRigSplitFixedFocalFixedPrincipalPoint factor from device.
   */
  void SetPinholeRigSplitFixedFocalFixedPrincipalPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigSplitFixedFocalFixedPrincipalPoint factor from host.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigSplitFixedFocalFixedPrincipalPoint factor from device.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeRigSplitFixedFocalFixedPrincipalPoint factor from host.
   */
  void SetPinholeRigSplitFixedFocalFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeRigSplitFixedFocalFixedPrincipalPoint factor from device.
   */
  void SetPinholeRigSplitFixedFocalFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeRigSplitFixedFocalFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigSplitFixedFocalFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeRigSplitFixedFocalFixedPrincipalPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts
   * PinholeRigSplitFixedFocalFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetPinholeRigSplitFixedFocalFixedPrincipalPointFocalDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts
   * PinholeRigSplitFixedFocalFixedPrincipalPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointFocalDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeRigSplitFixedFocalFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeRigSplitFixedFocalFixedPrincipalPoint factor from stacked device
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of PinholeRigSplitFixedFocalFixedPrincipalPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeRigSplitFixedFocalFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeRigSplitFixedFocalFixedPrincipalPointFixedPoint factor from host.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * PinholeRigSplitFixedFocalFixedPrincipalPointFixedPoint factor from device.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigSplitFixedFocalFixedPrincipalPointFixedPoint factor from host.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigSplitFixedFocalFixedPrincipalPointFixedPoint factor from device.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeRigSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeRigSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts
   * PinholeRigSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointFixedPointFocalDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts
   * PinholeRigSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointFixedPointFocalDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeRigSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeRigSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * PinholeRigSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * PinholeRigSplitFixedFocalFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedFocalFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * PinholeRigSplitFixedFocalFixedPrincipalPointFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeRigSplitFixedFocalFixedPrincipalPointFixedPointNum(size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPoint factor from host.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPoint factor from device.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPoint factor from host.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPoint factor from device.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFocalDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFocalDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPoint factor from
   * host.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPoint factor from
   * device.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPointFocalDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPointFocalDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * PinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetPinholeRigSplitFixedPoseFixedFocalFixedPrincipalPointFixedPointNum(
      size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeRigSplitFixedPrincipalPoint factor from host.
   */
  void SetOpencvFisheyeRigSplitFixedPrincipalPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeRigSplitFixedPrincipalPoint factor from device.
   */
  void SetOpencvFisheyeRigSplitFixedPrincipalPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigSplitFixedPrincipalPoint factor from host.
   */
  void SetOpencvFisheyeRigSplitFixedPrincipalPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigSplitFixedPrincipalPoint factor from device.
   */
  void
  SetOpencvFisheyeRigSplitFixedPrincipalPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * OpencvFisheyeRigSplitFixedPrincipalPoint factor from host.
   */
  void SetOpencvFisheyeRigSplitFixedPrincipalPointFocalAndExtraIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * OpencvFisheyeRigSplitFixedPrincipalPoint factor from device.
   */
  void
  SetOpencvFisheyeRigSplitFixedPrincipalPointFocalAndExtraIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeRigSplitFixedPrincipalPoint factor from host.
   */
  void SetOpencvFisheyeRigSplitFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeRigSplitFixedPrincipalPoint factor from device.
   */
  void SetOpencvFisheyeRigSplitFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeRigSplitFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigSplitFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeRigSplitFixedPrincipalPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void SetOpencvFisheyeRigSplitFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeRigSplitFixedPrincipalPoint factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeRigSplitFixedPrincipalPoint factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of OpencvFisheyeRigSplitFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeRigSplitFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeRigSplitFixedPrincipalPointFixedPoint factor from host.
   */
  void SetOpencvFisheyeRigSplitFixedPrincipalPointFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeRigSplitFixedPrincipalPointFixedPoint factor from device.
   */
  void
  SetOpencvFisheyeRigSplitFixedPrincipalPointFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigSplitFixedPrincipalPointFixedPoint factor from host.
   */
  void
  SetOpencvFisheyeRigSplitFixedPrincipalPointFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigSplitFixedPrincipalPointFixedPoint factor from device.
   */
  void
  SetOpencvFisheyeRigSplitFixedPrincipalPointFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * OpencvFisheyeRigSplitFixedPrincipalPointFixedPoint factor from host.
   */
  void
  SetOpencvFisheyeRigSplitFixedPrincipalPointFixedPointFocalAndExtraIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * OpencvFisheyeRigSplitFixedPrincipalPointFixedPoint factor from device.
   */
  void
  SetOpencvFisheyeRigSplitFixedPrincipalPointFixedPointFocalAndExtraIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeRigSplitFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeRigSplitFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeRigSplitFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeRigSplitFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeRigSplitFixedPrincipalPointFixedPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeRigSplitFixedPrincipalPointFixedPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * OpencvFisheyeRigSplitFixedPrincipalPointFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeRigSplitFixedPrincipalPointFixedPointNum(size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPoint factor from host.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPoint factor from device.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPoint factor from host.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFocalAndExtraIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPoint factor from device.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFocalAndExtraIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPoint factor from host.
   */
  void SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPoint factor from device.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPoint factor from stacked host
   * data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of OpencvFisheyeRigSplitFixedPoseFixedPrincipalPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * host.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * device.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * host.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPointFocalAndExtraIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the focal_and_extra argument for the
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * device.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPointFocalAndExtraIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * OpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedPrincipalPointFixedPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * host.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * device.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * host.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * device.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * host.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * device.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from
   * stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from host.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from device.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from host.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from device.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * OpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void
  SetOpencvFisheyeRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointNum(
      size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from host.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from device.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from host.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from device.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointNum(
      size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from host.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from device.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * OpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void
  SetOpencvFisheyeRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointNum(
      size_t num);

  /**
   * Set the indices for the pose argument for the
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from host.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from device.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from host.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from device.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from host.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from device.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPoint factor from stacked
   * device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointNum(size_t num);

  /**
   * Set the indices for the pose argument for the
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from host.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPoseIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the pose argument for the
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from device.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPoseIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from host.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from device.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * FullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetFullOpencvRigSplitFixedFocalAndExtraFixedPrincipalPointFixedPointNum(
      size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from host.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from device.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from host.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPointIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the point argument for the
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from device.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPointIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factor
   * from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPoint factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointNum(
      size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from host.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigIndicesFromHost(
      const unsigned int *const indices, size_t num);

  /**
   * Set the indices for the sensor_from_rig argument for the
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from device.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointSensorFromRigIndicesFromDevice(
      const unsigned int *const indices, size_t num);

  /**
   * Set the values for the pixel consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pixel consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPixelDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPoseDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the pose consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPoseDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the focal_and_extra consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointFocalAndExtraDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the principal_point consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPrincipalPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked host data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedHost(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the values for the point consts
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factor from stacked device data.
   *
   * The offset can be used to start writing from a specific index.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointPointDataFromStackedDevice(
      const float *const data, size_t offset, size_t num);

  /**
   * Set the current number of
   * FullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPoint
   * factors.
   *
   * The value is set during initialization and this function is only needed if
   * you want to change the problem between optimization runs. This is work in
   * progress and can have performance impacts.
   */
  void
  SetFullOpencvRigSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointFixedPointNum(
      size_t num);

private:
  SolverParams<float> params_;
  int device_id_;
  uint8_t *origin_ptr_;
  size_t scratch_inout_size_;
  size_t allocation_size_;

  int solver_iter_;
  int pcg_iter_;

  bool indices_valid_;

  float pcg_r_0_norm2_;
  float pcg_r_kp1_norm2_;

  size_t FullOpenCVPose_num_;
  size_t FullOpenCVPose_num_max_;
  size_t FullOpenCVSensorFromRig_num_;
  size_t FullOpenCVSensorFromRig_num_max_;
  size_t OpenCVFisheyeCalib_num_;
  size_t OpenCVFisheyeCalib_num_max_;
  size_t OpenCVFisheyeFocalAndExtra_num_;
  size_t OpenCVFisheyeFocalAndExtra_num_max_;
  size_t OpenCVFisheyePose_num_;
  size_t OpenCVFisheyePose_num_max_;
  size_t OpenCVFisheyePrincipalPoint_num_;
  size_t OpenCVFisheyePrincipalPoint_num_max_;
  size_t OpenCVFisheyeSensorFromRig_num_;
  size_t OpenCVFisheyeSensorFromRig_num_max_;
  size_t PinholeCalib_num_;
  size_t PinholeCalib_num_max_;
  size_t PinholeFocal_num_;
  size_t PinholeFocal_num_max_;
  size_t PinholePose_num_;
  size_t PinholePose_num_max_;
  size_t PinholePrincipalPoint_num_;
  size_t PinholePrincipalPoint_num_max_;
  size_t PinholeSensorFromRig_num_;
  size_t PinholeSensorFromRig_num_max_;
  size_t Point_num_;
  size_t Point_num_max_;
  size_t SimpleRadialCalib_num_;
  size_t SimpleRadialCalib_num_max_;
  size_t SimpleRadialFocalAndExtra_num_;
  size_t SimpleRadialFocalAndExtra_num_max_;
  size_t SimpleRadialPose_num_;
  size_t SimpleRadialPose_num_max_;
  size_t SimpleRadialPrincipalPoint_num_;
  size_t SimpleRadialPrincipalPoint_num_max_;
  size_t SimpleRadialSensorFromRig_num_;
  size_t SimpleRadialSensorFromRig_num_max_;
  size_t simple_radial_num_;
  size_t simple_radial_num_max_;
  size_t simple_radial_fixed_pose_num_;
  size_t simple_radial_fixed_pose_num_max_;
  size_t simple_radial_fixed_point_num_;
  size_t simple_radial_fixed_point_num_max_;
  size_t simple_radial_fixed_pose_fixed_point_num_;
  size_t simple_radial_fixed_pose_fixed_point_num_max_;
  size_t pinhole_num_;
  size_t pinhole_num_max_;
  size_t pinhole_fixed_pose_num_;
  size_t pinhole_fixed_pose_num_max_;
  size_t pinhole_fixed_point_num_;
  size_t pinhole_fixed_point_num_max_;
  size_t pinhole_fixed_pose_fixed_point_num_;
  size_t pinhole_fixed_pose_fixed_point_num_max_;
  size_t opencv_fisheye_num_;
  size_t opencv_fisheye_num_max_;
  size_t opencv_fisheye_fixed_pose_num_;
  size_t opencv_fisheye_fixed_pose_num_max_;
  size_t opencv_fisheye_fixed_point_num_;
  size_t opencv_fisheye_fixed_point_num_max_;
  size_t opencv_fisheye_fixed_pose_fixed_point_num_;
  size_t opencv_fisheye_fixed_pose_fixed_point_num_max_;
  size_t simple_radial_split_fixed_focal_and_extra_num_;
  size_t simple_radial_split_fixed_focal_and_extra_num_max_;
  size_t simple_radial_split_fixed_principal_point_num_;
  size_t simple_radial_split_fixed_principal_point_num_max_;
  size_t simple_radial_split_fixed_pose_fixed_focal_and_extra_num_;
  size_t simple_radial_split_fixed_pose_fixed_focal_and_extra_num_max_;
  size_t simple_radial_split_fixed_pose_fixed_principal_point_num_;
  size_t simple_radial_split_fixed_pose_fixed_principal_point_num_max_;
  size_t simple_radial_split_fixed_focal_and_extra_fixed_principal_point_num_;
  size_t
      simple_radial_split_fixed_focal_and_extra_fixed_principal_point_num_max_;
  size_t simple_radial_split_fixed_focal_and_extra_fixed_point_num_;
  size_t simple_radial_split_fixed_focal_and_extra_fixed_point_num_max_;
  size_t simple_radial_split_fixed_principal_point_fixed_point_num_;
  size_t simple_radial_split_fixed_principal_point_fixed_point_num_max_;
  size_t
      simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_;
  size_t
      simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max_;
  size_t simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_point_num_;
  size_t
      simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_point_num_max_;
  size_t simple_radial_split_fixed_pose_fixed_principal_point_fixed_point_num_;
  size_t
      simple_radial_split_fixed_pose_fixed_principal_point_fixed_point_num_max_;
  size_t
      simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_;
  size_t
      simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max_;
  size_t pinhole_split_fixed_focal_num_;
  size_t pinhole_split_fixed_focal_num_max_;
  size_t pinhole_split_fixed_principal_point_num_;
  size_t pinhole_split_fixed_principal_point_num_max_;
  size_t pinhole_split_fixed_pose_fixed_focal_num_;
  size_t pinhole_split_fixed_pose_fixed_focal_num_max_;
  size_t pinhole_split_fixed_pose_fixed_principal_point_num_;
  size_t pinhole_split_fixed_pose_fixed_principal_point_num_max_;
  size_t pinhole_split_fixed_focal_fixed_principal_point_num_;
  size_t pinhole_split_fixed_focal_fixed_principal_point_num_max_;
  size_t pinhole_split_fixed_focal_fixed_point_num_;
  size_t pinhole_split_fixed_focal_fixed_point_num_max_;
  size_t pinhole_split_fixed_principal_point_fixed_point_num_;
  size_t pinhole_split_fixed_principal_point_fixed_point_num_max_;
  size_t pinhole_split_fixed_pose_fixed_focal_fixed_principal_point_num_;
  size_t pinhole_split_fixed_pose_fixed_focal_fixed_principal_point_num_max_;
  size_t pinhole_split_fixed_pose_fixed_focal_fixed_point_num_;
  size_t pinhole_split_fixed_pose_fixed_focal_fixed_point_num_max_;
  size_t pinhole_split_fixed_pose_fixed_principal_point_fixed_point_num_;
  size_t pinhole_split_fixed_pose_fixed_principal_point_fixed_point_num_max_;
  size_t pinhole_split_fixed_focal_fixed_principal_point_fixed_point_num_;
  size_t pinhole_split_fixed_focal_fixed_principal_point_fixed_point_num_max_;
  size_t opencv_fisheye_split_fixed_focal_and_extra_num_;
  size_t opencv_fisheye_split_fixed_focal_and_extra_num_max_;
  size_t opencv_fisheye_split_fixed_principal_point_num_;
  size_t opencv_fisheye_split_fixed_principal_point_num_max_;
  size_t opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_num_;
  size_t opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_num_max_;
  size_t opencv_fisheye_split_fixed_pose_fixed_principal_point_num_;
  size_t opencv_fisheye_split_fixed_pose_fixed_principal_point_num_max_;
  size_t opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_num_;
  size_t
      opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_num_max_;
  size_t opencv_fisheye_split_fixed_focal_and_extra_fixed_point_num_;
  size_t opencv_fisheye_split_fixed_focal_and_extra_fixed_point_num_max_;
  size_t opencv_fisheye_split_fixed_principal_point_fixed_point_num_;
  size_t opencv_fisheye_split_fixed_principal_point_fixed_point_num_max_;
  size_t
      opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_;
  size_t
      opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max_;
  size_t opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_point_num_;
  size_t
      opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_point_num_max_;
  size_t opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_point_num_;
  size_t
      opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_point_num_max_;
  size_t
      opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_;
  size_t
      opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max_;
  size_t full_opencv_split_fixed_focal_and_extra_fixed_principal_point_num_;
  size_t full_opencv_split_fixed_focal_and_extra_fixed_principal_point_num_max_;
  size_t
      full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_;
  size_t
      full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max_;
  size_t simple_radial_rig_num_;
  size_t simple_radial_rig_num_max_;
  size_t simple_radial_rig_fixed_point_num_;
  size_t simple_radial_rig_fixed_point_num_max_;
  size_t simple_radial_rig_fixed_pose_num_;
  size_t simple_radial_rig_fixed_pose_num_max_;
  size_t simple_radial_rig_fixed_pose_fixed_point_num_;
  size_t simple_radial_rig_fixed_pose_fixed_point_num_max_;
  size_t pinhole_rig_num_;
  size_t pinhole_rig_num_max_;
  size_t pinhole_rig_fixed_point_num_;
  size_t pinhole_rig_fixed_point_num_max_;
  size_t pinhole_rig_fixed_pose_num_;
  size_t pinhole_rig_fixed_pose_num_max_;
  size_t pinhole_rig_fixed_pose_fixed_point_num_;
  size_t pinhole_rig_fixed_pose_fixed_point_num_max_;
  size_t opencv_fisheye_rig_num_;
  size_t opencv_fisheye_rig_num_max_;
  size_t opencv_fisheye_rig_fixed_point_num_;
  size_t opencv_fisheye_rig_fixed_point_num_max_;
  size_t opencv_fisheye_rig_fixed_pose_num_;
  size_t opencv_fisheye_rig_fixed_pose_num_max_;
  size_t opencv_fisheye_rig_fixed_pose_fixed_point_num_;
  size_t opencv_fisheye_rig_fixed_pose_fixed_point_num_max_;
  size_t simple_radial_rig_split_fixed_principal_point_num_;
  size_t simple_radial_rig_split_fixed_principal_point_num_max_;
  size_t simple_radial_rig_split_fixed_principal_point_fixed_point_num_;
  size_t simple_radial_rig_split_fixed_principal_point_fixed_point_num_max_;
  size_t simple_radial_rig_split_fixed_pose_fixed_principal_point_num_;
  size_t simple_radial_rig_split_fixed_pose_fixed_principal_point_num_max_;
  size_t
      simple_radial_rig_split_fixed_pose_fixed_principal_point_fixed_point_num_;
  size_t
      simple_radial_rig_split_fixed_pose_fixed_principal_point_fixed_point_num_max_;
  size_t
      simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_num_;
  size_t
      simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_num_max_;
  size_t
      simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_;
  size_t
      simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max_;
  size_t
      simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_;
  size_t
      simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max_;
  size_t
      simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_;
  size_t
      simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max_;
  size_t pinhole_rig_split_fixed_principal_point_num_;
  size_t pinhole_rig_split_fixed_principal_point_num_max_;
  size_t pinhole_rig_split_fixed_principal_point_fixed_point_num_;
  size_t pinhole_rig_split_fixed_principal_point_fixed_point_num_max_;
  size_t pinhole_rig_split_fixed_pose_fixed_principal_point_num_;
  size_t pinhole_rig_split_fixed_pose_fixed_principal_point_num_max_;
  size_t pinhole_rig_split_fixed_pose_fixed_principal_point_fixed_point_num_;
  size_t
      pinhole_rig_split_fixed_pose_fixed_principal_point_fixed_point_num_max_;
  size_t pinhole_rig_split_fixed_focal_fixed_principal_point_num_;
  size_t pinhole_rig_split_fixed_focal_fixed_principal_point_num_max_;
  size_t pinhole_rig_split_fixed_focal_fixed_principal_point_fixed_point_num_;
  size_t
      pinhole_rig_split_fixed_focal_fixed_principal_point_fixed_point_num_max_;
  size_t pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_num_;
  size_t
      pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_num_max_;
  size_t
      pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_fixed_point_num_;
  size_t
      pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_fixed_point_num_max_;
  size_t opencv_fisheye_rig_split_fixed_principal_point_num_;
  size_t opencv_fisheye_rig_split_fixed_principal_point_num_max_;
  size_t opencv_fisheye_rig_split_fixed_principal_point_fixed_point_num_;
  size_t opencv_fisheye_rig_split_fixed_principal_point_fixed_point_num_max_;
  size_t opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_num_;
  size_t opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_num_max_;
  size_t
      opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_fixed_point_num_;
  size_t
      opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_fixed_point_num_max_;
  size_t
      opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_num_;
  size_t
      opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_num_max_;
  size_t
      opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_;
  size_t
      opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max_;
  size_t
      opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_;
  size_t
      opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max_;
  size_t
      opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_;
  size_t
      opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max_;
  size_t full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_num_;
  size_t
      full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_num_max_;
  size_t
      full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_;
  size_t
      full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max_;
  size_t
      full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_;
  size_t
      full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_num_max_;
  size_t
      full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_;
  size_t
      full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point_num_max_;

  size_t get_nbytes();
  float LinearizeFirst();
  void Linearize();
  float DoResJacFirst();
  void DoResJac();
  void DoNormalize();
  void DoJtjpDirect();
  // Reduced camera system (params_.reduced_camera_system): see solver.cc.
  bool reduced_ = false;  // this solve runs the reduced PCG policy: its cap, the Q stop rule, the breakdown guards
  bool eliminate_points_ = false;  // and has Point nodes to eliminate: Schur product, back-substitution
  void RcsPointSolve(float* in, float* out);
  void RcsCopyCameras(const float* src_first, const float* src_point, const float* src_point_end,
                      const float* src_last_end, float* dst_first, float* dst_point_end);
  void RcsZeroCameras(float* first, float* point, float* point_end, float* last_end);
  void RcsZeroStep();
  void RcsReduceRhs();
  void RcsMatvec();
  void RcsBackSubstitute();
  void DoAlphaFirst();
  void DoAlpha();
  void DoUpdateStepFirst();
  void DoUpdateStep();
  void DoUpdateRFirst();
  void DoUpdateR();
  float DoRetractScore();
  void DoBeta();
  void DoUpdateP();
  void DoUpdateMp();
  float GetPredDecrease();

  float *marker__start_;
  float *nodes__FullOpenCVPose__storage_current_;
  float *nodes__FullOpenCVPose__storage_check_;
  float *nodes__FullOpenCVPose__storage_new_best_;
  float *nodes__FullOpenCVSensorFromRig__storage_current_;
  float *nodes__FullOpenCVSensorFromRig__storage_check_;
  float *nodes__FullOpenCVSensorFromRig__storage_new_best_;
  float *nodes__OpenCVFisheyeCalib__storage_current_;
  float *nodes__OpenCVFisheyeCalib__storage_check_;
  float *nodes__OpenCVFisheyeCalib__storage_new_best_;
  float *nodes__OpenCVFisheyeFocalAndExtra__storage_current_;
  float *nodes__OpenCVFisheyeFocalAndExtra__storage_check_;
  float *nodes__OpenCVFisheyeFocalAndExtra__storage_new_best_;
  float *nodes__OpenCVFisheyePose__storage_current_;
  float *nodes__OpenCVFisheyePose__storage_check_;
  float *nodes__OpenCVFisheyePose__storage_new_best_;
  float *nodes__OpenCVFisheyePrincipalPoint__storage_current_;
  float *nodes__OpenCVFisheyePrincipalPoint__storage_check_;
  float *nodes__OpenCVFisheyePrincipalPoint__storage_new_best_;
  float *nodes__OpenCVFisheyeSensorFromRig__storage_current_;
  float *nodes__OpenCVFisheyeSensorFromRig__storage_check_;
  float *nodes__OpenCVFisheyeSensorFromRig__storage_new_best_;
  float *nodes__PinholeCalib__storage_current_;
  float *nodes__PinholeCalib__storage_check_;
  float *nodes__PinholeCalib__storage_new_best_;
  float *nodes__PinholeFocal__storage_current_;
  float *nodes__PinholeFocal__storage_check_;
  float *nodes__PinholeFocal__storage_new_best_;
  float *nodes__PinholePose__storage_current_;
  float *nodes__PinholePose__storage_check_;
  float *nodes__PinholePose__storage_new_best_;
  float *nodes__PinholePrincipalPoint__storage_current_;
  float *nodes__PinholePrincipalPoint__storage_check_;
  float *nodes__PinholePrincipalPoint__storage_new_best_;
  float *nodes__PinholeSensorFromRig__storage_current_;
  float *nodes__PinholeSensorFromRig__storage_check_;
  float *nodes__PinholeSensorFromRig__storage_new_best_;
  float *nodes__Point__storage_current_;
  float *nodes__Point__storage_check_;
  float *nodes__Point__storage_new_best_;
  float *nodes__SimpleRadialCalib__storage_current_;
  float *nodes__SimpleRadialCalib__storage_check_;
  float *nodes__SimpleRadialCalib__storage_new_best_;
  float *nodes__SimpleRadialFocalAndExtra__storage_current_;
  float *nodes__SimpleRadialFocalAndExtra__storage_check_;
  float *nodes__SimpleRadialFocalAndExtra__storage_new_best_;
  float *nodes__SimpleRadialPose__storage_current_;
  float *nodes__SimpleRadialPose__storage_check_;
  float *nodes__SimpleRadialPose__storage_new_best_;
  float *nodes__SimpleRadialPrincipalPoint__storage_current_;
  float *nodes__SimpleRadialPrincipalPoint__storage_check_;
  float *nodes__SimpleRadialPrincipalPoint__storage_new_best_;
  float *nodes__SimpleRadialSensorFromRig__storage_current_;
  float *nodes__SimpleRadialSensorFromRig__storage_check_;
  float *nodes__SimpleRadialSensorFromRig__storage_new_best_;
  SharedIndex *facs__simple_radial__args__pose__idx_shared_;
  float *facs__simple_radial__args__sensor_from_rig__data_;
  SharedIndex *facs__simple_radial__args__calib__idx_shared_;
  SharedIndex *facs__simple_radial__args__point__idx_shared_;
  float *facs__simple_radial__args__pixel__data_;
  float *facs__simple_radial_fixed_pose__args__sensor_from_rig__data_;
  SharedIndex *facs__simple_radial_fixed_pose__args__calib__idx_shared_;
  SharedIndex *facs__simple_radial_fixed_pose__args__point__idx_shared_;
  float *facs__simple_radial_fixed_pose__args__pixel__data_;
  float *facs__simple_radial_fixed_pose__args__pose__data_;
  SharedIndex *facs__simple_radial_fixed_point__args__pose__idx_shared_;
  float *facs__simple_radial_fixed_point__args__sensor_from_rig__data_;
  SharedIndex *facs__simple_radial_fixed_point__args__calib__idx_shared_;
  float *facs__simple_radial_fixed_point__args__pixel__data_;
  float *facs__simple_radial_fixed_point__args__point__data_;
  float
      *facs__simple_radial_fixed_pose_fixed_point__args__sensor_from_rig__data_;
  SharedIndex
      *facs__simple_radial_fixed_pose_fixed_point__args__calib__idx_shared_;
  float *facs__simple_radial_fixed_pose_fixed_point__args__pixel__data_;
  float *facs__simple_radial_fixed_pose_fixed_point__args__pose__data_;
  float *facs__simple_radial_fixed_pose_fixed_point__args__point__data_;
  SharedIndex *facs__pinhole__args__pose__idx_shared_;
  float *facs__pinhole__args__sensor_from_rig__data_;
  SharedIndex *facs__pinhole__args__calib__idx_shared_;
  SharedIndex *facs__pinhole__args__point__idx_shared_;
  float *facs__pinhole__args__pixel__data_;
  float *facs__pinhole_fixed_pose__args__sensor_from_rig__data_;
  SharedIndex *facs__pinhole_fixed_pose__args__calib__idx_shared_;
  SharedIndex *facs__pinhole_fixed_pose__args__point__idx_shared_;
  float *facs__pinhole_fixed_pose__args__pixel__data_;
  float *facs__pinhole_fixed_pose__args__pose__data_;
  SharedIndex *facs__pinhole_fixed_point__args__pose__idx_shared_;
  float *facs__pinhole_fixed_point__args__sensor_from_rig__data_;
  SharedIndex *facs__pinhole_fixed_point__args__calib__idx_shared_;
  float *facs__pinhole_fixed_point__args__pixel__data_;
  float *facs__pinhole_fixed_point__args__point__data_;
  float *facs__pinhole_fixed_pose_fixed_point__args__sensor_from_rig__data_;
  SharedIndex *facs__pinhole_fixed_pose_fixed_point__args__calib__idx_shared_;
  float *facs__pinhole_fixed_pose_fixed_point__args__pixel__data_;
  float *facs__pinhole_fixed_pose_fixed_point__args__pose__data_;
  float *facs__pinhole_fixed_pose_fixed_point__args__point__data_;
  SharedIndex *facs__opencv_fisheye__args__pose__idx_shared_;
  float *facs__opencv_fisheye__args__sensor_from_rig__data_;
  SharedIndex *facs__opencv_fisheye__args__calib__idx_shared_;
  SharedIndex *facs__opencv_fisheye__args__point__idx_shared_;
  float *facs__opencv_fisheye__args__pixel__data_;
  float *facs__opencv_fisheye_fixed_pose__args__sensor_from_rig__data_;
  SharedIndex *facs__opencv_fisheye_fixed_pose__args__calib__idx_shared_;
  SharedIndex *facs__opencv_fisheye_fixed_pose__args__point__idx_shared_;
  float *facs__opencv_fisheye_fixed_pose__args__pixel__data_;
  float *facs__opencv_fisheye_fixed_pose__args__pose__data_;
  SharedIndex *facs__opencv_fisheye_fixed_point__args__pose__idx_shared_;
  float *facs__opencv_fisheye_fixed_point__args__sensor_from_rig__data_;
  SharedIndex *facs__opencv_fisheye_fixed_point__args__calib__idx_shared_;
  float *facs__opencv_fisheye_fixed_point__args__pixel__data_;
  float *facs__opencv_fisheye_fixed_point__args__point__data_;
  float *
      facs__opencv_fisheye_fixed_pose_fixed_point__args__sensor_from_rig__data_;
  SharedIndex
      *facs__opencv_fisheye_fixed_pose_fixed_point__args__calib__idx_shared_;
  float *facs__opencv_fisheye_fixed_pose_fixed_point__args__pixel__data_;
  float *facs__opencv_fisheye_fixed_pose_fixed_point__args__pose__data_;
  float *facs__opencv_fisheye_fixed_pose_fixed_point__args__point__data_;
  SharedIndex
      *facs__simple_radial_split_fixed_focal_and_extra__args__pose__idx_shared_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra__args__sensor_from_rig__data_;
  SharedIndex *
      facs__simple_radial_split_fixed_focal_and_extra__args__principal_point__idx_shared_;
  SharedIndex *
      facs__simple_radial_split_fixed_focal_and_extra__args__point__idx_shared_;
  float *facs__simple_radial_split_fixed_focal_and_extra__args__pixel__data_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra__args__focal_and_extra__data_;
  SharedIndex
      *facs__simple_radial_split_fixed_principal_point__args__pose__idx_shared_;
  float *
      facs__simple_radial_split_fixed_principal_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__simple_radial_split_fixed_principal_point__args__focal_and_extra__idx_shared_;
  SharedIndex *
      facs__simple_radial_split_fixed_principal_point__args__point__idx_shared_;
  float *facs__simple_radial_split_fixed_principal_point__args__pixel__data_;
  float *
      facs__simple_radial_split_fixed_principal_point__args__principal_point__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra__args__sensor_from_rig__data_;
  SharedIndex *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra__args__principal_point__idx_shared_;
  SharedIndex *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra__args__point__idx_shared_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra__args__pixel__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra__args__pose__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra__args__focal_and_extra__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_principal_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__simple_radial_split_fixed_pose_fixed_principal_point__args__focal_and_extra__idx_shared_;
  SharedIndex *
      facs__simple_radial_split_fixed_pose_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_principal_point__args__pixel__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_principal_point__args__pose__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point__args__pose__idx_shared_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point__args__pixel__data_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point__args__focal_and_extra__data_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_point__args__pose__idx_shared_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_point__args__principal_point__idx_shared_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_point__args__pixel__data_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_point__args__focal_and_extra__data_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_point__args__point__data_;
  SharedIndex *
      facs__simple_radial_split_fixed_principal_point_fixed_point__args__pose__idx_shared_;
  float *
      facs__simple_radial_split_fixed_principal_point_fixed_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__simple_radial_split_fixed_principal_point_fixed_point__args__focal_and_extra__idx_shared_;
  float *
      facs__simple_radial_split_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__simple_radial_split_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__simple_radial_split_fixed_principal_point_fixed_point__args__point__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__pixel__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__pose__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__focal_and_extra__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__principal_point__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_point__args__principal_point__idx_shared_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_point__args__pixel__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_point__args__pose__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_point__args__focal_and_extra__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_point__args__point__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_principal_point_fixed_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__simple_radial_split_fixed_pose_fixed_principal_point_fixed_point__args__focal_and_extra__idx_shared_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_principal_point_fixed_point__args__pose__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pose__idx_shared_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__sensor_from_rig__data_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__focal_and_extra__data_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *facs__pinhole_split_fixed_focal__args__pose__idx_shared_;
  float *facs__pinhole_split_fixed_focal__args__sensor_from_rig__data_;
  SharedIndex
      *facs__pinhole_split_fixed_focal__args__principal_point__idx_shared_;
  SharedIndex *facs__pinhole_split_fixed_focal__args__point__idx_shared_;
  float *facs__pinhole_split_fixed_focal__args__pixel__data_;
  float *facs__pinhole_split_fixed_focal__args__focal__data_;
  SharedIndex
      *facs__pinhole_split_fixed_principal_point__args__pose__idx_shared_;
  float
      *facs__pinhole_split_fixed_principal_point__args__sensor_from_rig__data_;
  SharedIndex
      *facs__pinhole_split_fixed_principal_point__args__focal__idx_shared_;
  SharedIndex
      *facs__pinhole_split_fixed_principal_point__args__point__idx_shared_;
  float *facs__pinhole_split_fixed_principal_point__args__pixel__data_;
  float
      *facs__pinhole_split_fixed_principal_point__args__principal_point__data_;
  float
      *facs__pinhole_split_fixed_pose_fixed_focal__args__sensor_from_rig__data_;
  SharedIndex *
      facs__pinhole_split_fixed_pose_fixed_focal__args__principal_point__idx_shared_;
  SharedIndex
      *facs__pinhole_split_fixed_pose_fixed_focal__args__point__idx_shared_;
  float *facs__pinhole_split_fixed_pose_fixed_focal__args__pixel__data_;
  float *facs__pinhole_split_fixed_pose_fixed_focal__args__pose__data_;
  float *facs__pinhole_split_fixed_pose_fixed_focal__args__focal__data_;
  float *
      facs__pinhole_split_fixed_pose_fixed_principal_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__pinhole_split_fixed_pose_fixed_principal_point__args__focal__idx_shared_;
  SharedIndex *
      facs__pinhole_split_fixed_pose_fixed_principal_point__args__point__idx_shared_;
  float
      *facs__pinhole_split_fixed_pose_fixed_principal_point__args__pixel__data_;
  float
      *facs__pinhole_split_fixed_pose_fixed_principal_point__args__pose__data_;
  float *
      facs__pinhole_split_fixed_pose_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__pinhole_split_fixed_focal_fixed_principal_point__args__pose__idx_shared_;
  float *
      facs__pinhole_split_fixed_focal_fixed_principal_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__pinhole_split_fixed_focal_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__pinhole_split_fixed_focal_fixed_principal_point__args__pixel__data_;
  float *
      facs__pinhole_split_fixed_focal_fixed_principal_point__args__focal__data_;
  float *
      facs__pinhole_split_fixed_focal_fixed_principal_point__args__principal_point__data_;
  SharedIndex
      *facs__pinhole_split_fixed_focal_fixed_point__args__pose__idx_shared_;
  float *
      facs__pinhole_split_fixed_focal_fixed_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__pinhole_split_fixed_focal_fixed_point__args__principal_point__idx_shared_;
  float *facs__pinhole_split_fixed_focal_fixed_point__args__pixel__data_;
  float *facs__pinhole_split_fixed_focal_fixed_point__args__focal__data_;
  float *facs__pinhole_split_fixed_focal_fixed_point__args__point__data_;
  SharedIndex *
      facs__pinhole_split_fixed_principal_point_fixed_point__args__pose__idx_shared_;
  float *
      facs__pinhole_split_fixed_principal_point_fixed_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__pinhole_split_fixed_principal_point_fixed_point__args__focal__idx_shared_;
  float *
      facs__pinhole_split_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__pinhole_split_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__pinhole_split_fixed_principal_point_fixed_point__args__point__data_;
  float *
      facs__pinhole_split_fixed_pose_fixed_focal_fixed_principal_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__pinhole_split_fixed_pose_fixed_focal_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__pinhole_split_fixed_pose_fixed_focal_fixed_principal_point__args__pixel__data_;
  float *
      facs__pinhole_split_fixed_pose_fixed_focal_fixed_principal_point__args__pose__data_;
  float *
      facs__pinhole_split_fixed_pose_fixed_focal_fixed_principal_point__args__focal__data_;
  float *
      facs__pinhole_split_fixed_pose_fixed_focal_fixed_principal_point__args__principal_point__data_;
  float *
      facs__pinhole_split_fixed_pose_fixed_focal_fixed_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__pinhole_split_fixed_pose_fixed_focal_fixed_point__args__principal_point__idx_shared_;
  float *
      facs__pinhole_split_fixed_pose_fixed_focal_fixed_point__args__pixel__data_;
  float *
      facs__pinhole_split_fixed_pose_fixed_focal_fixed_point__args__pose__data_;
  float *
      facs__pinhole_split_fixed_pose_fixed_focal_fixed_point__args__focal__data_;
  float *
      facs__pinhole_split_fixed_pose_fixed_focal_fixed_point__args__point__data_;
  float *
      facs__pinhole_split_fixed_pose_fixed_principal_point_fixed_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__pinhole_split_fixed_pose_fixed_principal_point_fixed_point__args__focal__idx_shared_;
  float *
      facs__pinhole_split_fixed_pose_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__pinhole_split_fixed_pose_fixed_principal_point_fixed_point__args__pose__data_;
  float *
      facs__pinhole_split_fixed_pose_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__pinhole_split_fixed_pose_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *
      facs__pinhole_split_fixed_focal_fixed_principal_point_fixed_point__args__pose__idx_shared_;
  float *
      facs__pinhole_split_fixed_focal_fixed_principal_point_fixed_point__args__sensor_from_rig__data_;
  float *
      facs__pinhole_split_fixed_focal_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__pinhole_split_fixed_focal_fixed_principal_point_fixed_point__args__focal__data_;
  float *
      facs__pinhole_split_fixed_focal_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__pinhole_split_fixed_focal_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_focal_and_extra__args__pose__idx_shared_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra__args__sensor_from_rig__data_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_focal_and_extra__args__principal_point__idx_shared_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_focal_and_extra__args__point__idx_shared_;
  float *facs__opencv_fisheye_split_fixed_focal_and_extra__args__pixel__data_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra__args__focal_and_extra__data_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_principal_point__args__pose__idx_shared_;
  float *
      facs__opencv_fisheye_split_fixed_principal_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_principal_point__args__focal_and_extra__idx_shared_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_principal_point__args__point__idx_shared_;
  float *facs__opencv_fisheye_split_fixed_principal_point__args__pixel__data_;
  float *
      facs__opencv_fisheye_split_fixed_principal_point__args__principal_point__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra__args__sensor_from_rig__data_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra__args__principal_point__idx_shared_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra__args__point__idx_shared_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra__args__pixel__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra__args__pose__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra__args__focal_and_extra__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_principal_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_pose_fixed_principal_point__args__focal_and_extra__idx_shared_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_pose_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_principal_point__args__pixel__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_principal_point__args__pose__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point__args__pose__idx_shared_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point__args__pixel__data_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point__args__focal_and_extra__data_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_point__args__pose__idx_shared_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_point__args__principal_point__idx_shared_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_point__args__pixel__data_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_point__args__focal_and_extra__data_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_point__args__point__data_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_principal_point_fixed_point__args__pose__idx_shared_;
  float *
      facs__opencv_fisheye_split_fixed_principal_point_fixed_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_principal_point_fixed_point__args__focal_and_extra__idx_shared_;
  float *
      facs__opencv_fisheye_split_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__opencv_fisheye_split_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__opencv_fisheye_split_fixed_principal_point_fixed_point__args__point__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__pixel__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__pose__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__focal_and_extra__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__principal_point__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_point__args__principal_point__idx_shared_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_point__args__pixel__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_point__args__pose__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_point__args__focal_and_extra__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_point__args__point__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_point__args__sensor_from_rig__data_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_point__args__focal_and_extra__idx_shared_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_point__args__pose__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pose__idx_shared_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__sensor_from_rig__data_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__focal_and_extra__data_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *
      facs__full_opencv_split_fixed_focal_and_extra_fixed_principal_point__args__pose__idx_shared_;
  float *
      facs__full_opencv_split_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__data_;
  float *
      facs__full_opencv_split_fixed_focal_and_extra_fixed_principal_point__args__focal_and_extra__data_;
  float *
      facs__full_opencv_split_fixed_focal_and_extra_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__full_opencv_split_fixed_focal_and_extra_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__full_opencv_split_fixed_focal_and_extra_fixed_principal_point__args__pixel__data_;
  SharedIndex *
      facs__full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__data_;
  float *
      facs__full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__pose__data_;
  float *
      facs__full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__focal_and_extra__data_;
  float *
      facs__full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__principal_point__data_;
  float *
      facs__full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__pixel__data_;
  SharedIndex *facs__simple_radial_rig__args__pose__idx_shared_;
  SharedIndex *facs__simple_radial_rig__args__sensor_from_rig__idx_shared_;
  SharedIndex *facs__simple_radial_rig__args__calib__idx_shared_;
  SharedIndex *facs__simple_radial_rig__args__point__idx_shared_;
  float *facs__simple_radial_rig__args__pixel__data_;
  SharedIndex *facs__simple_radial_rig_fixed_point__args__pose__idx_shared_;
  SharedIndex
      *facs__simple_radial_rig_fixed_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *facs__simple_radial_rig_fixed_point__args__calib__idx_shared_;
  float *facs__simple_radial_rig_fixed_point__args__pixel__data_;
  float *facs__simple_radial_rig_fixed_point__args__point__data_;
  SharedIndex
      *facs__simple_radial_rig_fixed_pose__args__sensor_from_rig__idx_shared_;
  SharedIndex *facs__simple_radial_rig_fixed_pose__args__calib__idx_shared_;
  SharedIndex *facs__simple_radial_rig_fixed_pose__args__point__idx_shared_;
  float *facs__simple_radial_rig_fixed_pose__args__pixel__data_;
  float *facs__simple_radial_rig_fixed_pose__args__pose__data_;
  SharedIndex *
      facs__simple_radial_rig_fixed_pose_fixed_point__args__sensor_from_rig__idx_shared_;
  SharedIndex
      *facs__simple_radial_rig_fixed_pose_fixed_point__args__calib__idx_shared_;
  float *facs__simple_radial_rig_fixed_pose_fixed_point__args__pixel__data_;
  float *facs__simple_radial_rig_fixed_pose_fixed_point__args__pose__data_;
  float *facs__simple_radial_rig_fixed_pose_fixed_point__args__point__data_;
  SharedIndex *facs__pinhole_rig__args__pose__idx_shared_;
  SharedIndex *facs__pinhole_rig__args__sensor_from_rig__idx_shared_;
  SharedIndex *facs__pinhole_rig__args__calib__idx_shared_;
  SharedIndex *facs__pinhole_rig__args__point__idx_shared_;
  float *facs__pinhole_rig__args__pixel__data_;
  SharedIndex *facs__pinhole_rig_fixed_point__args__pose__idx_shared_;
  SharedIndex
      *facs__pinhole_rig_fixed_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *facs__pinhole_rig_fixed_point__args__calib__idx_shared_;
  float *facs__pinhole_rig_fixed_point__args__pixel__data_;
  float *facs__pinhole_rig_fixed_point__args__point__data_;
  SharedIndex *facs__pinhole_rig_fixed_pose__args__sensor_from_rig__idx_shared_;
  SharedIndex *facs__pinhole_rig_fixed_pose__args__calib__idx_shared_;
  SharedIndex *facs__pinhole_rig_fixed_pose__args__point__idx_shared_;
  float *facs__pinhole_rig_fixed_pose__args__pixel__data_;
  float *facs__pinhole_rig_fixed_pose__args__pose__data_;
  SharedIndex *
      facs__pinhole_rig_fixed_pose_fixed_point__args__sensor_from_rig__idx_shared_;
  SharedIndex
      *facs__pinhole_rig_fixed_pose_fixed_point__args__calib__idx_shared_;
  float *facs__pinhole_rig_fixed_pose_fixed_point__args__pixel__data_;
  float *facs__pinhole_rig_fixed_pose_fixed_point__args__pose__data_;
  float *facs__pinhole_rig_fixed_pose_fixed_point__args__point__data_;
  SharedIndex *facs__opencv_fisheye_rig__args__pose__idx_shared_;
  SharedIndex *facs__opencv_fisheye_rig__args__sensor_from_rig__idx_shared_;
  SharedIndex *facs__opencv_fisheye_rig__args__calib__idx_shared_;
  SharedIndex *facs__opencv_fisheye_rig__args__point__idx_shared_;
  float *facs__opencv_fisheye_rig__args__pixel__data_;
  SharedIndex *facs__opencv_fisheye_rig_fixed_point__args__pose__idx_shared_;
  SharedIndex
      *facs__opencv_fisheye_rig_fixed_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *facs__opencv_fisheye_rig_fixed_point__args__calib__idx_shared_;
  float *facs__opencv_fisheye_rig_fixed_point__args__pixel__data_;
  float *facs__opencv_fisheye_rig_fixed_point__args__point__data_;
  SharedIndex
      *facs__opencv_fisheye_rig_fixed_pose__args__sensor_from_rig__idx_shared_;
  SharedIndex *facs__opencv_fisheye_rig_fixed_pose__args__calib__idx_shared_;
  SharedIndex *facs__opencv_fisheye_rig_fixed_pose__args__point__idx_shared_;
  float *facs__opencv_fisheye_rig_fixed_pose__args__pixel__data_;
  float *facs__opencv_fisheye_rig_fixed_pose__args__pose__data_;
  SharedIndex *
      facs__opencv_fisheye_rig_fixed_pose_fixed_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__opencv_fisheye_rig_fixed_pose_fixed_point__args__calib__idx_shared_;
  float *facs__opencv_fisheye_rig_fixed_pose_fixed_point__args__pixel__data_;
  float *facs__opencv_fisheye_rig_fixed_pose_fixed_point__args__pose__data_;
  float *facs__opencv_fisheye_rig_fixed_pose_fixed_point__args__point__data_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_principal_point__args__pose__idx_shared_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_principal_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_principal_point__args__focal_and_extra__idx_shared_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_principal_point__args__point__idx_shared_;
  float
      *facs__simple_radial_rig_split_fixed_principal_point__args__pixel__data_;
  float *
      facs__simple_radial_rig_split_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_principal_point_fixed_point__args__pose__idx_shared_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_principal_point_fixed_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_principal_point_fixed_point__args__focal_and_extra__idx_shared_;
  float *
      facs__simple_radial_rig_split_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__simple_radial_rig_split_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__simple_radial_rig_split_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point__args__focal_and_extra__idx_shared_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point__args__pixel__data_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point__args__pose__data_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__focal_and_extra__idx_shared_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__pose__data_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point__args__pose__idx_shared_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point__args__pixel__data_;
  float *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point__args__focal_and_extra__data_;
  float *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pose__idx_shared_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__sensor_from_rig__idx_shared_;
  float *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__focal_and_extra__data_;
  float *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__pixel__data_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__pose__data_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__focal_and_extra__data_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__sensor_from_rig__idx_shared_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pose__data_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__focal_and_extra__data_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex
      *facs__pinhole_rig_split_fixed_principal_point__args__pose__idx_shared_;
  SharedIndex *
      facs__pinhole_rig_split_fixed_principal_point__args__sensor_from_rig__idx_shared_;
  SharedIndex
      *facs__pinhole_rig_split_fixed_principal_point__args__focal__idx_shared_;
  SharedIndex
      *facs__pinhole_rig_split_fixed_principal_point__args__point__idx_shared_;
  float *facs__pinhole_rig_split_fixed_principal_point__args__pixel__data_;
  float *
      facs__pinhole_rig_split_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__pinhole_rig_split_fixed_principal_point_fixed_point__args__pose__idx_shared_;
  SharedIndex *
      facs__pinhole_rig_split_fixed_principal_point_fixed_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__pinhole_rig_split_fixed_principal_point_fixed_point__args__focal__idx_shared_;
  float *
      facs__pinhole_rig_split_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__pinhole_rig_split_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__pinhole_rig_split_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point__args__focal__idx_shared_;
  SharedIndex *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point__args__pixel__data_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point__args__pose__data_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__focal__idx_shared_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__pose__data_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point__args__pose__idx_shared_;
  SharedIndex *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point__args__pixel__data_;
  float *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point__args__focal__data_;
  float *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point_fixed_point__args__pose__idx_shared_;
  SharedIndex *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point_fixed_point__args__sensor_from_rig__idx_shared_;
  float *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point_fixed_point__args__focal__data_;
  float *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point__args__pixel__data_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point__args__pose__data_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point__args__focal__data_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_fixed_point__args__sensor_from_rig__idx_shared_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_fixed_point__args__pose__data_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_fixed_point__args__focal__data_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_principal_point__args__pose__idx_shared_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_principal_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_principal_point__args__focal_and_extra__idx_shared_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_principal_point__args__point__idx_shared_;
  float
      *facs__opencv_fisheye_rig_split_fixed_principal_point__args__pixel__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_principal_point_fixed_point__args__pose__idx_shared_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_principal_point_fixed_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_principal_point_fixed_point__args__focal_and_extra__idx_shared_;
  float *
      facs__opencv_fisheye_rig_split_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point__args__focal_and_extra__idx_shared_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point__args__pixel__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point__args__pose__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__focal_and_extra__idx_shared_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__pose__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point__args__pose__idx_shared_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point__args__pixel__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point__args__focal_and_extra__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pose__idx_shared_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__sensor_from_rig__idx_shared_;
  float *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__focal_and_extra__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__pixel__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__pose__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__focal_and_extra__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__sensor_from_rig__idx_shared_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pose__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__focal_and_extra__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point__args__pose__idx_shared_;
  SharedIndex *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point__args__pixel__data_;
  float *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point__args__focal_and_extra__data_;
  float *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pose__idx_shared_;
  SharedIndex *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__sensor_from_rig__idx_shared_;
  float *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__focal_and_extra__data_;
  float *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__point__data_;
  SharedIndex *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__idx_shared_;
  SharedIndex *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__point__idx_shared_;
  float *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__pixel__data_;
  float *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__pose__data_;
  float *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__focal_and_extra__data_;
  float *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__principal_point__data_;
  SharedIndex *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__sensor_from_rig__idx_shared_;
  float *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pixel__data_;
  float *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pose__data_;
  float *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__focal_and_extra__data_;
  float *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__principal_point__data_;
  float *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__point__data_;
  float *marker__scratch_inout_;
  float *facs__simple_radial__res_;
  float *facs__simple_radial_fixed_pose__res_;
  float *facs__simple_radial_fixed_point__res_;
  float *facs__simple_radial_fixed_pose_fixed_point__res_;
  float *facs__pinhole__res_;
  float *facs__pinhole_fixed_pose__res_;
  float *facs__pinhole_fixed_point__res_;
  float *facs__pinhole_fixed_pose_fixed_point__res_;
  float *facs__opencv_fisheye__res_;
  float *facs__opencv_fisheye_fixed_pose__res_;
  float *facs__opencv_fisheye_fixed_point__res_;
  float *facs__opencv_fisheye_fixed_pose_fixed_point__res_;
  float *facs__simple_radial_split_fixed_focal_and_extra__res_;
  float *facs__simple_radial_split_fixed_principal_point__res_;
  float *facs__simple_radial_split_fixed_pose_fixed_focal_and_extra__res_;
  float *facs__simple_radial_split_fixed_pose_fixed_principal_point__res_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point__res_;
  float *facs__simple_radial_split_fixed_focal_and_extra_fixed_point__res_;
  float *facs__simple_radial_split_fixed_principal_point_fixed_point__res_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__res_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_point__res_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_principal_point_fixed_point__res_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__res_;
  float *facs__pinhole_split_fixed_focal__res_;
  float *facs__pinhole_split_fixed_principal_point__res_;
  float *facs__pinhole_split_fixed_pose_fixed_focal__res_;
  float *facs__pinhole_split_fixed_pose_fixed_principal_point__res_;
  float *facs__pinhole_split_fixed_focal_fixed_principal_point__res_;
  float *facs__pinhole_split_fixed_focal_fixed_point__res_;
  float *facs__pinhole_split_fixed_principal_point_fixed_point__res_;
  float *facs__pinhole_split_fixed_pose_fixed_focal_fixed_principal_point__res_;
  float *facs__pinhole_split_fixed_pose_fixed_focal_fixed_point__res_;
  float *facs__pinhole_split_fixed_pose_fixed_principal_point_fixed_point__res_;
  float
      *facs__pinhole_split_fixed_focal_fixed_principal_point_fixed_point__res_;
  float *facs__opencv_fisheye_split_fixed_focal_and_extra__res_;
  float *facs__opencv_fisheye_split_fixed_principal_point__res_;
  float *facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra__res_;
  float *facs__opencv_fisheye_split_fixed_pose_fixed_principal_point__res_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point__res_;
  float *facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_point__res_;
  float *facs__opencv_fisheye_split_fixed_principal_point_fixed_point__res_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__res_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_point__res_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_point__res_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__res_;
  float *
      facs__full_opencv_split_fixed_focal_and_extra_fixed_principal_point__res_;
  float *
      facs__full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__res_;
  float *facs__simple_radial_rig__res_;
  float *facs__simple_radial_rig_fixed_point__res_;
  float *facs__simple_radial_rig_fixed_pose__res_;
  float *facs__simple_radial_rig_fixed_pose_fixed_point__res_;
  float *facs__pinhole_rig__res_;
  float *facs__pinhole_rig_fixed_point__res_;
  float *facs__pinhole_rig_fixed_pose__res_;
  float *facs__pinhole_rig_fixed_pose_fixed_point__res_;
  float *facs__opencv_fisheye_rig__res_;
  float *facs__opencv_fisheye_rig_fixed_point__res_;
  float *facs__opencv_fisheye_rig_fixed_pose__res_;
  float *facs__opencv_fisheye_rig_fixed_pose_fixed_point__res_;
  float *facs__simple_radial_rig_split_fixed_principal_point__res_;
  float *facs__simple_radial_rig_split_fixed_principal_point_fixed_point__res_;
  float *facs__simple_radial_rig_split_fixed_pose_fixed_principal_point__res_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point_fixed_point__res_;
  float *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point__res_;
  float *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__res_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__res_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__res_;
  float *facs__pinhole_rig_split_fixed_principal_point__res_;
  float *facs__pinhole_rig_split_fixed_principal_point_fixed_point__res_;
  float *facs__pinhole_rig_split_fixed_pose_fixed_principal_point__res_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point_fixed_point__res_;
  float *facs__pinhole_rig_split_fixed_focal_fixed_principal_point__res_;
  float *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point_fixed_point__res_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point__res_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_fixed_point__res_;
  float *facs__opencv_fisheye_rig_split_fixed_principal_point__res_;
  float *facs__opencv_fisheye_rig_split_fixed_principal_point_fixed_point__res_;
  float *facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point__res_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_fixed_point__res_;
  float *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point__res_;
  float *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__res_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__res_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__res_;
  float *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point__res_;
  float *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__res_;
  float *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__res_;
  float *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__res_;
  float *facs__simple_radial__args__pose__jac_;
  float *facs__simple_radial__args__calib__jac_;
  float *facs__simple_radial__args__point__jac_;
  float *facs__simple_radial_fixed_pose__args__calib__jac_;
  float *facs__simple_radial_fixed_pose__args__point__jac_;
  float *facs__simple_radial_fixed_point__args__pose__jac_;
  float *facs__simple_radial_fixed_point__args__calib__jac_;
  float *facs__simple_radial_fixed_pose_fixed_point__args__calib__jac_;
  float *facs__pinhole__args__pose__jac_;
  float *facs__pinhole__args__calib__jac_;
  float *facs__pinhole__args__point__jac_;
  float *facs__pinhole_fixed_pose__args__calib__jac_;
  float *facs__pinhole_fixed_pose__args__point__jac_;
  float *facs__pinhole_fixed_point__args__pose__jac_;
  float *facs__pinhole_fixed_point__args__calib__jac_;
  float *facs__pinhole_fixed_pose_fixed_point__args__calib__jac_;
  float *facs__opencv_fisheye__args__pose__jac_;
  float *facs__opencv_fisheye__args__calib__jac_;
  float *facs__opencv_fisheye__args__point__jac_;
  float *facs__opencv_fisheye_fixed_pose__args__calib__jac_;
  float *facs__opencv_fisheye_fixed_pose__args__point__jac_;
  float *facs__opencv_fisheye_fixed_point__args__pose__jac_;
  float *facs__opencv_fisheye_fixed_point__args__calib__jac_;
  float *facs__opencv_fisheye_fixed_pose_fixed_point__args__calib__jac_;
  float *facs__simple_radial_split_fixed_focal_and_extra__args__pose__jac_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra__args__principal_point__jac_;
  float *facs__simple_radial_split_fixed_focal_and_extra__args__point__jac_;
  float *facs__simple_radial_split_fixed_principal_point__args__pose__jac_;
  float *
      facs__simple_radial_split_fixed_principal_point__args__focal_and_extra__jac_;
  float *facs__simple_radial_split_fixed_principal_point__args__point__jac_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra__args__principal_point__jac_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra__args__point__jac_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_principal_point__args__focal_and_extra__jac_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_principal_point__args__point__jac_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point__args__pose__jac_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point__args__point__jac_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_point__args__pose__jac_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_point__args__principal_point__jac_;
  float *
      facs__simple_radial_split_fixed_principal_point_fixed_point__args__pose__jac_;
  float *
      facs__simple_radial_split_fixed_principal_point_fixed_point__args__focal_and_extra__jac_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__point__jac_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_point__args__principal_point__jac_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_principal_point_fixed_point__args__focal_and_extra__jac_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pose__jac_;
  float *facs__pinhole_split_fixed_focal__args__pose__jac_;
  float *facs__pinhole_split_fixed_focal__args__principal_point__jac_;
  float *facs__pinhole_split_fixed_focal__args__point__jac_;
  float *facs__pinhole_split_fixed_principal_point__args__pose__jac_;
  float *facs__pinhole_split_fixed_principal_point__args__focal__jac_;
  float *facs__pinhole_split_fixed_principal_point__args__point__jac_;
  float
      *facs__pinhole_split_fixed_pose_fixed_focal__args__principal_point__jac_;
  float *facs__pinhole_split_fixed_pose_fixed_focal__args__point__jac_;
  float
      *facs__pinhole_split_fixed_pose_fixed_principal_point__args__focal__jac_;
  float
      *facs__pinhole_split_fixed_pose_fixed_principal_point__args__point__jac_;
  float
      *facs__pinhole_split_fixed_focal_fixed_principal_point__args__pose__jac_;
  float
      *facs__pinhole_split_fixed_focal_fixed_principal_point__args__point__jac_;
  float *facs__pinhole_split_fixed_focal_fixed_point__args__pose__jac_;
  float
      *facs__pinhole_split_fixed_focal_fixed_point__args__principal_point__jac_;
  float
      *facs__pinhole_split_fixed_principal_point_fixed_point__args__pose__jac_;
  float
      *facs__pinhole_split_fixed_principal_point_fixed_point__args__focal__jac_;
  float *
      facs__pinhole_split_fixed_pose_fixed_focal_fixed_principal_point__args__point__jac_;
  float *
      facs__pinhole_split_fixed_pose_fixed_focal_fixed_point__args__principal_point__jac_;
  float *
      facs__pinhole_split_fixed_pose_fixed_principal_point_fixed_point__args__focal__jac_;
  float *
      facs__pinhole_split_fixed_focal_fixed_principal_point_fixed_point__args__pose__jac_;
  float *facs__opencv_fisheye_split_fixed_focal_and_extra__args__pose__jac_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra__args__principal_point__jac_;
  float *facs__opencv_fisheye_split_fixed_focal_and_extra__args__point__jac_;
  float *facs__opencv_fisheye_split_fixed_principal_point__args__pose__jac_;
  float *
      facs__opencv_fisheye_split_fixed_principal_point__args__focal_and_extra__jac_;
  float *facs__opencv_fisheye_split_fixed_principal_point__args__point__jac_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra__args__principal_point__jac_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra__args__point__jac_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_principal_point__args__focal_and_extra__jac_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_principal_point__args__point__jac_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point__args__pose__jac_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point__args__point__jac_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_point__args__pose__jac_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_point__args__principal_point__jac_;
  float *
      facs__opencv_fisheye_split_fixed_principal_point_fixed_point__args__pose__jac_;
  float *
      facs__opencv_fisheye_split_fixed_principal_point_fixed_point__args__focal_and_extra__jac_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__point__jac_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_point__args__principal_point__jac_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_point__args__focal_and_extra__jac_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pose__jac_;
  float *
      facs__full_opencv_split_fixed_focal_and_extra_fixed_principal_point__args__pose__jac_;
  float *
      facs__full_opencv_split_fixed_focal_and_extra_fixed_principal_point__args__point__jac_;
  float *
      facs__full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__point__jac_;
  float *facs__simple_radial_rig__args__pose__jac_;
  float *facs__simple_radial_rig__args__sensor_from_rig__jac_;
  float *facs__simple_radial_rig__args__calib__jac_;
  float *facs__simple_radial_rig__args__point__jac_;
  float *facs__simple_radial_rig_fixed_point__args__pose__jac_;
  float *facs__simple_radial_rig_fixed_point__args__sensor_from_rig__jac_;
  float *facs__simple_radial_rig_fixed_point__args__calib__jac_;
  float *facs__simple_radial_rig_fixed_pose__args__sensor_from_rig__jac_;
  float *facs__simple_radial_rig_fixed_pose__args__calib__jac_;
  float *facs__simple_radial_rig_fixed_pose__args__point__jac_;
  float *
      facs__simple_radial_rig_fixed_pose_fixed_point__args__sensor_from_rig__jac_;
  float *facs__simple_radial_rig_fixed_pose_fixed_point__args__calib__jac_;
  float *facs__pinhole_rig__args__pose__jac_;
  float *facs__pinhole_rig__args__sensor_from_rig__jac_;
  float *facs__pinhole_rig__args__calib__jac_;
  float *facs__pinhole_rig__args__point__jac_;
  float *facs__pinhole_rig_fixed_point__args__pose__jac_;
  float *facs__pinhole_rig_fixed_point__args__sensor_from_rig__jac_;
  float *facs__pinhole_rig_fixed_point__args__calib__jac_;
  float *facs__pinhole_rig_fixed_pose__args__sensor_from_rig__jac_;
  float *facs__pinhole_rig_fixed_pose__args__calib__jac_;
  float *facs__pinhole_rig_fixed_pose__args__point__jac_;
  float *facs__pinhole_rig_fixed_pose_fixed_point__args__sensor_from_rig__jac_;
  float *facs__pinhole_rig_fixed_pose_fixed_point__args__calib__jac_;
  float *facs__opencv_fisheye_rig__args__pose__jac_;
  float *facs__opencv_fisheye_rig__args__sensor_from_rig__jac_;
  float *facs__opencv_fisheye_rig__args__calib__jac_;
  float *facs__opencv_fisheye_rig__args__point__jac_;
  float *facs__opencv_fisheye_rig_fixed_point__args__pose__jac_;
  float *facs__opencv_fisheye_rig_fixed_point__args__sensor_from_rig__jac_;
  float *facs__opencv_fisheye_rig_fixed_point__args__calib__jac_;
  float *facs__opencv_fisheye_rig_fixed_pose__args__sensor_from_rig__jac_;
  float *facs__opencv_fisheye_rig_fixed_pose__args__calib__jac_;
  float *facs__opencv_fisheye_rig_fixed_pose__args__point__jac_;
  float *
      facs__opencv_fisheye_rig_fixed_pose_fixed_point__args__sensor_from_rig__jac_;
  float *facs__opencv_fisheye_rig_fixed_pose_fixed_point__args__calib__jac_;
  float *facs__simple_radial_rig_split_fixed_principal_point__args__pose__jac_;
  float *
      facs__simple_radial_rig_split_fixed_principal_point__args__sensor_from_rig__jac_;
  float *
      facs__simple_radial_rig_split_fixed_principal_point__args__focal_and_extra__jac_;
  float *facs__simple_radial_rig_split_fixed_principal_point__args__point__jac_;
  float *
      facs__simple_radial_rig_split_fixed_principal_point_fixed_point__args__pose__jac_;
  float *
      facs__simple_radial_rig_split_fixed_principal_point_fixed_point__args__sensor_from_rig__jac_;
  float *
      facs__simple_radial_rig_split_fixed_principal_point_fixed_point__args__focal_and_extra__jac_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point__args__sensor_from_rig__jac_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point__args__focal_and_extra__jac_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point__args__point__jac_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__sensor_from_rig__jac_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__focal_and_extra__jac_;
  float *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point__args__pose__jac_;
  float *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__jac_;
  float *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point__args__point__jac_;
  float *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pose__jac_;
  float *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__sensor_from_rig__jac_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__jac_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__point__jac_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__sensor_from_rig__jac_;
  float *facs__pinhole_rig_split_fixed_principal_point__args__pose__jac_;
  float *
      facs__pinhole_rig_split_fixed_principal_point__args__sensor_from_rig__jac_;
  float *facs__pinhole_rig_split_fixed_principal_point__args__focal__jac_;
  float *facs__pinhole_rig_split_fixed_principal_point__args__point__jac_;
  float *
      facs__pinhole_rig_split_fixed_principal_point_fixed_point__args__pose__jac_;
  float *
      facs__pinhole_rig_split_fixed_principal_point_fixed_point__args__sensor_from_rig__jac_;
  float *
      facs__pinhole_rig_split_fixed_principal_point_fixed_point__args__focal__jac_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point__args__sensor_from_rig__jac_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point__args__focal__jac_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point__args__point__jac_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__sensor_from_rig__jac_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__focal__jac_;
  float *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point__args__pose__jac_;
  float *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point__args__sensor_from_rig__jac_;
  float *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point__args__point__jac_;
  float *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point_fixed_point__args__pose__jac_;
  float *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point_fixed_point__args__sensor_from_rig__jac_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point__args__sensor_from_rig__jac_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point__args__point__jac_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_fixed_point__args__sensor_from_rig__jac_;
  float *facs__opencv_fisheye_rig_split_fixed_principal_point__args__pose__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_principal_point__args__sensor_from_rig__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_principal_point__args__focal_and_extra__jac_;
  float
      *facs__opencv_fisheye_rig_split_fixed_principal_point__args__point__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_principal_point_fixed_point__args__pose__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_principal_point_fixed_point__args__sensor_from_rig__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_principal_point_fixed_point__args__focal_and_extra__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point__args__sensor_from_rig__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point__args__focal_and_extra__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point__args__point__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__sensor_from_rig__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_fixed_point__args__focal_and_extra__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point__args__pose__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point__args__point__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pose__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__sensor_from_rig__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__point__jac_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__sensor_from_rig__jac_;
  float *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point__args__pose__jac_;
  float *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__jac_;
  float *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point__args__point__jac_;
  float *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__pose__jac_;
  float *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__sensor_from_rig__jac_;
  float *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__sensor_from_rig__jac_;
  float *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__args__point__jac_;
  float *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__args__sensor_from_rig__jac_;
  float *nodes__FullOpenCVPose__z_;
  float *nodes__FullOpenCVPose__z_end__;
  float *nodes__FullOpenCVSensorFromRig__z_;
  float *nodes__FullOpenCVSensorFromRig__z_end__;
  float *nodes__OpenCVFisheyeCalib__z_;
  float *nodes__OpenCVFisheyeCalib__z_end__;
  float *nodes__OpenCVFisheyeFocalAndExtra__z_;
  float *nodes__OpenCVFisheyeFocalAndExtra__z_end__;
  float *nodes__OpenCVFisheyePose__z_;
  float *nodes__OpenCVFisheyePose__z_end__;
  float *nodes__OpenCVFisheyePrincipalPoint__z_;
  float *nodes__OpenCVFisheyePrincipalPoint__z_end__;
  float *nodes__OpenCVFisheyeSensorFromRig__z_;
  float *nodes__OpenCVFisheyeSensorFromRig__z_end__;
  float *nodes__PinholeCalib__z_;
  float *nodes__PinholeCalib__z_end__;
  float *nodes__PinholeFocal__z_;
  float *nodes__PinholeFocal__z_end__;
  float *nodes__PinholePose__z_;
  float *nodes__PinholePose__z_end__;
  float *nodes__PinholePrincipalPoint__z_;
  float *nodes__PinholePrincipalPoint__z_end__;
  float *nodes__PinholeSensorFromRig__z_;
  float *nodes__PinholeSensorFromRig__z_end__;
  float *nodes__Point__z_;
  float *nodes__Point__z_end__;
  float *nodes__SimpleRadialCalib__z_;
  float *nodes__SimpleRadialCalib__z_end__;
  float *nodes__SimpleRadialFocalAndExtra__z_;
  float *nodes__SimpleRadialFocalAndExtra__z_end__;
  float *nodes__SimpleRadialPose__z_;
  float *nodes__SimpleRadialPose__z_end__;
  float *nodes__SimpleRadialPrincipalPoint__z_;
  float *nodes__SimpleRadialPrincipalPoint__z_end__;
  float *nodes__SimpleRadialSensorFromRig__z_;
  float *nodes__SimpleRadialSensorFromRig__z_end__;
  float *nodes__FullOpenCVPose__p_;
  float *nodes__FullOpenCVPose__p_end__;
  float *nodes__FullOpenCVSensorFromRig__p_;
  float *nodes__FullOpenCVSensorFromRig__p_end__;
  float *nodes__OpenCVFisheyeCalib__p_;
  float *nodes__OpenCVFisheyeCalib__p_end__;
  float *nodes__OpenCVFisheyeFocalAndExtra__p_;
  float *nodes__OpenCVFisheyeFocalAndExtra__p_end__;
  float *nodes__OpenCVFisheyePose__p_;
  float *nodes__OpenCVFisheyePose__p_end__;
  float *nodes__OpenCVFisheyePrincipalPoint__p_;
  float *nodes__OpenCVFisheyePrincipalPoint__p_end__;
  float *nodes__OpenCVFisheyeSensorFromRig__p_;
  float *nodes__OpenCVFisheyeSensorFromRig__p_end__;
  float *nodes__PinholeCalib__p_;
  float *nodes__PinholeCalib__p_end__;
  float *nodes__PinholeFocal__p_;
  float *nodes__PinholeFocal__p_end__;
  float *nodes__PinholePose__p_;
  float *nodes__PinholePose__p_end__;
  float *nodes__PinholePrincipalPoint__p_;
  float *nodes__PinholePrincipalPoint__p_end__;
  float *nodes__PinholeSensorFromRig__p_;
  float *nodes__PinholeSensorFromRig__p_end__;
  float *nodes__Point__p_;
  float *nodes__Point__p_end__;
  float *nodes__SimpleRadialCalib__p_;
  float *nodes__SimpleRadialCalib__p_end__;
  float *nodes__SimpleRadialFocalAndExtra__p_;
  float *nodes__SimpleRadialFocalAndExtra__p_end__;
  float *nodes__SimpleRadialPose__p_;
  float *nodes__SimpleRadialPose__p_end__;
  float *nodes__SimpleRadialPrincipalPoint__p_;
  float *nodes__SimpleRadialPrincipalPoint__p_end__;
  float *nodes__SimpleRadialSensorFromRig__p_;
  float *nodes__SimpleRadialSensorFromRig__p_end__;
  float *nodes__FullOpenCVPose__step_;
  float *nodes__FullOpenCVPose__step_end__;
  float *nodes__FullOpenCVSensorFromRig__step_;
  float *nodes__FullOpenCVSensorFromRig__step_end__;
  float *nodes__OpenCVFisheyeCalib__step_;
  float *nodes__OpenCVFisheyeCalib__step_end__;
  float *nodes__OpenCVFisheyeFocalAndExtra__step_;
  float *nodes__OpenCVFisheyeFocalAndExtra__step_end__;
  float *nodes__OpenCVFisheyePose__step_;
  float *nodes__OpenCVFisheyePose__step_end__;
  float *nodes__OpenCVFisheyePrincipalPoint__step_;
  float *nodes__OpenCVFisheyePrincipalPoint__step_end__;
  float *nodes__OpenCVFisheyeSensorFromRig__step_;
  float *nodes__OpenCVFisheyeSensorFromRig__step_end__;
  float *nodes__PinholeCalib__step_;
  float *nodes__PinholeCalib__step_end__;
  float *nodes__PinholeFocal__step_;
  float *nodes__PinholeFocal__step_end__;
  float *nodes__PinholePose__step_;
  float *nodes__PinholePose__step_end__;
  float *nodes__PinholePrincipalPoint__step_;
  float *nodes__PinholePrincipalPoint__step_end__;
  float *nodes__PinholeSensorFromRig__step_;
  float *nodes__PinholeSensorFromRig__step_end__;
  float *nodes__Point__step_;
  float *nodes__Point__step_end__;
  float *nodes__SimpleRadialCalib__step_;
  float *nodes__SimpleRadialCalib__step_end__;
  float *nodes__SimpleRadialFocalAndExtra__step_;
  float *nodes__SimpleRadialFocalAndExtra__step_end__;
  float *nodes__SimpleRadialPose__step_;
  float *nodes__SimpleRadialPose__step_end__;
  float *nodes__SimpleRadialPrincipalPoint__step_;
  float *nodes__SimpleRadialPrincipalPoint__step_end__;
  float *nodes__SimpleRadialSensorFromRig__step_;
  float *nodes__SimpleRadialSensorFromRig__step_end__;
  float *marker__w_start_;
  float *nodes__FullOpenCVPose__w_;
  float *nodes__FullOpenCVSensorFromRig__w_;
  float *nodes__OpenCVFisheyeCalib__w_;
  float *nodes__OpenCVFisheyeFocalAndExtra__w_;
  float *nodes__OpenCVFisheyePose__w_;
  float *nodes__OpenCVFisheyePrincipalPoint__w_;
  float *nodes__OpenCVFisheyeSensorFromRig__w_;
  float *nodes__PinholeCalib__w_;
  float *nodes__PinholeFocal__w_;
  float *nodes__PinholePose__w_;
  float *nodes__PinholePrincipalPoint__w_;
  float *nodes__PinholeSensorFromRig__w_;
  float *nodes__Point__w_;
  float *nodes__SimpleRadialCalib__w_;
  float *nodes__SimpleRadialFocalAndExtra__w_;
  float *nodes__SimpleRadialPose__w_;
  float *nodes__SimpleRadialPrincipalPoint__w_;
  float *nodes__SimpleRadialSensorFromRig__w_;
  float *marker__w_end_;
  float *marker__r_0_start_;
  float *nodes__FullOpenCVPose__r_0_;
  float *nodes__FullOpenCVSensorFromRig__r_0_;
  float *nodes__OpenCVFisheyeCalib__r_0_;
  float *nodes__OpenCVFisheyeFocalAndExtra__r_0_;
  float *nodes__OpenCVFisheyePose__r_0_;
  float *nodes__OpenCVFisheyePrincipalPoint__r_0_;
  float *nodes__OpenCVFisheyeSensorFromRig__r_0_;
  float *nodes__PinholeCalib__r_0_;
  float *nodes__PinholeFocal__r_0_;
  float *nodes__PinholePose__r_0_;
  float *nodes__PinholePrincipalPoint__r_0_;
  float *nodes__PinholeSensorFromRig__r_0_;
  float *nodes__Point__r_0_;
  float *nodes__SimpleRadialCalib__r_0_;
  float *nodes__SimpleRadialFocalAndExtra__r_0_;
  float *nodes__SimpleRadialPose__r_0_;
  float *nodes__SimpleRadialPrincipalPoint__r_0_;
  float *nodes__SimpleRadialSensorFromRig__r_0_;
  float *marker__r_0_end_;
  float *marker__r_k_start_;
  float *nodes__FullOpenCVPose__r_k_;
  float *nodes__FullOpenCVSensorFromRig__r_k_;
  float *nodes__OpenCVFisheyeCalib__r_k_;
  float *nodes__OpenCVFisheyeFocalAndExtra__r_k_;
  float *nodes__OpenCVFisheyePose__r_k_;
  float *nodes__OpenCVFisheyePrincipalPoint__r_k_;
  float *nodes__OpenCVFisheyeSensorFromRig__r_k_;
  float *nodes__PinholeCalib__r_k_;
  float *nodes__PinholeFocal__r_k_;
  float *nodes__PinholePose__r_k_;
  float *nodes__PinholePrincipalPoint__r_k_;
  float *nodes__PinholeSensorFromRig__r_k_;
  float *nodes__Point__r_k_;
  float *nodes__SimpleRadialCalib__r_k_;
  float *nodes__SimpleRadialFocalAndExtra__r_k_;
  float *nodes__SimpleRadialPose__r_k_;
  float *nodes__SimpleRadialPrincipalPoint__r_k_;
  float *nodes__SimpleRadialSensorFromRig__r_k_;
  float *marker__r_k_end_;
  float *marker__Mp_start_;
  float *nodes__FullOpenCVPose__Mp_;
  float *nodes__FullOpenCVSensorFromRig__Mp_;
  float *nodes__OpenCVFisheyeCalib__Mp_;
  float *nodes__OpenCVFisheyeFocalAndExtra__Mp_;
  float *nodes__OpenCVFisheyePose__Mp_;
  float *nodes__OpenCVFisheyePrincipalPoint__Mp_;
  float *nodes__OpenCVFisheyeSensorFromRig__Mp_;
  float *nodes__PinholeCalib__Mp_;
  float *nodes__PinholeFocal__Mp_;
  float *nodes__PinholePose__Mp_;
  float *nodes__PinholePrincipalPoint__Mp_;
  float *nodes__PinholeSensorFromRig__Mp_;
  float *nodes__Point__Mp_;
  float *nodes__SimpleRadialCalib__Mp_;
  float *nodes__SimpleRadialFocalAndExtra__Mp_;
  float *nodes__SimpleRadialPose__Mp_;
  float *nodes__SimpleRadialPrincipalPoint__Mp_;
  float *nodes__SimpleRadialSensorFromRig__Mp_;
  float *marker__Mp_end_;
  float *marker__precond_start_;
  float *nodes__FullOpenCVPose__precond_diag_;
  float *nodes__FullOpenCVPose__precond_tril_;
  float *nodes__FullOpenCVSensorFromRig__precond_diag_;
  float *nodes__FullOpenCVSensorFromRig__precond_tril_;
  float *nodes__OpenCVFisheyeCalib__precond_diag_;
  float *nodes__OpenCVFisheyeCalib__precond_tril_;
  float *nodes__OpenCVFisheyeFocalAndExtra__precond_diag_;
  float *nodes__OpenCVFisheyeFocalAndExtra__precond_tril_;
  float *nodes__OpenCVFisheyePose__precond_diag_;
  float *nodes__OpenCVFisheyePose__precond_tril_;
  float *nodes__OpenCVFisheyePrincipalPoint__precond_diag_;
  float *nodes__OpenCVFisheyePrincipalPoint__precond_tril_;
  float *nodes__OpenCVFisheyeSensorFromRig__precond_diag_;
  float *nodes__OpenCVFisheyeSensorFromRig__precond_tril_;
  float *nodes__PinholeCalib__precond_diag_;
  float *nodes__PinholeCalib__precond_tril_;
  float *nodes__PinholeFocal__precond_diag_;
  float *nodes__PinholeFocal__precond_tril_;
  float *nodes__PinholePose__precond_diag_;
  float *nodes__PinholePose__precond_tril_;
  float *nodes__PinholePrincipalPoint__precond_diag_;
  float *nodes__PinholePrincipalPoint__precond_tril_;
  float *nodes__PinholeSensorFromRig__precond_diag_;
  float *nodes__PinholeSensorFromRig__precond_tril_;
  float *nodes__Point__precond_diag_;
  float *nodes__Point__precond_tril_;
  float *nodes__SimpleRadialCalib__precond_diag_;
  float *nodes__SimpleRadialCalib__precond_tril_;
  float *nodes__SimpleRadialFocalAndExtra__precond_diag_;
  float *nodes__SimpleRadialFocalAndExtra__precond_tril_;
  float *nodes__SimpleRadialPose__precond_diag_;
  float *nodes__SimpleRadialPose__precond_tril_;
  float *nodes__SimpleRadialPrincipalPoint__precond_diag_;
  float *nodes__SimpleRadialPrincipalPoint__precond_tril_;
  float *nodes__SimpleRadialSensorFromRig__precond_diag_;
  float *nodes__SimpleRadialSensorFromRig__precond_tril_;
  float *marker__precond_end_;
  float *marker__jp_start_;
  float *facs__simple_radial__jp_;
  float *facs__simple_radial_fixed_pose__jp_;
  float *facs__simple_radial_fixed_point__jp_;
  float *facs__simple_radial_fixed_pose_fixed_point__jp_;
  float *facs__pinhole__jp_;
  float *facs__pinhole_fixed_pose__jp_;
  float *facs__pinhole_fixed_point__jp_;
  float *facs__pinhole_fixed_pose_fixed_point__jp_;
  float *facs__opencv_fisheye__jp_;
  float *facs__opencv_fisheye_fixed_pose__jp_;
  float *facs__opencv_fisheye_fixed_point__jp_;
  float *facs__opencv_fisheye_fixed_pose_fixed_point__jp_;
  float *facs__simple_radial_split_fixed_focal_and_extra__jp_;
  float *facs__simple_radial_split_fixed_principal_point__jp_;
  float *facs__simple_radial_split_fixed_pose_fixed_focal_and_extra__jp_;
  float *facs__simple_radial_split_fixed_pose_fixed_principal_point__jp_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point__jp_;
  float *facs__simple_radial_split_fixed_focal_and_extra_fixed_point__jp_;
  float *facs__simple_radial_split_fixed_principal_point_fixed_point__jp_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__jp_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_point__jp_;
  float *
      facs__simple_radial_split_fixed_pose_fixed_principal_point_fixed_point__jp_;
  float *
      facs__simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__jp_;
  float *facs__pinhole_split_fixed_focal__jp_;
  float *facs__pinhole_split_fixed_principal_point__jp_;
  float *facs__pinhole_split_fixed_pose_fixed_focal__jp_;
  float *facs__pinhole_split_fixed_pose_fixed_principal_point__jp_;
  float *facs__pinhole_split_fixed_focal_fixed_principal_point__jp_;
  float *facs__pinhole_split_fixed_focal_fixed_point__jp_;
  float *facs__pinhole_split_fixed_principal_point_fixed_point__jp_;
  float *facs__pinhole_split_fixed_pose_fixed_focal_fixed_principal_point__jp_;
  float *facs__pinhole_split_fixed_pose_fixed_focal_fixed_point__jp_;
  float *facs__pinhole_split_fixed_pose_fixed_principal_point_fixed_point__jp_;
  float *facs__pinhole_split_fixed_focal_fixed_principal_point_fixed_point__jp_;
  float *facs__opencv_fisheye_split_fixed_focal_and_extra__jp_;
  float *facs__opencv_fisheye_split_fixed_principal_point__jp_;
  float *facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra__jp_;
  float *facs__opencv_fisheye_split_fixed_pose_fixed_principal_point__jp_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point__jp_;
  float *facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_point__jp_;
  float *facs__opencv_fisheye_split_fixed_principal_point_fixed_point__jp_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__jp_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_focal_and_extra_fixed_point__jp_;
  float *
      facs__opencv_fisheye_split_fixed_pose_fixed_principal_point_fixed_point__jp_;
  float *
      facs__opencv_fisheye_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__jp_;
  float
      *facs__full_opencv_split_fixed_focal_and_extra_fixed_principal_point__jp_;
  float *
      facs__full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__jp_;
  float *facs__simple_radial_rig__jp_;
  float *facs__simple_radial_rig_fixed_point__jp_;
  float *facs__simple_radial_rig_fixed_pose__jp_;
  float *facs__simple_radial_rig_fixed_pose_fixed_point__jp_;
  float *facs__pinhole_rig__jp_;
  float *facs__pinhole_rig_fixed_point__jp_;
  float *facs__pinhole_rig_fixed_pose__jp_;
  float *facs__pinhole_rig_fixed_pose_fixed_point__jp_;
  float *facs__opencv_fisheye_rig__jp_;
  float *facs__opencv_fisheye_rig_fixed_point__jp_;
  float *facs__opencv_fisheye_rig_fixed_pose__jp_;
  float *facs__opencv_fisheye_rig_fixed_pose_fixed_point__jp_;
  float *facs__simple_radial_rig_split_fixed_principal_point__jp_;
  float *facs__simple_radial_rig_split_fixed_principal_point_fixed_point__jp_;
  float *facs__simple_radial_rig_split_fixed_pose_fixed_principal_point__jp_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_principal_point_fixed_point__jp_;
  float *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point__jp_;
  float *
      facs__simple_radial_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__jp_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__jp_;
  float *
      facs__simple_radial_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__jp_;
  float *facs__pinhole_rig_split_fixed_principal_point__jp_;
  float *facs__pinhole_rig_split_fixed_principal_point_fixed_point__jp_;
  float *facs__pinhole_rig_split_fixed_pose_fixed_principal_point__jp_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_principal_point_fixed_point__jp_;
  float *facs__pinhole_rig_split_fixed_focal_fixed_principal_point__jp_;
  float *
      facs__pinhole_rig_split_fixed_focal_fixed_principal_point_fixed_point__jp_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point__jp_;
  float *
      facs__pinhole_rig_split_fixed_pose_fixed_focal_fixed_principal_point_fixed_point__jp_;
  float *facs__opencv_fisheye_rig_split_fixed_principal_point__jp_;
  float *facs__opencv_fisheye_rig_split_fixed_principal_point_fixed_point__jp_;
  float *facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point__jp_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_principal_point_fixed_point__jp_;
  float *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point__jp_;
  float *
      facs__opencv_fisheye_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__jp_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__jp_;
  float *
      facs__opencv_fisheye_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__jp_;
  float *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point__jp_;
  float *
      facs__full_opencv_rig_split_fixed_focal_and_extra_fixed_principal_point_fixed_point__jp_;
  float *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point__jp_;
  float *
      facs__full_opencv_rig_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_fixed_point__jp_;
  float *marker__jp_end_;
  float *solver__current_diag_;
  float *solver__alpha_numerator_;
  float *solver__alpha_denominator_;
  float *solver__alpha_;
  float *solver__neg_alpha_;
  float *solver__beta_numerator_;
  float *solver__beta_;
  float *solver__r_0_norm2_tot_;
  float *solver__r_kp1_norm2_tot_;
  float *solver__pred_decrease_tot_;
  float *solver__res_tot_;
};

} // namespace caspar