# Usage:
#   python generate_caspar.py <out_dir> [f32|f64]

import inspect
import sys
from collections.abc import Callable
from itertools import combinations
from pathlib import Path
from typing import Annotated, Any, get_type_hints

# Must be set before importing symforce.symbolic
precision = sys.argv[2] if len(sys.argv) > 2 else "f32"

if precision not in ("f32", "f64"):
    print(f"ERROR: Unknown precision '{precision}'. Expected f32 or f64.")
    sys.exit(1)

import symforce  # noqa: E402

symforce.set_epsilon_to_number(1e-15 if precision == "f64" else 1e-6)

import symforce.symbolic as sf  # noqa: E402
from symforce import typing as T  # noqa: E402
from symforce.caspar import CasparLibrary  # noqa: E402
from symforce.caspar import memory as mem  # noqa: E402
from symforce.caspar.code_generation import factor as _factor_module  # noqa: E402
from symforce.caspar.memory.accessors import Common  # noqa: E402


# ---------------------------------------------------------------------------
# Generator fix: guard the SumStore argument against padding threads.
#
# symforce 0.12.0's `AddSum.write_template`
# (symforce/caspar/memory/accessors.py) closes the
# `if (global_thread_idx < problem_size)` guard and only then emits
#
#     SumStore<float>(out_rTr_local, shared, 0, global_thread_idx < problem_size, r4);
#
# `r4` is a plain register assigned inside the guard, so the padding threads of
# the last block pass an uninitialised value by value.  `SumStore` masks the
# data (`valid ? data : 0`) but only after the argument has been evaluated, so
# every score kernel reads an uninitialised register -- the hazard reported on
# upstream COLMAP PR #4611.  Evaluating the argument conditionally removes the
# read without changing the summed value: inactive threads already contribute
# zero.
#
# The template lives in the symforce wheel, not in this repository, so the fix
# is applied here as a subclass-free method replacement.  That keeps
# regeneration self-contained: an unmodified `symforce==0.12.0` from PyPI plus
# this script reproduce the generated tree byte for byte.
def _add_sum_write_template(self: mem.AddSum, idx: int) -> str:
    """Return the `SumStore` call with every summed argument guarded.

    Args:
        self: The `AddSum` (or `WriteSum`) accessor being written.
        idx: Index of the chunk of the accessor's storage being written.

    Returns:
        The CUDA template text for this chunk.
    """
    common: Common = Common(self, idx)
    guarded_args: str = ", ".join(
        f"(global_thread_idx < problem_size ? {{arg_{i}}} : static_cast<{common.storage_t}>(0))"
        for i in range(common.dim)
    )
    return f"""
    }}}};
    SumStore<{common.storage_t}>({self.name}_local, ({common.SharedT}*)inout_shared, {self.chunk_indices[idx][0]}, global_thread_idx < problem_size, {guarded_args});
    if (global_thread_idx < problem_size) {{{{
    """.strip()


# `WriteSum` inherits `write_template` from `AddSum`, so both are covered.
mem.AddSum.write_template = _add_sum_write_template


# ---------------------------------------------------------------------------
# Generator change: no shared `_local` buffer for the residual sum of factors
# with four tunable nodes.
#
# A factor kernel's static shared memory is its largest accessor buffer
# (`inout_shared`, 16 KB at 1024 threads) plus one SharedIndex array per
# tunable node (8 B x 1024 = 8 KB each) plus, for `AddSum` outputs, a
# `__shared__ float <name>_local[dim]` that only carries the block's sum from
# `SumStore` to `SumFlushFinal`.  With four tunable nodes (pose,
# sensor_from_rig, calib, point: the rig factors that refine intrinsics) the
# score and res_jac_first kernels need 16 KB + 32 KB + 4 B, 4 bytes over the
# 48 KB static limit.  The block size cannot simply shrink: SharedIndices
# groups the indices of every factor in 1024-thread blocks.
#
# For those factors only, `AddSumDirect` reduces exactly as `SumStore` does
# (warp sums into `inout_shared`, then warp 0) and has thread 0 add the block
# total to global memory itself, the one atomicAdd per block that
# `SumFlushFinal` did, so the `_local` buffer goes.  Every other kernel is
# generated as before.
class AddSumDirect(mem.AddSum):
    """`AddSum` whose block total goes straight to global memory."""

    def write_template(self, idx: int) -> str:
        common: Common = Common(self, idx)
        if common.dim != 1:
            raise NotImplementedError("AddSumDirect sums scalars only")
        t = common.storage_t
        return f"""
    }}}};
    {{{{
      auto group = cg::tiled_partition<32>(cg::this_thread_block());
      __syncthreads();
      {t} tot = cg::reduce(group, global_thread_idx < problem_size ? {{arg_0}} : static_cast<{t}>(0), cg::plus<{t}>());
      if (group.thread_rank() == 0) {{{{
        (({common.SharedT}*)inout_shared)[group.meta_group_rank()] = tot;
      }}}}
      __syncthreads();
      if (group.meta_group_rank() == 0) {{{{
        tot = cg::reduce(group, (({common.SharedT}*)inout_shared)[group.thread_rank()], cg::plus<{t}>());
        if (group.thread_rank() == 0) {{{{
          atomicAdd(&{self.name}[{self.chunk_indices[idx][0]}], tot);
        }}}}
      }}}}
    }}}}
    if (global_thread_idx < problem_size) {{{{
    """.strip()

    def pre_calc_code(self) -> str:  # noqa: PLR6301
        return ""

    def post_calc_code(self) -> str:  # noqa: PLR6301
        return ""


_FOUR_TUNABLE_NODES = 4
_factor_make_kernels = _factor_module.Factor.make_kernels


def _make_kernels_shared_budget(self: Any) -> Any:
    """Build a factor's kernels, with AddSumDirect for four tunable nodes."""
    if len(self.node_arg_types) < _FOUR_TUNABLE_NODES:
        return _factor_make_kernels(self)
    _factor_module.AddSum = AddSumDirect
    try:
        return _factor_make_kernels(self)
    finally:
        _factor_module.AddSum = mem.AddSum


_factor_module.Factor.make_kernels = _make_kernels_shared_budget


# Point and ConstPoint are shared across camera models so that different
# camera types can observe the same 3D points in the same node pool.
class Point(sf.V3):
    pass


class ConstPoint(sf.V3):
    pass


class ConstPixel(sf.V2):
    pass


# Calibration node layout:
#
# When both focal_and_extra/focal and principal_point are tunable, they
# are merged into a single V4 Calib node to save one shared-memory slot per
# block.
# This covers 4 variants: BASE, FIXED_POSE, FIXED_POINT, FIXED_POSE_FIXED_POINT.
#
# When at least one group is fixed, split V2 nodes are used (11 variants).
# Total: 4 merged + 11 split = 15 variants per camera model.
#
# Pose and Calib nodes are camera-model-specific to prevent cross-model
# batching.
# Check that generated kernels stay within the 48 KB shared memory limit if
# adding new parameter groups.


# SimpleRadial: params = [f, cx, cy, k]
class SimpleRadialPose(sf.Pose3):
    pass


class ConstSimpleRadialPose(sf.Pose3):
    pass


class SimpleRadialCalib(sf.V4):
    pass  # [f, k, cx, cy]  (merged)


class ConstSimpleRadialCalib(sf.V4):
    pass


class SimpleRadialPrincipalPoint(sf.V2):
    pass  # [cx, cy]  (split: pp tunable)


class ConstSimpleRadialPrincipalPoint(sf.V2):
    pass


class SimpleRadialFocalAndExtra(sf.V2):
    pass  # [f, k]    (split: focal tunable)


class ConstSimpleRadialFocalAndExtra(sf.V2):
    pass


# Pinhole: params = [fx, fy, cx, cy]
class PinholePose(sf.Pose3):
    pass


class ConstPinholePose(sf.Pose3):
    pass


class PinholeCalib(sf.V4):
    pass  # [fx, fy, cx, cy]  (merged)


class ConstPinholeCalib(sf.V4):
    pass


class PinholePrincipalPoint(sf.V2):
    pass  # [cx, cy]  (split: pp tunable)


class ConstPinholePrincipalPoint(sf.V2):
    pass


class PinholeFocal(sf.V2):
    pass  # [fx, fy]  (split: focal tunable)


class ConstPinholeFocal(sf.V2):
    pass


# OpenCVFisheye: camera.params = [fx, fy, cx, cy, k1, k2, k3, k4] (COLMAP's own
# OpenCVFisheyeCameraModel param order, sensor/models.h:554), but Caspar's
# merged Calib node packs [focal_and_extra..., principal_point...], the same
# convention SimpleRadial's merged calib=[f,k,cx,cy] already follows.
# refine_focal_length and refine_extra_params are always refined together (the
# merged focal_and_extra block, enforced in bundle_adjustment_caspar.cc's
# AddFactors), so focal_and_extra = [fx, fy, k1, k2, k3, k4] (6 floats),
# principal_point = [cx, cy] (2 floats), merged calib = [fx, fy, k1, k2, k3,
# k4, cx, cy] (8 floats, NOT camera.params' order).
#
# 8 floats vs Pinhole/SimpleRadial's 4-float merged calib -- double the
# per-factor shared-memory footprint of the existing merged Calib node.  This
# is the same arity as OPENCV (also 2 focal + 2 pp + 4 extra), which is the
# largest model Caspar has been shown to fit; THIN_PRISM_FISHEYE's 12 params
# are the ones that do not fit.  Codegen exits loudly if the 48 KB budget is
# exceeded.
class OpenCVFisheyePose(sf.Pose3):
    pass


class ConstOpenCVFisheyePose(sf.Pose3):
    pass


class OpenCVFisheyeCalib(sf.V8):
    pass  # [fx, fy, k1, k2, k3, k4, cx, cy]  (merged)


class ConstOpenCVFisheyeCalib(sf.V8):
    pass


class OpenCVFisheyePrincipalPoint(sf.V2):
    pass  # [cx, cy]  (split: pp tunable)


class ConstOpenCVFisheyePrincipalPoint(sf.V2):
    pass


class OpenCVFisheyeFocalAndExtra(sf.V6):
    pass  # [fx, fy, k1, k2, k3, k4]  (split: focal+extra tunable)


class ConstOpenCVFisheyeFocalAndExtra(sf.V6):
    pass


# FullOpenCV: camera.params = [fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6]
# (COLMAP's FullOpenCVCameraModel, sensor/models.h).  Twelve parameters: like
# THIN_PRISM_FISHEYE (upstream PR #4657), a merged or split *tunable* calib of
# this size does not fit the 48 KB shared-memory budget, so only the
# fixed-calibration factors are generated, with the calib passed as constant
# sequential data:
#   focal_and_extra = [fx, fy, k1, k2, p1, p2, k3, k4, k5, k6]
#   principal_point = [cx, cy]
# That is the calibrated-rig case (fixed intrinsics, fixed sensor_from_rig,
# variable points, fixed or variable rig poses), which is what a rig with an
# 8-coefficient OpenCV calibration runs.
class FullOpenCVPose(sf.Pose3):
    pass


class ConstFullOpenCVPose(sf.Pose3):
    pass


class ConstFullOpenCVSensorFromRig(sf.Pose3):
    pass


class ConstFullOpenCVPrincipalPoint(sf.V2):
    pass  # [cx, cy]


class ConstFullOpenCVFocalAndExtra(sf.Matrix(10, 1).__class__):
    pass  # [fx, fy, k1, k2, p1, p2, k3, k4, k5, k6]


# Constant sensor-from-rig calibration, stored as ConstantSequential
# (7 floats = 28 B f32 / 56 B f64 loaded from global memory per factor).
# ConstantShared would deduplicate to one slot per unique sensor per block,
# eliminating the per-factor global loads, but Caspar incorrectly counts
# ConstantShared nodes against the 48 KB shared-memory budget even though they
# are never loaded into shared memory.  Switch to ConstantShared once fixed.
# This choice does not affect Jacobian correctness: rig linkage is encoded
# through the shared rig_from_world pose node (same pose index for all sensors
# in a frame), not through sensor_from_rig.
class ConstSimpleRadialSensorFromRig(sf.Pose3):
    pass


class ConstPinholeSensorFromRig(sf.Pose3):
    pass


class ConstOpenCVFisheyeSensorFromRig(sf.Pose3):
    pass


# Tunable sensor_from_rig for the "rig" factors (refine_sensor_from_rig=true):
# one node per non-reference sensor of a rig, shared by every observation of
# that sensor, so the rig extrinsic is refined jointly with poses, points and
# intrinsics.  One type per model, like the Pose nodes, so that factors of
# different models are never batched together.  The reference sensor keeps the
# non-rig factors (identity sensor_from_rig): it fixes the rig's gauge.
class SimpleRadialSensorFromRig(sf.Pose3):
    pass


class PinholeSensorFromRig(sf.Pose3):
    pass


class OpenCVFisheyeSensorFromRig(sf.Pose3):
    pass


class FullOpenCVSensorFromRig(sf.Pose3):
    pass


def _make_variant(
    core_fn: Callable[..., Any],
    name: str,
    base_params: list[str],
    hints: dict[str, Any],
    fixed: dict[str, Any],
    overrides: dict[str, Any] | None = None,
) -> Callable[..., Any]:
    hints = {**hints, **(overrides or {})}
    new_hints = {}
    for p in base_params:
        if p in fixed:
            new_hints[p] = Annotated[fixed[p], mem.ConstantSequential]
        else:
            new_hints[p] = hints[p]

    tunable_params = [p for p in base_params if p not in fixed]
    const_params = [p for p in base_params if p in fixed]
    ordered = tunable_params + const_params

    # Caspar calls factors as fn(**symbolic_args), so the wrapper accepts both
    # positional and keyword arguments.
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        merged = {**dict(zip(ordered, args, strict=False)), **kwargs}
        return core_fn(*[merged[p] for p in base_params])

    wrapper.__name__ = name
    wrapper.__annotations__ = {p: new_hints[p] for p in ordered}
    wrapper.__annotations__["return"] = hints.get("return")
    wrapper.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [
            inspect.Parameter(p, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for p in ordered
        ]
    )
    return wrapper


def register_camera_model(
    caslib: CasparLibrary,
    model_name: str,
    core_fn: Callable[..., Any],
    fixable_params: dict[str, Any],
    must_fix_one_of: set[str] | None = None,
    include_all_fixed: bool = False,
) -> None:
    hints = get_type_hints(core_fn, include_extras=True)
    base_params = list(inspect.signature(core_fn).parameters.keys())
    fixable_items = list(fixable_params.items())

    # include_all_fixed extends the range to N for merged-calib models, where
    # the "all-fixed" subset still has a tunable Calib node.
    max_r = len(fixable_items) + (1 if include_all_fixed else 0)
    for r in range(max_r):
        for combo in combinations(fixable_items, r):
            fixed = dict(combo)

            # Skip split variants where both calib groups are tunable, as those
            # are handled by the merged-calib registration.
            if must_fix_one_of and not any(p in fixed for p in must_fix_one_of):
                continue

            if fixed:
                # Suffix order follows fixable_params definition order to
                # match the C++ dispatch naming.
                suffix = "_".join(
                    f"fixed_{p}" for p, _ in fixable_items if p in fixed
                )
                name = f"{model_name}_{suffix}"
            else:
                name = model_name

            caslib.add_factor(
                _make_variant(core_fn, name, base_params, hints, fixed)
            )


def register_rig_variants(
    caslib: CasparLibrary,
    model_name: str,
    core_fn: Callable[..., Any],
    sensor_from_rig_type: type,
    fixable_params: dict[str, Any],
    calib_fixed_sets: list[tuple[str, ...]],
) -> None:
    """Register the factors with a tunable sensor_from_rig.

    Every combination of {pose, point} fixed/tunable is registered for each
    calibration state in `calib_fixed_sets` (the calib parameters held
    constant: () for a tunable merged calib, ("principal_point",) for focal and
    extra only, both split groups for a calibrated camera).  Names follow
    register_camera_model with "_rig" after the model name, e.g.
    `opencv_fisheye_rig_split_fixed_pose_fixed_principal_point`.
    """
    hints = get_type_hints(core_fn, include_extras=True)
    base_params = list(inspect.signature(core_fn).parameters.keys())
    overrides = {
        "sensor_from_rig": Annotated[sensor_from_rig_type, mem.TunableShared]
    }
    fixable_items = list(fixable_params.items())
    for calib_fixed in calib_fixed_sets:
        for fix_pose in (False, True):
            for fix_point in (False, True):
                fixed_names = set(calib_fixed)
                if fix_pose:
                    fixed_names.add("pose")
                if fix_point:
                    fixed_names.add("point")
                fixed = {p: t for p, t in fixable_items if p in fixed_names}
                suffix = "_".join(
                    f"fixed_{p}" for p, _ in fixable_items if p in fixed
                )
                name = f"{model_name}_{suffix}" if suffix else model_name
                caslib.add_factor(
                    _make_variant(
                        core_fn, name, base_params, hints, fixed, overrides
                    )
                )


# --- Camera models ---

# Merged cores define the canonical projection math reused by split variants.


def simple_radial_core(
    pose: T.Annotated[SimpleRadialPose, mem.TunableShared],
    sensor_from_rig: T.Annotated[
        ConstSimpleRadialSensorFromRig, mem.ConstantSequential
    ],
    calib: T.Annotated[SimpleRadialCalib, mem.TunableShared],  # [f, k, cx, cy]
    point: T.Annotated[Point, mem.TunableShared],
    pixel: T.Annotated[ConstPixel, mem.ConstantSequential],
) -> sf.V2:
    """Reprojection residual for COLMAP's SIMPLE_RADIAL model (sensor/models.h).

    calib = [f, k, cx, cy]: single focal length, one radial distortion
    coefficient, and principal point.
    pose holds rig_from_world; sensor_from_rig is identity for single-camera
    rigs (cam_from_world == rig_from_world in that case).
    """
    cam_T_world = sensor_from_rig * pose  # type: ignore[operator]
    f, k, cx, cy = calib
    point_cam = cam_T_world * point
    depth = point_cam[2]
    p = sf.V2(point_cam[:2]) / (depth + sf.epsilon() * sf.sign_no_zero(depth))
    r = 1 + k * p.squared_norm()
    return f * r * p + sf.V2([cx, cy]) - pixel


def pinhole_core(
    pose: T.Annotated[PinholePose, mem.TunableShared],
    sensor_from_rig: T.Annotated[
        ConstPinholeSensorFromRig, mem.ConstantSequential
    ],
    calib: T.Annotated[PinholeCalib, mem.TunableShared],  # [fx, fy, cx, cy]
    point: T.Annotated[Point, mem.TunableShared],
    pixel: T.Annotated[ConstPixel, mem.ConstantSequential],
) -> sf.V2:
    """Reprojection residual for COLMAP's PINHOLE model (sensor/models.h).

    calib = [fx, fy, cx, cy]: two independent focal lengths and principal point,
    no distortion.
    pose holds rig_from_world; sensor_from_rig is identity for single-camera
    rigs (cam_from_world == rig_from_world in that case).
    """
    cam_T_world = sensor_from_rig * pose  # type: ignore[operator]
    fx, fy, cx, cy = calib
    point_cam = cam_T_world * point
    depth = point_cam[2]
    p = sf.V2(point_cam[:2]) / (depth + sf.epsilon() * sf.sign_no_zero(depth))
    return sf.V2([fx * p[0] + cx, fy * p[1] + cy]) - pixel


def opencv_fisheye_core(
    pose: T.Annotated[OpenCVFisheyePose, mem.TunableShared],
    sensor_from_rig: T.Annotated[
        ConstOpenCVFisheyeSensorFromRig, mem.ConstantSequential
    ],
    # [fx, fy, k1, k2, k3, k4, cx, cy]
    calib: T.Annotated[OpenCVFisheyeCalib, mem.TunableShared],
    point: T.Annotated[Point, mem.TunableShared],
    pixel: T.Annotated[ConstPixel, mem.ConstantSequential],
) -> sf.V2:
    """Reprojection residual for COLMAP's OPENCV_FISHEYE model.

    calib = [fx, fy, k1, k2, k3, k4, cx, cy] (focal_and_extra then
    principal_point, per the merged-calib packing convention -- see
    OpenCVFisheyeCalib's comment above; NOT camera.params'
    [fx, fy, cx, cy, k1, k2, k3, k4] order).

    Mirrors OpenCVFisheyeCameraModel in sensor/models.h, which composes
    BasePerspectiveFisheyeCameraModel::FisheyeFromNormal (models.h:429-438),
    Distortion (models.h:1660-1675) and ImgFromFisheye (models.h:1601-1611):

        r     = |(u, v)|                      # u = X/Z, v = Y/Z
        theta = atan(r)                       # here atan2(|(X, Y)|, Z)
        (uu, vv) = (u, v) * theta / r         # FisheyeFromNormal
        theta2   = uu^2 + vv^2                # already theta^2
        radial   = k1*theta2 + k2*theta2^2 + k3*theta2^3 + k4*theta2^4
        (x, y)   = (uu, vv) * (1 + radial)    # Distortion adds uu*radial
        (X, Y)   = (fx*x + cx, fy*y + cy)     # ImgFromFisheye

    i.e. the Kannala-Brandt polynomial
    theta_d = theta * (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8).

    models.h guards the theta/r division with `if (r > epsilon)`; a branch does
    not survive symbolic codegen, so `Matrix.norm(sf.epsilon())` is used
    instead -- it computes sqrt(r^2 + epsilon), which keeps theta/r finite and
    tends to 1 as r -> 0, the same limit the branch takes.  epsilon is 1e-6 for
    f32 and 1e-15 for f64 (set at module load).

    pose holds rig_from_world; sensor_from_rig is identity for single-camera
    rigs (cam_from_world == rig_from_world in that case).
    """
    cam_T_world = sensor_from_rig * pose
    fx, fy, k1, k2, k3, k4, cx, cy = calib
    point_cam = cam_T_world * point
    # theta from the ray: equal to atan(|XY/Z|) for Z > 0 and continuous through
    # Z = 0, where XY/Z mirrors the point and a rim observation stalls the LM.
    # The ray is normalised first, so the epsilons act on a unit ray, not on
    # metric X^2 + Y^2 and Z: the residual does not depend on the scene scale.
    ray = point_cam / point_cam.norm(sf.epsilon())
    xy = sf.V2(ray[:2])
    rho = xy.norm(sf.epsilon())
    theta = sf.atan2(rho, ray[2], sf.epsilon())
    theta2 = theta * theta
    radial = theta2 * (k1 + theta2 * (k2 + theta2 * (k3 + theta2 * k4)))
    scale = theta * (1 + radial) / rho
    return (
        sf.V2([fx * scale * xy[0] + cx, fy * scale * xy[1] + cy]) - pixel
    )


# Split cores delegate to merged cores to avoid duplicating projection math.


def simple_radial_split_core(
    pose: T.Annotated[SimpleRadialPose, mem.TunableShared],
    sensor_from_rig: T.Annotated[
        ConstSimpleRadialSensorFromRig, mem.ConstantSequential
    ],
    focal_and_extra: T.Annotated[SimpleRadialFocalAndExtra, mem.TunableShared],
    principal_point: T.Annotated[SimpleRadialPrincipalPoint, mem.TunableShared],
    point: T.Annotated[Point, mem.TunableShared],
    pixel: T.Annotated[ConstPixel, mem.ConstantSequential],
) -> sf.V2:
    """Split-calib variant of simple_radial_core.

    For COLMAP's SIMPLE_RADIAL model. Used when focal/extra and principal
    point are tuned independently.
    focal_and_extra = [f, k], principal_point = [cx, cy].
    """
    calib: Any = sf.V4(
        [
            focal_and_extra[0],
            focal_and_extra[1],
            principal_point[0],
            principal_point[1],
        ]
    )
    return simple_radial_core(pose, sensor_from_rig, calib, point, pixel)


def pinhole_split_core(
    pose: T.Annotated[PinholePose, mem.TunableShared],
    sensor_from_rig: T.Annotated[
        ConstPinholeSensorFromRig, mem.ConstantSequential
    ],
    focal: T.Annotated[PinholeFocal, mem.TunableShared],
    principal_point: T.Annotated[PinholePrincipalPoint, mem.TunableShared],
    point: T.Annotated[Point, mem.TunableShared],
    pixel: T.Annotated[ConstPixel, mem.ConstantSequential],
) -> sf.V2:
    """Split-calib variant of pinhole_core for COLMAP's PINHOLE model.

    Used when focal lengths and principal point are tuned independently.
    focal = [fx, fy], principal_point = [cx, cy].
    """
    calib: Any = sf.V4(
        [focal[0], focal[1], principal_point[0], principal_point[1]]
    )
    return pinhole_core(pose, sensor_from_rig, calib, point, pixel)


def opencv_fisheye_split_core(
    pose: T.Annotated[OpenCVFisheyePose, mem.TunableShared],
    sensor_from_rig: T.Annotated[
        ConstOpenCVFisheyeSensorFromRig, mem.ConstantSequential
    ],
    focal_and_extra: T.Annotated[OpenCVFisheyeFocalAndExtra, mem.TunableShared],
    principal_point: T.Annotated[
        OpenCVFisheyePrincipalPoint, mem.TunableShared
    ],
    point: T.Annotated[Point, mem.TunableShared],
    pixel: T.Annotated[ConstPixel, mem.ConstantSequential],
) -> sf.V2:
    """Split-calib variant of opencv_fisheye_core.

    Used whenever refine_principal_point disagrees with
    refine_focal_length/refine_extra_params -- including COLMAP's own default
    (refine_focal_length=True, refine_extra_params=True,
    refine_principal_point=False), and the pre-calibrated rig case
    (everything fixed), which is what a fisheye rig actually runs.
    focal_and_extra = [fx, fy, k1, k2, k3, k4], principal_point = [cx, cy].
    """
    calib = sf.V8(
        [
            focal_and_extra[0],
            focal_and_extra[1],
            focal_and_extra[2],
            focal_and_extra[3],
            focal_and_extra[4],
            focal_and_extra[5],
            principal_point[0],
            principal_point[1],
        ]
    )
    return opencv_fisheye_core(pose, sensor_from_rig, calib, point, pixel)


def full_opencv_project(point_cam, focal_and_extra, principal_point) -> sf.V2:
    """COLMAP FULL_OPENCV projection (FullOpenCVCameraModel, sensor/models.h).

    With (u, v) = (X/Z, Y/Z) and r2 = u^2 + v^2:

        radial = (1 + k1 r2 + k2 r2^2 + k3 r2^3) / (1 + k4 r2 + k5 r2^2 + k6 r2^3)
        x = u * radial + 2 p1 u v + p2 (r2 + 2 u^2)
        y = v * radial + 2 p2 u v + p1 (r2 + 2 v^2)
        (X, Y) = (fx x + cx, fy y + cy)

    i.e. COLMAP's Distortion() adds (du, dv) = (x - u, y - v) to (u, v).
    Bundle adjustment needs only this forward map, so the regions where the
    rational model does not invert play no part.
    """
    fx, fy, k1, k2, p1, p2, k3, k4, k5, k6 = focal_and_extra
    cx, cy = principal_point
    depth = point_cam[2]
    p = sf.V2(point_cam[:2]) / (depth + sf.epsilon() * sf.sign_no_zero(depth))
    u, v = p[0], p[1]
    u2 = u * u
    uv = u * v
    v2 = v * v
    r2 = u2 + v2
    r4 = r2 * r2
    r6 = r4 * r2
    radial = (1 + k1 * r2 + k2 * r4 + k3 * r6) / (1 + k4 * r2 + k5 * r4 + k6 * r6)
    x = u * radial + 2 * p1 * uv + p2 * (r2 + 2 * u2)
    y = v * radial + 2 * p2 * uv + p1 * (r2 + 2 * v2)
    return sf.V2([fx * x + cx, fy * y + cy])


def full_opencv_split_fixed_focal_and_extra_fixed_principal_point(
    pose: T.Annotated[FullOpenCVPose, mem.TunableShared],
    sensor_from_rig: T.Annotated[
        ConstFullOpenCVSensorFromRig, mem.ConstantSequential
    ],
    focal_and_extra: T.Annotated[
        ConstFullOpenCVFocalAndExtra, mem.ConstantSequential
    ],
    principal_point: T.Annotated[
        ConstFullOpenCVPrincipalPoint, mem.ConstantSequential
    ],
    point: T.Annotated[Point, mem.TunableShared],
    pixel: T.Annotated[ConstPixel, mem.ConstantSequential],
) -> sf.V2:
    """FULL_OPENCV fixed-calib pose+point BA residual."""
    cam_T_world = sensor_from_rig * pose
    return (
        full_opencv_project(cam_T_world * point, focal_and_extra, principal_point)
        - pixel
    )


def full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point(
    point: T.Annotated[Point, mem.TunableShared],
    sensor_from_rig: T.Annotated[
        ConstFullOpenCVSensorFromRig, mem.ConstantSequential
    ],
    pose: T.Annotated[ConstFullOpenCVPose, mem.ConstantSequential],
    focal_and_extra: T.Annotated[
        ConstFullOpenCVFocalAndExtra, mem.ConstantSequential
    ],
    principal_point: T.Annotated[
        ConstFullOpenCVPrincipalPoint, mem.ConstantSequential
    ],
    pixel: T.Annotated[ConstPixel, mem.ConstantSequential],
) -> sf.V2:
    """FULL_OPENCV fixed-pose/fixed-calib point BA residual."""
    cam_T_world = sensor_from_rig * pose
    return (
        full_opencv_project(cam_T_world * point, focal_and_extra, principal_point)
        - pixel
    )


def full_opencv_split_core(
    pose: T.Annotated[FullOpenCVPose, mem.TunableShared],
    sensor_from_rig: T.Annotated[
        ConstFullOpenCVSensorFromRig, mem.ConstantSequential
    ],
    focal_and_extra: T.Annotated[
        ConstFullOpenCVFocalAndExtra, mem.ConstantSequential
    ],
    principal_point: T.Annotated[
        ConstFullOpenCVPrincipalPoint, mem.ConstantSequential
    ],
    point: T.Annotated[Point, mem.TunableShared],
    pixel: T.Annotated[ConstPixel, mem.ConstantSequential],
) -> sf.V2:
    """FULL_OPENCV residual, the core of the fixed-calib rig factors."""
    cam_T_world = sensor_from_rig * pose
    return (
        full_opencv_project(cam_T_world * point, focal_and_extra, principal_point)
        - pixel
    )


dtype = mem.DType.DOUBLE if precision == "f64" else mem.DType.FLOAT
caslib = CasparLibrary(name="caspar_lib", dtype=dtype)


# Suffix order defines generated variant names and must match the C++ dispatch
# logic that builds names from BundleAdjustmentOptions.
#
# COLMAP flag mapping:
#   refine_rig_from_world                      -> pose
#   refine_focal_length && refine_extra_params -> focal_and_extra / focal
#   refine_principal_point                     -> principal_point
#   refine_points3D                            -> point
#
# Limitations:
#   - constant_rig_from_world_rotation not supported (needs separate pose
#     rotation/translation sub-nodes)
#   - refine_sensor_from_rig=true uses the rig factors registered at the end
#     (tunable SensorFromRig node); principal point refined alone with a
#     refined rig is not generated, FULL_OPENCV has fixed-calib rig factors only
#   - refine_focal_length != refine_extra_params not supported (observations
#     skipped with a warning because the merged focal_and_extra node
#     cannot be split)
#
# In the non-rig factors sensor_from_rig is constant sequential data. For
# single-camera datasets and reference sensors the host passes identity, making
# it a no-op. For multi-camera rigs it carries the per-sensor extrinsic
# calibration when it is not refined.

FIXABLE_SIMPLE_RADIAL = {
    "pose": ConstSimpleRadialPose,
    "point": ConstPoint,
}

FIXABLE_PINHOLE = {
    "pose": ConstPinholePose,
    "point": ConstPoint,
}

FIXABLE_OPENCV_FISHEYE = {
    "pose": ConstOpenCVFisheyePose,
    "point": ConstPoint,
}

FIXABLE_SIMPLE_RADIAL_SPLIT = {
    "pose": ConstSimpleRadialPose,
    "focal_and_extra": ConstSimpleRadialFocalAndExtra,
    "principal_point": ConstSimpleRadialPrincipalPoint,
    "point": ConstPoint,
}

FIXABLE_PINHOLE_SPLIT = {
    "pose": ConstPinholePose,
    "focal": ConstPinholeFocal,
    "principal_point": ConstPinholePrincipalPoint,
    "point": ConstPoint,
}

FIXABLE_OPENCV_FISHEYE_SPLIT = {
    "pose": ConstOpenCVFisheyePose,
    "focal_and_extra": ConstOpenCVFisheyeFocalAndExtra,
    "principal_point": ConstOpenCVFisheyePrincipalPoint,
    "point": ConstPoint,
}

# Merged: BASE, FIXED_POSE, FIXED_POINT, FIXED_POSE_FIXED_POINT (4 variants).
register_camera_model(
    caslib,
    "simple_radial",
    simple_radial_core,
    FIXABLE_SIMPLE_RADIAL,
    include_all_fixed=True,
)
register_camera_model(
    caslib, "pinhole", pinhole_core, FIXABLE_PINHOLE, include_all_fixed=True
)
register_camera_model(
    caslib,
    "opencv_fisheye",
    opencv_fisheye_core,
    FIXABLE_OPENCV_FISHEYE,
    include_all_fixed=True,
)

# Split: all variants where at least one of
# {focal_and_extra, principal_point} is fixed (11 variants per model).
register_camera_model(
    caslib,
    "simple_radial_split",
    simple_radial_split_core,
    FIXABLE_SIMPLE_RADIAL_SPLIT,
    must_fix_one_of={"focal_and_extra", "principal_point"},
)
register_camera_model(
    caslib,
    "pinhole_split",
    pinhole_split_core,
    FIXABLE_PINHOLE_SPLIT,
    must_fix_one_of={"focal", "principal_point"},
)
register_camera_model(
    caslib,
    "opencv_fisheye_split",
    opencv_fisheye_split_core,
    FIXABLE_OPENCV_FISHEYE_SPLIT,
    must_fix_one_of={"focal_and_extra", "principal_point"},
)

# ---------------------------------------------------------------------------
# Deliberate side effect of regenerating solver.{h,cc}: `initial_score`.
#
# COLMAP 4.2.0 vendors a solver.cc whose `GraphSolver::solve` never assigns
# `SolveResult::initial_score`, while `CasparBundleAdjustmentSummary::Create`
# reads it (src/colmap/estimators/bundle_adjustment_caspar.cc).  The struct is
# default-initialised, so the reported initial score is whatever was on the
# stack.  symforce 0.12.0 emits `result.initial_score = score_best;` right after
# the first residual/Jacobian pass, which fixes that read.
#
# The four regenerated aggregates (solver.{h,cc}, caspar_mappings.{h,cu}) carry
# this change into the built library.  It is wanted, not an accident: keep it in
# mind when comparing initial scores against a stock CASPAR build, where the
# number is meaningless.  Everything else in the regenerated aggregates is the
# OPENCV_FISHEYE wiring added below.
# ---------------------------------------------------------------------------
caslib.add_factor(full_opencv_split_fixed_focal_and_extra_fixed_principal_point)
caslib.add_factor(
    full_opencv_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point
)

# Rig factors (refine_sensor_from_rig=true), registered after every existing
# factor so that the factor-count arguments of the GraphSolver constructor keep
# their order and the rig counts follow them.  Calibration states: the merged
# calib (all intrinsics refined), focal and extra only (COLMAP's default
# refine_principal_point=false) and a calibrated camera.  Principal point only
# is not generated (the adapter fails loudly on it).
register_rig_variants(
    caslib,
    "simple_radial_rig",
    simple_radial_core,
    SimpleRadialSensorFromRig,
    FIXABLE_SIMPLE_RADIAL,
    [()],
)
register_rig_variants(
    caslib,
    "pinhole_rig",
    pinhole_core,
    PinholeSensorFromRig,
    FIXABLE_PINHOLE,
    [()],
)
register_rig_variants(
    caslib,
    "opencv_fisheye_rig",
    opencv_fisheye_core,
    OpenCVFisheyeSensorFromRig,
    FIXABLE_OPENCV_FISHEYE,
    [()],
)
register_rig_variants(
    caslib,
    "simple_radial_rig_split",
    simple_radial_split_core,
    SimpleRadialSensorFromRig,
    FIXABLE_SIMPLE_RADIAL_SPLIT,
    [("principal_point",), ("focal_and_extra", "principal_point")],
)
register_rig_variants(
    caslib,
    "pinhole_rig_split",
    pinhole_split_core,
    PinholeSensorFromRig,
    FIXABLE_PINHOLE_SPLIT,
    [("principal_point",), ("focal", "principal_point")],
)
register_rig_variants(
    caslib,
    "opencv_fisheye_rig_split",
    opencv_fisheye_split_core,
    OpenCVFisheyeSensorFromRig,
    FIXABLE_OPENCV_FISHEYE_SPLIT,
    [("principal_point",), ("focal_and_extra", "principal_point")],
)
register_rig_variants(
    caslib,
    "full_opencv_rig_split",
    full_opencv_split_core,
    FullOpenCVSensorFromRig,
    {
        "pose": ConstFullOpenCVPose,
        "focal_and_extra": ConstFullOpenCVFocalAndExtra,
        "principal_point": ConstFullOpenCVPrincipalPoint,
        "point": ConstPoint,
    },
    [("focal_and_extra", "principal_point")],
)

out_dir = Path(f"{sys.argv[1]}")
print(f"Generating Caspar kernels with precision {precision}: {out_dir}")
caslib.generate(out_dir, use_symlinks=False, python_bindings=False)
