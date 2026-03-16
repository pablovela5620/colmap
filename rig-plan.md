# Plan: 6-Camera Rig Reconstruction with ALIKED + LightGlue

## Context

6 synchronized fisheye cameras (dev0–dev5) in a rigid rig, each ~167s at 30fps, 1920x1080. Camera names suggest a head-mounted device:
- dev0: right-eye, dev1: left-front, dev2: left-eye, dev3: right, dev4: left, dev5: right-front

We don't know the inter-camera calibration → **"unknown rig sensor poses"** workflow.

## Key Insight: Rig-Aware Sequential Matching

COLMAP's sequential matcher has `expand_rig_images = true` (default ON). When rigs/frames are configured in the database, it **automatically matches images across cameras at the same and neighboring timesteps** — no need for exhaustive matching or custom scripts.

This means: **configure the rig BEFORE matching**.

Source: `src/colmap/controllers/pairing.h:93-124` — with `overlap=1`, `cam0/frame_0001.png` is matched against all other cameras' `frame_0001.png` (same frame) AND all cameras' `frame_0002.png` (neighboring frame).

## Folder Structure

```
test-rig-colmap/
  images/
    cam0/frame_0001.png ... frame_0167.png    # dev0: right-eye
    cam1/frame_0001.png ... frame_0167.png    # dev1: left-front
    cam2/frame_0001.png ... frame_0167.png    # dev2: left-eye
    cam3/frame_0001.png ... frame_0167.png    # dev3: right
    cam4/frame_0001.png ... frame_0167.png    # dev4: left
    cam5/frame_0001.png ... frame_0167.png    # dev5: right-front
  rig_config.json
  database.db
  sparse_initial/    # First pass: no rig constraints
  sparse_rig/        # Final pass: with rig constraints
```

Frame names match across folders so `rig_configurator` groups them into frames.

## Pipeline

### Step 1: Extract Frames (1fps)

```bash
cd /path/to/test-rig-colmap
for i in 0 1 2 3 4 5; do
  mkdir -p images/cam${i}
  ffmpeg -i videos/video_dev${i}_*.mp4 -vf "fps=1" images/cam${i}/frame_%04d.png
done
```

~167 frames × 6 cameras ≈ **~1000 images** total.

### Step 2: Feature Extraction

```bash
colmap feature_extractor \
  --database_path database.db \
  --image_path images \
  --ImageReader.camera_model OPENCV_FISHEYE \
  --ImageReader.single_camera_per_folder 1 \
  --FeatureExtraction.type ALIKED_N16ROT \
  --AlikedExtraction.max_num_features 2048
```

6 separate camera models, each camera gets its own trivial rig initially.

### Step 3: Create Rig Config + Configure Rig (BEFORE matching)

**`rig_config.json`:**
```json
[
  {
    "cameras": [
      {"image_prefix": "cam0/", "ref_sensor": true},
      {"image_prefix": "cam1/"},
      {"image_prefix": "cam2/"},
      {"image_prefix": "cam3/"},
      {"image_prefix": "cam4/"},
      {"image_prefix": "cam5/"}
    ]
  }
]
```

```bash
colmap rig_configurator \
  --database_path database.db \
  --rig_config_path rig_config.json
```

No `--input_path` yet — just sets up frame groupings (same-name images across cam folders → same frame). Sensor-from-rig poses left unknown.

### Step 4: Sequential Matching (rig-aware)

```bash
colmap sequential_matcher \
  --database_path database.db \
  --FeatureMatching.type ALIKED_LIGHTGLUE \
  --FeatureMatching.rig_verification 1 \
  --SequentialMatching.overlap 5 \
  --SequentialMatching.quadratic_overlap 1
```

With rig configured, `expand_rig_images=true` (default) means each image is matched against:
- All images in the same frame (cross-camera, same timestep)
- All images in neighboring frames (temporal + cross-camera)

This gives both temporal AND cross-camera matches in a single pass.

### Step 5: Initial Reconstruction (incremental mapper, no rig constraints)

```bash
colmap mapper \
  --database_path database.db \
  --image_path images \
  --output_path sparse_initial
```

Standard reconstruction treating cameras independently. Needed so rig_configurator can derive inter-camera extrinsics.

### Step 6: Re-configure Rig (derive extrinsics from reconstruction)

```bash
colmap rig_configurator \
  --database_path database.db \
  --rig_config_path rig_config.json \
  --input_path sparse_initial/0
```

Now with `--input_path`: computes average `sensor_from_rig` transforms from the reconstruction, updates camera calibrations.

### Step 7: Final Reconstruction with Rig Constraints

**Incremental mapper:**
```bash
colmap mapper \
  --database_path database.db \
  --image_path images \
  --output_path sparse_rig \
  --Mapper.ba_refine_sensor_from_rig 1
```

**Global mapper (glomap):**
```bash
KMP_DUPLICATE_LIB_OK=TRUE colmap global_mapper \
  --database_path database.db \
  --image_path images \
  --output_path sparse_rig \
  --GlobalMapper.ba_refine_sensor_from_rig 1 \
  --GlobalMapper.ba_refine_rig_from_world 1
```

Try incremental first (more robust), then glomap for comparison.

### Step 8: Verify

```bash
colmap model_analyzer --path sparse_rig/0
colmap gui --database_path database.db --image_path images --import_path sparse_rig/0
```

## Notes

- `KMP_DUPLICATE_LIB_OK=TRUE` needed for global mapper (dual OpenMP runtime on macOS)
- ALIKED enum values: `ALIKED_N16ROT` (extractor), `ALIKED_LIGHTGLUE` (matcher)
- The ALIKED ONNX model has a bug with dynamic descriptor dimensions — patched in `src/colmap/feature/aliked.cc:152` (falls back to known dims: 128 for n16rot, 64 for n32)
- Video mapping: dev0=cam0 (right-eye), dev1=cam1 (left-front), dev2=cam2 (left-eye), dev3=cam3 (right), dev4=cam4 (left), dev5=cam5 (right-front)
