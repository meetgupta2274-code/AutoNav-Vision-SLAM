# AutoNav Vision SLAM — Architecture

Author: Meet Gupta

This document explains how the system works, from one camera frame to a planned
path. Version 1 (the college project, kept in `legacy/`) detected people and ran
A* on an image grid. Version 2 is a real **monocular visual SLAM** system: it
estimates the camera pose (position + orientation) in every frame and builds a
3‑D map of the scene from ORB features.

---

## 1. Big picture

```
 camera / video / dataset
          │  BGR frame + timestamp
          ▼
 ┌─────────────────┐   boxes of people, cars...   ┌───────────────────────────┐
 │ YOLO11 + ByteTrack├──────────────┬───────────▶│ dynamic mask (no features │
 └─────────────────┘              │             │ on moving objects)        │
                                  │             └────────────┬──────────────┘
                                  │                          ▼
                                  │   ┌─────────────────────────────────────────┐
                                  │   │ ORB SLAM                                │
                                  │   │  ORB features → initialise (E / H)      │
                                  │   │  → track (motion model, PnP)            │
                                  │   │  → keyframes → local mapping + BA       │
                                  │   └──────────────┬──────────────────────────┘
                                  │                  │ camera pose, 3-D map points
                                  ▼                  ▼
                       ┌────────────────────┐  ┌──────────────────────────────┐
                       │ localise people in │  │ top-down occupancy grid       │
                       │ the map (depth of  │  │ (obstacles / free / unknown)  │
                       │ ground at feet)    │  └──────────────┬───────────────┘
                       └─────────┬──────────┘                 │
                                 └──────────────┬─────────────┘
                                                ▼
                                  ┌───────────────────────────┐
                                  │ goal selection + A* path  │
                                  │ from the real camera pose │
                                  └─────────────┬─────────────┘
                                                ▼
                     overlay JPEG (MJPEG) · telemetry (WebSocket 10 Hz) · map (WebSocket 2 Hz)
                                                ▼
                              React dashboard: video · 3-D map · grid · telemetry
```

Everything above runs in one background thread (`autonav/pipeline/runner.py`).
The FastAPI server only reads the latest results from a shared, lock-protected
state, so slow processing never blocks the API.

## 2. Folder layout

```
backend/
  autonav/
    slam/            the SLAM core (no web or YOLO code in here)
      camera.py        pinhole model + lens distortion, profiles from YAML
      features.py      ORB extraction spread evenly over the image
      matching.py      brute-force (ratio test) and search-by-projection
      geometry.py      poses, projection, triangulation, epipolar, Umeyama
      frame.py         one frame: keypoints, descriptors, pose
      map.py           map points, keyframes, covisibility
      initializer.py   two-view start (Essential matrix or Homography)
      optimizer.py     pose-only optimisation + bundle adjustment
      local_mapping.py new points, culling, fusion, local BA
      system.py        tracking state machine; the public SlamSystem API
    perception/      YOLO detector, dynamic mask, 3-D localisation of people
    planning/        occupancy grid, A*, target scoring (Navigator)
    pipeline/        frame sources + the processing thread
    viz/             overlay drawing
    sim/             synthetic textured room with exact ground truth
    api/             FastAPI app and request schemas
    config.py        typed settings (YAML + environment variables)
  config/            default.yaml and camera profiles (config/cameras/*.yaml)
  scripts/           calibrate, render, run offline, evaluate, download dataset
  tests/             pytest suite (unit tests + end-to-end SLAM test)
frontend/            React + Vite + Tailwind + three.js dashboard
legacy/              version 1 code and notebook, unchanged
```

## 3. Conventions

* **Pose**: `T_cw` is a 4×4 matrix that maps world points into the camera
  frame: `x_c = R_cw · x_w + t_cw`. The camera centre is `−R_cwᵀ t_cw`.
* **Frames**: OpenCV camera frame (x right, y **down**, z forward). The world
  frame is the camera frame of the first keyframe.
* **Scale**: a single camera cannot measure distance. After initialisation the
  map is scaled so that the median depth of the first points is **1 map unit**.
  All distances in the UI are in map units. To compare with ground truth, the
  trajectory is aligned with a similarity transform (rotation, translation, scale).

## 4. The SLAM, step by step

### 4.1 Features (`features.py`)
ORB (FAST corners + rotated BRIEF, 32-byte binary descriptors) on an 8-level
image pyramid (scale 1.2). We detect 3× more corners than needed and keep the
strongest ones **per 40×40 px cell**, so features cover the whole image. Low
texture? The FAST threshold drops from 20 to 7 automatically. Each keypoint
has a level `o`, and its position uncertainty is σ² = 1.2^(2o).

### 4.2 Initialisation (`initializer.py`)
Depth needs motion. The first good frame becomes the reference. For each later
frame:
1. match descriptors (nearest neighbour, ratio test 0.8);
2. fit an **Essential matrix** (general 3-D scene) and a **Homography**
   (flat scene / pure rotation) with RANSAC;
3. if the Homography explains ≥ 45 % of the inliers use it, otherwise the
   Essential matrix; decompose it into its candidate poses (4 each);
4. triangulate every candidate; keep points in front of both cameras with low
   reprojection error and some parallax;
5. accept the best candidate only if it is clearly better than the second
   (< 70 %), has ≥ 50 points and ≥ 1° median parallax.

Then: two keyframes are created, bundle adjustment refines them, and the scale
is normalised (median depth = 1). Pure rotation is rejected on purpose: it has
no parallax, so depth would be wrong.

### 4.3 Tracking (`system.py`)
Per frame, in this order:
1. **Motion model**: predict the pose with constant velocity
   (`T_k = V · T_{k−1}`), project the previous frame's map points and search
   for matching keypoints within 15 px (30 px on a second try).
2. If that fails, **match the reference keyframe** by descriptors.
3. If tracking was lost, **relocalise**: match against recent keyframes and solve
   **PnP with RANSAC** (SQPnP), then refine.
4. **Track the local map**: collect the points seen by keyframes that share
   points with this frame (the covisibility graph), project them, match within
   5 px, and optimise the pose again. ≥ 30 inliers = `OK`, otherwise `LOST`.

**Pose optimisation** (`optimizer.optimize_pose`) is Levenberg–Marquardt on the
reprojection error with analytic Jacobians and a **Huber** robust loss. It runs
4 rounds; after each round, matches with χ² > 5.991 (95 %, 2 DoF) are marked as
outliers.

### 4.4 Keyframes
A frame becomes a keyframe when ≥ 3 frames passed and it tracks < 75 % of the
reference keyframe's points, or when 20 frames passed, or immediately when
tracking gets weak (< 40 %).

### 4.5 Local mapping (`local_mapping.py`)
For each new keyframe:
1. register its observations and update each point's representative descriptor
   (the one with the smallest median Hamming distance to the others);
2. **cull** recent points that were rarely found when they should have been
   visible (found/visible < 25 %) or that are seen by ≤ 2 keyframes;
3. **create points**: match unmatched features with the 10 most covisible
   keyframes, keep pairs that satisfy the epipolar constraint, triangulate,
   and check depth, reprojection error and parallax;
4. **fuse duplicates** by projecting the keyframe's points into its neighbours;
5. **local bundle adjustment**: optimise the newest 8 covisible keyframes and
   all their points; other keyframes that see those points are held fixed
   (as is the first keyframe, to anchor the world). Our own LM solver uses the
   **Schur complement**: the point blocks are eliminated, so only a small dense
   system (6 × number of free keyframes) is solved. Observations that are
   still bad afterwards are removed.

### 4.6 A bug worth knowing about (rotation drift)
Multiplying rotation matrices again and again slowly breaks orthonormality.
`invert_pose` uses Rᵀ as the inverse, so the motion model amplified the error
every frame (we saw ~1.5× growth per frame and a 0.6 m error). All pose updates
now go through `scipy` rotations, and the velocity is re-orthonormalised with
an SVD (`geometry.orthonormalize`). There is a unit test for it.

## 5. Semantic part: YOLO in the SLAM

* **Dynamic-object masking**: boxes of people, bikes, cars, animals (with an
  8 px margin) are blanked out of the ORB mask. Moving objects would otherwise
  produce features that move, and the SLAM would think the *world* moved.
* **Tracking IDs**: ByteTrack gives each person a stable ID across frames.
* **3-D position of a person** (`localizer.py`): the person has no map points
  (they were masked), so we take the median depth of map points on the
  ground near their feet (a band centred on the bottom edge of the box) and
  back-project the box centre at that depth.

## 6. Navigation

* **Occupancy grid** (`occupancy.py`): a top-down x–z grid (≤ 100 cells per
  side) over the mapped area. The floor height is estimated as the 95th
  percentile of the points below the camera. Points between the floor (+15 %
  of the camera height) and slightly above the camera are **obstacles**
  (needs ≥ 2 points per cell). Rays from the keyframe that first saw each point
  mark **free** space. Obstacles get a 1-cell safety margin.
* **A\*** (`astar.py`): 8-connected, octile heuristic, no corner cutting.
  Costs: free 1, unknown 2, safety margin 6, obstacle blocked.
* **Goal** (`navigator.py`): a manual goal (click on the grid) or the best
  person, ranked like version 1: `0.6·confidence + 0.3·(short path) + 0.1·(close)`.
  The path starts from the **real SLAM position** of the camera and is drawn on
  the floor in the camera view.

## 7. API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | liveness + pipeline state (used by the Docker health check) |
| GET | `/api/status` | latest telemetry (same as the WebSocket) |
| GET | `/api/video_feed` | MJPEG stream with the overlay |
| GET | `/api/map` | latest map snapshot (points, keyframes, trajectory, grid) |
| GET | `/api/trajectory` | estimated trajectory, TUM format, as a download |
| GET | `/api/cameras`, `/api/datasets` | available camera profiles and data |
| POST | `/api/source` | switch source: `synthetic`, `webcam`, `video`, `images`, `tum` |
| POST | `/api/upload` | upload a video (type + size checked, stored with a random name) |
| POST | `/api/slam/reset` | clear the map |
| POST / DELETE | `/api/navigation/goal` | set / clear a manual goal |
| WS | `/ws/telemetry` | telemetry at 10 Hz |
| WS | `/ws/map` | map snapshot when it changes (≤ 2 Hz) |

Interactive docs: `http://localhost:8000/docs`.

## 8. Configuration

`backend/config/default.yaml`, overridable by environment variables with the
prefix `AUTONAV_` and `__` for nesting, e.g. `AUTONAV_SOURCE__TYPE=webcam`,
`AUTONAV_PERCEPTION__ENABLED=false`, `AUTONAV_LOGGING__JSON_FORMAT=true`.
Another file can be used with `AUTONAV_CONFIG=path/to/file.yaml`.

## 9. Testing and evaluation

* `pytest -m "not slow"` — 27 unit tests: geometry, matching, both optimisers
  (with outliers), initialisation (and refusal of pure rotation), A*, the
  occupancy grid, the person localiser, config and the API (including upload
  validation and path-traversal protection).
* `pytest -m slow` — renders 110 frames of the synthetic room and runs the full
  SLAM; it must stay initialised, never reset, track ≥ 90 % of frames and keep
  ATE below 2 % of the path length.
* `scripts/run_slam.py` + `scripts/evaluate_trajectory.py` — the standard
  metrics (ATE RMSE after Sim(3) alignment, RPE over 1 s) on TUM RGB-D or the
  rendered room.

Measured with `scripts/run_slam.py` on the real **TUM RGB-D freiburg1_xyz**
sequence (798 frames, hand-held, 8.0 m of motion, camera profile `tum_fr1`):

| Metric | Result |
|---|---|
| frames tracked | 796 / 798 (2 for initialisation), 0 resets |
| keyframes / map points | 66 / 3 035 |
| ATE RMSE (Sim(3)-aligned) | **2.5 cm** (0.31 % of the path), max 14 cm |
| RPE over 1 s | 3.6 cm |
| time per frame | median 116 ms, p95 823 ms (keyframes) on a throttled laptop CPU |

For comparison, the published C++ ORB-SLAM reaches about 0.9 cm on this
sequence; it also has loop closure and global BA, which this project does not
have yet. Errors are largest for forward/backward motion, which a single camera
observes less well than sideways motion.

Measured with `scripts/run_slam.py` on the rendered room (300 frames, one full
5.28 m loop): **ATE RMSE 1.0 cm (0.19 % of the path)**, RPE (1 s) 1.1 cm,
297 / 300 frames tracked (the first 3 are initialisation), 20 keyframes,
2 418 map points, no resets, median 49 ms per frame (p95 284 ms, the keyframes).

## 10. Known limitations and next steps

1. **No loop closure** — drift is not corrected when a place is revisited.
   Next step: bag-of-words place recognition (DBoW-style) + pose-graph
   optimisation.
2. **Local mapping runs on the tracking thread** — keyframe frames take longer
   (~250 ms on a laptop CPU vs ~35–60 ms for normal frames). Next step: a
   separate mapping thread like ORB-SLAM, with care for map locking.
3. **Monocular scale** is unknown and slowly drifts; an IMU or a depth camera
   would fix it.
4. **No keyframe culling** — memory grows with the length of the run.
5. The floor model assumes the camera started roughly level.
6. The AR path in the camera view has no occlusion test (it is drawn over
   objects that stand in front of the floor).
7. Python is slower than C++ ORB-SLAM3; the trade-off is that every line is
   readable and explainable.
