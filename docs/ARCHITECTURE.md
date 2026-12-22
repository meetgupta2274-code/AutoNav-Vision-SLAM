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
      vocabulary.py    ORB bag of visual words + keyframe database (place recognition)
      sim3.py          similarity transforms and the robust Sim3 solver
      pose_graph.py    Sim3 pose-graph optimisation
      loop_closing.py  loop detection, verification and correction
      persistence.py   save a map to one file and load it back
      system.py        tracking state machine; the public SlamSystem API
    perception/      YOLO detector, dynamic mask, 3-D localisation of people
    planning/        occupancy grid, A*, target scoring (Navigator)
    pipeline/        frame sources + the processing thread
    viz/             overlay drawing
    sim/             synthetic textured room with exact ground truth
    storage/         SQLite database (SQLAlchemy): runs, detections, uploads
    api/             FastAPI app and request schemas
    config.py        typed settings (YAML + environment variables)
  config/            default.yaml, camera profiles (cameras/*.yaml), ORB vocabulary (vocabulary/orb_vocab.npz)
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

**Lesson learned (mirrored start).** A homography has a two-fold ambiguity: a
mirrored motion explains the dominant plane as well as the true one, and its
wrong rotation even creates *fake* parallax. Early versions picked it, built a
mirrored first map, and tracking later "snapped" to the truth (a sudden 4x scale
jump). Now candidates from **both** models are scored on **all** matches with the
95 % reprojection bound; only points with real parallax may veto by depth sign;
and if two clearly different motions survive, the system waits for more motion.
On a flat-looking start (TUM fr1_xyz: a desk seen from above) this means waiting
about 4 s; with a 3-D scene and sideways motion it starts in about 0.5 s.
`tests/test_initializer.py` reproduces the bug from rendered frames.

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

### 4.6 Loop closing (`loop_closing.py`)
Small errors add up while the camera moves (**drift**), including the scale,
because a single camera cannot measure it. When the camera comes back to a
place it saw long ago, loop closing removes the accumulated drift:

1. **Recognise the place** (`vocabulary.py`). Every keyframe becomes a
   *bag of visual words*: each ORB descriptor is replaced by its nearest word
   from a 4 096-word vocabulary (k-majority clustering of ORB descriptors,
   trained by `scripts/train_vocabulary.py`, stored in
   `config/vocabulary/orb_vocab.npz`), weighted by TF-IDF. An inverted index
   finds old keyframes that share many words. Candidates must score at least
   as well as the keyframe's own neighbours, must not be recent or covisible,
   and the same place must come back for **3 keyframes in a row**.
2. **Verify the geometry** (`sim3.py`). Map points of the two keyframes are
   matched, and a **Sim3** (rotation, translation *and scale*) that maps the
   drifted side onto the old side is found with RANSAC (3-point Umeyama), then
   refined on the **reprojection error in both keyframes** (like ORB-SLAM's
   `OptimizeSim3`). The refinement matters: a 3-D fit is bent by the large
   depth errors of far points. More matches are then searched by projection;
   at least 40 are needed to accept the loop.
3. **Correct** (`loop_closing.py`, `pose_graph.py`).
   * the current keyframe and its recent neighbours (and their points) are moved by the Sim3;
   * duplicate points of the two visits are merged (keeping the older ones);
   * a **pose-graph optimisation** over all keyframes in Sim3 (7 DoF per
     keyframe) spreads the correction along the whole trajectory. Edges: the
     spanning tree and strong covisibility links (measured before the
     correction) plus the new loop links;
   * every map point is moved with its reference keyframe, then a **global
     bundle adjustment** (10 iterations) polishes poses and points together.

Because frames are stored relative to their keyframe, the whole saved
trajectory follows the correction automatically.

The SLAM also runs one **global BA when the map reaches 5 and 10 keyframes**:
the first map of a single camera is weak (little parallax), and this settles
the early poses before mistakes spread.

### 4.7 A bug worth knowing about (rotation drift)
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
| POST | `/api/stop` | stop processing, release the camera, save the run |
| GET | `/api/devices` | cameras on this computer |
| GET | `/api/runs`, `/api/runs/{id}` | run history |
| GET | `/api/runs/{id}/detections`, `/api/runs/{id}/trajectory` | what a run saw / where it went |
| POST | `/api/runs/{id}/load_map` | load that run's map into the running SLAM |
| DELETE | `/api/runs/{id}` | delete a run with its map and trajectory |

Interactive docs: `http://localhost:8000/docs`.

## 8. Storage: database and saved maps

**Database** (`autonav/storage/db.py`, SQLAlchemy 2, SQLite file `data/autonav.db`
by default; any SQLAlchemy URL such as PostgreSQL works too):

| Table | One row per | Main columns |
|---|---|---|
| `runs` | session (Start → Stop / switch / end of video) | source, camera, start/end, status, frames, tracked frames, keyframes, points, loops, resets, distance, ATE, map file, trajectory file, loaded map |
| `detections` | target seen (at most every 2 s per tracked person) | run, time, track id, label, confidence, x/y/z in the map |
| `uploads` | uploaded video | original name, stored (random) name, size, camera |

The database holds *facts about* runs; big data stays in files. The pipeline
writes a run's numbers every 5 s and on close. Runs still marked "running" at
start-up (after a crash) become "interrupted". SQLite runs in WAL mode so the API
can read while the pipeline writes.

**Saved maps** (`autonav/slam/persistence.py`): keyframes (pose, keypoints,
descriptors, which point each keypoint sees) and map points (position,
descriptor, colour) in one compressed `.npz` (~0.1 MB per keyframe), plus the
camera. Loading checks that the camera matches, rebuilds the observations and the
place-recognition database, and puts the SLAM in LOST. Relocalisation then uses
place recognition (bag of words) to pick candidate keyframes and PnP to find the
pose; a loaded map is never reset automatically.

## 8b. Configuration

`backend/config/default.yaml`, overridable by environment variables with the
prefix `AUTONAV_` and `__` for nesting, e.g. `AUTONAV_SOURCE__TYPE=webcam`,
`AUTONAV_PERCEPTION__ENABLED=false`, `AUTONAV_LOGGING__JSON_FORMAT=true`.
Another file can be used with `AUTONAV_CONFIG=path/to/file.yaml`.

## 9. Testing and evaluation

* `pytest -m "not slow"` — 34 unit tests: geometry, matching, both optimisers
  (with outliers), initialisation (pure rotation refused, mirrored start never
  chosen), Sim3 solver, pose graph, place recognition, A*, the occupancy grid,
  the person localiser, config and the API (upload validation, path traversal).
* `pytest -m slow` — two full runs on rendered images: 110 frames of the room
  (ATE < 2 % of the path) and 1.1 laps of the 40 m corridor (the loop must be
  found, no resets, ATE < 6 cm; it is about 9 cm without loop closing), a map
  save + reload with relocalisation, and a whole run through the API (record,
  save map, load it into a new run, stop, delete).
* `scripts/run_slam.py` + `scripts/evaluate_trajectory.py` — the standard
  metrics (ATE RMSE after Sim(3) alignment, RPE over 1 s) on TUM RGB-D or the
  rendered room.

Measured with `scripts/run_slam.py` (all numbers: ATE RMSE after Sim(3)
alignment, RPE over 1 s; "loop off" = `--no-loop`):

| Sequence | Frames tracked | Loop off: ATE (max) | Loop on: ATE (max) | Loops |
|---|---|---|---|---|
| **TUM fr1_xyz** (real, hand-held, 7.0 m tracked) | 677 / 798 ¹ | 1.05 cm (3.1) | **1.01 cm** (3.4) | 1 |
| Synthetic room (300 frames, 5.3 m) | 296 / 300 | — | **0.57 cm** (5.2) | 0 ² |
| Corridor, side camera (1 000 frames, 40.5 m) | 986 / 1 000 | 9.3 cm (24) | **3.6 cm** (6.5) | 1 |
| Corridor, side camera, "cheap camera" ³ | 986 / 1 000 | 13.2 cm (37) | **3.1 cm** (6.9) | 1 |
| Corridor, forward camera, "cheap camera" ³ | 978 / 1 000 | 15.0 cm (40) | **4.8 cm** (11.2) | 1 |

¹ the first ~4 s are a flat desk: initialisation waits until the motion is unambiguous.
² the room is small: old keyframes stay in view, so tracking never drifts away from them (nothing to close).
³ `--features 600 --noise 8`: fewer features and pixel noise, to force drift.

For comparison, the published C++ ORB-SLAM reaches about 0.9 cm on fr1_xyz.
Normal frames take 20–70 ms on a laptop CPU (depends on the scene and on CPU
throttling); a keyframe adds local BA; a loop correction takes 1.5–10 s.

## 10. Known limitations and next steps

1. **Slow start on flat scenes** — when the first view is mostly one plane, the
   initialisation waits (seconds) until the motion is unambiguous, instead of
   risking a mirrored map. Moving sideways in front of a 3-D scene starts it fast.
2. **Local mapping runs on the tracking thread** — keyframe frames take longer
   (~250 ms on a laptop CPU vs ~35–60 ms for normal frames). Next step: a
   separate mapping thread like ORB-SLAM, with care for map locking.
3. **Monocular scale** is unknown and slowly drifts; an IMU or a depth camera
   would fix it.
4. **No keyframe culling** — memory grows with the length of the run. Loop
   correction (pose graph + global BA) also takes longer as the map grows
   (1.5–10 s for 50–80 keyframes on a laptop CPU, during which tracking waits).
   Next step: run loop correction and global BA in a background thread.
5. The floor model assumes the camera started roughly level.
6. The AR path in the camera view has no occlusion test (it is drawn over
   objects that stand in front of the floor).
7. Python is slower than C++ ORB-SLAM3; the trade-off is that every line is
   readable and explainable.
