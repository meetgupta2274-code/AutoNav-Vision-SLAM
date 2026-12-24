# AutoNav Vision SLAM — Technical Document

| | |
|---|---|
| **Project** | AutoNav Vision SLAM (version 2.0.0) |
| **Author** | Meet Gupta |
| **Repository** | github.com/meetgupta2274-code/AutoNav-Vision-SLAM |
| **Status** | Development complete and tested · **cloud deployment pending** (see [section 13](#13-deployment-status-pending)) |
| **Related** | [README](../README.md) · [End-to-end flow](END_TO_END_FLOW.md) |

---

## Contents

1. [Purpose and scope](#1-purpose-and-scope)
2. [System overview](#2-system-overview)
3. [Repository structure: what every file does](#3-repository-structure-what-every-file-does)
4. [Conventions](#4-conventions)
5. [The SLAM core](#5-the-slam-core)
6. [Semantic perception](#6-semantic-perception)
7. [Navigation](#7-navigation)
8. [REST and WebSocket API](#8-rest-and-websocket-api)
9. [Configuration reference](#9-configuration-reference)
10. [Storage: database and saved maps](#10-storage-database-and-saved-maps)
11. [Testing and evaluation](#11-testing-and-evaluation)
12. [Build, CI/CD and containers](#12-build-cicd-and-containers)
13. [Deployment status (pending)](#13-deployment-status-pending)
14. [Security notes](#14-security-notes)
15. [Known limitations and next steps](#15-known-limitations-and-next-steps)

---

## 1. Purpose and scope

AutoNav Vision SLAM is a **monocular visual SLAM** system. From the images of one
ordinary camera it estimates, in every frame, the camera's **pose** (position and
orientation, 6 degrees of freedom) and builds a sparse **3-D map** of the scene. On top
of the SLAM it adds:

- **semantic perception**: YOLO11 finds people and moving objects; moving objects are
  removed from the SLAM, and people are placed in the 3-D map;
- **navigation**: an occupancy grid built from the map and an A\* path from the
  camera's real position to a target;
- **a service and a dashboard**: a FastAPI backend streams video, telemetry and the
  map to a React + three.js dashboard;
- **run history**: every session is recorded in a database, with its map, and a map can
  be loaded again later.

**History.** Version 1 (the original college project, kept unchanged in `legacy/`)
ran YOLO on each image and A\* on an image grid. It had no camera pose and no 3-D map.
Version 2 is a full rebuild as a real SLAM system. The SLAM core is written from scratch
in Python on top of OpenCV, NumPy and SciPy, following the design of ORB-SLAM.

## 2. System overview

### 2.1 Components

```
 camera / phone / video / dataset / demo room
          │  BGR frame + timestamp
          ▼
 ┌───────────────────┐   boxes of people, cars...   ┌───────────────────────────┐
 │ YOLO11 + ByteTrack├──────────────┬──────────────▶│ dynamic mask (no features │
 └───────────────────┘              │               │ on moving objects)        │
                                    │               └────────────┬──────────────┘
                                    │                            ▼
                                    │   ┌─────────────────────────────────────────┐
                                    │   │ ORB SLAM                                │
                                    │   │  ORB features → initialise (E / H)      │
                                    │   │  → track (motion model, PnP)            │
                                    │   │  → keyframes → local mapping + BA       │
                                    │   │  → loop closing (BoW, Sim3, pose graph) │
                                    │   └──────────────┬──────────────────────────┘
                                    │                  │ camera pose, 3-D map points
                                    ▼                  ▼
                       ┌────────────────────┐  ┌──────────────────────────────┐
                       │ localise people in │  │ top-down occupancy grid      │
                       │ the map (depth of  │  │ (obstacles / free / unknown) │
                       │ ground at feet)    │  └──────────────┬───────────────┘
                       └─────────┬──────────┘                 │
                                 └──────────────┬─────────────┘
                                                ▼
                                  ┌───────────────────────────┐
                                  │ goal selection + A* path  │
                                  │ from the real camera pose │
                                  └─────────────┬─────────────┘
                                                ▼
          overlay JPEG (MJPEG) · telemetry (WebSocket 10 Hz) · map (WebSocket ≤ 2 Hz)
          run history (SQLite) · saved maps (.npz) · trajectories (TUM text)
                                                ▼
                     React dashboard: video · 3-D map · grid · telemetry · runs
```

### 2.2 Process and thread model

| Thread / process | Code | Job |
|---|---|---|
| **Uvicorn event loop** | `api/app.py` | Serves REST, MJPEG and WebSockets. Never runs SLAM. Reads the latest results under a lock. |
| **Pipeline thread** (one) | `pipeline/runner.py` → `Pipeline._run` | Reads frames, runs YOLO → SLAM → planning → overlay, publishes results, records the run. |
| **Camera reader thread** (live sources only) | `pipeline/sources.py` → `_LatestFrameSource` | Reads the webcam / phone stream continuously and keeps only the newest frame, so the pipeline never works on old frames. Reconnects the phone stream when it drops. |
| **Browser** | `frontend/` | Shows the MJPEG video, listens to two WebSockets, sends REST commands. |

The API thread and the pipeline thread communicate in two directions:

- **Commands** (API → pipeline): the API puts a request in a "pending" slot protected
  by `_cmd_lock` (new source, stop, reset, goal, map load). The pipeline applies it at
  the start of its next loop. The API never touches the SLAM directly.
- **Results** (pipeline → API): the pipeline writes the newest JPEG, telemetry and map
  snapshot into `SharedState` under `state.lock`. Readers copy them out under the same
  lock.

This design means slow processing (for example a 5 s loop correction) never blocks the
API, and the API can never corrupt the SLAM state.

The [end-to-end flow document](END_TO_END_FLOW.md) follows each of these paths step by step.

## 3. Repository structure: what every file does

### 3.1 Top level

| Path | Purpose |
|---|---|
| `README.md` | Project overview, results, setup, usage |
| `docs/TECHNICAL_DOCUMENT.md` | This document |
| `docs/END_TO_END_FLOW.md` | Step-by-step flows: start-up, one frame, each user action, shutdown |
| `docs/images/` | README screenshots (taken from the running dashboard) and accuracy plots (made with `scripts/evaluate_trajectory.py --plot`) |
| `docker-compose.yml` | Runs backend + frontend (nginx) together; dashboard on port 8080 |
| `run.bat` | Windows one-click start: opens the backend and the dashboard in two windows |
| `.github/workflows/ci.yml` | GitHub Actions: backend lint + tests, frontend lint + build, Docker build |
| `.gitignore` | Keeps environments, `node_modules`, runtime data, model weights and videos out of git |
| `legacy/` | Version 1 (college project), unchanged, kept for reference |

### 3.2 `backend/` — project files

| Path | Purpose |
|---|---|
| `backend/requirements.txt` | Runtime dependencies (FastAPI, OpenCV, NumPy, SciPy, SQLAlchemy, Ultralytics, …) |
| `backend/requirements-dev.txt` | Runtime + pytest, httpx (API tests), ruff, matplotlib (plots) |
| `backend/pyproject.toml` | Package metadata (Python ≥ 3.10), pytest settings (the `slow` marker), ruff rules |
| `backend/Dockerfile` | Backend image: Python 3.12 slim, CPU-only PyTorch, YOLO weights fetched at build time, non-root user, health check |
| `backend/.dockerignore` | Keeps data, caches and environments out of the image |
| `backend/data/` | Runtime data (git-ignored except its README): datasets, uploads, `autonav.db`, saved maps, run trajectories |
| `backend/models/` | YOLO weights `yolo11n.pt` (git-ignored, downloaded once) |

### 3.3 `backend/autonav/` — the application package

| File | Purpose |
|---|---|
| `__init__.py` | Package description and version (`2.0.0`) |
| `__main__.py` | Entry point: `python -m autonav` starts Uvicorn with the FastAPI app factory |
| `config.py` | Typed settings (pydantic-settings): YAML file + `AUTONAV_*` environment variables; camera profile lookup; resolved paths (`data_dir`, `upload_dir`, `maps_dir`, `runs_dir`, database URL) |
| `logging_setup.py` | Logging: readable text for development, one JSON object per line for production |
| `evaluation.py` | Trajectory evaluation: read TUM files, associate timestamps, Sim(3) alignment, ATE and RPE |

#### `autonav/slam/` — the SLAM core (no web, YOLO or database code)

| File | Purpose |
|---|---|
| `camera.py` | Pinhole camera with Brown–Conrady distortion; loads profiles from YAML; rescales to the processing resolution; undistorts points |
| `features.py` | ORB extraction on an 8-level pyramid, spread evenly over the image (best corners per 40×40 px cell), adaptive FAST threshold |
| `frame.py` | One frame: keypoints (raw and undistorted), descriptors, colours, pose, map-point links, a KD-tree for fast area search |
| `matching.py` | Descriptor matching (Hamming distance, ratio test) and search-by-projection (position + descriptor, each keypoint used once) |
| `geometry.py` | Pose helpers (make / invert / compose), projection, triangulation, epipolar test, Umeyama alignment, `orthonormalize` |
| `map.py` | The map: map points, keyframes, observations, covisibility graph, spanning tree; one lock for the whole map; a version counter that changes with the map |
| `initializer.py` | Two-view start: Essential matrix and Homography with RANSAC, candidate poses scored on all matches, protection against the mirrored homography solution |
| `optimizer.py` | Our own Levenberg–Marquardt solvers: pose-only optimisation (Huber loss, χ² outlier rejection) and bundle adjustment with the Schur complement |
| `local_mapping.py` | Per new keyframe: register observations, cull bad points, triangulate new points with neighbours, fuse duplicates, local BA |
| `vocabulary.py` | ORB bag of visual words (load / train / transform / score) and the keyframe database (inverted index) for place recognition |
| `sim3.py` | Similarity transforms (rotation, translation, scale): compose, invert, 3-point RANSAC solver, reprojection refinement |
| `pose_graph.py` | Sim3 pose-graph optimisation over all keyframes (spreads a loop correction along the trajectory) |
| `loop_closing.py` | Loop detection (BoW candidates + consistency over 3 keyframes), Sim3 verification, map correction, point fusion, pose graph + global BA; also `register` and `place_candidates` used after a map is loaded |
| `persistence.py` | Save a map (keyframes + points + camera) to one compressed `.npz`; load it back, rebuild observations and the place-recognition database |
| `system.py` | `SlamSystem`: the public API (`process_image`, `trajectory`, `snapshot`, `reset`) and the tracking state machine (NOT_INITIALIZED → OK ↔ LOST), keyframe decisions, relocalisation, early global BA |

#### `autonav/perception/`

| File | Purpose |
|---|---|
| `detector.py` | `YoloDetector` (YOLO11 + ByteTrack via Ultralytics): boxes, labels, confidences, stable track IDs; `dynamic_mask` blanks moving-object boxes (+ margin) out of the ORB mask |
| `localizer.py` | Places each detected person in the 3-D map: median depth of map points on the ground near their feet, then back-projection |

#### `autonav/planning/`

| File | Purpose |
|---|---|
| `occupancy.py` | Builds the top-down occupancy grid from the map: floor height estimate, obstacle cells, free space by ray casting, safety margin |
| `astar.py` | Cost map, 8-connected A\* with octile heuristic and no corner cutting, nearest passable cell, path length |
| `navigator.py` | Keeps the grid, ranks targets (confidence, path length, distance), plans to the best target or the manual goal, outputs `NavigationPlan` |

#### `autonav/pipeline/`

| File | Purpose |
|---|---|
| `sources.py` | All frame sources behind one interface (`read`, `close`, `describe`): webcam, phone / IP camera (MJPEG or RTSP, auto-reconnect), video file, image folder, TUM sequence, synthetic room; webcam discovery (`list_webcams`); `safe_url` hides passwords in URLs |
| `runner.py` | `Pipeline`: the processing thread. Applies API commands, opens sources, runs YOLO → SLAM → localiser → planning → overlay, publishes results, records runs (start, stats every 5 s, detections every 2 s per target, finish with saved map / trajectory / ATE) |

#### `autonav/storage/`

| File | Purpose |
|---|---|
| `db.py` | SQLAlchemy models `Run`, `Detection`, `Upload` and the `Database` class (start / update / finish / list / delete runs, detections, uploads, health ping). SQLite in WAL mode with foreign keys on |

#### `autonav/api/`

| File | Purpose |
|---|---|
| `app.py` | FastAPI app factory: lifespan (start / stop the pipeline), CORS, all REST endpoints, MJPEG stream, the two WebSockets, upload validation, data-folder path check, upload pruning |
| `schemas.py` | Request / response models (`SourceRequest`, `GoalRequest`, `HealthResponse`, `MessageResponse`) and phone-URL normalisation (`http://` added, `/video` appended, only http / https / rtsp) |

#### `autonav/viz/` and `autonav/sim/`

| File | Purpose |
|---|---|
| `viz/overlay.py` | Draws on the camera image: tracked features, detection boxes with IDs and 3-D positions, the A\* path on the floor, status text, the "LOOP CLOSED" banner |
| `sim/room.py` | A small ray-cast renderer of textured box worlds with exact camera ground truth: the demo room and the 40 m corridor loop |

### 3.4 `backend/config/`

| Path | Purpose |
|---|---|
| `default.yaml` | Default settings (server, source, perception, SLAM, planning, stream, logging) |
| `cameras/*.yaml` | Camera profiles (intrinsics + distortion): `synthetic`, `webcam_default` (60° guess), `tum_fr1/2/3`, `kitti_00-02`, plus any profile made with `calibrate_camera.py` |
| `vocabulary/orb_vocab.npz` | Trained ORB vocabulary (4 096 words) for place recognition and loop closure |

### 3.5 `backend/scripts/` — command-line tools

| Script | Purpose |
|---|---|
| `calibrate_camera.py` | Calibrate a webcam or phone with a printed checkerboard (live or from photos); writes `config/cameras/<name>.yaml` |
| `download_tum.py` | Download a TUM RGB-D sequence into `data/datasets/` |
| `render_synthetic.py` | Render the synthetic room or corridor as a TUM-format dataset with exact ground truth |
| `run_slam.py` | Run the SLAM offline (no server) on a dataset or video; saves the trajectory and stats; prints ATE / RPE when ground truth exists; `--no-loop` switches loop closing off |
| `evaluate_trajectory.py` | Compare a trajectory with ground truth (ATE, RPE) and optionally plot it |
| `train_vocabulary.py` | Train the ORB vocabulary from image folders |

### 3.6 `backend/tests/` — pytest suite (38 tests)

| File | What it proves |
|---|---|
| `helpers.py` | Shared synthetic scenes and cameras for the tests |
| `test_geometry.py` | Pose inversion, triangulation, epipolar constraint, Umeyama similarity, rotation re-orthonormalisation |
| `test_matching.py` | Hamming distance, descriptor matching, search-by-projection (radius, already-taken keypoints, one use per keypoint) |
| `test_optimizer.py` | Pose optimisation recovers the pose and rejects outliers; bundle adjustment corrects a perturbed keyframe |
| `test_initializer.py` | Two-view start recovers the relative pose; pure rotation is refused; the mirrored homography solution is never chosen |
| `test_loop_closing.py` | Sim3 maths, Sim3 RANSAC with outliers and far points, pose graph spreads the loop error, vocabulary recognises the same place, **loop closure removes drift in the 40 m corridor** (slow) |
| `test_localizer.py` | A person is placed at the depth of the ground at their feet |
| `test_planning.py` | A\* goes around a wall, reports "no path" when enclosed, moves a goal off an obstacle; occupancy marks obstacles but not the floor; the navigator plans around a box; the dynamic mask blocks boxes |
| `test_api.py` | Health, camera and dataset lists, source validation, upload type / size checks, goal / reset / trajectory endpoints, environment overrides |
| `test_persistence.py` | A saved map reloads and the SLAM relocalises in it (slow); loading with another camera is refused |
| `test_runs.py` | Phone-URL normalisation; **a whole run through the API**: recorded, map saved, map loaded into a new run, stop, delete (slow) |
| `test_slam_end_to_end.py` | The full SLAM tracks the synthetic room accurately (slow) |

### 3.7 `frontend/` — React dashboard

| Path | Purpose |
|---|---|
| `package.json`, `package-lock.json` | Dependencies (React 19, three.js, `@react-three/fiber`, `drei`, Tailwind, Vite) and scripts (`dev`, `build`, `lint`) |
| `.npmrc` | Pins the public npm registry |
| `vite.config.js` | Dev server on port 5173 and a proxy for `/api` and `/ws` to the backend (one origin, no CORS problems) |
| `tailwind.config.js`, `postcss.config.js`, `src/index.css` | Styling (dark glass theme) |
| `eslint.config.js` | Lint rules (React hooks, refresh) |
| `index.html`, `src/main.jsx` | HTML shell and React entry |
| `src/App.jsx` | Layout, Live / Runs tabs, toast messages, goal set / clear |
| `src/lib/api.js` | All REST calls in one place, URL helpers for video, trajectory and WebSockets |
| `src/hooks/useSocket.js` | WebSocket hook: newest JSON message, reconnects with back-off |
| `src/components/SourceControls.jsx` | Source picker (Demo room / Webcam / Phone / Dataset), webcam device list, phone URL (remembered in the browser), camera profile, upload, Start, **Stop**, Reset, trajectory download |
| `src/components/VideoFeed.jsx` | MJPEG video with a source badge and a "Stopped" overlay |
| `src/components/Telemetry.jsx` | Tracking state, FPS, processing time, keyframes, points, loops, position, orientation, detections, navigation status |
| `src/components/MapView3D.jsx` | three.js view: coloured point cloud, keyframes, trajectory, loop links, current camera, planned path |
| `src/components/OccupancyMap.jsx` | Canvas view of the occupancy grid, the path and targets; click to set a goal |
| `src/components/RunsPage.jsx` | Run history table with load map, detections, trajectory download and delete |
| `Dockerfile`, `nginx.conf` | Production image: build with Node 20, serve with nginx, proxy `/api` and `/ws` to the backend (no buffering for MJPEG, WebSocket upgrade) |

### 3.8 `legacy/`

| Path | Purpose |
|---|---|
| `Jupyter-Notebook/day6.ipynb` | The original notebook |
| `backend_v1/` | The first FastAPI backend (YOLO + A\* on an image grid) |
| `extract.py`, `extracted_code.py` | Helper that pulled the code out of the notebook, and its output |

## 4. Conventions

* **Pose**: `T_cw` is a 4×4 matrix that maps world points into the camera frame:
  `x_c = R_cw · x_w + t_cw`. The camera centre is `−R_cwᵀ t_cw`.
* **Frames**: OpenCV camera frame (x right, y **down**, z forward). The world frame is
  the camera frame of the first keyframe. The 3-D view rotates it 180° about x for a
  y-up display.
* **Scale**: a single camera cannot measure distance. After initialisation the map is
  scaled so that the median depth of the first points is **1 map unit**. All distances
  in the UI are in map units. To compare with ground truth, the trajectory is aligned
  with a similarity transform (rotation, translation, scale).
* **Trajectory files**: TUM format, one line per frame:
  `timestamp tx ty tz qx qy qz qw` (camera-to-world).

## 5. The SLAM core

### 5.1 Features (`features.py`)

ORB (FAST corners + rotated BRIEF, 32-byte binary descriptors) on an 8-level image
pyramid (scale 1.2). We detect 3× more corners than needed and keep the strongest ones
**per 40×40 px cell**, so features cover the whole image. In low texture the FAST
threshold drops from 20 to 7 automatically. Each keypoint has a level `o`, and its
position uncertainty is σ² = 1.2^(2o).

### 5.2 Initialisation (`initializer.py`)

Depth needs motion. The first good frame becomes the reference. For each later frame:

1. match descriptors (nearest neighbour, ratio test 0.8);
2. fit an **Essential matrix** (general 3-D scene) and a **Homography** (flat scene or
   pure rotation) with RANSAC;
3. decompose both into their candidate poses;
4. triangulate every candidate and score it on **all** matches with the 95 %
   reprojection bound; only points with real parallax may veto a candidate by depth
   sign;
5. accept the best candidate only if it is clearly better than the second, has ≥ 50
   points and ≥ 1° median parallax. If two clearly different motions survive, wait for
   more motion.

Then two keyframes are created, bundle adjustment refines them, and the scale is
normalised (median depth = 1). Pure rotation is rejected on purpose: it has no parallax,
so depth would be wrong.

**Lesson learned (mirrored start).** A homography has a two-fold ambiguity: a mirrored
motion explains the dominant plane as well as the true one, and its wrong rotation even
creates *fake* parallax. Early versions picked it, built a mirrored first map, and
tracking later "snapped" to the truth (a sudden 4× scale jump). The scoring rules in
step 4–5 fix this. On a flat-looking start (TUM fr1_xyz: a desk seen from above) the
system waits about 4 s; with a 3-D scene and sideways motion it starts in about 0.5 s.
`tests/test_initializer.py` reproduces the bug from rendered frames.

### 5.3 Tracking (`system.py`)

State machine: **NOT_INITIALIZED → OK ↔ LOST**. Per frame, in this order:

1. **Motion model**: predict the pose with constant velocity (`T_k = V · T_{k−1}`),
   project the previous frame's map points and search for matching keypoints within
   15 px (30 px on a second try).
2. If that fails, **match the reference keyframe** by descriptors.
3. If tracking was lost, **relocalise**: candidate keyframes come from place recognition
   (bag of words, top 10) plus the most recent keyframes; for each, match and solve
   **PnP with RANSAC** (SQPnP), then refine.
4. **Track the local map**: collect the points seen by keyframes that share points with
   this frame (the covisibility graph), project them, match within 5 px, and optimise
   the pose again. ≥ 30 inliers = `OK`, otherwise `LOST`.

If tracking stays lost, a young map (≤ 5 keyframes) or one lost for more than 90 frames
is reset. A map **loaded from disk is never reset automatically**: the system waits
until the camera sees a known place.

**Pose optimisation** (`optimizer.optimize_pose`) is Levenberg–Marquardt on the
reprojection error with analytic Jacobians and a **Huber** robust loss. It runs 4
rounds; after each round, matches with χ² > 5.991 (95 %, 2 DoF) are marked as outliers.

### 5.4 Keyframes

A frame becomes a keyframe when ≥ 3 frames passed and it tracks < 75 % of the reference
keyframe's points, or when 20 frames passed, or immediately when tracking gets weak
(< 40 %). Frames with ≤ 15 tracked points never become keyframes.

### 5.5 Local mapping (`local_mapping.py`)

For each new keyframe:

1. register its observations and update each point's representative descriptor (the one
   with the smallest median Hamming distance to the others);
2. **cull** recent points that were rarely found when they should have been visible
   (found / visible < 25 %) or that are seen by ≤ 2 keyframes;
3. **create points**: match unmatched features with the 10 most covisible keyframes,
   keep pairs that satisfy the epipolar constraint, triangulate, and check depth,
   reprojection error and parallax;
4. **fuse duplicates** by projecting the keyframe's points into its neighbours;
5. **local bundle adjustment**: optimise the newest 8 covisible keyframes and all their
   points; other keyframes that see those points are held fixed (as is the first
   keyframe, to anchor the world). Our LM solver uses the **Schur complement**: the
   point blocks are eliminated, so only a small dense system (6 × number of free
   keyframes) is solved. Observations that are still bad afterwards are removed.

The SLAM also runs one **global BA when the map reaches 5 and 10 keyframes**: the first
map of a single camera is weak (little parallax), and this settles the early poses
before mistakes spread.

### 5.6 Loop closing (`loop_closing.py`)

Small errors add up while the camera moves (**drift**), including the scale. When the
camera comes back to a place it saw long ago, loop closing removes the accumulated
drift:

1. **Recognise the place** (`vocabulary.py`). Every keyframe becomes a *bag of visual
   words*: each ORB descriptor is replaced by its nearest word from a 4 096-word
   vocabulary (k-majority clustering, trained by `scripts/train_vocabulary.py`),
   weighted by TF-IDF. An inverted index finds old keyframes that share many words.
   Candidates must score at least as well as the keyframe's own neighbours, must not be
   recent or covisible, and the same place must come back for **3 keyframes in a row**.
2. **Verify the geometry** (`sim3.py`). Map points of the two keyframes are matched,
   and a **Sim3** (rotation, translation *and scale*) that maps the drifted side onto
   the old side is found with RANSAC (3-point Umeyama), then refined on the
   **reprojection error in both keyframes**. More matches are then searched by
   projection; at least 40 are needed to accept the loop.
3. **Correct** (`loop_closing.py`, `pose_graph.py`):
   * the current keyframe, its neighbours and their points are moved by the Sim3;
   * duplicate points of the two visits are merged (keeping the older ones);
   * a **pose-graph optimisation** over all keyframes in Sim3 (7 DoF each) spreads the
     correction along the whole trajectory (edges: spanning tree, strong covisibility,
     the new loop links);
   * every map point moves with its reference keyframe, then a **global bundle
     adjustment** (10 iterations) polishes poses and points together.

Because frames are stored relative to their keyframe, the whole saved trajectory follows
the correction automatically. The dashboard shows a "LOOP CLOSED" banner for about 1.5 s.

### 5.7 A bug worth knowing about (rotation drift)

Multiplying rotation matrices again and again slowly breaks orthonormality.
`invert_pose` uses Rᵀ as the inverse, so the motion model amplified the error every
frame (about 1.5× growth per frame and a 0.6 m error). All pose updates now go through
SciPy rotations, and the velocity is re-orthonormalised with an SVD
(`geometry.orthonormalize`). A unit test covers it.

## 6. Semantic perception

* **Detector** (`detector.py`): YOLO11n with ByteTrack, run on every 2nd frame (boxes
  are reused in between). Confidence threshold 0.35. Targets: `person`.
* **Dynamic-object masking**: boxes of people, bicycles, cars, motorcycles, buses,
  trucks, dogs and cats (with an 8 px margin) are blanked out of the ORB mask. Features
  on moving objects would make the SLAM think the *world* moved.
* **Stable IDs**: ByteTrack gives each person the same ID across frames.
* **3-D position of a person** (`localizer.py`): the person has no map points (they were
  masked), so we take the median depth of map points on the ground near their feet (a
  band centred on the bottom edge of the box) and back-project the box centre at that
  depth.
* **Graceful degradation**: if the weights are missing or Ultralytics cannot load,
  perception is switched off with a clear message and the SLAM keeps running.

## 7. Navigation

* **Occupancy grid** (`occupancy.py`): a top-down x–z grid (≤ 100 cells per side) over
  the mapped area. The floor height is the 95th percentile of the points below the
  camera. Points between the floor (+15 % of the camera height) and slightly above the
  camera are **obstacles** (≥ 2 points per cell). Rays from the keyframe that first saw
  each point mark **free** space. Obstacles get a 1-cell safety margin.
* **A\*** (`astar.py`): 8-connected, octile heuristic, no corner cutting. Costs: free 1,
  unknown 2, safety margin 6, obstacle blocked. A goal inside an obstacle is moved to
  the nearest passable cell.
* **Goal** (`navigator.py`): a manual goal (click on the grid) or the best person,
  ranked by `0.6·confidence + 0.3·(short path) + 0.1·(close)`. The path starts at the
  **real SLAM position** of the camera and is drawn on the floor in the camera view.
* **Re-planning**: when the map changes (rate-limited to the map publish rate) and every
  5 frames in between.

## 8. REST and WebSocket API

Interactive OpenAPI docs: `http://localhost:8000/docs`.

| Method | Path | Purpose | Errors |
|---|---|---|---|
| GET | `/api/health` | Status (`ok` / `degraded`), version, pipeline, perception, database, current run, stopped flag; used by the Docker health check | — |
| GET | `/api/status` | Latest telemetry (same as the WebSocket) | — |
| GET | `/api/video_feed` | MJPEG stream with the overlay (≤ 20 fps) | — |
| GET | `/api/map` | Latest map snapshot (points, colours, keyframes, trajectory, loops, grid, plan) | 404 no map yet |
| GET | `/api/trajectory` | Current trajectory, TUM format, as a download | — |
| GET | `/api/cameras` | Camera profile names | — |
| GET | `/api/datasets` | TUM sequences and videos found under the data folder | — |
| GET | `/api/devices` | Cameras on this computer (probes indexes 0–4, about 1 s) | — |
| POST | `/api/source` | Start a source: `synthetic`, `webcam`, `ip`, `video`, `images`, `tum` | 400 bad request / path outside data folder / unknown profile, 404 path missing |
| POST | `/api/upload?camera=…` | Upload a video (extension and size checked, stored under a random name) and start it | 400 unknown profile, 413 too large, 415 bad type |
| POST | `/api/stop` | Stop processing, release the camera, save the run | — |
| POST | `/api/slam/reset` | Clear the map | — |
| POST / DELETE | `/api/navigation/goal` | Set (`{x, z}` in map units) / clear a manual goal | — |
| GET | `/api/runs?limit=` | Run history (newest first) and the current run id | — |
| GET | `/api/runs/{id}` | One run | 404 |
| GET | `/api/runs/{id}/detections?limit=` | People seen in that run | 404 |
| GET | `/api/runs/{id}/trajectory` | That run's trajectory file | 404 |
| POST | `/api/runs/{id}/load_map` | Load that run's map into the running SLAM | 404 no map, 409 no source running |
| DELETE | `/api/runs/{id}` | Delete a run with its map and trajectory files | 404, 409 run still running |
| WS | `/ws/telemetry` | Telemetry JSON at 10 Hz | — |
| WS | `/ws/map` | Map snapshot when it changes (≤ 2 Hz) | — |

**Telemetry message** (main fields): `frame`, `timestamp`, `fps`, `process_ms`, `error`,
`run_id`, `stopped`, `source`, `camera {name, calibrated, width, height, fx}`,
`slam {state, tracked, keypoints, map_points, keyframes, is_keyframe, position,
orientation_ypr_deg, distance_travelled, resets, loops_closed, loop_closing, last_loop}`,
`perception {enabled, error, count, detections[]}`, `navigation {status, path, target, …}`.

**Map message**: `version`, `points` (flat xyz), `colors` (flat rgb), `keyframes`
(position + forward vector), `trajectory`, `loops`, `current`, `grid` (cells as base64),
`plan`.

## 9. Configuration reference

File: `backend/config/default.yaml`. Every value can be overridden by an environment
variable with the prefix `AUTONAV_` and `__` for nesting, for example
`AUTONAV_SOURCE__TYPE=webcam`. A different file can be used with
`AUTONAV_CONFIG=path/to/file.yaml`.

| Section | Key | Default | Meaning |
|---|---|---|---|
| `server` | `host`, `port` | `0.0.0.0`, `8000` | Listen address |
| | `cors_origins` | `localhost:5173` | Browser origins allowed to call the API |
| | `data_dir` | `data` | The only folder the API may read media from |
| | `max_upload_mb`, `keep_uploads` | `500`, `5` | Upload size limit and how many uploads to keep |
| | `autostart` | `true` | Start the pipeline with the server |
| | `database_url` | SQLite file `data/autonav.db` | Any SQLAlchemy URL (only SQLite is tested) |
| | `save_maps` | `true` | Save every run's map when it ends |
| `source` | `type` | `synthetic` | `synthetic`, `webcam`, `ip`, `video`, `images`, `tum` |
| | `camera` | `synthetic` | Camera profile in `config/cameras/` |
| | `path`, `index`, `url` | — , `0`, — | File / folder under `data_dir`, webcam index, phone URL |
| | `loop`, `realtime`, `fps` | `false`, `true`, `30` | Loop files, play at real speed, fps for images / demo |
| | `processing_width` | `640` | Frames are resized to this width |
| `perception` | `enabled`, `model_path` | `true`, `models/yolo11n.pt` | YOLO on / off and weights |
| | `confidence`, `every_n_frames` | `0.35`, `2` | Detection threshold, run YOLO every n-th frame |
| | `target_classes` | `[person]` | Navigation targets |
| | `dynamic_classes`, `mask_margin` | people, vehicles, animals; `8` | Classes masked out of the SLAM |
| | `device` | auto | `cpu`, `cuda:0`, … |
| `slam` | `n_features` | `1500` | ORB features per frame |
| | `scale_factor`, `n_levels`, `fast_threshold` | `1.2`, `8`, `20` | ORB pyramid and corner threshold |
| | `init_min_matches`, `init_min_points`, `init_min_parallax_deg` | `100`, `50`, `1.0` | Initialisation gates |
| | `min_tracked` | `30` | Inliers needed for tracking OK |
| | `kf_min_frames`, `kf_max_frames` | `3`, `20` | Keyframe spacing |
| | `lost_reset_frames` | `90` | Lost frames before a reset (not for loaded maps) |
| | `ba_window`, `ba_iterations` | `8`, `15` | Local BA size and iterations |
| | `loop_closing`, `loop_consistency` | `true`, `3` | Loop closing on / off, keyframes in a row that must agree |
| `planning` | `enabled`, `replan_every_n_frames` | `true`, `5` | Planner on / off and re-plan rate |
| | `w_confidence`, `w_path`, `w_distance` | `0.6`, `0.3`, `0.1` | Target ranking weights |
| | `unknown_cost`, `inflated_cost` | `2`, `6` | A\* cell costs |
| | `grid_cells`, `inflation_cells` | `100`, `1` | Grid size and safety margin |
| `stream` | `jpeg_quality`, `max_fps` | `80`, `20` | Video stream quality and rate |
| | `telemetry_hz`, `map_hz`, `map_max_points` | `10`, `2`, `8000` | WebSocket rates and map size |
| | `draw_keypoints` | `true` | Draw tracked features on the video |
| `logging` | `level`, `json_format` | `INFO`, `false` | Log level, JSON lines for production |

## 10. Storage: database and saved maps

### 10.1 Database (`storage/db.py`)

SQLAlchemy 2, SQLite file `data/autonav.db` by default. Other SQLAlchemy databases such
as PostgreSQL are supported in the code (the SQLite-only settings are skipped for them)
but **not tested yet**, and they need a driver (for example `psycopg`) that is not in
`requirements.txt`. SQLite runs in **WAL mode** so the API can read while the
pipeline writes, with **foreign keys on** so deleting a run deletes its detections.

| Table | One row per | Main columns |
|---|---|---|
| `runs` | session (Start → Stop / switch / end of video) | `started_at`, `ended_at`, `status` (running / stopped / finished / interrupted), `source_type`, `source_name`, `camera_profile`, `frames`, `tracked_frames`, `keyframes`, `map_points`, `loops_closed`, `resets`, `distance_travelled`, `ate_rmse_m`, `map_file`, `trajectory_file`, `loaded_map_from` |
| `detections` | target seen (at most every 2 s per tracked person) | `run_id` (FK, cascade), `timestamp`, `track_id`, `label`, `confidence`, `x`, `y`, `z` |
| `uploads` | uploaded video | `original_name`, `stored_name` (random), `size_bytes`, `camera_profile` |

**Design choices:**

- The database holds *facts about* runs; large data (maps, trajectories, videos) stays
  in files referenced by name.
- The pipeline writes a run's numbers every 5 s and on close, never per frame.
- Runs still marked `running` at start-up (after a crash or a killed process) become
  `interrupted`.
- A database error is logged and never stops the SLAM.
- Phone URLs are stored without passwords (`safe_url`).

### 10.2 Saved maps (`slam/persistence.py`)

One compressed `.npz` per run (about 0.1 MB per keyframe) in `data/maps/`:

- **meta**: camera (size, intrinsics), next ids, format version;
- **keyframes**: pose, keypoints, descriptors, which map point each keypoint sees
  (flattened arrays with offsets);
- **map points**: position, descriptor, colour.

**Loading** checks that the camera matches (size, and focal length within 2 %), resets
the SLAM, rebuilds keyframes, points and observations, registers every keyframe in the
place-recognition database and sets the state to `LOST` with *keep map when lost*.
Relocalisation then uses bag-of-words candidates + PnP to find the pose; the run row
records `loaded_map_from`.

### 10.3 Files on disk

```
backend/data/
  autonav.db                       run history
  maps/run_<id>.npz                saved map of each run
  runs/run_<id>_trajectory.txt     trajectory of each run (TUM format)
  uploads/<random>.mp4             uploaded videos (newest 5 kept)
  datasets/…                       TUM and synthetic sequences
```

## 11. Testing and evaluation

### 11.1 Automated tests

| Command | What runs | Time |
|---|---|---|
| `pytest -m "not slow"` | 34 unit tests (see [3.6](#36-backendtests--pytest-suite-38-tests)) | ~15 s |
| `pytest -m slow` | 4 end-to-end runs on rendered images: room (ATE < 2 % of the path), 1.1 laps of the 40 m corridor (loop must be found, no resets, ATE < 6 cm), map save + reload + relocalise, a whole run through the API | ~4 min |
| `ruff check autonav tests scripts` | Lint | seconds |
| `npm run lint`, `npm run build` | Frontend lint and production build | seconds |

### 11.2 Accuracy

Measured with `scripts/run_slam.py` (ATE RMSE after Sim(3) alignment, maximum error in
brackets, RPE over 1 s; "loop off" = `--no-loop`):

| Sequence | Frames tracked | Loop off: ATE (max) | Loop on: ATE (max) | Loops |
|---|---|---|---|---|
| **TUM fr1_xyz** (real, hand-held, 7.0 m tracked) | 677 / 798 ¹ | 1.05 cm (3.1) | **1.01 cm** (3.4) | 1 |
| Synthetic room (300 frames, 5.3 m) | 296 / 300 | — | **0.57 cm** (5.2) | 0 ² |
| Corridor, side camera (1 000 frames, 40.5 m) | 986 / 1 000 | 9.3 cm (24) | **3.6 cm** (6.5) | 1 |
| Corridor, side camera, "cheap camera" ³ | 986 / 1 000 | 13.2 cm (37) | **3.1 cm** (6.9) | 1 |
| Corridor, forward camera, "cheap camera" ³ | 978 / 1 000 | 15.0 cm (40) | **4.8 cm** (11.2) | 1 |

¹ the first ~4 s are a flat desk: initialisation waits until the motion is unambiguous.
² the room is small: old keyframes stay in view, so tracking never drifts away from them.
³ `--features 600 --noise 8`: fewer features and pixel noise, to force drift.

For comparison, the published C++ ORB-SLAM reaches about 0.9 cm on fr1_xyz.

### 11.3 Performance (laptop CPU)

| Step | Time |
|---|---|
| Normal frame (features + tracking) | 20–70 ms (depends on the scene and CPU throttling) |
| Keyframe frame (adds local mapping + local BA) | ~250 ms |
| Loop correction (pose graph + global BA) | 1.5–10 s, growing with the map |
| Saved map size | about 0.1 MB per keyframe (10 keyframes ≈ 0.8 MB) |

## 12. Build, CI/CD and containers

### 12.1 Continuous integration (`.github/workflows/ci.yml`)

Runs on every push to `main` and on every pull request:

| Job | Steps |
|---|---|
| `backend` | Python 3.12, CPU PyTorch, dev requirements → `ruff check` → unit tests → end-to-end SLAM tests |
| `frontend` | Node 20, `npm ci` → `npm run lint` → `npm run build` |
| `docker` | After both pass: `docker compose build` (both images) |

### 12.2 Containers

| Image | Base | Notes |
|---|---|---|
| Backend | `python:3.12-slim` | CPU-only PyTorch (much smaller than CUDA wheels), YOLO weights fetched at build time, runs as non-root user `autonav`, `/app/data` volume, health check on `/api/health` every 30 s |
| Frontend | `node:20-alpine` (build) → `nginx:1.27-alpine` | Serves the built dashboard; proxies `/api` (no buffering, for MJPEG) and `/ws` (WebSocket upgrade) to the backend, so the browser sees one origin; uploads up to 500 MB |

`docker-compose.yml` starts the backend (port 8000, `./backend/data` mounted, JSON
logs) and the frontend (port 8080), which waits until the backend is healthy.

## 13. Deployment status (pending)

### 13.1 Current state

| Item | Status |
|---|---|
| Development of all features | **Done** |
| Automated tests (38) and CI | **Done**, green on every push |
| Docker images, Compose, nginx proxy, health check, JSON logs | **Written**; CI builds both images on every push |
| Local run on Windows (Python backend + Vite dashboard) | **Done** and tested |
| Local run in Docker (`docker compose up`) | **Not tested yet** (Docker is not installed on the development laptop; CI builds the images but does not start them) |
| PostgreSQL instead of SQLite | **Not tested yet** (supported in the code, needs a driver) |
| Public cloud deployment | **Pending** |

### 13.2 Why cloud deployment is not done now

The decision is deliberate. Deploying today would give a public link that costs money,
cannot show the most important feature (live camera SLAM) and can be controlled by
anyone. The reasons, in order of weight:

1. **Live camera cannot reach a cloud server yet.** The backend reads cameras attached
   to the machine it runs on (OpenCV `VideoCapture`). A cloud server has no camera, and
   a phone running IP Webcam on a home Wi-Fi network has a private address that a cloud
   server cannot reach. Showing live SLAM online needs a new feature: the **browser**
   opens the visitor's camera and streams frames to the server (WebSocket or WebRTC).
   Browsers only allow camera access on **HTTPS**, so a domain and a TLS certificate are
   needed too. Without this, a cloud deployment can only show the demo room, datasets
   and uploaded videos.

2. **Compute cost.** YOLO11 + the Python SLAM need roughly **2 vCPU and 4–8 GB RAM**
   to run smoothly (PyTorch alone uses about 1 GB). Free-tier micro instances (1 GB RAM)
   are too small: the process would run out of memory or be very slow. A suitable
   instance (for example AWS `m7i-flex.large` / `c7i-flex.large`) running 24/7 uses
   free credits or real money every hour. There is no GPU need, but CPU time is
   continuous because the pipeline processes frames all the time.

3. **Single-user design.** One server runs **one** pipeline and one SLAM map. Every
   visitor would see and control the same session: one person pressing Stop or
   uploading a video changes it for everybody. A public deployment needs per-visitor
   sessions or a read-only "viewer" mode with one owner.

4. **No authentication or rate limiting yet.** Control endpoints (`/api/source`,
   `/api/stop`, `/api/upload` up to 500 MB, `DELETE /api/runs/{id}`) are open, which is
   fine on a laptop but not on the internet. A public deployment needs login (or an API
   key) for control actions, rate limits and a smaller upload limit.

5. **Storage is local.** SQLite and map files on one disk are right for a single machine.
   In the cloud they need a persistent volume (or PostgreSQL + object storage) and
   backups, so runs survive a server replacement.

### 13.3 Deployment plan (when it is picked up)

| Step | Work |
|---|---|
| 1 | **Browser camera streaming**: the dashboard captures the camera (`getUserMedia`) and sends JPEG frames over a WebSocket; a new `browser` source type feeds them to the pipeline |
| 2 | **Access control**: owner login or API key for control endpoints, read-only viewer mode for everyone else, rate limits, lower upload limit |
| 3 | **Server**: one cloud VM (2 vCPU, 8 GB RAM, Ubuntu), Docker + Compose, `git clone`, `docker compose up -d` |
| 4 | **HTTPS**: a domain + a TLS certificate (Let's Encrypt) in front of nginx; CORS set to that domain |
| 5 | **Data**: `backend/data` on a persistent disk with snapshots (or PostgreSQL via `AUTONAV_SERVER__DATABASE_URL`, after adding a driver and testing it) |
| 6 | **Operations**: JSON logs to the cloud log service, the existing health check for restarts, budget alerts, stop the VM when not demonstrating |
| 7 | **CD**: build images in CI, push to a registry, pull on the server |

Until then, the recommended way to show the project is the GitHub repository, the CI
badge, the results tables and a short screen recording of a live session.

## 14. Security notes

What is already in place:

- **Path safety**: the API only opens media inside `data_dir`; any path that resolves
  outside it (for example `../`) is refused (tested).
- **Upload checks**: allowed extensions only, size limit while streaming (the file is
  deleted if it is too big), random stored names, only the newest 5 kept (tested).
- **Input validation**: every request body is a Pydantic model; phone URLs must be
  http / https / rtsp.
- **Secrets**: passwords in camera URLs are never logged or stored.
- **Containers**: the backend runs as a non-root user; only ports 8000 / 8080 are exposed.
- **CORS**: only the configured dashboard origins.

What a public deployment still needs: authentication, rate limiting and HTTPS (see
[13.3](#133-deployment-plan-when-it-is-picked-up)).

## 15. Known limitations and next steps

1. **Slow start on flat scenes**: when the first view is mostly one plane,
   initialisation waits (seconds) until the motion is unambiguous, instead of risking a
   mirrored map. Moving sideways in front of a 3-D scene starts it fast.
2. **Local mapping runs on the tracking thread**: keyframe frames take longer (~250 ms
   vs ~35–60 ms for normal frames). Next step: a separate mapping thread like ORB-SLAM,
   with care for map locking.
3. **Monocular scale** is unknown and slowly drifts; an IMU or a depth camera would fix it.
4. **No keyframe culling**: memory grows with the length of the run. Loop correction
   also takes longer as the map grows (1.5–10 s for 50–80 keyframes, during which
   tracking waits). Next step: loop correction and global BA in a background thread.
5. **Loaded maps need the same camera** (same resolution and focal length within 2 %).
6. The floor model assumes the camera started roughly level.
7. The AR path in the camera view has no occlusion test (it is drawn over objects that
   stand in front of the floor).
8. Python is slower than C++ ORB-SLAM3; the trade-off is that every line is readable and
   explainable.
