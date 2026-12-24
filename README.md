# AutoNav Vision SLAM 🧭

[![CI](https://github.com/meetgupta2274-code/AutoNav-Vision-SLAM/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/meetgupta2274-code/AutoNav-Vision-SLAM/actions/workflows/ci.yml)
[![TUM fr1_xyz ATE](https://img.shields.io/badge/TUM%20fr1__xyz%20ATE-1.01%20cm-2ea44f)](#results)
[![loop closure](https://img.shields.io/badge/loop%20closure-9.3%20%E2%86%92%203.6%20cm-2ea44f)](#results)
[![tests](https://img.shields.io/badge/tests-38%20in%20CI-blue)](#testing-and-evaluation)
[![python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](backend/pyproject.toml)

Point **one ordinary camera** at a room (a webcam, a phone, a video or a benchmark dataset) and
get, in every frame, **where the camera is and where it looks**, a **3-D map** of the room, the
**people** in it, and a **path** to them.

> *Walk once around a 40 m corridor.* Small errors add up on the way. When the camera sees the
> start again, the system recognises the place, measures the drift and corrects the whole map:
> **"LOOP CLOSED - drift corrected"**, error down from **9.3 cm to 3.6 cm**.

It is a monocular visual SLAM system with its **SLAM core written from scratch in Python**
(OpenCV, NumPy, SciPy; no SLAM library):

- **ORB features** → two-view start (Essential matrix / Homography) → **tracking** (motion
  model, PnP relocalisation, local map) → keyframes → **local bundle adjustment** with an own
  Levenberg–Marquardt solver and the Schur complement;
- **loop closure**: ORB **bag of words** to recognise places, **Sim3** to measure the drift
  (including scale), **pose-graph optimisation** + global BA to remove it;
- **YOLO11 + ByteTrack**: moving objects are **masked out of the SLAM**, and each person is
  **placed in the 3-D map**;
- **navigation**: an **occupancy grid** built from the map and **A\*** from the real camera pose;
- a **FastAPI** backend and a **React + three.js** dashboard, with **run history in SQLite** and
  **saved maps** that can be loaded again later.

**Live demo:** not deployed yet, on purpose (see [Deployment status](#deployment-status)). It
starts locally with two commands and a built-in demo room, so no camera is needed.

![The dashboard right after a loop closure: camera view with tracked ORB features, the 3-D map of the 40 m corridor loop, the occupancy grid, and the SLAM status](docs/images/dashboard_loop_closed.jpg)

---

## Contents

- [Results](#results)
- [Tech stack](#tech-stack)
- [Screenshots](#screenshots)
- [How it works](#how-it-works)
- [Data](#data)
- [Run it locally](#run-it-locally)
- [Configuration](#configuration)
- [API](#api)
- [Testing and evaluation](#testing-and-evaluation)
- [Deployment status](#deployment-status)
- [Limits](#limits)
- [Project layout](#project-layout)
- More: [Technical document](docs/TECHNICAL_DOCUMENT.md) · [End-to-end flow](docs/END_TO_END_FLOW.md) · [Data folder](backend/data/README.md)

## Results

| | |
|---|---|
| Accuracy on a real camera | **TUM RGB-D fr1_xyz** (hand-held, 798 frames, 7.0 m): ATE **1.01 cm** after Sim(3) alignment, max 3.4 cm, 85 % of frames tracked. The published C++ ORB-SLAM reaches about 0.9 cm here. |
| Loop closure | Synthetic 40 m corridor loop (1 000 frames, exact ground truth): ATE **9.3 cm → 3.6 cm** with loop closing on; with a simulated cheap camera (fewer features, pixel noise) **13.2 cm → 3.1 cm** |
| Speed (laptop CPU) | SLAM alone: median **41 ms** per frame on TUM, **23 ms** on the corridor; keyframe frames add local BA (p95 160–270 ms); one loop correction takes 1.5–10 s. Live dashboard with YOLO and video streaming: **6–9 frames per second** on average (TUM: 798 frames in 2 min 11 s; corridor: 1 000 frames in 1 min 51 s) |
| Robustness | No resets on any of these runs; moving objects masked by YOLO; a loaded map is never thrown away when tracking is lost |
| Run history | Every session in SQLite (frames, % tracked, keyframes, points, loops, people seen, ATE when ground truth exists); map + trajectory saved per run; **load an old map** and the SLAM relocalises in it |
| Tests | **38** (34 unit + 4 end-to-end SLAM runs on rendered images with ground truth); ruff, ESLint; all in GitHub Actions with a Docker image build |

All accuracy numbers are reproducible with [`scripts/run_slam.py`](backend/scripts/run_slam.py)
(commands in [Testing and evaluation](#testing-and-evaluation)). The TUM and corridor numbers
and the plots below were re-measured on 24 Dec 2026.

| TUM fr1_xyz (real camera): 1.01 cm | Corridor, loop closing **off**: 9.3 cm | Corridor, loop closing **on**: 3.6 cm |
|---|---|---|
| ![Estimated vs true trajectory on TUM fr1_xyz](docs/images/accuracy_tum_fr1_xyz.png) | ![Corridor without loop closing: the end drifts away from the start](docs/images/accuracy_corridor_loop_off.png) | ![Corridor with loop closing: estimate on top of the ground truth](docs/images/accuracy_corridor_loop_on.png) |

Black: ground truth. Red: this SLAM after Sim(3) alignment (top view).

## Tech stack

| Area | Technology |
|---|---|
| SLAM core (own code) | Python 3.12, OpenCV 4 (ORB, RANSAC, PnP), NumPy, SciPy; own Levenberg–Marquardt bundle adjustment (Schur complement), own Sim3 solver, pose graph and bag-of-words place recognition |
| Perception | Ultralytics **YOLO11n**, ByteTrack, PyTorch (CPU) |
| Navigation | Occupancy grid from the SLAM map, 8-connected A\* |
| Backend | FastAPI, Uvicorn, Pydantic v2, pydantic-settings (YAML + env), MJPEG streaming, WebSockets |
| Storage | SQLAlchemy 2 on SQLite (WAL mode); compressed `.npz` map files; TUM-format trajectories |
| Frontend | React 19, Vite, Tailwind CSS, three.js (`@react-three/fiber`, `drei`) |
| Quality and delivery | pytest, ruff, ESLint, GitHub Actions, Docker (CPU image, non-root, health check), nginx |

## Screenshots

| **Real camera** (TUM fr1_xyz): green = tracked ORB features; the person is found by YOLO (0.90), masked out of the SLAM, placed in the map, and the A\* path to the person is drawn on the floor | **The same moment on the occupancy grid**: obstacles (red) and free space built from the map, A\* path from the camera (green dot) to the person |
|---|---|
| ![Real camera frame with tracked ORB features, the detected person and the A* path on the floor](docs/images/camera_person_path.jpg) | ![Occupancy grid with the A* path to the detected person](docs/images/occupancy_person_path.jpg) |
| **3-D map after the loop closure**: points (8 000 shown), 66 keyframes and the trajectory of the 40 m corridor | **Demo room**: occupancy grid of the room and the A\* path to a goal clicked on the grid |
| ![3-D point cloud and trajectory of the corridor loop](docs/images/map_loop.jpg) | ![Occupancy grid of the demo room with the A* path to a clicked goal](docs/images/occupancy_room_goal.jpg) |

**Run history.** Every session is a row: accuracy (ATE) when ground truth exists, loops,
people seen, and a saved map. Run 4 played the same sequence again, loaded the map of run 3 (**↺3**), found itself in it and
kept extending it:

![Runs page with four runs](docs/images/runs.jpg)

Screenshots taken from the running dashboard on a laptop CPU. TUM RGB-D images © TU Munich, CC BY 4.0.

## How it works

```
Camera · phone · video · TUM dataset · demo room
   │  frame + timestamp (one background thread; the API never blocks on it)
   ▼
1. Perceive      YOLO11 + ByteTrack (every 2nd frame) → people, vehicles, animals with stable IDs
                 → their boxes are masked out, so no ORB features land on moving things
2. Track         ORB (1 500 per frame, spread over the image) → motion model → reference keyframe
                 → PnP relocalisation when lost → local map → pose (LM, Huber, χ² outlier rejection)
3. Map           new keyframe → triangulate, cull, fuse → local bundle adjustment (own LM + Schur)
4. Close loops   bag of words (4 096 words) → 3 keyframes agree → Sim3 RANSAC + refinement
                 → Sim3 pose graph → global BA → "LOOP CLOSED"
5. Locate people median depth of the ground at their feet → x, y, z in the map
6. Plan          map → occupancy grid → A* from the real camera pose to the best person or a goal
7. Serve         FastAPI: MJPEG video, WebSockets (telemetry 10 Hz, map ≤ 2 Hz), REST control
                 SQLite run history, saved maps, trajectories
   ▼
React + three.js dashboard: video · 3-D map · occupancy grid · telemetry · runs
```

Every module and file is described in the [technical document](docs/TECHNICAL_DOCUMENT.md); the
[end-to-end flow](docs/END_TO_END_FLOW.md) follows one frame and every button through the system.

## Data

| Source | What it is | How to get it |
|---|---|---|
| **TUM RGB-D fr1_xyz** | Real hand-held camera over a desk, with motion-capture ground truth (CC BY 4.0) | `python scripts\download_tum.py freiburg1_xyz` (~0.4 GB) |
| **Synthetic room** | Rendered 8 m room with exact ground truth; also the live demo | Built in; `scripts\render_synthetic.py` saves it as a dataset |
| **Synthetic corridor** | 40 m square corridor walked 1.1 times, for loop closure | `scripts\render_synthetic.py --world corridor --look 45 --frames 1000 --out data\datasets\synthetic_corridor_side` |
| **Your camera** | Webcam, phone (IP Webcam app, MJPEG / RTSP), or a video upload | From the dashboard; calibrate with `scripts\calibrate_camera.py` for best accuracy |

Runtime data (datasets, uploads, the database, saved maps) lives in `backend/data/`, which is
git-ignored. See the [data folder README](backend/data/README.md).

## Run it locally

You need Python 3.10+ and Node 18+ (CI uses 3.12 and 20).

**1. Backend**

```powershell
python -m venv myenv
.\myenv\Scripts\Activate.ps1
pip install -r backend\requirements-dev.txt
cd backend
mkdir models -Force; cd models; python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"; cd ..   # YOLO weights, once (~5 MB)
python -m autonav                                         # http://localhost:8000/docs
```

Without the YOLO weights the app still runs, with perception switched off.

**2. Dashboard**

```powershell
cd frontend
npm install
npm run dev                                               # http://localhost:5173
```

The demo room starts by itself. `.\run.bat` starts both in one step.

**Use your phone's back camera:** install **IP Webcam** (Android), tap *Start server*, keep the
phone on the same Wi-Fi, choose **Phone** in the dashboard and paste the address it shows
(for example `http://192.168.1.5:8080`). The stream reconnects by itself if the Wi-Fi drops.

**With Docker instead:** `docker compose up --build` (dashboard on port 8080). CI builds both
images on every push; a full container run has not been tested yet.

## Configuration

Defaults are in [`backend/config/default.yaml`](backend/config/default.yaml). Any value can be
overridden by an environment variable: prefix `AUTONAV_`, `__` between levels. Full list in the
[technical document](docs/TECHNICAL_DOCUMENT.md#9-configuration-reference).

| Variable | Default | Meaning |
|---|---|---|
| `AUTONAV_SOURCE__TYPE` | `synthetic` | Source at start-up: `synthetic`, `webcam`, `ip`, `video`, `images`, `tum` |
| `AUTONAV_SOURCE__CAMERA` | `synthetic` | Camera profile in `config/cameras/` (intrinsics + distortion) |
| `AUTONAV_SOURCE__PROCESSING_WIDTH` | `640` | Frames are resized to this width before processing |
| `AUTONAV_SLAM__N_FEATURES` | `1500` | ORB features per frame |
| `AUTONAV_SLAM__LOOP_CLOSING` | `true` | Recognise revisited places and remove drift |
| `AUTONAV_SLAM__LOOP_CONSISTENCY` | `3` | Keyframes in a row that must agree before a loop is accepted |
| `AUTONAV_PERCEPTION__ENABLED` | `true` | YOLO on or off |
| `AUTONAV_PERCEPTION__CONFIDENCE` | `0.35` | Detection threshold |
| `AUTONAV_PERCEPTION__DEVICE` | auto | `cpu`, `cuda:0`, … |
| `AUTONAV_PLANNING__ENABLED` | `true` | Occupancy grid + A\* on or off |
| `AUTONAV_SERVER__DATA_DIR` | `data` | The only folder the API reads media from; also holds the database and maps |
| `AUTONAV_SERVER__SAVE_MAPS` | `true` | Save every run's map when it ends |
| `AUTONAV_SERVER__CORS_ORIGINS` | `["http://localhost:5173"]` | Browser origins allowed to call the API (JSON list) |
| `AUTONAV_SERVER__MAX_UPLOAD_MB` | `500` | Upload size limit |
| `AUTONAV_LOGGING__JSON_FORMAT` | `false` | One JSON object per log line (for production) |
| `AUTONAV_CONFIG` | – | Use another YAML file instead of `default.yaml` |

## API

Interactive docs are at `http://localhost:8000/docs`.

| Method | Path | |
|---|---|---|
| GET | `/api/video_feed` | MJPEG stream with the overlay (features, boxes, path, status) |
| WS | `/ws/telemetry` · `/ws/map` | Telemetry at 10 Hz · map snapshot when it changes (≤ 2 Hz) |
| POST | `/api/source` | Start a source: `synthetic`, `webcam`, `ip` (phone), `video`, `images`, `tum` |
| POST | `/api/upload` · `/api/stop` · `/api/slam/reset` | Upload a video and play it · stop and save the run · clear the map |
| POST, DELETE | `/api/navigation/goal` | Set or clear a manual goal `{x, z}` |
| GET | `/api/runs` · `/api/runs/{id}` · `/api/runs/{id}/detections` · `/api/runs/{id}/trajectory` | Run history, one run, people seen, trajectory file |
| POST | `/api/runs/{id}/load_map` | Load that run's map into the running SLAM |
| DELETE | `/api/runs/{id}` | Delete a run with its map and trajectory |
| GET | `/api/health` · `/api/devices` · `/api/cameras` · `/api/datasets` | Status · cameras on this computer · camera profiles · datasets |

Errors are FastAPI's standard `{"detail": ...}` with a matching status (400, 404, 409, 413, 415, 422).
The full table is in the [technical document](docs/TECHNICAL_DOCUMENT.md#8-rest-and-websocket-api).

## Testing and evaluation

```powershell
cd backend
python -m pytest -m "not slow"          # 34 unit tests (~15 s): geometry, matching, optimisers, init, Sim3, pose graph, A*, API
python -m pytest -m slow                # 4 end-to-end runs: room, 40 m loop, map save/load, run history through the API
python -m ruff check autonav tests scripts
python scripts\run_slam.py --tum data\datasets\rgbd_dataset_freiburg1_xyz --camera tum_fr1             # ATE / RPE printed
python scripts\run_slam.py --tum data\datasets\synthetic_corridor_side --camera synthetic [--no-loop]
python scripts\evaluate_trajectory.py <groundtruth.txt> results\trajectory_tum.txt --plot results\ate.png
cd ..\frontend
npm run lint; npm run build
```

## Deployment status

**Not deployed yet, on purpose.** The container setup exists (Docker images, nginx proxy,
health check, JSON logs) and CI builds it, but a public link today would:

- **not show the main feature**: a cloud server has no camera, and a phone on home Wi-Fi cannot
  reach it. Live camera online needs browser camera streaming + HTTPS (planned next);
- **cost money all the time**: YOLO + SLAM need about 2 vCPU and 4–8 GB RAM, more than a
  free-tier instance;
- **be open to everyone**: one server runs one SLAM session, with no login yet.

The reasoning and the step-by-step plan are in the
[technical document](docs/TECHNICAL_DOCUMENT.md#13-deployment-status-pending).

## Limits

- **Scale is relative.** One camera cannot measure distance; the map is in map units and its
  scale drifts slowly (loop closure corrects it). An IMU or a depth camera would make it metric.
- **Flat-scene start.** If the first view is mostly one plane, initialisation waits for clear
  motion (about 4 s on TUM fr1_xyz) instead of risking a mirrored map. Moving sideways starts it in about 0.5 s.
- **One thread.** Mapping and loop correction run on the tracking thread, so a loop correction
  pauses tracking for 1.5–10 s. A separate mapping thread is the next step.
- **No keyframe culling yet**, so memory grows with the length of a run.
- **Python, not C++.** Slower than ORB-SLAM3, but every step is readable and explained.
- **Not tested yet:** a real phone stream end to end, a full `docker compose up`, PostgreSQL
  instead of SQLite.

## Project layout

```
backend/autonav/  slam/ (the SLAM core), perception/ (YOLO), planning/ (grid, A*), pipeline/ (sources,
                  processing thread), storage/ (SQLite), api/ (FastAPI), viz/, sim/ (rendered worlds)
backend/config/   default.yaml, camera profiles, ORB vocabulary
backend/scripts/  run_slam, evaluate_trajectory, render_synthetic, download_tum, calibrate_camera, train_vocabulary
backend/tests/    38 pytest tests (unit + end-to-end SLAM)
frontend/         React + three.js dashboard, nginx Docker image
docs/             technical document, end-to-end flow, images
legacy/           version 1 (the original college project), unchanged
.github/          CI: lint, tests, end-to-end SLAM runs, Docker build
```

Built by **Meet Gupta**. Version 1 started as a college project; version 2 is a full rebuild as a
real visual SLAM system.
