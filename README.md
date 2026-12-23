<div align="center">

# AutoNav Vision SLAM

**Monocular ORB visual SLAM written from scratch in Python, with YOLO11 semantic masking,
loop closure, A\* navigation on the SLAM map, a run-history database and a live 3-D dashboard.**

[![CI](https://github.com/meetgupta2274-code/AutoNav-Vision-SLAM/actions/workflows/ci.yml/badge.svg)](https://github.com/meetgupta2274-code/AutoNav-Vision-SLAM/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-images%20built%20in%20CI-2496ED?logo=docker&logoColor=white)

**1.0 cm ATE on TUM RGB-D fr1_xyz** · **loop closure cuts drift 9.3 → 3.6 cm on a 40 m loop** · **38 automated tests in CI**

</div>

---

## Table of contents

- [Overview](#overview)
- [Key features](#key-features)
- [Results](#results)
- [System architecture](#system-architecture)
- [Tech stack](#tech-stack)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Datasets and evaluation](#datasets-and-evaluation)
- [Testing and quality](#testing-and-quality)
- [Configuration](#configuration)
- [API at a glance](#api-at-a-glance)
- [Project structure](#project-structure)
- [Documentation](#documentation)
- [Deployment status](#deployment-status)
- [Limitations and roadmap](#limitations-and-roadmap)
- [Acknowledgements](#acknowledgements)
- [Author](#author)

---

## Overview

AutoNav Vision SLAM takes a **single ordinary camera** (a webcam, a phone, a video or a
benchmark dataset) and, frame by frame:

1. estimates the **6-DoF pose** of the camera (where it is and where it looks);
2. builds a sparse **3-D map** of the scene from ORB features;
3. detects people with **YOLO11 + ByteTrack**, removes moving objects from the SLAM and
   **places each person in the 3-D map**;
4. turns the map into a **top-down occupancy grid** and plans an **A\*** path from the
   camera's real position to a target;
5. streams everything to a **React + three.js dashboard** and records each session in a
   **database**, with its map, so any map can be **loaded again** later.

The SLAM core (initialisation, tracking, local mapping, bundle adjustment, place
recognition, Sim3 loop correction, pose-graph optimisation) is **our own Python code**,
built on OpenCV, NumPy and SciPy. It does not wrap ORB-SLAM or any other SLAM library.

The project started as a college project (version 1, kept in [`legacy/`](legacy)) that
detected people and ran A\* on an image grid. Version 2 is a full rebuild as a real
visual SLAM system with production engineering around it.

## Key features

| Area | What it does |
|---|---|
| **Visual SLAM** | ORB features on an 8-level pyramid, two-view initialisation (Essential matrix / Homography with mirrored-solution protection), constant-velocity tracking, PnP relocalisation, keyframes, triangulation, **local bundle adjustment** with our own Levenberg–Marquardt + Schur-complement solver |
| **Loop closure** | ORB **bag of words** (4 096-word vocabulary) for place recognition, **Sim3** RANSAC + reprojection refinement (fixes scale drift), Sim3 **pose-graph optimisation** and **global BA** |
| **Semantic perception** | **YOLO11 + ByteTrack**: people, vehicles and animals are **masked out of the SLAM** (dynamic-object-aware), and each tracked person gets a **3-D position** in the map |
| **Navigation** | Top-down **occupancy grid** from the SLAM map (free / obstacle / unknown + safety margin), **A\*** from the real camera pose, automatic target ranking or a goal clicked on the grid |
| **Inputs** | Built-in synthetic room (exact ground truth), **webcam** with a device picker, **phone camera** over Wi-Fi (IP Webcam / any MJPEG or RTSP stream), **video upload**, image folders, **TUM RGB-D** sequences |
| **Run history** | Every session is stored in **SQLite** (SQLAlchemy): frames, % tracked, keyframes, points, loops, distance, people seen, ATE when ground truth exists |
| **Map persistence** | Each run's map is saved to a compressed file; **Load map** relocalises a new session inside an old map and keeps extending it |
| **Dashboard** | Live annotated video (MJPEG), interactive **3-D point cloud** with trajectory and loop links, occupancy grid with the path, live telemetry, **Runs** page, Start / **Stop** controls |
| **Engineering** | Typed config (YAML + environment variables), JSON logging, OpenAPI docs, input validation, Docker + nginx, GitHub Actions CI (lint, unit tests, end-to-end SLAM runs, Docker build) |

## Results

Absolute trajectory error (ATE, RMSE after Sim(3) alignment, the standard monocular metric),
measured with [`scripts/run_slam.py`](backend/scripts/run_slam.py):

| Sequence | Frames tracked | ATE, loop closing off | ATE, loop closing on |
|---|---|---|---|
| **TUM RGB-D fr1_xyz** (real hand-held camera, 7.0 m) | 677 / 798 | 1.05 cm | **1.01 cm** |
| Synthetic room (300 frames, 5.3 m) | 296 / 300 | — | **0.57 cm** |
| Synthetic corridor loop (1 000 frames, 40.5 m) | 986 / 1 000 | 9.3 cm | **3.6 cm** |
| Same corridor, simulated cheap camera (fewer features, pixel noise) | 986 / 1 000 | 13.2 cm | **3.1 cm** |

For reference, the published C++ ORB-SLAM reaches about **0.9 cm** on fr1_xyz.
Normal frames take **20–70 ms** on a laptop CPU. Full details and footnotes are in the
[technical document](docs/TECHNICAL_DOCUMENT.md#11-testing-and-evaluation).

## System architecture

```mermaid
flowchart LR
    SRC["Frame source<br/>webcam · phone · video · dataset · demo room"] --> Y["YOLO11 + ByteTrack"]
    Y -->|"moving-object mask"| S["ORB SLAM<br/>track · map · BA · loop closure"]
    SRC --> S
    S -->|"pose + 3-D points"| L["Person localiser"]
    Y --> L
    S --> G["Occupancy grid"]
    G --> A["A* planner + target ranking"]
    L --> A
    S --> DB[("SQLite run history<br/>+ saved maps")]
    A --> O["Overlay + telemetry"]
    O -->|"MJPEG · WebSocket"| UI["React dashboard<br/>video · 3-D map · grid · runs"]
```

All processing runs in **one background thread**. The FastAPI server only reads the
latest results from a lock-protected shared state, so slow processing never blocks the
API. The [end-to-end flow document](docs/END_TO_END_FLOW.md) follows one frame and every
user action through the system.

## Tech stack

| Layer | Technology |
|---|---|
| SLAM core | Python 3.12, OpenCV 4 (ORB, RANSAC, PnP), NumPy, SciPy (rotations, KD-trees, linear algebra) |
| Perception | Ultralytics **YOLO11n**, ByteTrack (`lap`), PyTorch (CPU) |
| Backend | **FastAPI**, Uvicorn, Pydantic v2, pydantic-settings, MJPEG streaming, WebSockets |
| Database | **SQLAlchemy 2** on **SQLite** (WAL mode). Other databases such as PostgreSQL are supported in the code but not tested yet |
| Frontend | **React 19**, Vite 5, Tailwind CSS, **three.js** (`@react-three/fiber`, `drei`), lucide icons |
| Quality | pytest, ruff, ESLint, GitHub Actions |
| Delivery | Docker (CPU PyTorch image, non-root user, health check), nginx reverse proxy, Docker Compose |

## Getting started

### Prerequisites

- **Python 3.10+** (CI uses 3.12)
- **Node.js 18+** (CI uses 20)
- Windows, Linux or macOS. Commands below are for Windows PowerShell.

### 1. Install

```powershell
git clone https://github.com/meetgupta2274-code/AutoNav-Vision-SLAM.git
cd AutoNav-Vision-SLAM
python -m venv myenv
.\myenv\Scripts\Activate.ps1
pip install -r backend\requirements-dev.txt
cd frontend; npm install; cd ..
```

### 2. Get the YOLO weights (one time)

The weights (`backend/models/yolo11n.pt`, about 5 MB) are not stored in git. Without
them the app still runs, with perception switched off.

```powershell
mkdir backend\models -Force; cd backend\models
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
cd ..\..
```

### 3. Run

Two terminals, environment activated in the first:

```powershell
cd backend; python -m autonav          # API + SLAM on http://localhost:8000
```

```powershell
cd frontend; npm run dev               # dashboard on http://localhost:5173
```

Or start both at once with `.\run.bat`.

Open **http://localhost:5173**. The synthetic demo room starts automatically.
Interactive API docs: **http://localhost:8000/docs**.

### Run with Docker

```bash
docker compose up --build
```

Dashboard on **http://localhost:8080**. nginx serves the dashboard and forwards API,
video and WebSocket traffic to the backend. Docker Desktop cannot pass a local webcam
into a container, so use the demo room, a dataset, an uploaded video or a phone stream.

> **Status:** CI builds both images on every push, but a full `docker compose up` run
> has not been tested yet. The tested way to run the project is the local setup above.

## Usage

### Choose a source

| Source | How |
|---|---|
| **Demo room** | Starts automatically. A rendered room with exact ground truth, no camera needed. |
| **Webcam** | Choose *Webcam*, pick the device from the list, pick a camera profile, press **Start**. Move the camera **sideways** for the first second so the map can initialise. |
| **Phone** | See below. Best for walking around a room. |
| **Dataset** | Any TUM-format sequence or video file inside `backend/data/` appears under *Dataset*. |
| **Upload** | Upload a video file from the dashboard (type and size checked, last 5 kept). |

Press **Stop** at any time: the camera is released, the map stays on screen and the run
is saved.

### Use a phone's back camera

1. Install **IP Webcam** (Android, free) from the Play Store.
2. Open it and tap **Start server**. It shows an address such as `http://192.168.1.5:8080`.
3. Keep the phone and the computer on the **same Wi-Fi**.
4. In the dashboard choose **Phone**, paste the address and press **Start**.

Any network camera with an MJPEG or RTSP stream works the same way. The stream
reconnects by itself if the Wi-Fi drops.

### Calibrate your camera (recommended)

Without calibration the `webcam_default` profile assumes a 60° field of view. It works,
but pose and scale are approximate. To calibrate, print a 9×6 checkerboard and run:

```powershell
cd backend
python scripts\calibrate_camera.py --name my_webcam                   # live: SPACE = capture, ENTER = finish
python scripts\calibrate_camera.py --name my_phone --images photos\   # from saved photos
```

The new profile appears in the dashboard's camera list.

### Runs, saved maps and the database

- Every **Start** creates a run. **Stop**, switching source or the end of a video closes
  it, saves its map (`backend/data/maps/run_<id>.npz`) and trajectory
  (`backend/data/runs/`), and computes ATE when ground truth exists.
- The **Runs** tab lists all runs, with buttons to **load the map**, view
  **detections**, download the **trajectory** and **delete** the run.
- **Load map**: start the same camera, press *Load map* on an old run and point the
  camera at a place from that map. The SLAM relocalises in it and keeps extending it.
- The database is one file, `backend/data/autonav.db`. Nothing to install.

## Datasets and evaluation

```powershell
cd backend
python scripts\render_synthetic.py                                   # synthetic room with ground truth
python scripts\render_synthetic.py --world corridor --look 45 --frames 1000 --out data\datasets\synthetic_corridor_side
python scripts\download_tum.py freiburg1_xyz                         # TUM RGB-D benchmark (~0.4 GB)
python scripts\run_slam.py --tum data\datasets\rgbd_dataset_freiburg1_xyz --camera tum_fr1
python scripts\evaluate_trajectory.py data\datasets\rgbd_dataset_freiburg1_xyz\groundtruth.txt results\trajectory_tum.txt --plot results\ate.png
```

`run_slam.py` prints ATE and RPE automatically when the sequence has a `groundtruth.txt`.
Add `--no-loop` to compare with loop closing switched off.

## Testing and quality

```powershell
cd backend
python -m pytest -m "not slow"      # 34 unit tests, about 15 s
python -m pytest -m slow            # 4 end-to-end runs: room, 40 m loop, map save/load, run history via the API
python -m ruff check autonav tests scripts
cd ..\frontend; npm run lint; npm run build
```

GitHub Actions runs all of these, plus a Docker image build, on every push to `main`.

## Configuration

All settings live in [`backend/config/default.yaml`](backend/config/default.yaml). Any
value can be overridden with an environment variable (prefix `AUTONAV_`, `__` for
nesting):

```powershell
$env:AUTONAV_SOURCE__TYPE = "webcam"
$env:AUTONAV_PERCEPTION__ENABLED = "false"
$env:AUTONAV_SLAM__N_FEATURES = "2000"
$env:AUTONAV_LOGGING__JSON_FORMAT = "true"
```

The full list of settings is in the
[technical document](docs/TECHNICAL_DOCUMENT.md#9-configuration-reference).

## API at a glance

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Liveness, pipeline and database status |
| `GET` | `/api/video_feed` | MJPEG stream with the overlay |
| `WS` | `/ws/telemetry`, `/ws/map` | Live telemetry (10 Hz) and map snapshots (≤ 2 Hz) |
| `POST` | `/api/source`, `/api/upload`, `/api/stop` | Start a source, upload a video, stop |
| `GET` | `/api/devices`, `/api/cameras`, `/api/datasets` | Cameras, camera profiles and datasets available |
| `POST` / `DELETE` | `/api/navigation/goal` | Set or clear a manual navigation goal |
| `GET` / `POST` / `DELETE` | `/api/runs/…` | Run history, detections, trajectory, load map, delete |

The full table is in the [technical document](docs/TECHNICAL_DOCUMENT.md#8-rest-and-websocket-api).
Interactive docs: `http://localhost:8000/docs`.

## Project structure

```
AutoNav-Vision-SLAM/
├── backend/
│   ├── autonav/
│   │   ├── slam/          # the SLAM core: features, tracking, mapping, BA, loop closure, persistence
│   │   ├── perception/    # YOLO11 detector, dynamic mask, 3-D person localiser
│   │   ├── planning/      # occupancy grid, A*, target ranking
│   │   ├── pipeline/      # frame sources + the processing thread
│   │   ├── storage/       # SQLite run-history database
│   │   ├── api/           # FastAPI app and request schemas
│   │   ├── viz/           # overlay drawing
│   │   ├── sim/           # synthetic worlds with exact ground truth
│   │   ├── config.py      # typed settings
│   │   └── evaluation.py  # ATE / RPE
│   ├── config/            # default.yaml, camera profiles, ORB vocabulary
│   ├── scripts/           # calibrate, render, download, run offline, evaluate, train vocabulary
│   └── tests/             # pytest suite (unit + end-to-end)
├── frontend/              # React + Vite + Tailwind + three.js dashboard
├── docs/                  # technical document, end-to-end flow
├── legacy/                # version 1 (college project), unchanged
├── docker-compose.yml
└── run.bat                # one-click local start (Windows)
```

Every file is described in the
[technical document](docs/TECHNICAL_DOCUMENT.md#3-repository-structure-what-every-file-does).

## Documentation

| Document | Contents |
|---|---|
| [Technical document](docs/TECHNICAL_DOCUMENT.md) | Architecture, what every folder and file does, the SLAM algorithms, perception, navigation, storage, API, configuration, testing, CI/CD, deployment status, limitations |
| [End-to-end flow](docs/END_TO_END_FLOW.md) | Start-up, the life of one frame, every user action (start, stop, upload, load map, goal, delete), run lifecycle, threading, shutdown and crash recovery |
| [`backend/data/README.md`](backend/data/README.md) | Layout of the runtime data folder |

## Deployment status

**Cloud deployment is pending, on purpose.** The container setup is written (Docker
images, nginx reverse proxy, health check, JSON logs) and CI builds the images on every
push; a full container run is still to be tested.
It is not hosted publicly yet for these reasons:

- **Compute cost.** YOLO + SLAM need about 2 vCPU and 4–8 GB RAM to run smoothly. A
  free-tier micro instance (1 GB) is too small, and a suitable instance running 24/7
  costs money.
- **Live camera.** A cloud server has no camera, and a phone on home Wi-Fi is not
  reachable from the cloud. Live camera online needs a browser-to-server camera stream
  and HTTPS, which is the next feature planned.
- **Single-user design and no login yet.** One server runs one SLAM session. Before a
  public link, visitors need their own sessions (or a read-only demo mode) and the
  control endpoints need authentication and rate limits.

The full reasoning and the deployment plan are in the
[technical document](docs/TECHNICAL_DOCUMENT.md#13-deployment-status-pending).

## Limitations and roadmap

- **Monocular scale** is relative (map units) and drifts slowly. An IMU or a depth
  camera would make it metric.
- **Local mapping and loop correction run on the tracking thread**. A loop correction
  pauses tracking for a few seconds. Next step: a separate mapping thread.
- **Flat-scene start**: when the first view is mostly one plane, initialisation waits
  for unambiguous motion instead of risking a mirrored map.
- **No keyframe culling** yet, so memory grows with the length of a run.
- **Roadmap:** browser camera streaming, multi-session support and authentication, a
  mapping thread, keyframe culling, then cloud deployment.

## Acknowledgements

- Mur-Artal, Montiel and Tardós, *ORB-SLAM* (IEEE T-RO 2015) and Mur-Artal and Tardós,
  *ORB-SLAM2* (IEEE T-RO 2017): the design this SLAM follows.
- Sturm et al., *A Benchmark for the Evaluation of RGB-D SLAM Systems* (IROS 2012):
  the TUM RGB-D dataset (CC BY 4.0) and its evaluation method.
- Gálvez-López and Tardós, *Bags of Binary Words for Fast Place Recognition in Image
  Sequences* (IEEE T-RO 2012).
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) and ByteTrack.

## Author

**Meet Gupta**
