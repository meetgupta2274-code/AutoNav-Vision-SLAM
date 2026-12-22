# AutoNav Vision SLAM

> Monocular **ORB visual SLAM** written from scratch in Python (OpenCV, NumPy,
> SciPy), with **YOLO11** semantic masking and **A\*** navigation on the map the
> SLAM builds, served by FastAPI and shown in a React + three.js dashboard.

Author: Meet Gupta

![CI](https://github.com/meetgupta2274-code/AutoNav-Vision-SLAM/actions/workflows/ci.yml/badge.svg)

## What it does

* Tracks the **6-DoF camera pose** in every frame and builds a sparse **3-D map**
  from ORB features: two-view initialisation (Essential matrix / Homography),
  motion-model tracking, PnP relocalisation, keyframes, triangulation and
  **local bundle adjustment** (own Levenberg–Marquardt solver with the Schur complement).
* Uses **YOLO11 + ByteTrack** to find people. Moving objects are **masked out of
  the SLAM**, and each person is **placed in the 3-D map**.
* Builds a **top-down occupancy grid** from the map and plans an **A\* path** from
  the real camera position to the best person or to any point you click.
* Streams everything to a **dashboard**: annotated video, 3-D point cloud with
  trajectory, occupancy grid with the path, and live telemetry.
* **Loop closure**: recognises revisited places (ORB bag of words), measures the
  drift with a Sim3 (including scale), merges the map and corrects the whole
  trajectory (Sim3 pose graph + global BA).
* **Run history (database)**: every session is saved in SQLite with its numbers,
  detected people, map and trajectory; a **Runs** page lists them, and any saved
  **map can be loaded again** (the SLAM then finds itself in it).
* **Stop button** (camera off, map kept and saved), a **camera picker** for the
  computer's cameras, and a **Phone** source to use a phone's back camera over Wi-Fi.
* Comes with a **synthetic textured room** that has exact ground truth, so it can
  be tested and demonstrated without a camera.

Accuracy (ATE after Sim(3) alignment):

* **TUM RGB-D fr1_xyz** (real camera): **1.0 cm** (published C++ ORB-SLAM: ~0.9 cm).
* Synthetic 40 m corridor loop: **9.3 cm → 3.6 cm** with loop closure
  (simulated cheap camera: 13.2 → 3.1 cm).
* Synthetic room: 0.6 cm over 5.3 m.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for how every part works.

## Quick start (Windows, local)

Requirements: Python 3.10+ and Node.js 18+.

```powershell
python -m venv myenv
myenv\Scripts\pip install -r backend\requirements-dev.txt
cd frontend; npm install; cd ..
.\run.bat
```

Open **http://localhost:5173**. The demo room starts automatically. The API docs
are at http://localhost:8000/docs.

Manual start:

```powershell
cd backend; ..\myenv\Scripts\python -m autonav      # backend on :8000
cd frontend; npm run dev                           # dashboard on :5173
```

The YOLO weights (`backend/models/yolo11n.pt`) are not in git. If they are
missing, the app still runs with perception switched off. To get them:
`cd backend\models; ..\..\myenv\Scripts\python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"`.

## Quick start (Docker)

```bash
docker compose up --build
```

Dashboard on **http://localhost:8080**. Docker Desktop cannot pass a webcam into
the container, so use the demo room, a dataset or an uploaded video there.

## Using your own camera

1. Print a 9×6 checkerboard and run
   `python scripts/calibrate_camera.py --name my_webcam` in `backend/`.
2. In the dashboard choose **Webcam**, select the `my_webcam` profile, press **Start**.
3. Move the camera **sideways** (not only rotating) for the first second, so the
   map can initialise. Without calibration, `webcam_default` guesses a
   60° field of view: it works, but pose and scale are approximate.

## Using your phone's back camera

SLAM works best when the camera moves around a room, so a phone you carry is
ideal. One-time setup (about 2 minutes):

1. Install **IP Webcam** (Android, free) from the Play Store.
2. Open it, scroll down and tap **Start server**. It shows an address like
   `http://192.168.1.5:8080`.
3. Keep the phone and the computer on the **same Wi-Fi**.
4. In the dashboard choose **Phone**, paste that address, press **Start**.

Any network camera with an MJPEG/RTSP stream works the same way (`http://...`
or `rtsp://...`). Without calibrating the phone, choose `webcam_default`; for
better accuracy, calibrate it (photos of a checkerboard + `calibrate_camera.py --images`).

## Runs, saved maps and the database

* Every **Start** creates a run; **Stop**, switching source or the end of a video
  closes it and saves its map (`backend/data/maps/run_<id>.npz`) and trajectory
  (`backend/data/runs/`).
* The **Runs** page shows all runs (frames, % tracked, keyframes, points, loops,
  people seen, accuracy when ground truth exists). Buttons: load map, detections,
  download trajectory, delete.
* **Load map**: start the same camera, then press load on an old run, and point the
  camera at a place from that map: it relocalises and keeps extending the old map.
* The database is one SQLite file, `backend/data/autonav.db` (nothing to install).
  To use PostgreSQL instead, set `AUTONAV_SERVER__DATABASE_URL=postgresql://...`.

## Datasets and evaluation

```powershell
cd backend
python scripts\render_synthetic.py                       # synthetic room with ground truth
python scripts\render_synthetic.py --world corridor --look 45 --frames 1000 --out data\datasets\synthetic_corridor_side   # 40 m loop
python scripts\download_tum.py freiburg1_xyz             # TUM RGB-D benchmark (~0.4 GB)
python scripts\run_slam.py --tum data\datasets\rgbd_dataset_freiburg1_xyz --camera tum_fr1
python scripts\evaluate_trajectory.py data\datasets\rgbd_dataset_freiburg1_xyz\groundtruth.txt results\trajectory_tum.txt --plot results\ate.png
```

Add `--no-loop` to `run_slam.py` to compare with loop closing switched off. `run_slam.py` prints ATE / RPE automatically when the sequence has a
`groundtruth.txt`. Datasets in `backend/data/` also appear under **Dataset** in the dashboard.

## Tests and quality

```powershell
cd backend
..\myenv\Scripts\python -m pytest -m "not slow"   # 34 unit tests, ~15 s
..\myenv\Scripts\python -m pytest -m slow         # 4 full runs: room, 40 m loop, map save/load, run history through the API
..\myenv\Scripts\python -m ruff check autonav tests scripts
cd ..\frontend; npm run lint; npm run build
```

GitHub Actions runs all of these, plus a Docker build, on every push.

## Configuration

`backend/config/default.yaml`. Every value can be overridden with an environment
variable, for example `AUTONAV_SOURCE__TYPE=webcam`,
`AUTONAV_PERCEPTION__ENABLED=false` or `AUTONAV_SLAM__N_FEATURES=2000`.

## Project layout

```
backend/   autonav/ (slam, perception, planning, pipeline, api, viz, sim), config/, scripts/, tests/
frontend/  React dashboard (video, 3-D map, occupancy grid, telemetry)
docs/      ARCHITECTURE.md
legacy/    version 1 (college project): notebook and the first FastAPI backend
```

## Limitations

Local mapping and loop correction run on the tracking thread (a loop correction
pauses tracking for a few seconds); monocular scale is relative (map units). Details and next steps are in the
[architecture document](docs/ARCHITECTURE.md#10-known-limitations-and-next-steps).

## License

MIT.
