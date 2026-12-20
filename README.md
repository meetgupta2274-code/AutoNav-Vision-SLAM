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
* Comes with a **synthetic textured room** that has exact ground truth, so it can
  be tested and demonstrated without a camera.

Accuracy on the real **TUM RGB-D freiburg1_xyz** benchmark (798 frames, 8.0 m of hand-held motion): **ATE RMSE 2.5 cm (0.31 % of the path)**, 796 / 798 frames tracked, no resets (published C++ ORB-SLAM: about 0.9 cm on the same sequence).
On the synthetic room (300 frames, one full 5.3 m loop, `scripts/run_slam.py`): **ATE RMSE 1.0 cm (0.19 % of the path)**, 99 % of frames tracked, no resets, median 49 ms per frame on a laptop CPU.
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

## Datasets and evaluation

```powershell
cd backend
python scripts\render_synthetic.py                       # synthetic room with ground truth
python scripts\download_tum.py freiburg1_xyz             # TUM RGB-D benchmark (~0.4 GB)
python scripts\run_slam.py --tum data\datasets\rgbd_dataset_freiburg1_xyz --camera tum_fr1
python scripts\evaluate_trajectory.py data\datasets\rgbd_dataset_freiburg1_xyz\groundtruth.txt results\trajectory_tum.txt --plot results\ate.png
```

`run_slam.py` prints ATE / RPE automatically when the sequence has a
`groundtruth.txt`. Datasets in `backend/data/` also appear under **Dataset** in the dashboard.

## Tests and quality

```powershell
cd backend
..\myenv\Scripts\python -m pytest -m "not slow"   # 27 unit tests, ~5 s
..\myenv\Scripts\python -m pytest -m slow         # full SLAM on rendered images vs ground truth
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

No loop closure yet; local mapping runs on the tracking thread; monocular scale
is relative (map units). Details and next steps are in the
[architecture document](docs/ARCHITECTURE.md#10-known-limitations-and-next-steps).

## License

MIT.
