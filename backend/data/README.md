# data/

Everything the backend may open through the API lives here (it refuses paths
outside this folder). Contents are git-ignored.

```
data/
  datasets/
    synthetic_room/                    <- python scripts/render_synthetic.py
    rgbd_dataset_freiburg1_xyz/        <- python scripts/download_tum.py freiburg1_xyz
  uploads/                             <- videos uploaded from the dashboard (last 5 kept)
  autonav.db                           <- run history database (SQLite)
  maps/run_<id>.npz                    <- saved map of each run (load it from the Runs page)
  runs/run_<id>_trajectory.txt         <- trajectory of each run (TUM format)
  my_walk.mp4                          <- any video you copy here shows up under "Dataset"
```
