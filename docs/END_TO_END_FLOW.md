# AutoNav Vision SLAM — End-to-End Flow

| | |
|---|---|
| **Project** | AutoNav Vision SLAM (version 2.0.0) |
| **Author** | Meet Gupta |
| **Purpose** | Follow the system step by step: start-up, the life of one frame, every user action, the life of a run, shutdown and recovery |
| **Related** | [README](../README.md) · [Technical document](TECHNICAL_DOCUMENT.md) |

---

## Contents

1. [The big picture in one diagram](#1-the-big-picture-in-one-diagram)
2. [Flow A — Start-up](#2-flow-a--start-up)
3. [Flow B — The life of one frame](#3-flow-b--the-life-of-one-frame)
4. [Flow C — From the backend to the screen](#4-flow-c--from-the-backend-to-the-screen)
5. [Flow D — Starting a source](#5-flow-d--starting-a-source)
6. [Flow E — Uploading a video](#6-flow-e--uploading-a-video)
7. [Flow F — Stop](#7-flow-f--stop)
8. [Flow G — Loading a saved map](#8-flow-g--loading-a-saved-map)
9. [Flow H — Navigation goal and reset](#9-flow-h--navigation-goal-and-reset)
10. [Flow I — Runs page and deleting a run](#10-flow-i--runs-page-and-deleting-a-run)
11. [Flow J — The life of a run](#11-flow-j--the-life-of-a-run)
12. [Flow K — Loop closure during a run](#12-flow-k--loop-closure-during-a-run)
13. [Flow L — Shutdown, crash recovery and failures](#13-flow-l--shutdown-crash-recovery-and-failures)
14. [Flow M — Offline evaluation (no server)](#14-flow-m--offline-evaluation-no-server)
15. [Where each step lives in the code](#15-where-each-step-lives-in-the-code)

---

## 1. The big picture in one diagram

```mermaid
flowchart TB
    subgraph Browser["Browser (React dashboard)"]
        UI["Buttons: Start · Stop · Reset · Upload · Load map · Delete · click on grid"]
        V["Video panel (MJPEG)"]
        T["Telemetry panel"]
        M3["3-D map + occupancy grid"]
        R["Runs page"]
    end

    subgraph API["FastAPI (event loop)"]
        REST["REST endpoints"]
        MJ["/api/video_feed"]
        WS1["/ws/telemetry"]
        WS2["/ws/map"]
    end

    subgraph PIPE["Pipeline thread"]
        CMD["apply pending commands"]
        SRC["read frame"]
        PROC["YOLO → SLAM → localise → plan → overlay"]
        PUB["publish to SharedState"]
        REC["record run"]
    end

    CAM["Camera reader thread<br/>(webcam / phone)"]
    DB[("SQLite<br/>autonav.db")]
    FILES[("data/maps · data/runs · data/uploads")]

    UI -->|"HTTP"| REST
    REST -->|"pending slot (_cmd_lock)"| CMD
    REST --> DB
    CMD --> SRC
    CAM --> SRC
    SRC --> PROC --> PUB
    PROC --> REC --> DB
    REC --> FILES
    PUB -->|"state.lock"| MJ --> V
    PUB --> WS1 --> T
    PUB --> WS2 --> M3
    REST --> R
```

**Two rules make the system safe and responsive:**

1. **The API never touches the SLAM.** It only drops a request into a "pending" slot
   (protected by `_cmd_lock`). The pipeline thread picks it up at the start of its next
   loop.
2. **The pipeline never waits for the API.** It writes its newest results into
   `SharedState` (protected by `state.lock`); the API copies them out when a client asks.

---

## 2. Flow A — Start-up

Command: `python -m autonav` (in `backend/`).

| # | Step | Code |
|---|---|---|
| 1 | Load settings: `config/default.yaml`, then `AUTONAV_*` environment variables on top | `config.get_settings` |
| 2 | Start Uvicorn with the app factory on `host:port` (default `0.0.0.0:8000`) | `__main__.main` |
| 3 | Configure logging (text, or JSON lines in Docker) | `logging_setup.setup_logging` |
| 4 | Create the `Pipeline`: open the database (create tables if needed, SQLite in WAL mode, foreign keys on) | `Pipeline.__init__`, `storage.db.Database` |
| 5 | Mark runs left as `running` by a previous crash as `interrupted` | `Database.mark_interrupted` |
| 6 | Load YOLO11 from `models/yolo11n.pt`. If it is missing or broken, perception is switched off with a message and everything else still works | `Pipeline._init_detector` |
| 7 | Register CORS, REST routes, the MJPEG route and the two WebSockets | `api.app.create_app` |
| 8 | Lifespan start: create `data/uploads/`; if `autostart` is on, start the pipeline thread | `lifespan` |
| 9 | The default source (the demo room) is already in the pending slot, so the first loop opens it and **run #N starts** | `Pipeline._run` → `_open_source` |

Then, in a second terminal, `npm run dev` starts Vite on port 5173. Vite proxies `/api`
and `/ws` to port 8000, so the browser talks to one origin. (In Docker, nginx does the
same job on port 8080.)

When the dashboard loads:

1. `App.jsx` opens two WebSockets (`/ws/telemetry`, `/ws/map`) through `useSocket`; the
   green dot in the header shows the connection.
2. `VideoFeed` points an `<img>` at `/api/video_feed` (MJPEG).
3. `SourceControls` fetches camera profiles (`/api/cameras`) and datasets
   (`/api/datasets`).

---

## 3. Flow B — The life of one frame

This loop runs in the pipeline thread for every frame (`Pipeline._run`).

```mermaid
flowchart TB
    A["(1) Apply pending commands<br/>(source, stop, reset, goal)"] --> B{"source open?"}
    B -- no --> Z["sleep 0.1 s"] --> A
    B -- yes --> C["(2) Read the newest frame"]
    C --> D{"frame ok?"}
    D -- "no, file ended" --> FIN["finish run ('finished')"] --> A
    D -- yes --> E["(3) Real-time pacing (files only)"]
    E --> F["(4) Resize to 640 px wide"]
    F --> G["(5) Create SLAM on first frame / load pending map"]
    G --> H["(6) YOLO + ByteTrack (every 2nd frame)"]
    H --> I["(7) Dynamic mask from moving-object boxes"]
    I --> J["(8) SLAM: process_image(frame, ts, mask)"]
    J --> K["(9) Place people in 3-D"]
    K --> L["(10) Record run (counts, detections, stats every 5 s)"]
    L --> M{"11. map changed?"}
    M -- yes --> N["occupancy grid + A* plan + publish map"]
    M -- no --> O["re-plan every 5 frames"]
    N --> P["(12) Draw overlay, encode JPEG, build telemetry"]
    O --> P
    P --> Q["(13) Publish to SharedState"] --> A
```

### Step by step

1. **Apply commands.** Take whatever the API left in the pending slots: a new source,
   stop, reset, a goal. (Map loads are applied in step 5, once a SLAM exists.)
2. **Read a frame.** `source.read()` returns `(ok, BGR image, timestamp)`.
   - Live sources (webcam, phone) have their own **reader thread** that always keeps
     only the newest frame, so the pipeline never processes a backlog of old frames.
   - Files (video, images, TUM) are read in order.
   - If a file has ended, the run is closed as `finished` and the loop idles.
3. **Pacing.** For files with `realtime: true`, wait so the video plays at its real
   speed. If the SLAM falls more than 1 s behind, it does not try to catch up.
4. **Resize** to `processing_width` (640 px) so speed does not depend on the camera
   resolution.
5. **Ensure the SLAM.** On the first frame of a source (or if the size changes) create
   a `SlamSystem` with the camera profile scaled to this size. If a map load is pending,
   apply it now (see [Flow G](#8-flow-g--loading-a-saved-map)).
6. **Perception.** Every 2nd frame, YOLO11 + ByteTrack return boxes, labels,
   confidences and stable track IDs. In between, the last boxes are reused.
7. **Dynamic mask.** Boxes of people, vehicles and animals (+ 8 px margin) are blanked
   out, so ORB finds no features on moving things.
8. **SLAM** (`SlamSystem.process_image`):
   1. extract ORB features (outside the mask), evenly spread over the image;
   2. if not initialised: try two-view initialisation against the reference frame;
   3. otherwise track: motion model → (fallback) reference keyframe → (if lost)
      relocalise with bag-of-words candidates + PnP → track the local map → pose
      optimisation;
   4. decide whether this frame becomes a **keyframe**; if yes: local mapping (new
      points, culling, fusion, local BA), early global BA at 5 and 10 keyframes, and
      **loop detection** (see [Flow K](#12-flow-k--loop-closure-during-a-run));
   5. return a `SlamResult`: state, pose, tracked points, counts, map version, loop event.
9. **Localise people.** For each target, take the median depth of map points on the
   ground near their feet and back-project the box centre: the person gets `x, y, z`.
10. **Record the run.** Count the frame (and whether it was tracked); log each tracked
    person at most every 2 s into a buffer; every 5 s write the buffer and the run's
    numbers to the database.
11. **Navigation.** If the map changed (and the map publish rate allows), rebuild the
    occupancy grid from a map snapshot, plan with A\*, and publish the map. Otherwise
    re-plan every 5 frames (or at once after a new goal).
12. **Overlay and telemetry.** Draw tracked features, boxes with IDs and 3-D positions,
    the path on the floor, status text, and the "LOOP CLOSED" banner (about 1.5 s after a
    loop). Encode as JPEG. Build the telemetry dictionary (FPS, timing, SLAM state,
    position, orientation, detections, navigation).
13. **Publish.** Under `state.lock`, store the JPEG (with a sequence number) and the
    telemetry. Back to step 1.

---

## 4. Flow C — From the backend to the screen

| Channel | Producer | Rate | Consumer |
|---|---|---|---|
| `GET /api/video_feed` (MJPEG, `multipart/x-mixed-replace`) | Sends the newest JPEG when its sequence number changes | ≤ 20 fps | `<img>` in `VideoFeed.jsx` |
| `WS /ws/telemetry` | Sends the newest telemetry | 10 Hz | `Telemetry.jsx`, header, `SourceControls` (running / stopped) |
| `WS /ws/map` | Sends the map only when `map_seq` changed | ≤ 2 Hz | `MapView3D.jsx` (three.js), `OccupancyMap.jsx` (canvas) |

In the browser:

- `useSocket` keeps the newest message and **reconnects** with back-off (0.5 s up to
  5 s) if the backend restarts.
- `MapView3D` turns the flat arrays into a coloured point cloud, keyframe markers, the
  trajectory line, loop links, the current camera and the planned path (rotated 180°
  about x for a y-up view).
- `OccupancyMap` decodes the base64 grid and draws cells, the path and targets; a click
  converts the pixel back to map coordinates for a goal.
- The **Stop** button is enabled only while `telemetry.source` is set and
  `telemetry.stopped` is false.

---

## 5. Flow D — Starting a source

The user picks **Demo room / Webcam / Phone / Dataset**, a camera profile, and presses
**Start**.

```mermaid
sequenceDiagram
    actor U as User
    participant FE as Dashboard
    participant API as FastAPI
    participant P as Pipeline thread
    participant DB as Database

    U->>FE: choose source + profile, press Start
    FE->>API: POST /api/source {type, index | url | path, camera}
    API->>API: validate (schema, phone URL, path inside data folder, profile exists)
    API->>P: put source in pending slot
    API-->>FE: 200 "switching to …"
    P->>P: next loop: apply commands
    P->>DB: finish the previous run ("stopped") + save its map
    P->>P: close old source, drop old SLAM, reset navigator and tracker
    P->>P: open new source (webcam / IpCameraSource / file / demo)
    P->>DB: start_run(type, name, camera) → new run id
    P->>P: first frame → new SlamSystem
    P-->>FE: telemetry shows new source and run id
```

Source-specific details:

| Source | What happens when it opens |
|---|---|
| **Webcam** | `WebcamSource(index)` opens the device (DirectShow on Windows) and starts its reader thread. The device list came from `GET /api/devices`, which probes indexes 0–4 (skipping the one in use). |
| **Phone** | The URL is normalised (`http://` added, `/video` appended if there is no path; only http / https / rtsp allowed). `IpCameraSource` opens it with FFmpeg and an 8 s timeout, and its reader thread **reconnects** if the stream drops. The password, if any, is removed before the URL is logged or stored. The dashboard remembers the URL in the browser. |
| **Dataset** | The path must resolve inside `data/` (`../` tricks are refused). TUM folders become an image-list source with timestamps from `rgb.txt`; videos use `VideoFileSource`. If the TUM folder has `groundtruth.txt`, the run gets an ATE when it ends. |
| **Demo room** | `SyntheticSource` renders the textured room in real time with a known trajectory. |

If opening fails (camera busy, phone unreachable, file missing), the error is stored in
`state.error`, shown in the telemetry panel and in `/api/health` (`degraded`), and the
pipeline waits for the next command.

---

## 6. Flow E — Uploading a video

| # | Step |
|---|---|
| 1 | The user picks a video file; the dashboard sends `POST /api/upload?camera=<profile>` as multipart form data |
| 2 | The API checks the extension (`.mp4 .avi .mov .mkv .webm .m4v`, else **415**) and the profile (else **400**) |
| 3 | The file is streamed to `data/uploads/<random>.ext` in 1 MB chunks; if it passes the size limit (500 MB) it is deleted and **413** is returned |
| 4 | An `uploads` row is written (original name, stored name, size, camera) |
| 5 | Old uploads beyond the newest 5 are deleted from disk and from the database |
| 6 | The API puts a `video` source in the pending slot → [Flow D](#5-flow-d--starting-a-source) from "next loop" on. The run's source name shows the original file name with "(upload)" |
| 7 | When the video ends, the run closes as `finished` ([Flow J](#11-flow-j--the-life-of-a-run)) |

---

## 7. Flow F — Stop

```mermaid
sequenceDiagram
    actor U as User
    participant FE as Dashboard
    participant API as FastAPI
    participant P as Pipeline thread
    participant DB as Database

    U->>FE: press Stop
    FE->>API: POST /api/stop
    API->>P: pending stop = true, pending source = none
    API-->>FE: 200 "stopped, the run and its map are being saved"
    P->>DB: finish run ("stopped"): last stats + detections
    P->>P: save trajectory (data/runs) + map (data/maps), ATE if ground truth
    P->>P: close the source (camera released)
    P-->>FE: telemetry: stopped = true, source = null, run_id = null
    FE->>FE: video dimmed with "Stopped", Stop disabled, map stays on screen
```

The SLAM object and the last map snapshot stay in memory, so the 3-D view and grid stay
visible. Pressing **Start** again opens a source and starts a **new** run with a new map.

---

## 8. Flow G — Loading a saved map

Goal: continue in a place mapped before. Precondition: a source is running, with the
same camera (same resolution, focal length within 2 %).

```mermaid
sequenceDiagram
    actor U as User
    participant FE as Runs page
    participant API as FastAPI
    participant P as Pipeline thread
    participant S as SlamSystem
    participant DB as Database

    U->>FE: Start the camera, then "Load map" on run 7
    FE->>API: POST /api/runs/7/load_map
    API->>DB: run 7 exists and has a map file?
    alt no run / no map file
        API-->>FE: 404
    else no source running
        API-->>FE: 409 "start a camera, video or dataset first"
    else ok
        API->>P: pending map = (7, data/maps/run_7.npz)
        API-->>FE: 200 "point the camera at a mapped place"
        P->>S: next frame: load_map(file)
        S->>S: check camera, reset, rebuild keyframes, points, observations
        S->>S: register keyframes for place recognition, state = LOST, keep map
        P->>DB: current run: loaded_map_from = 7
        loop every frame until relocalised
            S->>S: BoW candidates (top 10) + recent keyframes → PnP RANSAC
        end
        S-->>P: state OK in the old map, mapping continues and extends it
    end
```

A loaded map is never thrown away automatically when tracking is lost; the system keeps
waiting for a known view. The Runs page marks the new run with "↺7". If the camera does
not match, the load is refused and the message appears in the telemetry panel.

---

## 9. Flow H — Navigation goal and reset

**Set a goal.** The user clicks a cell on the occupancy grid → `OccupancyMap` converts
it to map coordinates → `POST /api/navigation/goal {x, z}` → pending goal → the next
frame plans to it at once (no 5-frame wait). The path appears on the grid, in the 3-D
view and on the floor in the video. **Clear** (`DELETE /api/navigation/goal`) returns to
automatic target choice: the best person by `0.6·confidence + 0.3·short path + 0.1·close`.

**Reset.** `POST /api/slam/reset` → pending reset → the SLAM clears its map and starts
initialising again, and the navigator forgets its grid. The run continues (same run id);
its `resets` counter goes up.

---

## 10. Flow I — Runs page and deleting a run

| Action | Request | What happens |
|---|---|---|
| Open the Runs tab | `GET /api/runs?limit=100` every 5 s | Rows with status, source, duration, frames, % tracked, keyframes, points, loops, people, ATE, "↺" for loaded maps; the current run shows "running" and cannot be deleted |
| Detections | `GET /api/runs/{id}/detections` | Time, track ID, label, confidence and 3-D position of each logged person |
| Trajectory | `GET /api/runs/{id}/trajectory` | Downloads `run_<id>_trajectory_tum.txt` (404 if the run saved none) |
| Load map | `POST /api/runs/{id}/load_map` | [Flow G](#8-flow-g--loading-a-saved-map) |
| Delete | confirm dialog → `DELETE /api/runs/{id}` | Refused with 409 if it is the current run; otherwise the row and its detections are deleted (cascade) and the map and trajectory files are removed |

---

## 11. Flow J — The life of a run

```mermaid
stateDiagram-v2
    [*] --> running: source opened (start_run)
    running --> running: every 5 s, stats + detections written
    running --> stopped: Stop / switch source / server shutdown
    running --> finished: video or dataset ended
    running --> interrupted: process killed (fixed at next start-up)
    stopped --> [*]
    finished --> [*]
    interrupted --> [*]
```

On **stopped** and **finished**, `_finish_run` does, in order:

1. writes the last buffered detections and the final numbers (frames, tracked frames,
   keyframes, map points, loops, resets, distance);
2. if the map has at least 2 keyframes:
   - saves the trajectory to `data/runs/run_<id>_trajectory.txt` (TUM format);
   - if the source is a TUM sequence with `groundtruth.txt`, computes **ATE** (Sim(3)
     alignment) and stores it;
   - saves the map to `data/maps/run_<id>.npz` (if `save_maps` is on);
3. sets `ended_at`, `status` and the file names on the row.

Each of these steps is wrapped in error handling: a failure is logged and never stops the
pipeline.

---

## 12. Flow K — Loop closure during a run

Runs inside step 8 of [Flow B](#3-flow-b--the-life-of-one-frame) whenever a keyframe is
inserted:

| # | Step | Result |
|---|---|---|
| 1 | Convert the keyframe's descriptors to a bag of words and add it to the inverted index | Searchable place |
| 2 | Query old keyframes that share many words; drop recent and covisible ones and weak scores | Candidates |
| 3 | Require the same place to come back for 3 keyframes in a row | Consistent candidate |
| 4 | Match map points of both keyframes, solve a Sim3 with RANSAC, refine on reprojection in both views, search more matches (≥ 40 needed) | Verified loop with drift (rotation, translation, scale) |
| 5 | Move the current side by the Sim3, merge duplicate points | Map stitched |
| 6 | Sim3 pose-graph optimisation over all keyframes, move points with their keyframes, global BA | Drift removed along the whole trajectory |
| 7 | Clear the velocity (re-find the next frame by keyframe matching), raise the loop event | Banner "LOOP CLOSED" on the video, loop link in the 3-D view, `loops_closed + 1` |

Tracking pauses during steps 4–6 (1.5–10 s depending on the map size), because they run
on the pipeline thread. The API keeps serving the last frame meanwhile.

---

## 13. Flow L — Shutdown, crash recovery and failures

**Normal shutdown** (Ctrl + C, or the container stops):

1. Uvicorn runs the lifespan exit → `pipeline.stop()`;
2. the pipeline thread is asked to stop and joined (up to 10 s);
3. the current run is closed as `stopped`, with its map and trajectory saved;
4. the source is closed (camera released) and the database connections are closed.

**Crash or kill** (power loss, killed process): the run stays `running` in the
database. At the next start-up `mark_interrupted` changes it to `interrupted`. Its last
stats (at most 5 s old) are kept; its map was not saved.

**Failure handling at a glance:**

| Failure | Behaviour |
|---|---|
| YOLO weights missing / Ultralytics broken | Perception off, message in telemetry; SLAM and navigation still run |
| YOLO fails on one frame | Logged; that frame has no detections |
| Camera / phone cannot be opened | Error in telemetry and `/api/health` = `degraded`; waits for the next command |
| Phone Wi-Fi drops | Reader thread reconnects; the source shows "reconnecting" |
| Tracking lost | Relocalisation every frame; a young map resets quickly, a loaded map never resets |
| Database write fails | Logged; the SLAM keeps running |
| Map / trajectory save fails | Logged; the run is still closed |
| Backend restarts | The dashboard's WebSockets reconnect by themselves |

---

## 14. Flow M — Offline evaluation (no server)

Used to measure accuracy, with no API or dashboard involved:

```
render_synthetic.py / download_tum.py      →  data/datasets/<sequence>/ (images + rgb.txt + groundtruth.txt)
run_slam.py --tum <sequence> --camera <p>  →  SlamSystem frame by frame (same code as the server)
                                           →  results/trajectory_tum.txt + stats.json
                                           →  ATE / RPE printed (evaluation.evaluate)
evaluate_trajectory.py gt.txt est.txt --plot ate.png   →  numbers + plot
```

The same `SlamSystem` class runs here and in the server, so the accuracy measured offline
is the accuracy of the live system. The CI runs the same idea on rendered sequences in
the `slow` tests.

---

## 15. Where each step lives in the code

| Flow step | File → function |
|---|---|
| Settings | `backend/autonav/config.py` → `get_settings` |
| Server start | `backend/autonav/__main__.py` → `main`; `api/app.py` → `create_app`, `lifespan` |
| Command slots | `pipeline/runner.py` → `switch_source`, `request_stop`, `request_map_load`, `request_reset`, `set_goal`, `_apply_commands` |
| Frame loop | `pipeline/runner.py` → `_run` |
| Sources | `pipeline/sources.py` → `WebcamSource`, `IpCameraSource`, `VideoFileSource`, `tum_source`, `SyntheticSource` |
| Perception | `perception/detector.py` → `YoloDetector.detect`, `dynamic_mask`; `perception/localizer.py` → `localize_detections` |
| SLAM | `slam/system.py` → `process_image`, `_initialize`, `_track`, `_relocalize`, `_need_keyframe`, `_insert_keyframe` |
| Mapping and BA | `slam/local_mapping.py`, `slam/optimizer.py` |
| Loop closure | `slam/loop_closing.py`, `slam/vocabulary.py`, `slam/sim3.py`, `slam/pose_graph.py` |
| Navigation | `planning/navigator.py` → `update_map`, `plan`; `planning/occupancy.py`; `planning/astar.py` |
| Overlay | `viz/overlay.py` → `draw_overlay` |
| Publishing | `pipeline/runner.py` → `_telemetry`, `_publish_map`, `SharedState` |
| Streaming | `api/app.py` → `video_feed`, `ws_telemetry`, `ws_map` |
| Run records | `pipeline/runner.py` → `_start_run`, `_record`, `_flush_run`, `_finish_run`; `storage/db.py` |
| Map files | `slam/persistence.py` → `save_map`, `load_map` |
| Dashboard | `frontend/src/App.jsx`, `components/*`, `hooks/useSocket.js`, `lib/api.js` |
