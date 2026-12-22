"""The processing thread: source -> YOLO -> SLAM -> planning -> overlay -> shared state."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..config import Settings, SourceSettings, camera_profile_path
from ..evaluation import evaluate
from ..perception.detector import Detection, YoloDetector, dynamic_mask
from ..perception.localizer import localize_detections
from ..planning.navigator import NavigationPlan, Navigator, NavigatorConfig
from ..planning.occupancy import OccupancyConfig
from ..slam.camera import PinholeCamera
from ..slam.local_mapping import LocalMappingConfig
from ..slam.loop_closing import LoopClosingConfig
from ..slam.persistence import load_map, save_map
from ..slam.system import SlamConfig, SlamResult, SlamSystem, TrackingState
from ..storage.db import Database
from ..viz.overlay import draw_overlay
from .sources import (
    FrameSource,
    IpCameraSource,
    SyntheticSource,
    VideoFileSource,
    WebcamSource,
    image_folder_source,
    safe_url,
    tum_source,
)

STATS_EVERY_S = 5.0  # how often the running run's row is updated
DETECTION_LOG_EVERY_S = 2.0  # one detection row per tracked target at most this often

log = logging.getLogger(__name__)


@dataclass
class SharedState:
    """What the API reads. Written only by the pipeline thread, under ``lock``."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    jpeg: bytes | None = None
    frame_seq: int = 0
    telemetry: dict = field(default_factory=dict)
    map_payload: dict | None = None
    map_seq: int = 0
    error: str | None = None


def _slam_config(s: Settings) -> SlamConfig:
    c = s.slam
    return SlamConfig(
        n_features=c.n_features,
        scale_factor=c.scale_factor,
        n_levels=c.n_levels,
        fast_threshold=c.fast_threshold,
        init_min_matches=c.init_min_matches,
        init_min_points=c.init_min_points,
        init_min_parallax_deg=c.init_min_parallax_deg,
        min_tracked=c.min_tracked,
        kf_min_frames=c.kf_min_frames,
        kf_max_frames=c.kf_max_frames,
        lost_reset_frames=c.lost_reset_frames,
        local_mapping=LocalMappingConfig(ba_window=c.ba_window, ba_iterations=c.ba_iterations),
        loop_closing=LoopClosingConfig(enabled=c.loop_closing, consistency=c.loop_consistency),
    )


def _navigator_config(s: Settings) -> NavigatorConfig:
    p = s.planning
    return NavigatorConfig(
        w_confidence=p.w_confidence,
        w_path=p.w_path,
        w_distance=p.w_distance,
        unknown_cost=p.unknown_cost,
        inflated_cost=p.inflated_cost,
        occupancy=OccupancyConfig(max_cells=p.grid_cells, inflation_cells=p.inflation_cells),
    )


def _forward(T_wc: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in T_wc[:3, 2]]


def trajectory_to_tum(traj: list[tuple[float, np.ndarray]]) -> str:
    """TUM format: 'timestamp tx ty tz qx qy qz qw' per line (camera-to-world)."""
    lines = []
    for ts, T in traj:
        q = Rotation.from_matrix(T[:3, :3]).as_quat()  # x, y, z, w
        t = T[:3, 3]
        lines.append(f"{ts:.6f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


class Pipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.state = SharedState()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cmd_lock = threading.Lock()
        self._pending_source: SourceSettings | None = settings.source
        self._pending_reset = False
        self._pending_goal: tuple[float, float] | None | str = "keep"
        self._pending_stop = False
        self._pending_map: tuple[int, Path] | None = None  # (run id, map file) to load
        self.stopped = False  # True after the Stop button: no source, map kept on screen

        self.db = Database(settings.database_url_resolved)
        n = self.db.mark_interrupted()
        if n:
            log.info("%d run(s) from a previous session were marked as interrupted", n)
        self.run_id: int | None = None
        self._run_frames = 0
        self._run_tracked = 0
        self._last_stats = 0.0
        self._det_logged: dict[tuple[str, int | None], float] = {}
        self._det_buffer: list[dict] = []

        self.source: FrameSource | None = None
        self.source_settings: SourceSettings | None = None
        self.profile: PinholeCamera | None = None
        self.camera: PinholeCamera | None = None
        self.slam: SlamSystem | None = None
        self.navigator = Navigator(_navigator_config(settings))
        self.detector: YoloDetector | None = None
        self.perception_error: str | None = None
        self._init_detector()

    # ------------------------------------------------------------- lifecycle
    def _init_detector(self) -> None:
        p = self.settings.perception
        if not p.enabled:
            return
        model = self.settings.resolve(p.model_path)
        if not model.exists():
            self.perception_error = f"YOLO model not found at {model}; perception disabled"
            log.warning(self.perception_error)
            return
        try:
            self.detector = YoloDetector(
                model, p.confidence, tuple(p.target_classes), tuple(p.dynamic_classes), p.device
            )
            log.info("YOLO loaded from %s", model)
        except Exception as exc:  # ultralytics missing or broken install
            self.perception_error = f"YOLO could not be loaded: {exc}"
            log.exception("YOLO could not be loaded")

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Server shutdown: end the thread, save the current run."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10.0)
        self._finish_run("stopped")
        if self.source:
            self.source.close()
            self.source = None
        self.db.engine.dispose()

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    # -------------------------------------------------------------- commands
    def switch_source(self, source: SourceSettings) -> None:
        camera_profile_path(source.camera)  # validate early so the API can return 400
        with self._cmd_lock:
            self._pending_source = source
            self._pending_stop = False

    def request_stop(self) -> None:
        """Stop processing and release the camera; the map stays on screen and is saved."""
        with self._cmd_lock:
            self._pending_stop = True
            self._pending_source = None

    def request_map_load(self, run_id: int) -> None:
        """Load the saved map of an earlier run into the running SLAM (it then relocalises)."""
        run = self.db.get_run(run_id)
        if run is None or not run.map_file:
            raise LookupError(f"run {run_id} has no saved map")
        path = self.settings.maps_dir / run.map_file
        if not path.exists():
            raise LookupError(f"map file {run.map_file} is missing")
        if self.source is None:
            raise RuntimeError("start a camera, video or dataset first, then load the map")
        with self._cmd_lock:
            self._pending_map = (run_id, path)

    def request_reset(self) -> None:
        with self._cmd_lock:
            self._pending_reset = True

    def set_goal(self, goal: tuple[float, float] | None) -> None:
        with self._cmd_lock:
            self._pending_goal = goal

    def trajectory_tum(self) -> str:
        slam = self.slam
        return trajectory_to_tum(slam.trajectory()) if slam is not None else ""

    # ------------------------------------------------------------- internals
    def _open_source(self, src: SourceSettings) -> None:
        self._finish_run("stopped")
        if self.source:
            self.source.close()
        self.source = None
        self.stopped = False
        self.slam = None
        self.camera = None
        self.navigator.reset()
        if self.detector:
            self.detector.reset_tracking()
        self.profile = PinholeCamera.from_yaml(camera_profile_path(src.camera))
        data = self.settings.data_dir
        if src.type == "webcam":
            self.source = WebcamSource(src.index)
        elif src.type == "ip":
            if not src.url:
                raise ValueError("phone / IP camera needs a URL")
            self.source = IpCameraSource(src.url)
        elif src.type == "synthetic":
            self.source = SyntheticSource(self.profile, fps=src.fps, loop=True)
        else:
            if not src.path:
                raise ValueError(f"source type '{src.type}' needs a path")
            path = (data / src.path).resolve() if not Path(src.path).is_absolute() else Path(src.path)
            if not path.exists():
                raise FileNotFoundError(f"{path} does not exist")
            if src.type == "video":
                self.source = VideoFileSource(path, loop=src.loop)
            elif src.type == "images":
                self.source = image_folder_source(path, src.fps, src.loop)
            elif src.type == "tum":
                self.source = tum_source(path, src.loop)
        self.source_settings = src
        log.info("Source opened: %s (camera profile %s)", self.source.describe() if self.source else None, src.camera)
        self._start_run(src)

    def _apply_commands(self) -> bool:
        """Apply queued API commands. Returns True when the plan must be recomputed now."""
        with self._cmd_lock:
            pending, self._pending_source = self._pending_source, None
            reset, self._pending_reset = self._pending_reset, False
            goal, self._pending_goal = self._pending_goal, "keep"
            stop, self._pending_stop = self._pending_stop, False
        if stop:
            self._finish_run("stopped")
            if self.source:
                self.source.close()
            self.source = None
            self.stopped = True
            with self.state.lock:
                self.state.telemetry = {
                    **self.state.telemetry,
                    "stopped": True,
                    "source": None,
                    "run_id": None,
                    "time": time.time(),
                }
            log.info("Stopped by the user")
        if pending is not None:
            try:
                self._open_source(pending)
                self.state.error = None
            except Exception as exc:
                log.exception("Could not open source")
                self.state.error = f"Could not open source: {exc}"
        if reset and self.slam is not None:
            self.slam.reset()
            self.navigator.reset()
        if goal != "keep":
            self.navigator.manual_goal = goal  # type: ignore[assignment]
            return True
        return False

    def _ensure_slam(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        if self.slam is not None and self.camera is not None and (self.camera.width, self.camera.height) == (w, h):
            return
        assert self.profile is not None
        self.camera = self.profile.scaled_to(w, h)
        self.slam = SlamSystem(self.camera, _slam_config(self.settings))
        log.info("SLAM started for %dx%d frames (fx=%.1f)", w, h, self.camera.fx)

    def _run(self) -> None:
        st = self.settings
        dets: list[Detection] = []
        plan: NavigationPlan | None = None
        frame_i = 0
        fps = 0.0
        last_t = time.perf_counter()
        last_map_pub = 0.0
        map_version_pub = -1
        play_start: tuple[float, float] | None = None  # (wall time, media time) for real-time pacing
        last_src: FrameSource | None = None
        force_plan = False
        loop_flash_until = -1
        dynamic = set(st.perception.dynamic_classes)
        while not self._stop.is_set():
            force_plan = self._apply_commands() or force_plan  # kept until a frame is planned
            src = self.source
            if src is None:
                time.sleep(0.1)
                continue
            if src is not last_src:  # a new source: restart counters and pacing
                last_src, frame_i, play_start, dets, plan, fps, map_version_pub = src, 0, None, [], None, 0.0, -1
                loop_flash_until = -1  # a banner from the previous source must not carry over
            ok, frame, ts = src.read()
            if not ok or frame is None:
                if src.finished:
                    self._finish_run("finished")
                    self._publish_idle()
                    time.sleep(0.2)
                else:
                    time.sleep(0.005)
                continue

            # Real-time pacing for files (a live camera paces itself).
            if not src.is_live and self.source_settings is not None and self.source_settings.realtime:
                now = time.perf_counter()
                if play_start is None:
                    play_start = (now, ts)
                wait = (ts - play_start[1]) - (now - play_start[0])
                if wait > 0:
                    time.sleep(min(wait, 0.5))
                elif wait < -1.0:  # fell behind (slow SLAM): don't try to catch up
                    play_start = (now, ts)

            if st.source.processing_width and frame.shape[1] != st.source.processing_width:
                scale = st.source.processing_width / frame.shape[1]
                frame = cv2.resize(
                    frame,
                    (st.source.processing_width, int(round(frame.shape[0] * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            self._ensure_slam(frame)
            self._apply_map_load()
            slam, camera = self.slam, self.camera
            assert slam is not None and camera is not None

            if self.detector is not None and frame_i % max(1, st.perception.every_n_frames) == 0:
                try:
                    dets = self.detector.detect(frame)
                except Exception:
                    log.exception("YOLO failed on a frame")
                    dets = []
            mask = dynamic_mask(frame.shape, [d.box for d in dets if d.label in dynamic], st.perception.mask_margin)
            result = slam.process_image(frame, ts, mask)

            targets = [d for d in dets if d.label in set(st.perception.target_classes)]
            localize_detections(targets, result, camera)
            self._record(result, targets)

            # Rebuild the occupancy grid when the map changed (rate-limited).
            now = time.perf_counter()
            if (
                st.planning.enabled
                and result.map_version != map_version_pub
                and (result.is_keyframe or now - last_map_pub > 1.0 / max(st.stream.map_hz, 0.1))
            ):
                snap = slam.snapshot(st.stream.map_max_points)
                self.navigator.update_map(snap)
                plan = self.navigator.plan(result.position, targets)
                self._publish_map(snap, result, plan)
                last_map_pub = now
                map_version_pub = result.map_version
                force_plan = False
            elif st.planning.enabled and (force_plan or frame_i % max(1, st.planning.replan_every_n_frames) == 0):
                plan = self.navigator.plan(result.position, targets)
                force_plan = False

            dt = now - last_t
            last_t = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 and dt > 0 else (1.0 / dt if dt > 0 else 0.0)
            floor_y = self.navigator.grid.floor_y if self.navigator.grid is not None else None
            if result.loop_event is not None:
                loop_flash_until = frame_i + 45  # show 'LOOP CLOSED' for about 1.5 s
            overlay = draw_overlay(
                frame,
                result,
                camera,
                dets,
                plan,
                floor_y,
                fps,
                st.stream.draw_keypoints,
                dynamic,
                loop_flash=frame_i < loop_flash_until,
            )
            ok, buf = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, st.stream.jpeg_quality])
            telemetry = self._telemetry(result, camera, dets, plan, fps)
            with self.state.lock:
                if ok:
                    self.state.jpeg = buf.tobytes()
                    self.state.frame_seq += 1
                self.state.telemetry = telemetry
            frame_i += 1

    # -------------------------------------------------------- run history
    def _source_name(self, src: SourceSettings) -> str:
        if src.type == "webcam":
            return f"camera {src.index}"
        if src.type == "ip":
            return safe_url(src.url or "")
        if src.type == "synthetic":
            return "demo room"
        name = src.path or ""
        if src.type == "video" and name.startswith("uploads/"):
            original = self.db.upload_name(Path(name).name)
            if original:
                return f"{original} (upload)"
        return name

    def _start_run(self, src: SourceSettings) -> None:
        try:
            self.run_id = self.db.start_run(src.type, self._source_name(src), src.camera)
        except Exception:
            log.exception("could not record the run in the database")
            self.run_id = None
        self._run_frames = 0
        self._run_tracked = 0
        self._last_stats = time.perf_counter()
        self._det_logged.clear()
        self._det_buffer.clear()

    def _stats(self) -> dict:
        slam = self.slam
        out = {"frames": self._run_frames, "tracked_frames": self._run_tracked}
        if slam is not None:
            traj = slam.trajectory()
            dist = 0.0
            if len(traj) > 1:
                p = np.array([T[:3, 3] for _, T in traj])
                dist = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
            out.update(
                keyframes=len(slam.map.keyframes),
                map_points=len(slam.map.points),
                loops_closed=len(slam.loop_closer.events),
                resets=slam.n_resets,
                distance_travelled=round(dist, 4),
            )
        return out

    def _record(self, result: SlamResult, targets: list[Detection]) -> None:
        """Count frames, log detections (throttled) and refresh the run row now and then."""
        if self.run_id is None:
            return
        self._run_frames += 1
        if result.state == TrackingState.OK:
            self._run_tracked += 1
        now = time.perf_counter()
        for d in targets:
            key = (d.label, d.track_id)
            if now - self._det_logged.get(key, -1e9) < DETECTION_LOG_EVERY_S:
                continue
            self._det_logged[key] = now
            w = d.world_position
            self._det_buffer.append(
                {
                    "run_id": self.run_id,
                    "timestamp": float(result.timestamp),
                    "track_id": d.track_id,
                    "label": d.label,
                    "confidence": float(d.confidence),
                    "x": None if w is None else float(w[0]),
                    "y": None if w is None else float(w[1]),
                    "z": None if w is None else float(w[2]),
                }
            )
        if now - self._last_stats >= STATS_EVERY_S:
            self._last_stats = now
            self._flush_run()

    def _flush_run(self) -> None:
        if self.run_id is None:
            return
        try:
            self.db.add_detections(self._det_buffer)
            self._det_buffer = []
            self.db.update_run(self.run_id, **self._stats())
        except Exception:
            log.exception("could not update the run in the database")

    def _finish_run(self, status: str) -> None:
        """Close the current run: final numbers, saved map and trajectory, accuracy if possible."""
        if self.run_id is None:
            return
        run_id, self.run_id = self.run_id, None
        fields: dict = {}
        try:
            self.run_id = run_id  # let _flush_run write the last detections
            self._flush_run()
        finally:
            self.run_id = None
        fields.update(self._stats())
        slam = self.slam
        if slam is not None and len(slam.map.keyframes) >= 2:
            try:
                traj = slam.trajectory()
                if traj:
                    self.settings.runs_dir.mkdir(parents=True, exist_ok=True)
                    traj_name = f"run_{run_id}_trajectory.txt"
                    (self.settings.runs_dir / traj_name).write_text(trajectory_to_tum(traj), encoding="utf-8")
                    fields["trajectory_file"] = traj_name
                    gt = self._ground_truth_file()
                    if gt is not None and len(traj) >= 3:
                        fields["ate_rmse_m"] = float(evaluate(gt, self.settings.runs_dir / traj_name)["ate_rmse_m"])
                if self.settings.server.save_maps:
                    map_name = f"run_{run_id}.npz"
                    save_map(slam, self.settings.maps_dir / map_name)
                    fields["map_file"] = map_name
            except Exception:
                log.exception("could not save the map / trajectory of run %d", run_id)
        try:
            self.db.finish_run(run_id, status, **fields)
            log.info(
                "Run %d %s (%s frames, %s keyframes)", run_id, status, fields.get("frames"), fields.get("keyframes")
            )
        except Exception:
            log.exception("could not close run %d in the database", run_id)

    def _ground_truth_file(self) -> Path | None:
        src = self.source_settings
        if src is None or src.type != "tum" or not src.path:
            return None
        gt = (self.settings.data_dir / src.path / "groundtruth.txt").resolve()
        return gt if gt.exists() else None

    def _apply_map_load(self) -> None:
        with self._cmd_lock:
            pending, self._pending_map = self._pending_map, None
        if pending is None or self.slam is None:
            return
        src_run, path = pending
        try:
            info = load_map(self.slam, path)
            self.navigator.reset()
            self.state.error = None
            if self.run_id is not None:
                self.db.update_run(self.run_id, loaded_map_from=src_run)
            log.info("Loaded map of run %d: %s", src_run, info)
        except Exception as exc:
            log.warning("could not load map of run %d: %s", src_run, exc)
            self.state.error = f"Could not load the map of run {src_run}: {exc}"

    # ------------------------------------------------------------ publishing
    def _telemetry(
        self, r: SlamResult, camera: PinholeCamera, dets: list[Detection], plan: NavigationPlan | None, fps: float
    ) -> dict:
        slam = self.slam
        pos = r.position
        ypr = None
        if r.T_cw is not None:
            ypr = [round(float(v), 2) for v in Rotation.from_matrix(r.T_cw[:3, :3].T).as_euler("YXZ", degrees=True)]
        travelled = 0.0
        if slam is not None:
            traj = slam.trajectory()
            if len(traj) > 1:
                p = np.array([T[:3, 3] for _, T in traj])
                travelled = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        return {
            "time": time.time(),
            "frame": r.frame_id,
            "timestamp": r.timestamp,
            "fps": round(fps, 2),
            "process_ms": round(r.process_ms, 1),
            "error": self.state.error,
            "run_id": self.run_id,
            "stopped": self.stopped,
            "source": self.source.describe() if self.source else None,
            "camera": {
                "name": camera.name,
                "calibrated": camera.calibrated,
                "width": camera.width,
                "height": camera.height,
                "fx": round(camera.fx, 2),
            },
            "slam": {
                "state": r.state.value,
                "tracked": r.n_tracked,
                "keypoints": int(len(r.keypoints)),
                "map_points": r.n_map_points,
                "keyframes": r.n_keyframes,
                "is_keyframe": r.is_keyframe,
                "position": None if pos is None else [round(float(v), 4) for v in pos],
                "orientation_ypr_deg": ypr,
                "distance_travelled": round(travelled, 3),
                "resets": slam.n_resets if slam else 0,
                "loops_closed": r.n_loops,
                "loop_closing": bool(slam and slam.loop_closer.active),
                "last_loop": slam.loop_closer.events[-1].to_dict() if slam and slam.loop_closer.events else None,
            },
            "perception": {
                "enabled": self.detector is not None,
                "error": self.perception_error,
                "count": len(dets),
                "detections": [d.to_dict() for d in dets],
            },
            "navigation": plan.to_dict()
            if plan is not None
            else {"status": "DISABLED" if not self.settings.planning.enabled else "NO_MAP"},
        }

    def _publish_map(self, snap: dict, r: SlamResult, plan: NavigationPlan | None) -> None:
        pts = np.round(snap["points"], 3)
        kfs = snap["keyframe_poses"]
        current = None
        if r.T_cw is not None:
            T_wc = np.linalg.inv(r.T_cw)
            current = {"position": [round(float(v), 4) for v in T_wc[:3, 3]], "forward": _forward(T_wc)}
        payload = {
            "version": snap["version"],
            "points": pts.ravel().tolist(),
            "colors": snap["colors"].ravel().tolist(),
            "keyframes": [[*np.round(T[:3, 3], 4).tolist(), *_forward(T)] for T in kfs],
            "trajectory": np.round(snap["trajectory"], 4).ravel().tolist(),
            "loops": np.round(snap["loops"], 4).ravel().tolist(),
            "current": current,
            "grid": self.navigator.grid.to_dict() if self.navigator.grid is not None else None,
            "plan": plan.to_dict() if plan is not None else None,
        }
        with self.state.lock:
            self.state.map_payload = payload
            self.state.map_seq += 1

    def _publish_idle(self) -> None:
        with self.state.lock:
            if self.state.telemetry:
                src = self.source.describe() if self.source else None
                self.state.telemetry = {**self.state.telemetry, "source": src, "time": time.time()}
