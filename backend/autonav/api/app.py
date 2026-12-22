"""FastAPI application: REST control, MJPEG video and WebSocket telemetry."""

from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse

from .. import __version__
from ..config import Settings, SourceSettings, available_cameras, get_settings
from ..logging_setup import setup_logging
from ..pipeline.runner import Pipeline
from ..pipeline.sources import list_webcams
from .schemas import GoalRequest, HealthResponse, MessageResponse, SourceRequest

log = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.logging.level, settings.logging.json_format)
    pipeline = Pipeline(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        if settings.server.autostart:
            pipeline.start()
        yield
        pipeline.stop()

    app = FastAPI(
        title="AutoNav Vision SLAM",
        version=__version__,
        description="Monocular ORB SLAM with semantic (YOLO) masking and A* navigation on the SLAM map.",
        lifespan=lifespan,
    )
    app.state.pipeline = pipeline
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.server.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------ status
    @app.get("/api/health", response_model=HealthResponse, tags=["status"])
    def health() -> HealthResponse:
        with pipeline.state.lock:
            error = pipeline.state.error
        return HealthResponse(
            status="ok" if pipeline.running and not error else "degraded",
            version=__version__,
            pipeline_running=pipeline.running,
            perception_enabled=pipeline.detector is not None,
            source=pipeline.source.describe() if pipeline.source else None,
            error=error,
            database=pipeline.db.ping(),
            run_id=pipeline.run_id,
            stopped=pipeline.stopped,
        )

    @app.get("/api/status", tags=["status"])
    def status() -> dict:
        with pipeline.state.lock:
            return dict(pipeline.state.telemetry)

    @app.get("/api/cameras", tags=["config"])
    def cameras() -> dict:
        return {"cameras": available_cameras()}

    @app.get("/api/datasets", tags=["config"])
    def datasets() -> dict:
        """Folders and videos under the data folder that can be used as a source."""
        data = settings.data_dir
        out = []
        if data.exists():
            for p in sorted(data.rglob("*")):
                rel = p.relative_to(data).as_posix()
                if p.is_dir() and (p / "rgb.txt").exists():
                    out.append({"type": "tum", "path": rel})
                elif p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                    out.append({"type": "video", "path": rel})
        return {"data_dir": str(data), "items": out}

    # ------------------------------------------------------------------ video
    @app.get("/api/video_feed", tags=["stream"])
    async def video_feed() -> StreamingResponse:
        async def gen():
            last = -1
            interval = 1.0 / max(settings.stream.max_fps, 1.0)
            while True:
                with pipeline.state.lock:
                    seq, jpeg = pipeline.state.frame_seq, pipeline.state.jpeg
                if jpeg is not None and seq != last:
                    last = seq
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                await asyncio.sleep(interval)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    # ---------------------------------------------------------------- control
    @app.post("/api/source", response_model=MessageResponse, tags=["control"])
    def set_source(req: SourceRequest) -> MessageResponse:
        if req.path is not None:
            _check_inside_data(settings, req.path)
        src = SourceSettings(**{**settings.source.model_dump(), **req.model_dump()})
        try:
            pipeline.switch_source(src)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return MessageResponse(message=f"switching to {req.type}")

    @app.post("/api/upload", response_model=MessageResponse, tags=["control"])
    async def upload(
        file: UploadFile = File(...),
        camera: str = Query("webcam_default", description="Camera profile for this video"),
    ) -> MessageResponse:
        ext = Path(file.filename or "").suffix.lower()
        if ext not in VIDEO_EXTS:
            raise HTTPException(415, f"Unsupported file type '{ext}'. Allowed: {sorted(VIDEO_EXTS)}")
        if camera not in available_cameras():
            raise HTTPException(400, f"Unknown camera profile '{camera}'")
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        dest = settings.upload_dir / f"{uuid.uuid4().hex}{ext}"
        limit = settings.server.max_upload_mb * 1024 * 1024
        size = 0
        try:
            with dest.open("wb") as fh:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, f"File larger than {settings.server.max_upload_mb} MB")
                    fh.write(chunk)
        except HTTPException:
            dest.unlink(missing_ok=True)
            raise
        pipeline.db.add_upload(file.filename or dest.name, dest.name, size, camera)
        pipeline.db.delete_uploads(_prune_uploads(settings, keep=dest))
        rel = dest.relative_to(settings.data_dir).as_posix()
        pipeline.switch_source(
            SourceSettings(
                **{**settings.source.model_dump(), "type": "video", "path": rel, "camera": camera, "loop": False}
            )
        )
        log.info("Uploaded %s (%.1f MB) as %s", file.filename, size / 1e6, rel)
        return MessageResponse(message=f"processing {file.filename}")

    @app.post("/api/stop", response_model=MessageResponse, tags=["control"])
    def stop() -> MessageResponse:
        """Stop processing and release the camera. The map stays visible and the run is saved."""
        pipeline.request_stop()
        return MessageResponse(message="stopped; the run and its map are being saved")

    @app.get("/api/devices", tags=["config"])
    def devices() -> dict:
        """Cameras on this computer that can be opened (takes ~1 s: each index is tried)."""
        in_use = None
        if pipeline.source is not None and pipeline.source.kind == "webcam":
            in_use = getattr(pipeline.source, "index", None)
        return {"webcams": list_webcams(4, in_use=in_use)}

    @app.post("/api/slam/reset", response_model=MessageResponse, tags=["control"])
    def reset() -> MessageResponse:
        pipeline.request_reset()
        return MessageResponse(message="SLAM reset requested")

    @app.post("/api/navigation/goal", response_model=MessageResponse, tags=["control"])
    def set_goal(goal: GoalRequest) -> MessageResponse:
        pipeline.set_goal((goal.x, goal.z))
        return MessageResponse(message=f"goal set to ({goal.x:.2f}, {goal.z:.2f})")

    @app.delete("/api/navigation/goal", response_model=MessageResponse, tags=["control"])
    def clear_goal() -> MessageResponse:
        pipeline.set_goal(None)
        return MessageResponse(message="manual goal cleared; following detected targets")

    # ------------------------------------------------------------------- data
    @app.get("/api/map", tags=["data"])
    def map_snapshot() -> dict:
        with pipeline.state.lock:
            payload = pipeline.state.map_payload
        if payload is None:
            raise HTTPException(404, "No map yet")
        return payload

    @app.get("/api/trajectory", response_class=PlainTextResponse, tags=["data"])
    def trajectory() -> PlainTextResponse:
        """Estimated camera trajectory in TUM format (timestamp tx ty tz qx qy qz qw)."""
        return PlainTextResponse(
            pipeline.trajectory_tum(),
            headers={"Content-Disposition": 'attachment; filename="trajectory_tum.txt"'},
        )

    # ------------------------------------------------------------ run history
    @app.get("/api/runs", tags=["runs"])
    def runs(limit: int = Query(50, ge=1, le=500)) -> dict:
        return {"runs": pipeline.db.list_runs(limit), "current_run": pipeline.run_id}

    def _run_or_404(run_id: int):
        run = pipeline.db.get_run(run_id)
        if run is None:
            raise HTTPException(404, f"run {run_id} not found")
        return run

    @app.get("/api/runs/{run_id}", tags=["runs"])
    def run_detail(run_id: int) -> dict:
        return _run_or_404(run_id).to_dict()

    @app.get("/api/runs/{run_id}/detections", tags=["runs"])
    def run_detections(run_id: int, limit: int = Query(500, ge=1, le=5000)) -> dict:
        _run_or_404(run_id)
        return {"detections": pipeline.db.detections(run_id, limit)}

    @app.get("/api/runs/{run_id}/trajectory", tags=["runs"])
    def run_trajectory(run_id: int) -> FileResponse:
        run = _run_or_404(run_id)
        path = settings.runs_dir / run.trajectory_file if run.trajectory_file else None
        if path is None or not path.exists():
            raise HTTPException(404, "this run has no saved trajectory")
        return FileResponse(path, media_type="text/plain", filename=f"run_{run_id}_trajectory_tum.txt")

    @app.post("/api/runs/{run_id}/load_map", response_model=MessageResponse, tags=["runs"])
    def run_load_map(run_id: int) -> MessageResponse:
        """Load this run's saved map into the running SLAM; it relocalises when it sees a known place."""
        _run_or_404(run_id)
        try:
            pipeline.request_map_load(run_id)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return MessageResponse(message=f"loading the map of run {run_id}; point the camera at a mapped place")

    @app.delete("/api/runs/{run_id}", response_model=MessageResponse, tags=["runs"])
    def run_delete(run_id: int) -> MessageResponse:
        if run_id == pipeline.run_id:
            raise HTTPException(409, "this run is still running; stop it first")
        run = pipeline.db.delete_run(run_id)
        if run is None:
            raise HTTPException(404, f"run {run_id} not found")
        for folder, name in ((settings.maps_dir, run.map_file), (settings.runs_dir, run.trajectory_file)):
            if name:
                (folder / name).unlink(missing_ok=True)
        return MessageResponse(message=f"run {run_id} deleted")

    # ------------------------------------------------------------- websockets
    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        interval = 1.0 / max(settings.stream.telemetry_hz, 0.5)
        try:
            while True:
                with pipeline.state.lock:
                    data = dict(pipeline.state.telemetry)
                if data:
                    await ws.send_json(data)
                await asyncio.sleep(interval)
        except (WebSocketDisconnect, RuntimeError):
            pass

    @app.websocket("/ws/map")
    async def ws_map(ws: WebSocket) -> None:
        await ws.accept()
        interval = 1.0 / max(settings.stream.map_hz, 0.2)
        last = -1
        try:
            while True:
                with pipeline.state.lock:
                    seq, payload = pipeline.state.map_seq, pipeline.state.map_payload
                if payload is not None and seq != last:
                    last = seq
                    await ws.send_json(payload)
                await asyncio.sleep(interval)
        except (WebSocketDisconnect, RuntimeError):
            pass

    return app


def _check_inside_data(settings: Settings, rel: str) -> None:
    """Only files under the data folder may be opened through the API."""
    data = settings.data_dir.resolve()
    target = (data / rel).resolve()
    if data != target and data not in target.parents:
        raise HTTPException(400, "path must be inside the data folder")
    if not target.exists():
        raise HTTPException(404, f"{rel} not found in the data folder")


def _prune_uploads(settings: Settings, keep: Path) -> list[str]:
    """Keep only the newest uploads; returns the names of the deleted files."""
    files = sorted(settings.upload_dir.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    deleted = []
    for old in files[settings.server.keep_uploads :]:
        if old != keep:
            try:
                old.unlink()
                deleted.append(old.name)
            except OSError:
                log.warning("Could not delete old upload %s", old)
    return deleted
