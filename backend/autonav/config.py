"""Typed application settings.

Priority (highest first): explicit arguments, environment variables
(``AUTONAV_...``, nested with ``__`` e.g. ``AUTONAV_SOURCE__TYPE=webcam``),
the YAML file named by ``AUTONAV_CONFIG`` (default ``config/default.yaml``),
then the defaults below.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict, YamlConfigSettingsSource

BASE_DIR = Path(__file__).resolve().parents[1]  # the backend/ folder
DEFAULT_CONFIG = BASE_DIR / "config" / "default.yaml"
CAMERA_DIR = BASE_DIR / "config" / "cameras"

SourceType = Literal["synthetic", "webcam", "ip", "video", "images", "tum"]


class ServerSettings(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    data_dir: str = "data"  # datasets and uploads must live under this folder
    max_upload_mb: int = 500
    keep_uploads: int = 5
    autostart: bool = True  # start the processing thread with the server
    # Run history, detections and uploads. Empty = SQLite file <data_dir>/autonav.db;
    # any SQLAlchemy URL works, e.g. postgresql://user:pw@host/autonav.
    database_url: str | None = None
    save_maps: bool = True  # save the map of every run (data/maps/run_<id>.npz) when it ends


class SourceSettings(BaseModel):
    type: SourceType = "synthetic"
    path: str | None = None  # video file, image folder or TUM sequence folder (relative to data_dir)
    index: int = 0  # webcam index
    url: str | None = None  # network camera, e.g. phone IP Webcam app: http://192.168.1.5:8080/video
    camera: str = "synthetic"  # camera profile name in config/cameras
    loop: bool = False
    realtime: bool = True  # play files at their own frame rate (False = as fast as possible)
    fps: float = 30.0  # used for image folders and the synthetic scene
    processing_width: int = 640  # frames are resized to this width before processing


class PerceptionSettings(BaseModel):
    enabled: bool = True
    model_path: str = "models/yolo11n.pt"
    confidence: float = 0.35
    target_classes: list[str] = ["person"]
    dynamic_classes: list[str] = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "dog", "cat"]
    every_n_frames: int = 2  # run YOLO on every n-th frame, reuse boxes in between
    mask_margin: int = 8
    device: str | None = None  # e.g. "cpu", "cuda:0"; None = auto


class SlamSettings(BaseModel):
    n_features: int = 1500
    scale_factor: float = 1.2
    n_levels: int = 8
    fast_threshold: int = 20
    init_min_matches: int = 100
    init_min_points: int = 50
    init_min_parallax_deg: float = 1.0
    min_tracked: int = 30
    kf_min_frames: int = 3
    kf_max_frames: int = 20
    lost_reset_frames: int = 90
    ba_window: int = 8
    ba_iterations: int = 15
    loop_closing: bool = True  # recognise revisited places and remove drift
    loop_consistency: int = 3  # keyframes in a row that must agree on a loop


class PlanningSettings(BaseModel):
    enabled: bool = True
    replan_every_n_frames: int = 5
    w_confidence: float = 0.6
    w_path: float = 0.3
    w_distance: float = 0.1
    unknown_cost: float = 2.0
    inflated_cost: float = 6.0
    grid_cells: int = 100
    inflation_cells: int = 1


class StreamSettings(BaseModel):
    jpeg_quality: int = Field(80, ge=10, le=100)
    max_fps: float = 20.0
    telemetry_hz: float = 10.0
    map_hz: float = 2.0
    map_max_points: int = 8000
    draw_keypoints: bool = True


class LoggingSettings(BaseModel):
    level: str = "INFO"
    json_format: bool = False


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AUTONAV_", env_nested_delimiter="__", extra="ignore")

    server: ServerSettings = ServerSettings()
    source: SourceSettings = SourceSettings()
    perception: PerceptionSettings = PerceptionSettings()
    slam: SlamSettings = SlamSettings()
    planning: PlanningSettings = PlanningSettings()
    stream: StreamSettings = StreamSettings()
    logging: LoggingSettings = LoggingSettings()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_path = Path(os.environ.get("AUTONAV_CONFIG", DEFAULT_CONFIG))
        sources: list[PydanticBaseSettingsSource] = [init_settings, env_settings]
        if yaml_path.exists():
            sources.append(YamlConfigSettingsSource(settings_cls, yaml_file=yaml_path))
        return tuple(sources)

    # ----------------------------------------------------------------- helpers
    def resolve(self, path: str | Path) -> Path:
        """Paths in the config are relative to the backend folder."""
        p = Path(path)
        return p if p.is_absolute() else (BASE_DIR / p).resolve()

    @property
    def data_dir(self) -> Path:
        return self.resolve(self.server.data_dir)

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def maps_dir(self) -> Path:
        return self.data_dir / "maps"

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    @property
    def database_url_resolved(self) -> str:
        """Default: an SQLite file in the data folder; relative SQLite paths are relative to the backend folder."""
        url = self.server.database_url
        prefix = "sqlite:///"
        if not url:
            return prefix + (self.data_dir / "autonav.db").as_posix()
        if url.startswith(prefix) and not Path(url[len(prefix) :]).is_absolute():
            return prefix + (BASE_DIR / url[len(prefix) :]).resolve().as_posix()
        return url


def available_cameras() -> list[str]:
    return sorted(p.stem for p in CAMERA_DIR.glob("*.yaml"))


def camera_profile_path(name: str) -> Path:
    if name not in available_cameras():
        raise ValueError(f"Unknown camera profile '{name}'. Available: {', '.join(available_cameras())}")
    return CAMERA_DIR / f"{name}.yaml"


@lru_cache
def get_settings() -> Settings:
    return Settings()
