"""Request / response models for the HTTP API."""

from __future__ import annotations

from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, Field, model_validator

from ..config import SourceType


def normalize_camera_url(url: str) -> str:
    """Accept 'http(s)://' or 'rtsp://' camera URLs; a bare IP Webcam address gets '/video'."""
    url = url.strip()
    if "://" not in url:
        url = "http://" + url
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https", "rtsp"):
        raise ValueError("camera URL must start with http://, https:// or rtsp://")
    if not parts.hostname:
        raise ValueError("camera URL needs a host, e.g. http://192.168.1.5:8080")
    if parts.scheme in ("http", "https") and parts.path in ("", "/"):
        parts = parts._replace(path="/video")  # the IP Webcam app's MJPEG stream
    return urlunsplit(parts)


class SourceRequest(BaseModel):
    type: SourceType = Field(description="synthetic | webcam | ip | video | images | tum")
    path: str | None = Field(None, description="For video/images/tum: path relative to the data folder")
    index: int = Field(0, ge=0, description="Webcam index")
    url: str | None = Field(None, description="For ip: camera URL, e.g. http://192.168.1.5:8080 (IP Webcam app)")
    camera: str = Field("webcam_default", description="Camera profile name (see GET /api/cameras)")
    loop: bool = False
    realtime: bool = True

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"type": "synthetic", "camera": "synthetic"},
                {"type": "webcam", "index": 0, "camera": "webcam_default"},
                {"type": "ip", "url": "http://192.168.1.5:8080", "camera": "webcam_default"},
                {"type": "tum", "path": "datasets/rgbd_dataset_freiburg1_xyz", "camera": "tum_fr1"},
            ]
        }
    }

    @model_validator(mode="after")
    def _check_url(self) -> SourceRequest:
        if self.type == "ip":
            if not self.url:
                raise ValueError("source type 'ip' needs a url")
            self.url = normalize_camera_url(self.url)
        return self


class GoalRequest(BaseModel):
    x: float = Field(description="World x of the goal (map units)")
    z: float = Field(description="World z of the goal (map units)")


class HealthResponse(BaseModel):
    status: str
    version: str
    pipeline_running: bool
    perception_enabled: bool
    source: dict | None = None
    error: str | None = None
    database: bool = True
    run_id: int | None = None
    stopped: bool = False


class MessageResponse(BaseModel):
    ok: bool = True
    message: str
