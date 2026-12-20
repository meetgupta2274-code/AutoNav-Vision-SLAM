"""Request / response models for the HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..config import SourceType


class SourceRequest(BaseModel):
    type: SourceType = Field(description="synthetic | webcam | video | images | tum")
    path: str | None = Field(None, description="For video/images/tum: path relative to the data folder")
    index: int = Field(0, ge=0, description="Webcam index")
    camera: str = Field("webcam_default", description="Camera profile name (see GET /api/cameras)")
    loop: bool = False
    realtime: bool = True

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"type": "synthetic", "camera": "synthetic"},
                {"type": "webcam", "index": 0, "camera": "webcam_default"},
                {"type": "tum", "path": "datasets/rgbd_dataset_freiburg1_xyz", "camera": "tum_fr1"},
            ]
        }
    }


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


class MessageResponse(BaseModel):
    ok: bool = True
    message: str
