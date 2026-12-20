"""Pinhole camera model with OpenCV (Brown-Conrady) distortion."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
import yaml

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PinholeCamera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    name: str = "camera"
    calibrated: bool = True
    _K: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        K = np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])
        object.__setattr__(self, "_K", K)

    # ----------------------------------------------------------------- factories
    @classmethod
    def from_dict(cls, data: dict, name: str = "camera") -> PinholeCamera:
        if "hfov_deg" in data and "fx" not in data:
            return cls.from_fov(int(data["width"]), int(data["height"]), float(data["hfov_deg"]), name=name)
        dist = data.get("dist", [0.0] * 5)
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            dist=tuple(float(d) for d in dist),
            name=data.get("name", name),
            calibrated=bool(data.get("calibrated", True)),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> PinholeCamera:
        path = Path(path)
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return cls.from_dict(data, name=path.stem)

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float = 60.0, name: str = "uncalibrated") -> PinholeCamera:
        """Rough intrinsics for an uncalibrated camera (square pixels, centred)."""
        f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return cls(width, height, f, f, width / 2.0, height / 2.0, name=name, calibrated=False)

    # ------------------------------------------------------------------- helpers
    @property
    def K(self) -> np.ndarray:
        return self._K

    @property
    def has_distortion(self) -> bool:
        return any(abs(d) > 1e-12 for d in self.dist)

    def scaled_to(self, width: int, height: int) -> PinholeCamera:
        """Same camera after the image is resized to (width, height)."""
        if width == self.width and height == self.height:
            return self
        sx = width / self.width
        sy = height / self.height
        if abs(sx - sy) > 0.02:
            log.warning(
                "Frame %dx%d has a different aspect ratio than camera profile %s (%dx%d); intrinsics are approximate",
                width,
                height,
                self.name,
                self.width,
                self.height,
            )
        return replace(
            self,
            width=width,
            height=height,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
        )

    def undistort_points(self, uv: np.ndarray) -> np.ndarray:
        """Remove lens distortion from pixel points; result is still in pixels."""
        if len(uv) == 0 or not self.has_distortion:
            return uv.astype(np.float64)
        pts = uv.reshape(-1, 1, 2).astype(np.float64)
        out = cv2.undistortPoints(pts, self.K, np.array(self.dist), P=self.K)
        return out.reshape(-1, 2)

    def in_image(self, uv: np.ndarray, margin: float = 0.0) -> np.ndarray:
        return (
            (uv[:, 0] >= margin)
            & (uv[:, 0] < self.width - margin)
            & (uv[:, 1] >= margin)
            & (uv[:, 1] < self.height - margin)
        )

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "dist": list(self.dist),
            "calibrated": self.calibrated,
        }
