"""YOLO object detection + tracking, and the dynamic-object mask for SLAM.

People and vehicles move. If ORB features on them were used, the SLAM would
think the *world* moved, so their boxes are masked out before feature
extraction (semantic / dynamic-object-aware SLAM). The same detections are
also the navigation targets.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Detection:
    track_id: int | None
    label: str
    confidence: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels
    world_position: np.ndarray | None = field(default=None)  # filled in by the localiser

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) // 2, (y1 + y2) // 2

    def to_dict(self) -> dict:
        return {
            "id": self.track_id,
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "box": list(self.box),
            "world": None if self.world_position is None else [round(float(v), 3) for v in self.world_position],
        }


class YoloDetector:
    """Thin wrapper around Ultralytics YOLO with ByteTrack IDs."""

    def __init__(
        self,
        model_path: str | Path,
        confidence: float = 0.35,
        target_classes: tuple[str, ...] = ("person",),
        dynamic_classes: tuple[str, ...] = ("person", "bicycle", "car", "motorcycle", "bus", "truck", "dog", "cat"),
        device: str | None = None,
        image_size: int = 640,
    ) -> None:
        # Never let ultralytics pip-install packages at runtime; dependencies belong in requirements.txt.
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from ultralytics import YOLO  # imported lazily: heavy, and optional for SLAM-only use

        self.model = YOLO(str(model_path))
        self.confidence = confidence
        self.target_classes = set(target_classes)
        self.dynamic_classes = set(dynamic_classes)
        self.device = device
        self.image_size = image_size
        self._tracking_ok = True

    def reset_tracking(self) -> None:
        """Forget track IDs (call when the video source changes)."""
        predictor = getattr(self.model, "predictor", None)
        trackers = getattr(predictor, "trackers", None) if predictor is not None else None
        if trackers:
            for tracker in trackers:
                tracker.reset()

    def detect(self, image: np.ndarray) -> list[Detection]:
        kwargs = dict(conf=self.confidence, verbose=False, imgsz=self.image_size)
        if self.device:
            kwargs["device"] = self.device
        results = None
        if self._tracking_ok:
            try:
                results = self.model.track(image, persist=True, tracker="bytetrack.yaml", **kwargs)
            except Exception as exc:  # e.g. missing 'lap' package for the tracker
                log.warning("YOLO tracking unavailable (%s); falling back to plain detection", exc)
                self._tracking_ok = False
        if results is None:
            results = self.model(image, **kwargs)
        out: list[Detection] = []
        for r in results:
            names = r.names
            for box in r.boxes:
                label = names.get(int(box.cls[0]), str(int(box.cls[0])))
                if label not in self.target_classes and label not in self.dynamic_classes:
                    continue
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                tid = int(box.id[0]) if box.id is not None else None
                out.append(Detection(tid, label, float(box.conf[0]), (x1, y1, x2, y2)))
        return out

    def is_dynamic(self, det: Detection) -> bool:
        return det.label in self.dynamic_classes

    def is_target(self, det: Detection) -> bool:
        return det.label in self.target_classes


def dynamic_mask(shape: tuple[int, ...], boxes: list[tuple[int, int, int, int]], margin: int = 8) -> np.ndarray | None:
    """uint8 mask for feature extraction: 255 = usable, 0 = on a moving object."""
    if not boxes:
        return None
    h, w = shape[:2]
    mask = np.full((h, w), 255, dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(
            mask, (max(0, x1 - margin), max(0, y1 - margin)), (min(w - 1, x2 + margin), min(h - 1, y2 + margin)), 0, -1
        )
    return mask
