"""A single camera frame with its features and (once tracked) its pose."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .camera import PinholeCamera
from .features import FeatureSet, OrbExtractor


class Frame:
    def __init__(
        self,
        frame_id: int,
        timestamp: float,
        camera: PinholeCamera,
        features: FeatureSet,
        scale_factor: float = 1.2,
        colors: np.ndarray | None = None,
    ) -> None:
        self.id = frame_id
        self.timestamp = timestamp
        self.camera = camera
        self.keypoints_raw = features.keypoints
        self.keypoints = camera.undistort_points(features.keypoints)  # used for geometry
        self.octaves = features.octaves
        self.descriptors = features.descriptors
        self.sigma2 = (scale_factor ** (2 * features.octaves)).astype(np.float64)
        n = len(features)
        self.colors = colors if colors is not None else np.full((n, 3), 200, dtype=np.uint8)
        self.point_ids = np.full(n, -1, dtype=np.int64)  # matched map point per keypoint
        self.T_cw: np.ndarray | None = None
        self._tree: cKDTree | None = None

    def __len__(self) -> int:
        return len(self.keypoints)

    @classmethod
    def from_image(
        cls,
        frame_id: int,
        timestamp: float,
        image: np.ndarray,
        camera: PinholeCamera,
        extractor: OrbExtractor,
        mask: np.ndarray | None = None,
    ) -> Frame:
        features = extractor.detect(image, mask)
        colors = None
        if image.ndim == 3 and len(features):
            xy = np.round(features.keypoints).astype(int)
            xy[:, 0] = np.clip(xy[:, 0], 0, image.shape[1] - 1)
            xy[:, 1] = np.clip(xy[:, 1], 0, image.shape[0] - 1)
            colors = image[xy[:, 1], xy[:, 0]][:, ::-1].copy()  # BGR -> RGB
        return cls(frame_id, timestamp, camera, features, extractor.scale_factor, colors)

    @property
    def tree(self) -> cKDTree:
        """KD-tree over the keypoints, built once and reused by every projection search."""
        if self._tree is None:
            self._tree = cKDTree(self.keypoints if len(self.keypoints) else np.zeros((1, 2)) - 1e9)
        return self._tree

    @property
    def matched_indices(self) -> np.ndarray:
        return np.flatnonzero(self.point_ids >= 0)

    @property
    def n_tracked(self) -> int:
        return int(np.count_nonzero(self.point_ids >= 0))
