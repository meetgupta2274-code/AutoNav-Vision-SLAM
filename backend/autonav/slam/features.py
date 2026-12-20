"""ORB feature extraction with an even spread of keypoints over the image."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class FeatureSet:
    keypoints: np.ndarray  # (N,2) float64 raw (distorted) pixel positions
    octaves: np.ndarray  # (N,) int pyramid level of each keypoint
    descriptors: np.ndarray  # (N,32) uint8 ORB descriptors

    def __len__(self) -> int:
        return len(self.keypoints)

    @classmethod
    def empty(cls) -> FeatureSet:
        return cls(np.zeros((0, 2)), np.zeros(0, dtype=np.int32), np.zeros((0, 32), dtype=np.uint8))


class OrbExtractor:
    """Detect ORB keypoints and spread them over a grid.

    Plain ``cv2.ORB`` tends to put most keypoints on a few strongly textured
    areas. Tracking is far more stable when features cover the whole image, so
    we detect more than needed and keep the strongest ones per grid cell.
    """

    def __init__(
        self,
        n_features: int = 1500,
        scale_factor: float = 1.2,
        n_levels: int = 8,
        fast_threshold: int = 20,
        min_fast_threshold: int = 7,
        cell_size: int = 40,
    ) -> None:
        self.n_features = n_features
        self.scale_factor = scale_factor
        self.n_levels = n_levels
        self.cell_size = cell_size
        common = dict(
            nfeatures=n_features * 3,
            scaleFactor=scale_factor,
            nlevels=n_levels,
            edgeThreshold=19,
            patchSize=31,
            scoreType=cv2.ORB_HARRIS_SCORE,
        )
        self._orb = cv2.ORB_create(fastThreshold=fast_threshold, **common)
        self._orb_low = cv2.ORB_create(fastThreshold=min_fast_threshold, **common)

    def detect(self, gray: np.ndarray, mask: np.ndarray | None = None) -> FeatureSet:
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        kps = self._orb.detect(gray, mask)
        if len(kps) < self.n_features:
            # Low-texture scene: retry with a lower FAST threshold.
            low = self._orb_low.detect(gray, mask)
            if len(low) > len(kps):
                kps = low
        kps = self._distribute(list(kps), gray.shape)
        if not kps:
            return FeatureSet.empty()
        kps, desc = self._orb.compute(gray, kps)
        if desc is None or len(kps) == 0:
            return FeatureSet.empty()
        pts = np.array([k.pt for k in kps], dtype=np.float64)
        octaves = np.array([k.octave for k in kps], dtype=np.int32)
        return FeatureSet(pts, octaves, desc)

    def _distribute(self, kps: list[cv2.KeyPoint], shape: tuple[int, ...]) -> list[cv2.KeyPoint]:
        if len(kps) <= self.n_features:
            return kps
        h, w = shape[:2]
        cols = max(1, w // self.cell_size)
        rows = max(1, h // self.cell_size)
        quota = max(1, int(np.ceil(self.n_features / (rows * cols))))
        order = sorted(range(len(kps)), key=lambda i: -kps[i].response)
        counts = np.zeros((rows, cols), dtype=np.int32)
        chosen: list[int] = []
        leftover: list[int] = []
        for i in order:
            x, y = kps[i].pt
            r = min(rows - 1, int(y * rows / h))
            c = min(cols - 1, int(x * cols / w))
            if counts[r, c] < quota:
                counts[r, c] += 1
                chosen.append(i)
            else:
                leftover.append(i)
        if len(chosen) < self.n_features:
            chosen.extend(leftover[: self.n_features - len(chosen)])
        chosen = sorted(chosen, key=lambda i: -kps[i].response)[: self.n_features]
        return [kps[i] for i in chosen]
