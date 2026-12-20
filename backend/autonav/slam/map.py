"""The sparse 3-D map: map points, keyframes and their covisibility."""

from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .frame import Frame
from .geometry import camera_center
from .matching import hamming


@dataclass
class MapPoint:
    id: int
    position: np.ndarray  # (3,) world coordinates
    descriptor: np.ndarray  # (32,) uint8 representative ORB descriptor
    color: np.ndarray  # (3,) uint8 RGB
    first_kf_id: int
    observations: dict[int, int] = field(default_factory=dict)  # keyframe id -> keypoint index
    n_visible: int = 1  # times it was inside the view of a tracked frame
    n_found: int = 1  # times it was actually matched in a tracked frame

    @property
    def found_ratio(self) -> float:
        return self.n_found / max(1, self.n_visible)


class KeyFrame:
    def __init__(self, kf_id: int, frame: Frame) -> None:
        assert frame.T_cw is not None
        self.id = kf_id
        self.frame_id = frame.id
        self.timestamp = frame.timestamp
        self.T_cw = frame.T_cw.copy()
        self.keypoints = frame.keypoints
        self.keypoints_raw = frame.keypoints_raw
        self.octaves = frame.octaves
        self.descriptors = frame.descriptors
        self.sigma2 = frame.sigma2
        self.colors = frame.colors
        self.point_ids = np.full(len(frame), -1, dtype=np.int64)

    @property
    def center(self) -> np.ndarray:
        return camera_center(self.T_cw)

    @property
    def tracked_point_ids(self) -> np.ndarray:
        return self.point_ids[self.point_ids >= 0]


class Map:
    """Thread-safe container. Mutations happen on the SLAM thread; readers take snapshots."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.points: dict[int, MapPoint] = {}
        self.keyframes: dict[int, KeyFrame] = {}
        self._next_point_id = 0
        self._next_kf_id = 0
        self.version = 0  # bumped on every change, lets the API skip unchanged snapshots

    # ------------------------------------------------------------------ keyframes
    def add_keyframe(self, frame: Frame) -> KeyFrame:
        with self.lock:
            kf = KeyFrame(self._next_kf_id, frame)
            self._next_kf_id += 1
            self.keyframes[kf.id] = kf
            self.version += 1
            return kf

    def covisibility(self, kf: KeyFrame) -> Counter:
        """Other keyframes sharing map points with ``kf`` and how many they share."""
        counts: Counter = Counter()
        for pid in kf.tracked_point_ids:
            mp = self.points.get(int(pid))
            if mp is None:
                continue
            for other in mp.observations:
                if other != kf.id:
                    counts[other] += 1
        return counts

    def best_covisible(self, kf: KeyFrame, n: int, min_shared: int = 1) -> list[KeyFrame]:
        return [
            self.keyframes[k]
            for k, c in self.covisibility(kf).most_common(n)
            if c >= min_shared and k in self.keyframes
        ]

    # ------------------------------------------------------------------- points
    def add_point(self, position: np.ndarray, descriptor: np.ndarray, color: np.ndarray, kf_id: int) -> MapPoint:
        with self.lock:
            mp = MapPoint(
                self._next_point_id,
                np.asarray(position, dtype=np.float64),
                descriptor.copy(),
                np.asarray(color, dtype=np.uint8),
                kf_id,
            )
            self._next_point_id += 1
            self.points[mp.id] = mp
            self.version += 1
            return mp

    def add_observation(self, mp: MapPoint, kf: KeyFrame, idx: int) -> None:
        mp.observations[kf.id] = int(idx)
        kf.point_ids[idx] = mp.id

    def remove_observation(self, mp: MapPoint, kf: KeyFrame) -> None:
        idx = mp.observations.pop(kf.id, None)
        if idx is not None and kf.point_ids[idx] == mp.id:
            kf.point_ids[idx] = -1

    def remove_point(self, pid: int) -> None:
        with self.lock:
            mp = self.points.pop(pid, None)
            if mp is None:
                return
            for kf_id, idx in mp.observations.items():
                kf = self.keyframes.get(kf_id)
                if kf is not None and kf.point_ids[idx] == pid:
                    kf.point_ids[idx] = -1
            self.version += 1

    def replace_point(self, old_id: int, new_id: int) -> None:
        """Merge duplicate ``old_id`` into ``new_id``."""
        with self.lock:
            old = self.points.get(old_id)
            new = self.points.get(new_id)
            if old is None or new is None or old_id == new_id:
                return
            for kf_id, idx in old.observations.items():
                kf = self.keyframes.get(kf_id)
                if kf is None:
                    continue
                if kf_id in new.observations:
                    kf.point_ids[idx] = -1
                else:
                    self.add_observation(new, kf, idx)
            new.n_visible += old.n_visible
            new.n_found += old.n_found
            self.points.pop(old_id, None)
            self.update_descriptor(new)
            self.version += 1

    def update_descriptor(self, mp: MapPoint) -> None:
        """Pick the observed descriptor with the smallest median distance to the others."""
        descs = []
        for kf_id, idx in mp.observations.items():
            kf = self.keyframes.get(kf_id)
            if kf is not None:
                descs.append(kf.descriptors[idx])
        if len(descs) < 3:
            if descs:
                mp.descriptor = descs[-1].copy()
            return
        D = np.stack(descs)
        dist = hamming(D[:, None, :], D[None, :, :])
        mp.descriptor = D[int(np.argmin(np.median(dist, axis=1)))].copy()

    # ----------------------------------------------------------------- snapshots
    def point_arrays(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Positions, descriptors and a validity mask for the given point ids."""
        pos = np.zeros((len(ids), 3))
        desc = np.zeros((len(ids), 32), dtype=np.uint8)
        valid = np.zeros(len(ids), dtype=bool)
        for i, pid in enumerate(ids):
            mp = self.points.get(int(pid))
            if mp is not None:
                pos[i] = mp.position
                desc[i] = mp.descriptor
                valid[i] = True
        return pos, desc, valid

    def clear(self) -> None:
        with self.lock:
            self.points.clear()
            self.keyframes.clear()
            self._next_point_id = 0
            self._next_kf_id = 0
            self.version += 1
