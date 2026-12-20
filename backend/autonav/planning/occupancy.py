"""Top-down 2-D occupancy grid built from the sparse SLAM map.

The world frame is the first keyframe's camera frame (x right, y down,
z forward), so the ground plane is roughly x-z, assuming the camera started
roughly level. Each map point is classified by height:

* points far below the camera are the floor (free, not an obstacle),
* points between the floor and slightly above the camera are obstacles.

The floor height is estimated from the data, so the same rule works whatever
the (unknown) monocular scale is. Free space comes from ray-casting: the line
from the keyframe that saw a point to that point crossed empty space.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass

import cv2
import numpy as np

UNKNOWN, FREE, OCCUPIED, INFLATED = 0, 1, 2, 3


@dataclass
class OccupancyConfig:
    max_cells: int = 100  # cells along the longer side of the grid
    margin: float = 0.5  # extra border around the mapped area (map units)
    floor_percentile: float = 95.0  # y-percentile of below-camera points taken as the floor
    floor_clearance: float = 0.15  # fraction of camera height above the floor still counted as floor
    above_camera: float = 0.5  # fraction of camera height above the camera still counted as obstacle
    min_hits: int = 2  # obstacle points needed to mark a cell occupied
    inflation_cells: int = 1  # safety margin around obstacles


@dataclass
class OccupancyGrid:
    origin: np.ndarray  # world (x, z) of the corner of cell (0, 0)
    resolution: float  # map units per cell
    cells: np.ndarray  # (rows=z, cols=x) uint8 with UNKNOWN / FREE / OCCUPIED / INFLATED
    camera_height: float  # estimated camera height above the floor (map units)
    floor_y: float  # estimated world y of the floor (y points down)

    @property
    def shape(self) -> tuple[int, int]:
        return self.cells.shape

    def world_to_cell(self, x: float, z: float) -> tuple[int, int]:
        c = int(np.floor((x - self.origin[0]) / self.resolution))
        r = int(np.floor((z - self.origin[1]) / self.resolution))
        return r, c

    def cell_to_world(self, r: int, c: int) -> tuple[float, float]:
        return (self.origin[0] + (c + 0.5) * self.resolution, self.origin[1] + (r + 0.5) * self.resolution)

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.cells.shape[0] and 0 <= c < self.cells.shape[1]

    def to_dict(self) -> dict:
        return {
            "origin": [float(self.origin[0]), float(self.origin[1])],
            "resolution": float(self.resolution),
            "rows": int(self.cells.shape[0]),
            "cols": int(self.cells.shape[1]),
            "camera_height": float(self.camera_height),
            "floor_y": float(self.floor_y),
            "cells_b64": base64.b64encode(np.ascontiguousarray(self.cells).tobytes()).decode("ascii"),
        }


def build_occupancy(
    points: np.ndarray,
    origins: np.ndarray,
    camera_positions: np.ndarray,
    cfg: OccupancyConfig | None = None,
) -> OccupancyGrid | None:
    cfg = cfg or OccupancyConfig()
    if len(points) < 20 or len(camera_positions) == 0:
        return None
    cam_y = float(np.median(camera_positions[:, 1]))
    below = points[points[:, 1] > cam_y, 1]
    if len(below) >= 10:
        floor_y = float(np.percentile(below, cfg.floor_percentile))
        height = max(floor_y - cam_y, 1e-6)
    else:  # no floor in view: fall back to a band around the camera
        height = float(np.median(np.abs(points[:, 1] - cam_y))) or 1.0
        floor_y = cam_y + height
    top = cam_y - cfg.above_camera * height
    bottom = floor_y - cfg.floor_clearance * height
    obstacles = points[(points[:, 1] >= top) & (points[:, 1] <= bottom)]

    xz_all = np.r_[points[:, [0, 2]], camera_positions[:, [0, 2]]]
    lo = np.percentile(xz_all, 1, axis=0) - cfg.margin
    hi = np.percentile(xz_all, 99, axis=0) + cfg.margin
    lo = np.minimum(lo, camera_positions[:, [0, 2]].min(axis=0) - cfg.margin)
    hi = np.maximum(hi, camera_positions[:, [0, 2]].max(axis=0) + cfg.margin)
    resolution = float(max(hi - lo) / cfg.max_cells)
    cols = max(1, int(np.ceil((hi[0] - lo[0]) / resolution)))
    rows = max(1, int(np.ceil((hi[1] - lo[1]) / resolution)))
    grid = OccupancyGrid(lo, resolution, np.zeros((rows, cols), dtype=np.uint8), height, floor_y)

    def to_rc(xz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = np.floor((xz[:, 0] - lo[0]) / resolution).astype(np.int64)
        r = np.floor((xz[:, 1] - lo[1]) / resolution).astype(np.int64)
        ok = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
        return r, c, ok

    # Free space: sample along each viewing ray (stopping short of the point itself).
    if len(origins):
        n_samples = 24
        t = np.linspace(0.0, 0.9, n_samples)[None, :, None]
        a = origins[:, None, [0, 2]]
        b = points[:, None, [0, 2]]
        samples = (a + (b - a) * t).reshape(-1, 2)
        r, c, ok = to_rc(samples)
        grid.cells[r[ok], c[ok]] = FREE
    r, c, ok = to_rc(camera_positions[:, [0, 2]])
    grid.cells[r[ok], c[ok]] = FREE

    # Obstacles override free space when seen often enough.
    if len(obstacles):
        r, c, ok = to_rc(obstacles[:, [0, 2]])
        hits = np.zeros((rows, cols), dtype=np.int32)
        np.add.at(hits, (r[ok], c[ok]), 1)
        occ = hits >= cfg.min_hits
        if cfg.inflation_cells > 0:
            k = 2 * cfg.inflation_cells + 1
            dil = cv2.dilate(occ.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
            grid.cells[dil & ~occ] = INFLATED
        grid.cells[occ] = OCCUPIED
    return grid
