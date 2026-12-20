"""A tiny ray-cast renderer for a textured room with box obstacles.

It produces real images with an exactly known camera trajectory, so the whole
SLAM pipeline (ORB extraction included) can be tested and demonstrated without
a camera or a dataset download.

World frame: x right, y down, z forward (same as the camera convention).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..slam.camera import PinholeCamera
from ..slam.geometry import make_pose


@dataclass
class Face:
    origin: np.ndarray  # a corner of the rectangle
    u_axis: np.ndarray  # edge vector 1 (length = face width)
    v_axis: np.ndarray  # edge vector 2 (length = face height)
    texture: np.ndarray  # grayscale or BGR texture image

    @property
    def normal(self) -> np.ndarray:
        n = np.cross(self.u_axis, self.v_axis)
        return n / np.linalg.norm(n)


def _make_texture(rng: np.random.Generator, size: int = 768) -> np.ndarray:
    base = int(rng.integers(90, 160))
    img = np.full((size, size, 3), base, dtype=np.uint8)
    for _ in range(int(rng.integers(140, 220))):
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        kind = rng.integers(0, 3)
        x, y = (int(v) for v in rng.integers(0, size, 2))
        s = int(rng.integers(8, 60))
        if kind == 0:
            cv2.rectangle(img, (x, y), (x + s, y + int(rng.integers(8, 60))), color, -1)
        elif kind == 1:
            cv2.circle(img, (x, y), s // 2, color, -1)
        else:
            cv2.line(img, (x, y), (x + int(rng.integers(-80, 80)), y + int(rng.integers(-80, 80))), color, 3)
    return cv2.GaussianBlur(img, (3, 3), 0)


def _box_faces(center, size, rng) -> list[Face]:
    c = np.asarray(center, dtype=float)
    sx, sy, sz = np.asarray(size, dtype=float) / 2
    ex, ey, ez = np.array([2 * sx, 0, 0]), np.array([0, 2 * sy, 0]), np.array([0, 0, 2 * sz])
    lo = c - [sx, sy, sz]
    hi = c + [sx, sy, sz]
    return [
        Face(lo, ex, ey, _make_texture(rng)),  # z = lo
        Face(np.array([lo[0], lo[1], hi[2]]), ex, ey, _make_texture(rng)),  # z = hi
        Face(lo, ez, ey, _make_texture(rng)),  # x = lo
        Face(np.array([hi[0], lo[1], lo[2]]), ez, ey, _make_texture(rng)),  # x = hi
        Face(lo, ex, ez, _make_texture(rng)),  # y = lo (top)
        Face(np.array([lo[0], hi[1], lo[2]]), ex, ez, _make_texture(rng)),  # y = hi (bottom)
    ]


class SyntheticRoom:
    """Room 8 m x 3 m x 8 m with a few boxes standing on the floor."""

    def __init__(self, camera: PinholeCamera, seed: int = 7) -> None:
        self.camera = camera
        rng = np.random.default_rng(seed)
        self.faces: list[Face] = []
        self.faces += _box_faces((0, 0, 0), (8, 3, 8), rng)  # the room itself (seen from inside)
        self.boxes = [
            ((1.6, 1.0, 2.0), (1.0, 1.0, 1.0)),
            ((-1.8, 0.75, 1.0), (0.8, 1.5, 0.8)),
            ((0.2, 1.1, -2.2), (1.4, 0.8, 0.6)),
            ((-1.0, 1.2, 2.8), (0.6, 0.6, 0.6)),
        ]
        for center, size in self.boxes:
            self.faces += _box_faces(center, size, rng)
        K = camera.K
        u, v = np.meshgrid(np.arange(camera.width) + 0.5, np.arange(camera.height) + 0.5)
        rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1)
        self._rays_c = rays.reshape(-1, 3)

    def render(self, T_wc: np.ndarray) -> np.ndarray:
        """Ray-cast one image. Two passes: find the nearest face per pixel, then texture it.

        Pass 1 is a few vector operations per face (the ray/plane hit and its
        face coordinates are linear in the ray direction). Pass 2 samples each
        face's texture once with cv2.remap, which is bilinear, tiled and runs in C.
        """
        cam = self.camera
        R, c = T_wc[:3, :3], T_wc[:3, 3]
        d = (self._rays_c @ R.T).astype(np.float32)  # ray directions in world frame
        n_pix = len(d)
        best_t = np.full(n_pix, np.inf, dtype=np.float32)
        best_face = np.full(n_pix, -1, dtype=np.int32)
        best_a = np.zeros(n_pix, dtype=np.float32)
        best_b = np.zeros(n_pix, dtype=np.float32)
        for fi, face in enumerate(self.faces):
            n, u, v = face.normal, face.u_axis, face.v_axis
            proj = d @ np.stack([n, u / (u @ u), v / (v @ v)], axis=1).astype(np.float32)  # (N,3)
            oc = c - face.origin
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (-(oc @ n)) / proj[:, 0]
            a = (oc @ u) / (u @ u) + t * proj[:, 1]
            b = (oc @ v) / (v @ v) + t * proj[:, 2]
            hit = (t > 1e-3) & (t < best_t) & (a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)
            best_t[hit] = t[hit]
            best_face[hit] = fi
            best_a[hit] = a[hit]
            best_b[hit] = b[hit]

        out = np.zeros((n_pix, 3), dtype=np.float32)
        norms = np.linalg.norm(d, axis=1)
        for fi, face in enumerate(self.faces):
            idx = np.flatnonzero(best_face == fi)
            if len(idx) == 0:
                continue
            # Texture density: ~200 texels per metre, tiled (BORDER_WRAP).
            # cv2.remap limits each map dimension to 32767, so pack the pixel list into 512-wide rows.
            k = len(idx)
            rows = -(-k // 512)
            map_x = np.zeros(rows * 512, dtype=np.float32)
            map_y = np.zeros(rows * 512, dtype=np.float32)
            map_x[:k] = best_a[idx] * (np.linalg.norm(face.u_axis) * 200.0)
            map_y[:k] = best_b[idx] * (np.linalg.norm(face.v_axis) * 200.0)
            col = cv2.remap(
                face.texture,
                map_x.reshape(rows, 512),
                map_y.reshape(rows, 512),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_WRAP,
            )
            # Simple shading so faces at different angles differ in brightness.
            shade = 0.6 + 0.4 * np.abs(d[idx] @ face.normal) / norms[idx]
            out[idx] = col.reshape(-1, 3)[:k] * shade[:, None]
        return np.clip(out, 0, 255).astype(np.uint8).reshape(cam.height, cam.width, 3)


def demo_trajectory(n_frames: int, radius: float = 1.0) -> list[np.ndarray]:
    """Smooth camera path (T_wc list): a slow loop at eye height, looking around."""
    poses = []
    for i in range(n_frames):
        s = i / max(1, n_frames - 1)
        ang = 2 * np.pi * s
        pos = np.array([radius * np.sin(ang), -0.2 + 0.1 * np.sin(3 * ang), -radius * (1 - np.cos(ang)) * 0.6])
        yaw = 0.5 * np.sin(ang)
        pitch = 0.08 * np.sin(2 * ang)
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        R_yaw = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        R_pitch = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        poses.append(make_pose(R_yaw @ R_pitch, pos))
    return poses
