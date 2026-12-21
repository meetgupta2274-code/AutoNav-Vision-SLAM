"""A tiny ray-cast renderer for textured worlds made of boxes.

It produces real images with an exactly known camera trajectory, so the whole
SLAM pipeline (ORB extraction included) can be tested and demonstrated without
a camera or a dataset download. Two worlds are built in:

* ``SyntheticRoom`` - an 8 m room with boxes (the dashboard demo);
* ``corridor_world`` - a square corridor around a big block, for loop closure:
  walking once around it brings the camera back to a place it has not seen
  for a long time.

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


def _make_texture(rng: np.random.Generator, size: int = 768, height: int | None = None) -> np.ndarray:
    width, height = size, height or size
    base = int(rng.integers(90, 160))
    img = np.full((height, width, 3), base, dtype=np.uint8)
    density = width * height / 768**2  # keep the same number of shapes per area
    for _ in range(int(rng.integers(140, 220) * density)):
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        kind = rng.integers(0, 3)
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        s = int(rng.integers(8, 60))
        if kind == 0:
            cv2.rectangle(img, (x, y), (x + s, y + int(rng.integers(8, 60))), color, -1)
        elif kind == 1:
            cv2.circle(img, (x, y), s // 2, color, -1)
        else:
            cv2.line(img, (x, y), (x + int(rng.integers(-80, 80)), y + int(rng.integers(-80, 80))), color, 3)
    return cv2.GaussianBlur(img, (3, 3), 0)


def _box_faces(center, size, rng, texels_per_m: float | None = None) -> list[Face]:
    """Six faces of a box. ``texels_per_m`` = None uses square 768 px tiled textures;
    a number gives each face its own texture covering it once (no visible repeats)."""
    c = np.asarray(center, dtype=float)
    sx, sy, sz = np.asarray(size, dtype=float) / 2
    ex, ey, ez = np.array([2 * sx, 0, 0]), np.array([0, 2 * sy, 0]), np.array([0, 0, 2 * sz])
    lo = c - [sx, sy, sz]
    hi = c + [sx, sy, sz]

    def tex(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        if texels_per_m is None:
            return _make_texture(rng)
        w = int(min(2400, max(64, np.ceil(np.linalg.norm(u) * texels_per_m) + 2)))
        h = int(min(2400, max(64, np.ceil(np.linalg.norm(v) * texels_per_m) + 2)))
        return _make_texture(rng, w, h)

    corners = [
        (lo, ex, ey),  # z = lo
        (np.array([lo[0], lo[1], hi[2]]), ex, ey),  # z = hi
        (lo, ez, ey),  # x = lo
        (np.array([hi[0], lo[1], lo[2]]), ez, ey),  # x = hi
        (lo, ex, ez),  # y = lo (top)
        (np.array([lo[0], hi[1], lo[2]]), ex, ez),  # y = hi (bottom)
    ]
    return [Face(o, u, v, tex(u, v)) for o, u, v in corners]


class SyntheticWorld:
    """An outer box seen from inside, plus box obstacles, rendered by ray casting."""

    def __init__(
        self,
        camera: PinholeCamera,
        room_size: tuple[float, float, float],
        boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
        seed: int = 7,
        texels_per_m: float = 200.0,
        unique_textures: bool = False,
    ) -> None:
        self.camera = camera
        self.texels_per_m = texels_per_m
        rng = np.random.default_rng(seed)
        per_face = texels_per_m if unique_textures else None
        self.faces: list[Face] = []
        self.faces += _box_faces((0, 0, 0), room_size, rng, per_face)  # the outer box (seen from inside)
        self.boxes = boxes
        for center, size in self.boxes:
            self.faces += _box_faces(center, size, rng, per_face)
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
            # Texture coordinates in texels, tiled (BORDER_WRAP) where a texture is smaller than its face.
            # cv2.remap limits each map dimension to 32767, so pack the pixel list into 512-wide rows.
            k = len(idx)
            rows = -(-k // 512)
            map_x = np.zeros(rows * 512, dtype=np.float32)
            map_y = np.zeros(rows * 512, dtype=np.float32)
            map_x[:k] = best_a[idx] * (np.linalg.norm(face.u_axis) * self.texels_per_m)
            map_y[:k] = best_b[idx] * (np.linalg.norm(face.v_axis) * self.texels_per_m)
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


class SyntheticRoom(SyntheticWorld):
    """Room 8 m x 3 m x 8 m with a few boxes standing on the floor (the dashboard demo)."""

    def __init__(self, camera: PinholeCamera, seed: int = 7) -> None:
        boxes = [
            ((1.6, 1.0, 2.0), (1.0, 1.0, 1.0)),
            ((-1.8, 0.75, 1.0), (0.8, 1.5, 0.8)),
            ((0.2, 1.1, -2.2), (1.4, 0.8, 0.6)),
            ((-1.0, 1.2, 2.8), (0.6, 0.6, 0.6)),
        ]
        super().__init__(camera, (8, 3, 8), boxes, seed=seed)


def corridor_world(camera: PinholeCamera, seed: int = 11) -> SyntheticWorld:
    """14 m x 14 m hall with a 7 m x 7 m block in the middle: a 3.5 m wide square corridor.

    Every wall has its own non-repeating texture, so places look different
    (as in a real building) and a revisit can be recognised.
    """
    boxes = [
        ((0.0, 0.0, 0.0), (7.0, 3.0, 7.0)),  # central block, floor to ceiling
        ((5.6, 1.1, 1.5), (0.6, 0.8, 0.6)),  # a few small obstacles along the corridor
        ((-1.5, 1.05, 5.4), (0.8, 0.9, 0.5)),
        ((-5.5, 1.2, -2.0), (0.5, 0.6, 0.9)),
        ((2.0, 1.0, -5.6), (0.7, 1.0, 0.6)),
    ]
    return SyntheticWorld(camera, (14, 3, 14), boxes, seed=seed, texels_per_m=150.0, unique_textures=True)


def corridor_trajectory(
    n_frames: int, half_size: float = 5.25, laps: float = 1.1, look_offset_deg: float = 0.0
) -> list[np.ndarray]:
    """Walk around the corridor looking ahead (T_wc list); ``laps`` > 1 revisits the start.

    The path is a rounded square (superellipse, p = 4) along the middle of the
    corridor, walked at constant speed, so corners are taken like a person would.
    ``look_offset_deg`` turns the camera away from the walking direction (positive =
    towards the central block): looking ahead is the hardest case for a single camera
    (forward motion gives little parallax); a side-looking camera is the easier one.
    """
    p = 4.0
    th = np.linspace(0.0, 2 * np.pi, 4000, endpoint=False)
    sx, cz = np.sin(th), np.cos(th)
    dense = np.c_[half_size * np.sign(sx) * np.abs(sx) ** (2 / p), -half_size * np.sign(cz) * np.abs(cz) ** (2 / p)]
    seg = np.linalg.norm(np.diff(np.r_[dense, dense[:1]], axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(seg)]  # arc length at each dense sample (closed)
    total = arc[-1]
    loop_pts = np.r_[dense, dense[:1]]
    poses = []
    for i in range(n_frames):
        d = (laps * total * i / max(1, n_frames - 1)) % total
        x = np.interp(d, arc, loop_pts[:, 0])
        z = np.interp(d, arc, loop_pts[:, 1])
        d2 = (d + 0.3) % total  # look towards a point 30 cm ahead
        dx, dz = np.interp(d2, arc, loop_pts[:, 0]) - x, np.interp(d2, arc, loop_pts[:, 1]) - z
        frac = d / total
        heading = np.arctan2(dx, dz) - np.radians(look_offset_deg) + 0.12 * np.sin(2 * np.pi * 6 * frac)
        c, s = np.cos(heading), np.sin(heading)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        pos = np.array([x, -0.1 + 0.05 * np.sin(2 * np.pi * 5 * frac), z])
        poses.append(make_pose(R, pos))
    return poses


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
