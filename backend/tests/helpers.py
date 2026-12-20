"""Shared synthetic data for the tests."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from autonav.slam.camera import PinholeCamera
from autonav.slam.geometry import make_pose, project_world

CAMERA = PinholeCamera(640, 480, 500.0, 500.0, 320.0, 240.0, name="test")
K = CAMERA.K


def random_scene(n: int = 400, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform([-3, -2, 4], [3, 2, 10], (n, 3))


def pose(rotvec, t) -> np.ndarray:
    return make_pose(Rotation.from_rotvec(rotvec).as_matrix(), t)


def observe(T_cw: np.ndarray, X: np.ndarray, noise: float = 0.0, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Pixels of X seen from T_cw, plus a mask of points that are in front and inside the image."""
    uv, depth = project_world(K, T_cw, X)
    if noise:
        uv = uv + np.random.default_rng(seed).normal(0, noise, uv.shape)
    ok = (depth > 0) & CAMERA.in_image(uv)
    return uv, ok


def rotation_error_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(Ra @ Rb.T).as_rotvec())))
