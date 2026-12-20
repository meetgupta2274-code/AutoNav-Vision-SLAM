"""Rigid-body and multi-view geometry helpers.

Pose convention used everywhere in the SLAM code:

* ``T_cw`` is a 4x4 matrix that maps a world point into camera coordinates
  (``x_c = R_cw @ x_w + t_cw``).
* The camera frame is the usual OpenCV one: x right, y down, z forward.
* The world frame is the camera frame of the first keyframe.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

CHI2_2DOF = 5.991  # 95 % chi-square threshold for a 2-D reprojection error
CHI2_1DOF = 3.841  # 95 % chi-square threshold for a 1-D (epipolar) error


def make_pose(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def orthonormalize(T: np.ndarray) -> np.ndarray:
    """Project the rotation block back onto SO(3).

    Chained matrix products slowly lose orthonormality through rounding. Since
    ``invert_pose`` uses R^T as the inverse, an unchecked drift would be
    amplified frame after frame by the constant-velocity motion model.
    """
    U, _, Vt = np.linalg.svd(T[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    out = T.copy()
    out[:3, :3] = R
    return out


def invert_pose(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def camera_center(T_cw: np.ndarray) -> np.ndarray:
    """Position of the camera in world coordinates."""
    return -T_cw[:3, :3].T @ T_cw[:3, 3]


def transform_points(T: np.ndarray, X: np.ndarray) -> np.ndarray:
    return X @ T[:3, :3].T + T[:3, 3]


def pose_to_vec(T: np.ndarray) -> np.ndarray:
    """4x4 pose -> 6-vector (rotation vector, translation)."""
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def vec_to_pose(v: np.ndarray) -> np.ndarray:
    return make_pose(Rotation.from_rotvec(v[:3]).as_matrix(), v[3:6])


def project(K: np.ndarray, X_c: np.ndarray) -> np.ndarray:
    """Project camera-frame points (N,3) to pixels (N,2). Depth must be > 0."""
    z = X_c[:, 2:3]
    uv = X_c[:, :2] / z
    return uv * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])


def project_world(K: np.ndarray, T_cw: np.ndarray, X_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project world points. Returns (pixels (N,2), depth (N,))."""
    X_c = transform_points(T_cw, X_w)
    depth = X_c[:, 2]
    safe = X_c.copy()
    safe[:, 2] = np.where(depth > 1e-9, depth, 1e-9)
    return project(K, safe), depth


def reprojection_error_sq(
    K: np.ndarray, T_cw: np.ndarray, X_w: np.ndarray, uv: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Squared pixel error per point and depth per point."""
    proj, depth = project_world(K, T_cw, X_w)
    return np.sum((proj - uv) ** 2, axis=1), depth


def triangulate(K: np.ndarray, T1: np.ndarray, T2: np.ndarray, uv1: np.ndarray, uv2: np.ndarray) -> np.ndarray:
    """Linear (DLT) triangulation. Returns world points (N,3); NaN where it failed."""
    if len(uv1) == 0:
        return np.zeros((0, 3))
    P1 = K @ T1[:3]
    P2 = K @ T2[:3]
    Xh = cv2.triangulatePoints(P1, P2, uv1.T.astype(np.float64), uv2.T.astype(np.float64))
    w = Xh[3]
    with np.errstate(divide="ignore", invalid="ignore"):
        X = (Xh[:3] / w).T
    X[np.abs(w) < 1e-12] = np.nan
    return X


def parallax_cos(c1: np.ndarray, c2: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Cosine of the angle between the two viewing rays of each point."""
    r1 = X - c1
    r2 = X - c2
    n = np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sum(r1 * r2, axis=1) / n


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def fundamental_from_poses(K: np.ndarray, T1: np.ndarray, T2: np.ndarray) -> np.ndarray:
    """F such that x2^T F x1 = 0 for pixel points x1 in view 1 and x2 in view 2."""
    T21 = T2 @ invert_pose(T1)
    E = skew(T21[:3, 3]) @ T21[:3, :3]
    Kinv = np.linalg.inv(K)
    return Kinv.T @ E @ Kinv


def epipolar_distance_sq(F: np.ndarray, uv1: np.ndarray, uv2: np.ndarray) -> np.ndarray:
    """Squared distance of uv2 to the epipolar line of uv1 (pixels^2)."""
    x1 = np.c_[uv1, np.ones(len(uv1))]
    x2 = np.c_[uv2, np.ones(len(uv2))]
    lines = x1 @ F.T  # (N,3) lines in image 2
    num = np.sum(lines * x2, axis=1) ** 2
    den = lines[:, 0] ** 2 + lines[:, 1] ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return num / den


def umeyama_alignment(
    src: np.ndarray, dst: np.ndarray, with_scale: bool = True
) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares similarity transform so that ``dst ~= s * R @ src + t``.

    Used to compare a monocular trajectory (unknown scale) with ground truth.
    """
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = np.mean(np.sum(xs**2, axis=1))
    s = float(np.trace(np.diag(D) @ S) / var_s) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t
