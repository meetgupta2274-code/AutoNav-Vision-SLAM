"""Similarity transforms (Sim3) and the robust Sim3 solver used to verify a loop.

A single camera cannot see scale, so after a long walk the map has drifted not
only in position and rotation but also in scale. The correction between the
"old" and the "new" version of a revisited place is therefore a similarity:
``x -> s * R @ x + t`` (7 degrees of freedom).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import make_pose, project, umeyama_alignment


@dataclass(frozen=True)
class Sim3:
    s: float
    R: np.ndarray
    t: np.ndarray

    @classmethod
    def identity(cls) -> Sim3:
        return cls(1.0, np.eye(3), np.zeros(3))

    @classmethod
    def from_pose(cls, T: np.ndarray) -> Sim3:
        return cls(1.0, T[:3, :3].copy(), T[:3, 3].copy())

    def to_pose(self) -> np.ndarray:
        """SE(3) camera pose equivalent to a Sim3 camera pose (ORB-SLAM: t / s)."""
        return make_pose(self.R, self.t / self.s)

    def apply(self, X: np.ndarray) -> np.ndarray:
        return self.s * (X @ self.R.T) + self.t

    def __mul__(self, other: Sim3) -> Sim3:  # composition: (self * other)(x) = self(other(x))
        return Sim3(self.s * other.s, self.R @ other.R, self.s * self.R @ other.t + self.t)

    def inverse(self) -> Sim3:
        Ri = self.R.T
        return Sim3(1.0 / self.s, Ri, -(Ri @ self.t) / self.s)

    def log_vec(self) -> np.ndarray:
        """Compact 7-vector (rotation vector, translation, log scale) used as an error measure."""
        return np.r_[Rotation.from_matrix(self.R).as_rotvec(), self.t, np.log(self.s)]

    @classmethod
    def from_vec(cls, v: np.ndarray) -> Sim3:
        return cls(float(np.exp(v[6])), Rotation.from_rotvec(v[:3]).as_matrix(), np.asarray(v[3:6], dtype=float))


def solve_sim3_ransac(
    K: np.ndarray,
    X1: np.ndarray,
    X2: np.ndarray,
    uv1: np.ndarray,
    uv2: np.ndarray,
    T1: np.ndarray,
    T2: np.ndarray,
    sigma2_1: np.ndarray,
    sigma2_2: np.ndarray,
    iterations: int = 300,
    min_inliers: int = 20,
    seed: int = 0,
) -> tuple[Sim3, np.ndarray] | None:
    """Find S with X2 ~= S(X1) from matched map points of two keyframes.

    X1/X2 are world positions of the matched points as stored on each side
    (current side drifted, loop side old). A hypothesis is checked by
    reprojection: S(X1) must land on the matched keypoint in keyframe 2
    (pose T2) and S^-1(X2) on the keypoint in keyframe 1 (pose T1).
    Returns (S, inlier mask) or None.
    """
    n = len(X1)
    if n < max(3, min_inliers):
        return None
    rng = np.random.default_rng(seed)
    th1 = 9.21 * sigma2_1  # chi2 99 %, 2 DoF (as ORB-SLAM's Sim3 solver)
    th2 = 9.21 * sigma2_2

    def inliers_of(S: Sim3) -> np.ndarray:
        Xc2 = S.apply(X1) @ T2[:3, :3].T + T2[:3, 3]
        Xc1 = S.inverse().apply(X2) @ T1[:3, :3].T + T1[:3, 3]
        ok = (Xc2[:, 2] > 0) & (Xc1[:, 2] > 0)
        e2 = np.full(n, np.inf)
        e1 = np.full(n, np.inf)
        e2[ok] = np.sum((project(K, Xc2[ok]) - uv2[ok]) ** 2, axis=1)
        e1[ok] = np.sum((project(K, Xc1[ok]) - uv1[ok]) ** 2, axis=1)
        return (e2 < th2) & (e1 < th1)

    best_mask = None
    best_S = None
    best_count = 0
    for _ in range(iterations):
        idx = rng.choice(n, 3, replace=False)
        a, b = X1[idx], X2[idx]
        if np.linalg.matrix_rank(a - a.mean(axis=0), tol=1e-9) < 2:
            continue
        s, R, t = umeyama_alignment(a, b, with_scale=True)
        if not np.isfinite(s) or s <= 0:
            continue
        S = Sim3(s, R, t)
        mask = inliers_of(S)
        c = int(mask.sum())
        if c > best_count:
            best_count, best_mask, best_S = c, mask, S
            if c > 0.9 * n:
                break
    if best_mask is None or best_S is None or best_count < min_inliers:
        return None
    # Refine on the inliers by minimising the reprojection error in both keyframes
    # (as ORB-SLAM's OptimizeSim3). A 3-D least-squares fit is not good enough here:
    # far points have large depth errors (little parallax), which bend the rotation.
    S, mask = best_S, best_mask
    for _ in range(2):
        if mask.sum() < 3:
            break
        S = refine_sim3(K, S, X1[mask], X2[mask], uv1[mask], uv2[mask], T1, T2, sigma2_1[mask], sigma2_2[mask])
        mask = inliers_of(S)
    if mask.sum() < min_inliers:
        return None
    return S, mask


def refine_sim3(
    K: np.ndarray,
    S: Sim3,
    X1: np.ndarray,
    X2: np.ndarray,
    uv1: np.ndarray,
    uv2: np.ndarray,
    T1: np.ndarray,
    T2: np.ndarray,
    sigma2_1: np.ndarray,
    sigma2_2: np.ndarray,
) -> Sim3:
    """Levenberg-Marquardt (Huber) on the 7 Sim3 parameters; the points stay fixed."""
    from scipy.optimize import least_squares

    w1 = 1.0 / np.sqrt(sigma2_1)[:, None]
    w2 = 1.0 / np.sqrt(sigma2_2)[:, None]

    def residuals(d: np.ndarray) -> np.ndarray:
        Sd = Sim3.from_vec(d) * S
        Xc2 = Sd.apply(X1) @ T2[:3, :3].T + T2[:3, 3]
        Xc1 = Sd.inverse().apply(X2) @ T1[:3, :3].T + T1[:3, 3]
        Xc2[:, 2] = np.maximum(Xc2[:, 2], 1e-6)
        Xc1[:, 2] = np.maximum(Xc1[:, 2], 1e-6)
        r2 = (project(K, Xc2) - uv2) * w2
        r1 = (project(K, Xc1) - uv1) * w1
        return np.r_[r1.ravel(), r2.ravel()]

    res = least_squares(
        residuals, np.zeros(7), loss="huber", f_scale=float(np.sqrt(9.21)), method="trf", x_scale="jac", max_nfev=50
    )
    return Sim3.from_vec(res.x) * S
