"""Trajectory accuracy metrics (TUM format): ATE after Sim(3) alignment and RPE.

Monocular SLAM has no metric scale, so the estimate is first aligned to the
ground truth with a similarity transform (Umeyama, 7 DoF).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .slam.geometry import umeyama_alignment


def load_tum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Timestamps (N,) and positions (N,3) from 'ts tx ty tz qx qy qz qw' lines."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append([float(v) for v in line.split()[:4]])
    data = np.array(rows)
    return data[:, 0], data[:, 1:4]


def associate(t_gt: np.ndarray, t_est: np.ndarray, max_dt: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs (gt, est) with the closest timestamps within max_dt."""
    idx = np.searchsorted(t_gt, t_est)
    idx = np.clip(idx, 1, len(t_gt) - 1)
    left, right = t_gt[idx - 1], t_gt[idx]
    best = np.where(np.abs(t_est - left) <= np.abs(t_est - right), idx - 1, idx)
    ok = np.abs(t_gt[best] - t_est) <= max_dt
    return best[ok], np.flatnonzero(ok)


def evaluate(gt_file: Path, est_file: Path, rpe_window: float = 1.0) -> dict:
    t_gt, p_gt = load_tum(gt_file)
    t_est, p_est = load_tum(est_file)
    gi, ei = associate(t_gt, t_est)
    if len(gi) < 3:
        raise SystemExit("Fewer than 3 matching timestamps: are both files TUM format with the same clock?")
    gt, est, ts = p_gt[gi], p_est[ei], t_est[ei]
    s, R, t = umeyama_alignment(est, gt, with_scale=True)
    aligned = s * est @ R.T + t
    err = np.linalg.norm(aligned - gt, axis=1)

    rpe = []
    j = 0
    for i in range(len(ts)):
        while j < len(ts) and ts[j] - ts[i] < rpe_window:
            j += 1
        if j >= len(ts):
            break
        rpe.append(np.linalg.norm((aligned[j] - aligned[i]) - (gt[j] - gt[i])))
    rpe = np.array(rpe) if rpe else np.zeros(1)
    path_len = float(np.linalg.norm(np.diff(gt, axis=0), axis=1).sum())
    return {
        "matched_poses": int(len(gi)),
        "estimated_poses": int(len(t_est)),
        # Ground truth is often sampled faster than the camera (TUM: 100 Hz vs 30 Hz),
        # so coverage is measured against the estimated poses.
        "coverage": round(len(gi) / max(len(t_est), 1), 3),
        "scale": round(float(s), 4),
        "path_length_m": round(path_len, 3),
        "ate_rmse_m": round(float(np.sqrt(np.mean(err**2))), 4),
        "ate_mean_m": round(float(err.mean()), 4),
        "ate_max_m": round(float(err.max()), 4),
        "ate_percent_of_path": round(100 * float(np.sqrt(np.mean(err**2))) / max(path_len, 1e-9), 2),
        f"rpe_{rpe_window:g}s_rmse_m": round(float(np.sqrt(np.mean(rpe**2))), 4),
        "_aligned": aligned,
        "_gt": gt,
    }
