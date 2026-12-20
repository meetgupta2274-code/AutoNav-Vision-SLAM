"""Compare an estimated trajectory with ground truth (TUM format files).

Monocular SLAM has no metric scale, so the estimate is first aligned to the
ground truth with a similarity transform (Umeyama, 7 DoF). Then:

* ATE (absolute trajectory error): RMSE of position differences after alignment.
* RPE (relative pose error): drift over a fixed time window (default 1 s).

Usage:
    python scripts/evaluate_trajectory.py ground_truth.txt estimate.txt [--plot out.png]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autonav.slam.geometry import umeyama_alignment  # noqa: E402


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ground_truth", type=Path)
    ap.add_argument("estimate", type=Path)
    ap.add_argument("--rpe-window", type=float, default=1.0, help="seconds")
    ap.add_argument("--plot", type=Path, help="save a top-down plot (needs matplotlib)")
    ap.add_argument("--json", type=Path, help="also write the metrics as JSON")
    args = ap.parse_args()

    res = evaluate(args.ground_truth, args.estimate, args.rpe_window)
    aligned, gt = res.pop("_aligned"), res.pop("_gt")
    for k, v in res.items():
        print(f"{k:>24}: {v}")
    if args.json:
        args.json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot(gt[:, 0], gt[:, 2], "k-", label="ground truth")
        ax.plot(aligned[:, 0], aligned[:, 2], "r--", label="ORB SLAM (Sim3-aligned)")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("z [m]")
        ax.set_aspect("equal")
        ax.legend()
        ax.set_title(f"ATE RMSE {res['ate_rmse_m']:.3f} m over {res['path_length_m']:.2f} m")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"plot saved to {args.plot}")


if __name__ == "__main__":
    main()
