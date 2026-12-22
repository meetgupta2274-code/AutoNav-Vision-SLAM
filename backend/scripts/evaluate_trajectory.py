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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autonav.evaluation import evaluate  # noqa: E402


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
