"""Render the synthetic room as a TUM-format dataset (images + exact ground truth).

    python scripts/render_synthetic.py --frames 600 --out data/datasets/synthetic_room

Then run and evaluate it like any TUM sequence:
    python scripts/run_slam.py --tum data/datasets/synthetic_room --camera synthetic
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autonav.config import camera_profile_path  # noqa: E402
from autonav.sim.room import SyntheticRoom, demo_trajectory  # noqa: E402
from autonav.slam import PinholeCamera  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--out", type=Path, default=Path("data/datasets/synthetic_room"))
    args = ap.parse_args()

    camera = PinholeCamera.from_yaml(camera_profile_path("synthetic"))
    room = SyntheticRoom(camera)
    poses = demo_trajectory(args.frames)
    (args.out / "rgb").mkdir(parents=True, exist_ok=True)
    rgb_lines = ["# timestamp filename"]
    gt_lines = ["# timestamp tx ty tz qx qy qz qw"]
    for i, T in enumerate(poses):
        ts = i / args.fps
        name = f"rgb/{i:05d}.png"
        cv2.imwrite(str(args.out / name), room.render(T))
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        t = T[:3, 3]
        rgb_lines.append(f"{ts:.6f} {name}")
        gt_lines.append(f"{ts:.6f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}")
        if i % 50 == 0:
            print(f"rendered {i}/{args.frames}")
    (args.out / "rgb.txt").write_text("\n".join(rgb_lines) + "\n", encoding="utf-8")
    (args.out / "groundtruth.txt").write_text("\n".join(gt_lines) + "\n", encoding="utf-8")
    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
