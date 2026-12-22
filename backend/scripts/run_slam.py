"""Run the SLAM offline (no server) on a dataset or video and save the trajectory.

Examples:
    python scripts/run_slam.py --tum data/datasets/rgbd_dataset_freiburg1_xyz --camera tum_fr1
    python scripts/run_slam.py --tum data/datasets/synthetic_room --camera synthetic
    python scripts/run_slam.py --video data/my_walk.mp4 --camera webcam_default --show

Writes <out>/trajectory_tum.txt and <out>/stats.json. If the TUM folder has a
groundtruth.txt, it also prints ATE/RPE (see evaluate_trajectory.py).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autonav.config import camera_profile_path  # noqa: E402
from autonav.evaluation import evaluate  # noqa: E402
from autonav.logging_setup import setup_logging  # noqa: E402
from autonav.pipeline.runner import trajectory_to_tum  # noqa: E402
from autonav.pipeline.sources import VideoFileSource, tum_source  # noqa: E402
from autonav.slam import PinholeCamera, SlamConfig, SlamSystem  # noqa: E402
from autonav.slam.loop_closing import LoopClosingConfig  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--tum", type=Path, help="TUM RGB-D sequence folder (with rgb.txt)")
    src.add_argument("--video", type=Path, help="video file")
    ap.add_argument("--camera", required=True, help="camera profile name in config/cameras")
    ap.add_argument("--width", type=int, default=640, help="processing width")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--show", action="store_true", help="show the keypoints while running")
    ap.add_argument("--no-loop", action="store_true", help="switch loop closing off (for comparison)")
    ap.add_argument("--features", type=int, default=1500, help="ORB features per frame")
    ap.add_argument("--noise", type=float, default=0.0, help="add Gaussian pixel noise (simulate a cheap camera)")
    args = ap.parse_args()
    setup_logging("INFO")
    log = logging.getLogger("run_slam")

    source = tum_source(args.tum, loop=False) if args.tum else VideoFileSource(args.video, loop=False)
    profile = PinholeCamera.from_yaml(camera_profile_path(args.camera))
    slam: SlamSystem | None = None
    states: Counter = Counter()
    times = []
    n = 0
    t_start = time.perf_counter()
    while True:
        ok, frame, ts = source.read()
        if not ok:
            if source.finished:
                break
            continue
        if args.width and frame.shape[1] != args.width:
            s = args.width / frame.shape[1]
            frame = cv2.resize(frame, (args.width, round(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
        if args.noise > 0:
            noise = np.random.default_rng(n).normal(0, args.noise, frame.shape)
            frame = np.clip(frame + noise, 0, 255).astype(np.uint8)
        if slam is None:
            cfg = SlamConfig(n_features=args.features, loop_closing=LoopClosingConfig(enabled=not args.no_loop))
            slam = SlamSystem(profile.scaled_to(frame.shape[1], frame.shape[0]), cfg)
        r = slam.process_image(frame, ts)
        states[r.state.value] += 1
        times.append(r.process_ms)
        n += 1
        if n % 50 == 0:
            log.info(
                "frame %d  state %s  tracked %d  map %d pts / %d KFs",
                n,
                r.state.value,
                r.n_tracked,
                r.n_map_points,
                r.n_keyframes,
            )
        if args.show:
            vis = frame.copy()
            for (u, v), t in zip(r.keypoints.astype(int), r.tracked):
                cv2.circle(vis, (int(u), int(v)), 2, (0, 255, 0) if t else (120, 120, 120), -1)
            cv2.imshow("ORB SLAM", vis)
            if cv2.waitKey(1) == 27:
                break
        if args.max_frames and n >= args.max_frames:
            break
    if slam is None:
        raise SystemExit("no frames read")

    args.out.mkdir(parents=True, exist_ok=True)
    traj_file = args.out / "trajectory_tum.txt"
    traj_file.write_text(trajectory_to_tum(slam.trajectory()), encoding="utf-8")
    t_arr = np.array(times)
    stats = {
        "frames": n,
        "states": dict(states),
        "tracked_ratio": round(states.get("OK", 0) / max(n, 1), 3),
        "keyframes": len(slam.map.keyframes),
        "map_points": len(slam.map.points),
        "resets": slam.n_resets,
        "loops_closed": [e.to_dict() for e in slam.loop_closer.events],
        "ms_per_frame_median": round(float(np.median(t_arr)), 1),
        "ms_per_frame_p95": round(float(np.percentile(t_arr, 95)), 1),
        "wall_time_s": round(time.perf_counter() - t_start, 1),
    }
    gt = args.tum / "groundtruth.txt" if args.tum else None
    if gt is not None and gt.exists():
        metrics = evaluate(gt, traj_file)
        metrics.pop("_aligned")
        metrics.pop("_gt")
        stats["evaluation"] = metrics
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"trajectory: {traj_file}")


if __name__ == "__main__":
    main()
