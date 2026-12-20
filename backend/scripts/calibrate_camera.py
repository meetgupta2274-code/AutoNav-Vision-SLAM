"""Calibrate a webcam with a printed checkerboard and save a camera profile.

Print a checkerboard (default 9x6 inner corners, 25 mm squares), then:

    python scripts/calibrate_camera.py --name my_webcam            # live: SPACE = capture, ENTER = finish
    python scripts/calibrate_camera.py --name my_phone --images photos/   # from saved photos

The profile is written to config/cameras/<name>.yaml and can be selected in
the dashboard. Capture 15-25 views with the board at different angles and
distances, covering the whole image, including the corners.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autonav.config import CAMERA_DIR  # noqa: E402

CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


def find_corners(gray: np.ndarray, pattern: tuple[int, int]) -> np.ndarray | None:
    ok, corners = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CRITERIA)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="profile name to save")
    ap.add_argument("--cols", type=int, default=9, help="inner corners per row")
    ap.add_argument("--rows", type=int, default=6, help="inner corners per column")
    ap.add_argument("--square", type=float, default=0.025, help="square size in metres")
    ap.add_argument("--images", type=Path, help="folder of photos instead of the live camera")
    ap.add_argument("--camera-index", type=int, default=0)
    ap.add_argument("--width", type=int, default=640, help="calibrate at the processing width")
    args = ap.parse_args()

    pattern = (args.cols, args.rows)
    objp = np.zeros((args.cols * args.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0 : args.cols, 0 : args.rows].T.reshape(-1, 2) * args.square
    obj_pts, img_pts = [], []
    size = None

    def prep(img: np.ndarray) -> np.ndarray:
        if args.width and img.shape[1] != args.width:
            s = args.width / img.shape[1]
            img = cv2.resize(img, (args.width, round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        return img

    if args.images:
        for p in sorted(args.images.iterdir()):
            img = cv2.imread(str(p))
            if img is None:
                continue
            img = prep(img)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            c = find_corners(gray, pattern)
            print(f"{p.name}: {'ok' if c is not None else 'board not found'}")
            if c is not None:
                obj_pts.append(objp)
                img_pts.append(c)
                size = gray.shape[::-1]
    else:
        cap = cv2.VideoCapture(args.camera_index)
        print("SPACE = capture view, ENTER = calibrate, ESC = quit")
        while True:
            ok, img = cap.read()
            if not ok:
                continue
            img = prep(img)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            c = find_corners(gray, pattern)
            vis = img.copy()
            if c is not None:
                cv2.drawChessboardCorners(vis, pattern, c, True)
            cv2.putText(vis, f"views: {len(img_pts)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("calibration", vis)
            key = cv2.waitKey(1)
            if key == 32 and c is not None:
                obj_pts.append(objp)
                img_pts.append(c)
                size = gray.shape[::-1]
            elif key == 13:
                break
            elif key == 27:
                return
        cap.release()
        cv2.destroyAllWindows()

    if len(img_pts) < 8 or size is None:
        raise SystemExit(f"Need at least 8 good views, have {len(img_pts)}")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    print(f"RMS reprojection error: {rms:.3f} px (below 0.5 is good, above 1.0 recapture)")
    profile = {
        "name": args.name,
        "width": int(size[0]),
        "height": int(size[1]),
        "fx": float(K[0, 0]),
        "fy": float(K[1, 1]),
        "cx": float(K[0, 2]),
        "cy": float(K[1, 2]),
        "dist": [float(d) for d in dist.ravel()[:5]],
        "calibrated": True,
        "rms_px": round(float(rms), 4),
    }
    out = CAMERA_DIR / f"{args.name}.yaml"
    out.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
