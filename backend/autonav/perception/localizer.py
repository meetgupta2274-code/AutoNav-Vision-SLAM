"""Place 2-D detections into the 3-D SLAM map.

Features on a person are masked out (they move), so the person has no map
points of their own. Their depth is taken from the static map points just
around and below their feet (the ground they stand on), which share the same
depth. The box centre is then back-projected at that depth.
"""

from __future__ import annotations

import numpy as np

from ..slam.camera import PinholeCamera
from ..slam.geometry import invert_pose, transform_points
from ..slam.system import SlamResult
from .detector import Detection


def localize_detections(
    detections: list[Detection], result: SlamResult, camera: PinholeCamera, min_points: int = 3
) -> None:
    if result.T_cw is None or len(result.tracked_xyz) == 0:
        return
    Xc = transform_points(result.T_cw, result.tracked_xyz)
    depth = Xc[:, 2]
    uv = result.tracked_uv
    T_wc = invert_pose(result.T_cw)
    K = camera.K
    for det in detections:
        x1, y1, x2, y2 = det.box
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        u, v = uv[:, 0], uv[:, 1]
        front = depth > 0
        # Ground just in front of and behind the feet: a band centred on the feet row,
        # so nearer and farther floor points balance out in the median.
        feet = front & (u >= x1 - 0.25 * bw) & (u <= x2 + 0.25 * bw) & (np.abs(v - y2) <= 0.12 * bh)
        sel = feet
        if feet.sum() < min_points:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            sel = front & (np.abs(u - cx) <= 0.8 * bw) & (np.abs(v - cy) <= 0.8 * bh)
        if sel.sum() < min_points:
            det.world_position = None
            continue
        z = float(np.median(depth[sel]))
        pc = camera.undistort_points(np.array([[(x1 + x2) / 2, (y1 + y2) / 2]], dtype=np.float64))[0]
        p_cam = np.array([(pc[0] - K[0, 2]) / K[0, 0] * z, (pc[1] - K[1, 2]) / K[1, 1] * z, z])
        det.world_position = T_wc[:3, :3] @ p_cam + T_wc[:3, 3]
