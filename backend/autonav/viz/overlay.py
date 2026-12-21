"""Draw SLAM, perception and navigation information on the camera image."""

from __future__ import annotations

import cv2
import numpy as np

from ..perception.detector import Detection
from ..planning.navigator import NavigationPlan
from ..slam.camera import PinholeCamera
from ..slam.geometry import project_world
from ..slam.system import SlamResult, TrackingState

STATE_COLORS = {
    TrackingState.OK: (80, 200, 80),
    TrackingState.LOST: (60, 60, 230),
    TrackingState.NOT_INITIALIZED: (0, 190, 240),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _label(img: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int], scale: float = 0.45) -> None:
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    x, y = org
    y = max(th + 4, y)
    cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 2, y + 3), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), FONT, scale, color, 1, cv2.LINE_AA)


def draw_overlay(
    image: np.ndarray,
    result: SlamResult,
    camera: PinholeCamera,
    detections: list[Detection],
    plan: NavigationPlan | None,
    floor_y: float | None,
    fps: float,
    draw_keypoints: bool = True,
    dynamic_labels: set[str] | None = None,
    loop_flash: bool = False,
) -> np.ndarray:
    img = image.copy()
    dynamic_labels = dynamic_labels or set()

    # Moving objects are masked out of SLAM: tint them.
    if detections:
        tint = img.copy()
        for d in detections:
            if d.label in dynamic_labels:
                x1, y1, x2, y2 = d.box
                cv2.rectangle(tint, (x1, y1), (x2, y2), (40, 40, 200), -1)
        img = cv2.addWeighted(tint, 0.18, img, 0.82, 0)

    if draw_keypoints and len(result.keypoints):
        for (u, v), tracked in zip(result.keypoints.astype(int), result.tracked):
            if tracked:
                cv2.circle(img, (int(u), int(v)), 2, (60, 230, 60), -1, cv2.LINE_AA)
            else:
                cv2.circle(img, (int(u), int(v)), 1, (150, 150, 150), -1)

    # Planned path, drawn on the floor in the camera view (augmented reality).
    if plan is not None and plan.path and result.T_cw is not None and floor_y is not None:
        pts = np.array([[x, floor_y, z] for x, z in plan.path])
        uv, depth = project_world(camera.K, result.T_cw, pts)
        ok = depth > 0.05
        poly = uv[ok].astype(np.int32)
        if len(poly) >= 2:
            cv2.polylines(img, [poly], False, (0, 140, 255), 3, cv2.LINE_AA)
            cv2.circle(img, tuple(poly[-1]), 7, (0, 140, 255), -1, cv2.LINE_AA)

    goal_id = plan.target_id if plan is not None and plan.goal_source == "target" else None
    for d in detections:
        x1, y1, x2, y2 = d.box
        is_goal = goal_id is not None and d.track_id == goal_id
        color = (0, 140, 255) if is_goal else ((60, 60, 230) if d.label in dynamic_labels else (200, 200, 60))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        tid = f"#{d.track_id} " if d.track_id is not None else ""
        dist = ""
        if d.world_position is not None and result.position is not None:
            dist = f" | {np.linalg.norm(d.world_position - result.position):.2f}u"
        _label(img, f"{tid}{d.label} {d.confidence:.2f}{dist}{'  GOAL' if is_goal else ''}", (x1, y1 - 6), color)

    # Status panel.
    state_color = STATE_COLORS.get(result.state, (255, 255, 255))
    lines = [
        (f"SLAM {result.state.value}", state_color),
        (f"tracked {result.n_tracked}/{len(result.keypoints)}", (230, 230, 230)),
        (f"map {result.n_map_points} pts  {result.n_keyframes} KFs", (230, 230, 230)),
        (f"{fps:.1f} FPS  {result.process_ms:.0f} ms", (230, 230, 230)),
        (f"loops closed {result.n_loops}", (0, 215, 255) if result.n_loops else (200, 200, 200)),
    ]
    if plan is not None:
        lines.append((f"nav {plan.status}", (0, 140, 255) if plan.status == "PATH_FOUND" else (200, 200, 200)))
    panel_h = 18 * len(lines) + 10
    cv2.rectangle(img, (6, 6), (230, 6 + panel_h), (0, 0, 0), -1)
    for i, (text, color) in enumerate(lines):
        cv2.putText(img, text, (14, 24 + 18 * i), FONT, 0.48, color, 1, cv2.LINE_AA)
    if loop_flash:
        text = "LOOP CLOSED - drift corrected"
        (tw, th), _ = cv2.getTextSize(text, FONT, 0.8, 2)
        x = (img.shape[1] - tw) // 2
        cv2.rectangle(img, (x - 10, 14), (x + tw + 10, 24 + th), (0, 0, 0), -1)
        cv2.putText(img, text, (x, 18 + th), FONT, 0.8, (0, 215, 255), 2, cv2.LINE_AA)
    if not camera.calibrated:
        _label(img, "camera not calibrated: scale/pose approximate", (10, img.shape[0] - 10), (0, 190, 240), 0.42)
    return img
