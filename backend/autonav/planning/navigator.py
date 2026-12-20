"""Goal selection and path planning from the robot's real (SLAM) position."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..perception.detector import Detection
from .astar import astar, cost_map, nearest_passable, path_length
from .occupancy import OccupancyConfig, OccupancyGrid, build_occupancy


@dataclass
class NavigatorConfig:
    w_confidence: float = 0.6  # target ranking weights (same idea as version 1)
    w_path: float = 0.3
    w_distance: float = 0.1
    unknown_cost: float = 2.0
    inflated_cost: float = 6.0
    occupancy: OccupancyConfig = field(default_factory=OccupancyConfig)


@dataclass
class TargetScore:
    detection: Detection
    path: list[tuple[float, float]] | None
    path_length: float | None  # map units
    distance: float  # straight-line, map units
    score: float = 0.0

    def to_dict(self) -> dict:
        return {
            **self.detection.to_dict(),
            "path_length": None if self.path_length is None else round(self.path_length, 3),
            "distance": round(self.distance, 3),
            "score": round(self.score, 3),
        }


@dataclass
class NavigationPlan:
    status: str  # NO_MAP | NO_GOAL | PATH_FOUND | NO_PATH
    goal_source: str  # none | target | manual
    goal: tuple[float, float] | None = None
    path: list[tuple[float, float]] = field(default_factory=list)  # world (x, z) waypoints
    path_length: float | None = None
    target_id: int | None = None
    targets: list[TargetScore] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "goal_source": self.goal_source,
            "goal": None if self.goal is None else [round(self.goal[0], 3), round(self.goal[1], 3)],
            "path": [[round(x, 3), round(z, 3)] for x, z in self.path],
            "path_length": None if self.path_length is None else round(self.path_length, 3),
            "target_id": self.target_id,
            "targets": [t.to_dict() for t in self.targets],
        }


def _norm(v: float, lo: float, hi: float) -> float:
    return 0.0 if hi <= lo else (v - lo) / (hi - lo)


class Navigator:
    def __init__(self, config: NavigatorConfig | None = None) -> None:
        self.cfg = config or NavigatorConfig()
        self.grid: OccupancyGrid | None = None
        self._cost: np.ndarray | None = None
        self.manual_goal: tuple[float, float] | None = None

    def reset(self) -> None:
        self.grid = None
        self._cost = None
        self.manual_goal = None

    def update_map(self, snapshot: dict) -> None:
        cams = snapshot["keyframe_poses"][:, :3, 3] if len(snapshot["keyframe_poses"]) else np.zeros((0, 3))
        self.grid = build_occupancy(snapshot["all_points"], snapshot["point_origins"], cams, self.cfg.occupancy)
        self._cost = (
            None if self.grid is None else cost_map(self.grid.cells, self.cfg.unknown_cost, self.cfg.inflated_cost)
        )

    def _plan_to(
        self, start_rc: tuple[int, int], goal_xz: tuple[float, float]
    ) -> tuple[list[tuple[float, float]] | None, float | None]:
        assert self.grid is not None and self._cost is not None
        goal_rc = self.grid.world_to_cell(*goal_xz)
        goal_rc = (min(max(goal_rc[0], 0), self.grid.shape[0] - 1), min(max(goal_rc[1], 0), self.grid.shape[1] - 1))
        goal_rc = nearest_passable(self._cost, goal_rc)
        if goal_rc is None:
            return None, None
        cost = self._cost.copy()
        cost[start_rc] = 1.0  # the robot can always leave its own cell
        cells = astar(cost, start_rc, goal_rc)
        if cells is None:
            return None, None
        return [self.grid.cell_to_world(r, c) for r, c in cells], path_length(cells) * self.grid.resolution

    def plan(self, position: np.ndarray | None, detections: list[Detection]) -> NavigationPlan:
        if self.grid is None or self._cost is None or position is None:
            return NavigationPlan("NO_MAP", "none")
        start_rc = self.grid.world_to_cell(float(position[0]), float(position[2]))
        if not self.grid.in_bounds(*start_rc):
            return NavigationPlan("NO_MAP", "none")

        if self.manual_goal is not None:
            path, length = self._plan_to(start_rc, self.manual_goal)
            return NavigationPlan("PATH_FOUND" if path else "NO_PATH", "manual", self.manual_goal, path or [], length)

        scored: list[TargetScore] = []
        for det in detections:
            if det.world_position is None:
                continue
            goal = (float(det.world_position[0]), float(det.world_position[2]))
            path, length = self._plan_to(start_rc, goal)
            dist = float(np.hypot(goal[0] - position[0], goal[1] - position[2]))
            scored.append(TargetScore(det, path, length, dist))
        if not scored:
            return NavigationPlan("NO_GOAL", "none")

        confs = [t.detection.confidence for t in scored]
        dists = [t.distance for t in scored]
        lens = [t.path_length for t in scored if t.path_length is not None]
        for t in scored:
            c = _norm(t.detection.confidence, min(confs), max(confs)) if len(scored) > 1 else 1.0
            d = 1.0 - _norm(t.distance, min(dists), max(dists)) if len(scored) > 1 else 1.0
            if t.path_length is None:
                p = 0.0
            else:
                p = 1.0 - _norm(t.path_length, min(lens), max(lens)) if len(lens) > 1 else 1.0
            t.score = self.cfg.w_confidence * c + self.cfg.w_path * p + self.cfg.w_distance * d
        scored.sort(key=lambda t: (t.path is not None, t.score), reverse=True)
        best = scored[0]
        goal = (float(best.detection.world_position[0]), float(best.detection.world_position[2]))
        return NavigationPlan(
            "PATH_FOUND" if best.path else "NO_PATH",
            "target",
            goal,
            best.path or [],
            best.path_length,
            best.detection.track_id,
            scored,
        )
