"""A* path search on the occupancy grid (8-connected)."""

from __future__ import annotations

import heapq
import math

import numpy as np

from .occupancy import FREE, INFLATED, OCCUPIED, UNKNOWN

SQRT2 = math.sqrt(2.0)
_MOVES = [
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, SQRT2),
    (-1, 1, SQRT2),
    (1, -1, SQRT2),
    (1, 1, SQRT2),
]


def cost_map(cells: np.ndarray, unknown_cost: float = 2.0, inflated_cost: float = 6.0) -> np.ndarray:
    """Per-cell traversal cost; inf = blocked."""
    cost = np.full(cells.shape, np.inf)
    cost[cells == FREE] = 1.0
    cost[cells == UNKNOWN] = unknown_cost
    cost[cells == INFLATED] = inflated_cost
    cost[cells == OCCUPIED] = np.inf
    return cost


def astar(cost: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]] | None:
    """Cheapest path from start to goal, or None. The start cell is always allowed."""
    rows, cols = cost.shape
    if not (0 <= goal[0] < rows and 0 <= goal[1] < cols) or not np.isfinite(cost[goal]):
        return None
    if not (0 <= start[0] < rows and 0 <= start[1] < cols):
        return None
    g = np.full(cost.shape, np.inf)
    g[start] = 0.0
    came: dict[tuple[int, int], tuple[int, int]] = {}
    closed = np.zeros(cost.shape, dtype=bool)

    def h(rc: tuple[int, int]) -> float:  # octile distance: admissible for 8-connected grids
        dr, dc = abs(rc[0] - goal[0]), abs(rc[1] - goal[1])
        return (dr + dc) + (SQRT2 - 2) * min(dr, dc)

    heap = [(h(start), 0.0, start)]
    while heap:
        _, gc, cur = heapq.heappop(heap)
        if closed[cur]:
            continue
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        closed[cur] = True
        r, c = cur
        for dr, dc, step in _MOVES:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or closed[nr, nc]:
                continue
            cell_cost = cost[nr, nc]
            if not np.isfinite(cell_cost):
                continue
            if dr and dc and (not np.isfinite(cost[r, nc]) or not np.isfinite(cost[nr, c])):
                continue  # do not cut corners between two blocked cells
            ng = gc + step * cell_cost
            if ng < g[nr, nc]:
                g[nr, nc] = ng
                came[(nr, nc)] = cur
                heapq.heappush(heap, (ng + h((nr, nc)), ng, (nr, nc)))
    return None


def nearest_passable(cost: np.ndarray, cell: tuple[int, int], max_radius: int = 6) -> tuple[int, int] | None:
    """Closest cell with finite cost (used when a goal lands on an obstacle)."""
    rows, cols = cost.shape
    r0, c0 = cell
    for rad in range(0, max_radius + 1):
        best = None
        for r in range(r0 - rad, r0 + rad + 1):
            for c in range(c0 - rad, c0 + rad + 1):
                if max(abs(r - r0), abs(c - c0)) != rad or not (0 <= r < rows and 0 <= c < cols):
                    continue
                if np.isfinite(cost[r, c]):
                    d = (r - r0) ** 2 + (c - c0) ** 2
                    if best is None or d < best[0]:
                        best = (d, (r, c))
        if best:
            return best[1]
    return None


def path_length(path: list[tuple[int, int]]) -> float:
    """Length in cells (diagonal steps count sqrt(2))."""
    return float(sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(path, path[1:])))
