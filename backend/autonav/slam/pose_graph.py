"""Pose-graph optimisation over keyframe Sim3 poses (the "essential graph").

After a loop is found, only the keyframe poses are optimised (not the points),
which is fast even for long runs. Every edge stores the relative similarity
between two keyframes as it was measured before the correction; the loop edge
says "these two keyframes see the same place". The optimiser spreads the loop
error smoothly over the whole trajectory, including the scale drift.

Each keyframe pose ``G_i`` (world -> camera, Sim3) is updated on the left:
``G_i = Exp(d_i) * G_i0`` with ``d_i = (rotation vector, translation, log scale)``.
The residual of edge (i, j) with measurement ``M_ij`` is
``log(M_ij^-1 * G_i * G_j^-1)`` (7 numbers, zero when the edge is satisfied).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .sim3 import Sim3


@dataclass
class PoseGraphEdge:
    i: int  # node index
    j: int  # node index
    measurement: Sim3  # expected G_i * G_j^-1
    weight: float = 1.0


def _stack(nodes: list[Sim3]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (np.array([n.s for n in nodes]), np.array([n.R for n in nodes]), np.array([n.t for n in nodes]))


def optimize_pose_graph(
    nodes: list[Sim3],
    edges: list[PoseGraphEdge],
    fixed: set[int],
    max_nfev: int = 60,
) -> tuple[list[Sim3], float, float]:
    """Returns (optimised nodes, cost before, cost after)."""
    n = len(nodes)
    free = [k for k in range(n) if k not in fixed]
    col = {k: c for c, k in enumerate(free)}
    s0, R0, t0 = _stack(nodes)
    ei = np.array([e.i for e in edges])
    ej = np.array([e.j for e in edges])
    w = np.sqrt(np.array([e.weight for e in edges]))[:, None]
    minv = [e.measurement.inverse() for e in edges]
    ms, mR, mt = _stack(minv)

    def current(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s, R, t = s0.copy(), R0.copy(), t0.copy()
        if free:
            d = x.reshape(len(free), 7)
            dR = Rotation.from_rotvec(d[:, :3]).as_matrix()
            es = np.exp(d[:, 6])
            idx = np.array(free)
            R[idx] = dR @ R0[idx]
            t[idx] = es[:, None] * np.einsum("nij,nj->ni", dR, t0[idx]) + d[:, 3:6]
            s[idx] = es * s0[idx]
        return s, R, t

    def residuals(x: np.ndarray) -> np.ndarray:
        s, R, t = current(x)
        # G_i * G_j^-1
        sj_inv = 1.0 / s[ej]
        Rj_T = np.transpose(R[ej], (0, 2, 1))
        tj_inv = -np.einsum("nij,nj->ni", Rj_T, t[ej]) * sj_inv[:, None]
        rs = s[ei] * sj_inv
        rR = R[ei] @ Rj_T
        rt = s[ei, None] * np.einsum("nij,nj->ni", R[ei], tj_inv) + t[ei]
        # M^-1 * (G_i * G_j^-1)
        es = ms * rs
        eR = mR @ rR
        et = ms[:, None] * np.einsum("nij,nj->ni", mR, rt) + mt
        r = np.c_[Rotation.from_matrix(eR).as_rotvec(), et, np.log(es)]
        return (r * w).ravel()

    x0 = np.zeros(7 * len(free))
    r0 = residuals(x0)
    if not free or not edges:
        return nodes, float(r0 @ r0), float(r0 @ r0)

    sparsity = lil_matrix((7 * len(edges), 7 * len(free)), dtype=np.int8)
    for k, e in enumerate(edges):
        for node in (e.i, e.j):
            c = col.get(node)
            if c is not None:
                sparsity[7 * k : 7 * k + 7, 7 * c : 7 * c + 7] = 1
    res = least_squares(
        residuals, x0, jac_sparsity=sparsity, method="trf", x_scale="jac", max_nfev=max_nfev, ftol=1e-8, xtol=1e-10
    )
    s, R, t = current(res.x)
    out = [Sim3(float(s[k]), R[k], t[k]) for k in range(n)]
    return out, float(r0 @ r0), float(res.fun @ res.fun)
