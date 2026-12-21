"""Local mapping: grow and refine the map around each new keyframe."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .geometry import (
    CHI2_1DOF,
    CHI2_2DOF,
    epipolar_distance_sq,
    fundamental_from_poses,
    parallax_cos,
    project_world,
    reprojection_error_sq,
    triangulate,
)
from .map import KeyFrame, Map
from .matching import TH_LOW, match_descriptors, search_by_projection
from .optimizer import BAProblem, bundle_adjust

log = logging.getLogger(__name__)


@dataclass
class LocalMappingConfig:
    n_neighbors: int = 10  # covisible keyframes used to create new points
    ba_window: int = 8  # keyframes optimised in local bundle adjustment
    ba_max_fixed: int = 12  # extra keyframes held fixed to anchor the window
    ba_iterations: int = 15
    fuse_radius: float = 4.0
    min_found_ratio: float = 0.25


class LocalMapper:
    def __init__(self, slam_map: Map, K: np.ndarray, config: LocalMappingConfig | None = None) -> None:
        self.map = slam_map
        self.K = K
        self.cfg = config or LocalMappingConfig()
        self.recent_points: list[int] = []
        self.last_ba_ms = 0.0

    def reset(self) -> None:
        self.recent_points.clear()

    def process(self, kf: KeyFrame) -> None:
        with self.map.lock:
            self._register_observations(kf)
            self._cull_recent_points(kf)
            new_ids = self._create_new_points(kf)
            self.recent_points.extend(new_ids)
            self._fuse(kf)
            t0 = time.perf_counter()
            self.local_bundle_adjustment(kf)
            self.last_ba_ms = (time.perf_counter() - t0) * 1000.0
            self.map.version += 1

    # ------------------------------------------------------------------- steps
    def _register_observations(self, kf: KeyFrame) -> None:
        for idx in np.flatnonzero(kf.point_ids >= 0):
            mp = self.map.points.get(int(kf.point_ids[idx]))
            if mp is None:
                kf.point_ids[idx] = -1
                continue
            if kf.id in mp.observations:  # same point matched twice in one keyframe
                kf.point_ids[idx] = -1
                continue
            self.map.add_observation(mp, kf, int(idx))
            self.map.update_descriptor(mp)

    def _cull_recent_points(self, kf: KeyFrame) -> None:
        keep: list[int] = []
        for pid in self.recent_points:
            mp = self.map.points.get(pid)
            if mp is None:
                continue
            age = kf.id - mp.first_kf_id
            if mp.found_ratio < self.cfg.min_found_ratio or (age >= 2 and len(mp.observations) <= 2):
                self.map.remove_point(pid)
            elif age < 3:
                keep.append(pid)
        self.recent_points = keep

    def _create_new_points(self, kf: KeyFrame) -> list[int]:
        neighbors = self.map.best_covisible(kf, self.cfg.n_neighbors)
        if not neighbors:
            neighbors = sorted((k for k in self.map.keyframes.values() if k.id != kf.id), key=lambda k: -k.id)[:2]
        K = self.K
        c1 = kf.center
        created: list[int] = []
        for nb in neighbors:
            c2 = nb.center
            baseline = np.linalg.norm(c1 - c2)
            depths = self._median_depth(nb)
            if depths is None or baseline / depths < 0.01:
                continue
            u1 = np.flatnonzero(kf.point_ids < 0)
            u2 = np.flatnonzero(nb.point_ids < 0)
            if len(u1) < 2 or len(u2) < 2:
                continue
            m = match_descriptors(kf.descriptors[u1], nb.descriptors[u2], ratio=0.7, max_distance=TH_LOW)
            if len(m) == 0:
                continue
            i1 = u1[m[:, 0]]
            i2 = u2[m[:, 1]]
            p1 = kf.keypoints[i1]
            p2 = nb.keypoints[i2]
            F = fundamental_from_poses(K, kf.T_cw, nb.T_cw)
            epi = epipolar_distance_sq(F, p1, p2) < CHI2_1DOF * nb.sigma2[i2]
            if not epi.any():
                continue
            i1, i2, p1, p2 = i1[epi], i2[epi], p1[epi], p2[epi]
            X = triangulate(K, kf.T_cw, nb.T_cw, p1, p2)
            finite = np.all(np.isfinite(X), axis=1)
            Xs = np.where(finite[:, None], X, 0.0)
            e1, d1 = reprojection_error_sq(K, kf.T_cw, Xs, p1)
            e2, d2 = reprojection_error_sq(K, nb.T_cw, Xs, p2)
            cos = parallax_cos(c1, c2, Xs)
            ok = (
                finite
                & (d1 > 0)
                & (d2 > 0)
                & (cos < 0.9998)
                & (e1 < CHI2_2DOF * kf.sigma2[i1])
                & (e2 < CHI2_2DOF * nb.sigma2[i2])
            )
            for a, b, x in zip(i1[ok], i2[ok], X[ok]):
                if kf.point_ids[a] >= 0 or nb.point_ids[b] >= 0:
                    continue
                mp = self.map.add_point(x, kf.descriptors[a], kf.colors[a], kf.id)
                self.map.add_observation(mp, kf, int(a))
                self.map.add_observation(mp, nb, int(b))
                created.append(mp.id)
        return created

    def _median_depth(self, kf: KeyFrame) -> float | None:
        ids = kf.tracked_point_ids
        if len(ids) == 0:
            return None
        pos, _, valid = self.map.point_arrays(ids)
        if not valid.any():
            return None
        _, depth = project_world(self.K, kf.T_cw, pos[valid])
        depth = depth[depth > 0]
        return float(np.median(depth)) if len(depth) else None

    def _fuse(self, kf: KeyFrame) -> None:
        """Project this keyframe's points into its neighbours and merge duplicates."""
        ids = kf.tracked_point_ids
        if len(ids) == 0:
            return
        for nb in self.map.best_covisible(kf, self.cfg.n_neighbors):
            pos, desc, valid = self.map.point_arrays(ids)
            uv, depth = project_world(self.K, nb.T_cw, pos)
            sel = valid & (depth > 0)
            if not sel.any():
                continue
            sel_idx = np.flatnonzero(sel)
            matches = search_by_projection(
                uv[sel_idx],
                desc[sel_idx],
                nb.keypoints,
                nb.descriptors,
                radius=self.cfg.fuse_radius,
                max_distance=TH_LOW,
                ratio=1.0,
                tree=cKDTree(nb.keypoints),
            )
            for mi, kp in matches:
                pid = int(ids[sel_idx[mi]])
                mp = self.map.points.get(pid)
                if mp is None:
                    continue
                existing = int(nb.point_ids[kp])
                if existing == pid:
                    continue
                if existing >= 0:
                    other = self.map.points.get(existing)
                    if other is None:
                        continue
                    if len(other.observations) > len(mp.observations):
                        self.map.replace_point(pid, existing)
                    else:
                        self.map.replace_point(existing, pid)
                elif nb.id not in mp.observations:
                    self.map.add_observation(mp, nb, int(kp))

    # ---------------------------------------------------------------- local BA
    def local_bundle_adjustment(self, kf: KeyFrame) -> None:
        local = [kf] + self.map.best_covisible(kf, self.cfg.ba_window - 1)
        local_ids = {k.id for k in local}
        point_ids: set[int] = set()
        for k in local:
            point_ids.update(int(p) for p in k.tracked_point_ids)
        point_ids = {p for p in point_ids if p in self.map.points and len(self.map.points[p].observations) >= 2}
        if len(point_ids) < 10:
            return
        fixed_counts: dict[int, int] = {}
        for pid in point_ids:
            for kid in self.map.points[pid].observations:
                if kid not in local_ids:
                    fixed_counts[kid] = fixed_counts.get(kid, 0) + 1
        fixed_ids = sorted(fixed_counts, key=lambda k: -fixed_counts[k])[: self.cfg.ba_max_fixed]

        cams = local + [self.map.keyframes[k] for k in fixed_ids if k in self.map.keyframes]
        fixed = np.array([k.id not in local_ids for k in cams])
        first_kf = min(self.map.keyframes)
        fixed |= np.array([k.id == first_kf for k in cams])  # keep the world frame anchored
        if fixed.all():
            return
        if not fixed.any():
            fixed[-1] = True
        self.run_bundle_adjustment(cams, fixed, point_ids, self.cfg.ba_iterations, "local BA")

    def run_bundle_adjustment(
        self, cams: list[KeyFrame], fixed: np.ndarray, point_ids: set[int], iterations: int, label: str
    ) -> None:
        """Optimise the given keyframes (except the fixed ones) and points; drop bad observations."""
        cam_index = {k.id: i for i, k in enumerate(cams)}
        pids = sorted(point_ids)
        pt_index = {p: i for i, p in enumerate(pids)}
        cam_idx, pt_idx, uv, sig2, obs_ref = [], [], [], [], []
        for pid in pids:
            mp = self.map.points[pid]
            for kid, kp in mp.observations.items():
                ci = cam_index.get(kid)
                if ci is None:
                    continue
                k = cams[ci]
                cam_idx.append(ci)
                pt_idx.append(pt_index[pid])
                uv.append(k.keypoints[kp])
                sig2.append(k.sigma2[kp])
                obs_ref.append((pid, kid))
        prob = BAProblem(
            poses=np.array([k.T_cw for k in cams]),
            fixed=fixed,
            points=np.array([self.map.points[p].position for p in pids]),
            cam_idx=np.array(cam_idx),
            pt_idx=np.array(pt_idx),
            uv=np.array(uv),
            sigma2=np.array(sig2),
        )
        result = bundle_adjust(self.K, prob, max_iterations=iterations)

        for i, k in enumerate(cams):
            if not fixed[i]:
                k.T_cw = result.poses[i]
        for p, x in zip(pids, result.points):
            self.map.points[p].position = x
        # Drop observations that are still bad after optimisation.
        bad = (result.chi2 > CHI2_2DOF) | (result.depth <= 0)
        for pid, kid in np.array(obs_ref, dtype=object)[bad]:
            mp = self.map.points.get(pid)
            k = self.map.keyframes.get(kid)
            if mp is not None and k is not None:
                self.map.remove_observation(mp, k)
                if len(mp.observations) < 2:
                    self.map.remove_point(pid)
        log.debug(
            "%s: %d kfs (%d fixed), %d points, cost %.1f -> %.1f",
            label,
            len(cams),
            int(fixed.sum()),
            len(pids),
            result.cost_before,
            result.cost_after,
        )
