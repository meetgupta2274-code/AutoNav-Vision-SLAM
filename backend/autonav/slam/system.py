"""Monocular ORB SLAM front end (tracking) plus the glue to local mapping.

Per frame:

1. extract ORB features (dynamic objects such as people can be masked out),
2. if there is no map yet, try two-view initialisation,
3. otherwise predict the pose with a constant-velocity model and match the
   last frame's map points by projection; fall back to descriptor matching
   against the reference keyframe, or to relocalisation when lost,
4. refine the pose against the local map (points seen by nearby keyframes),
5. decide whether the frame becomes a keyframe; if so, local mapping grows
   the map and runs local bundle adjustment.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np

from .camera import PinholeCamera
from .features import OrbExtractor
from .frame import Frame
from .geometry import camera_center, invert_pose, make_pose, orthonormalize, project_world
from .initializer import Initializer
from .local_mapping import LocalMapper, LocalMappingConfig
from .loop_closing import LoopCloser, LoopClosingConfig, LoopEvent
from .map import KeyFrame, Map
from .matching import match_descriptors, search_by_projection
from .optimizer import optimize_pose

log = logging.getLogger(__name__)


class TrackingState(str, Enum):
    NOT_INITIALIZED = "NOT_INITIALIZED"
    OK = "OK"
    LOST = "LOST"


@dataclass
class SlamConfig:
    n_features: int = 1500
    scale_factor: float = 1.2
    n_levels: int = 8
    fast_threshold: int = 20
    init_min_matches: int = 100
    init_min_points: int = 50
    init_min_parallax_deg: float = 1.0
    min_tracked: int = 30  # inliers needed to call tracking OK
    motion_radius: float = 15.0  # px search window when tracking with the motion model
    local_map_radius: float = 5.0  # px search window when tracking the local map
    max_local_keyframes: int = 20
    kf_min_frames: int = 3
    kf_max_frames: int = 20
    kf_tracked_ratio: float = 0.75
    reloc_keyframes: int = 30  # most recent keyframes tried during relocalisation
    lost_reset_frames: int = 90  # start a new map after this many lost frames
    # A monocular map starts weak (little parallax). Once a few keyframes have seen the
    # first points from more angles, one global BA fixes the early poses and scale.
    early_global_ba_at: tuple[int, ...] = (5, 10)
    early_global_ba_iterations: int = 20
    local_mapping: LocalMappingConfig = field(default_factory=LocalMappingConfig)
    loop_closing: LoopClosingConfig = field(default_factory=LoopClosingConfig)


@dataclass
class SlamResult:
    frame_id: int
    timestamp: float
    state: TrackingState
    T_cw: np.ndarray | None
    keypoints: np.ndarray  # raw pixel positions of all keypoints
    tracked: np.ndarray  # bool per keypoint: matched to a map point
    is_keyframe: bool
    n_map_points: int
    n_keyframes: int
    process_ms: float
    map_version: int
    tracked_xyz: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # world points of tracked keypoints
    tracked_uv: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # their raw (image) pixels
    loop_event: LoopEvent | None = None  # set on the frame whose keyframe closed a loop
    n_loops: int = 0

    @property
    def n_tracked(self) -> int:
        return int(self.tracked.sum())

    @property
    def position(self) -> np.ndarray | None:
        return None if self.T_cw is None else camera_center(self.T_cw)


class SlamSystem:
    def __init__(self, camera: PinholeCamera, config: SlamConfig | None = None) -> None:
        self.camera = camera
        self.cfg = config or SlamConfig()
        self.K = camera.K
        self.extractor = OrbExtractor(
            n_features=self.cfg.n_features,
            scale_factor=self.cfg.scale_factor,
            n_levels=self.cfg.n_levels,
            fast_threshold=self.cfg.fast_threshold,
        )
        self.map = Map()
        self.mapper = LocalMapper(self.map, self.K, self.cfg.local_mapping)
        self.loop_closer = LoopCloser(self.map, self.K, self.mapper, self.cfg.loop_closing)
        self.initializer = Initializer(
            self.K,
            self.cfg.init_min_matches,
            self.cfg.init_min_points,
            self.cfg.init_min_parallax_deg,
        )
        self.n_resets = 0
        self._frame_counter = 0
        self._reset_state()

    # ------------------------------------------------------------------ public
    def reset(self) -> None:
        log.info("SLAM reset (map had %d keyframes, %d points)", len(self.map.keyframes), len(self.map.points))
        self.n_resets += 1
        self.map.clear()
        self.mapper.reset()
        self.loop_closer.reset()
        self.initializer.reset()
        self._reset_state()

    def process_image(self, image: np.ndarray, timestamp: float, mask: np.ndarray | None = None) -> SlamResult:
        frame = Frame.from_image(self._next_frame_id(), timestamp, image, self.camera, self.extractor, mask)
        return self.process_frame(frame)

    def process_frame(self, frame: Frame) -> SlamResult:
        t0 = time.perf_counter()
        is_kf = False
        self._loop_event = None
        if self.state == TrackingState.NOT_INITIALIZED:
            self._initialize(frame)
        else:
            is_kf = self._track(frame)
        idx = frame.matched_indices
        xyz, _, valid = self.map.point_arrays(frame.point_ids[idx])
        return SlamResult(
            frame_id=frame.id,
            timestamp=frame.timestamp,
            state=self.state,
            T_cw=None if frame.T_cw is None else frame.T_cw.copy(),
            keypoints=frame.keypoints_raw,
            tracked=frame.point_ids >= 0,
            is_keyframe=is_kf,
            n_map_points=len(self.map.points),
            n_keyframes=len(self.map.keyframes),
            process_ms=(time.perf_counter() - t0) * 1000.0,
            map_version=self.map.version,
            tracked_xyz=xyz[valid],
            tracked_uv=frame.keypoints_raw[idx[valid]],
            loop_event=self._loop_event,
            n_loops=len(self.loop_closer.events),
        )

    def trajectory(self) -> list[tuple[float, np.ndarray]]:
        """(timestamp, T_wc) for every tracked frame, using the latest keyframe poses."""
        out = []
        with self.map.lock:
            for ts, kf_id, T_rel in self._trajectory:
                kf = self.map.keyframes.get(kf_id)
                if kf is not None:
                    out.append((ts, invert_pose(T_rel @ kf.T_cw)))
        return out

    def next_frame_id(self) -> int:
        return self._next_frame_id()

    # --------------------------------------------------------------- internals
    def _next_frame_id(self) -> int:
        fid = self._frame_counter
        self._frame_counter += 1
        return fid

    def _reset_state(self) -> None:
        self.state = TrackingState.NOT_INITIALIZED
        self.last_frame: Frame | None = None
        self.velocity: np.ndarray | None = None
        self.ref_kf: KeyFrame | None = None
        self.last_kf_frame_id = -1
        self.lost_count = 0
        self._loop_event: LoopEvent | None = None
        self.keep_map_when_lost = False  # True after loading a saved map
        self._trajectory: list[tuple[float, int, np.ndarray]] = []

    # ---------------------------------------------------------- initialisation
    def _initialize(self, frame: Frame) -> None:
        res = self.initializer.try_initialize(frame)
        if res is None:
            return
        ref = self.initializer.reference
        assert ref is not None
        ref.T_cw = np.eye(4)
        frame.T_cw = res.T_cw
        kf0 = self.map.add_keyframe(ref)
        kf1 = self.map.add_keyframe(frame)
        for (i1, i2), X in zip(res.matches, res.points):
            mp = self.map.add_point(X, ref.descriptors[i1], ref.colors[i1], kf0.id)
            self.map.add_observation(mp, kf0, int(i1))
            self.map.add_observation(mp, kf1, int(i2))
            self.map.update_descriptor(mp)

        self.mapper.local_bundle_adjustment(kf1)

        # Normalise the arbitrary monocular scale: median scene depth = 1.
        ids = kf0.tracked_point_ids
        pos, _, valid = self.map.point_arrays(ids)
        _, depth = project_world(self.K, kf0.T_cw, pos[valid])
        depth = depth[depth > 0]
        if len(depth) < self.cfg.init_min_points * 0.75 or kf1.tracked_point_ids.size < self.cfg.init_min_points * 0.75:
            log.info("Initialisation rejected after BA (%d good points); retrying", len(depth))
            self.map.clear()
            self.initializer.reset()
            return
        s = 1.0 / float(np.median(depth))
        for mp in self.map.points.values():
            mp.position = mp.position * s
        kf1.T_cw = make_pose(kf1.T_cw[:3, :3], kf1.T_cw[:3, 3] * s)

        frame.T_cw = kf1.T_cw.copy()
        frame.point_ids = kf1.point_ids.copy()
        self.mapper.recent_points = list(self.map.points)
        self.loop_closer.process(kf0)  # registers them in the place-recognition database
        self.loop_closer.process(kf1)
        self.ref_kf = kf1
        self.last_kf_frame_id = frame.id
        self.last_frame = frame
        self.velocity = None
        self.state = TrackingState.OK
        self._trajectory.append((ref.timestamp, kf0.id, np.eye(4)))
        self._trajectory.append((frame.timestamp, kf1.id, np.eye(4)))
        self.map.version += 1

    # ---------------------------------------------------------------- tracking
    def _track(self, frame: Frame) -> bool:
        ok = False
        if self.state == TrackingState.OK:
            if self.velocity is not None:
                ok = self._track_motion_model(frame)
            if not ok:
                ok = self._track_reference_keyframe(frame)
        else:
            ok = self._relocalize(frame)
        if ok:
            ok = self._track_local_map(frame)

        if not ok:
            frame.T_cw = None
            frame.point_ids[:] = -1
            self.velocity = None
            self.state = TrackingState.LOST
            self.lost_count += 1
            # A loaded (saved) map is never thrown away automatically: wait until the
            # camera sees a known place. A young map is restarted quickly instead.
            if not self.keep_map_when_lost and (
                len(self.map.keyframes) <= 5 or self.lost_count > self.cfg.lost_reset_frames
            ):
                self.reset()
            return False

        self.state = TrackingState.OK
        self.lost_count = 0
        if self.last_frame is not None and self.last_frame.T_cw is not None:
            self.velocity = orthonormalize(frame.T_cw @ invert_pose(self.last_frame.T_cw))
        is_kf = self._need_keyframe(frame)
        if is_kf:
            self._insert_keyframe(frame)
        assert self.ref_kf is not None
        self._trajectory.append((frame.timestamp, self.ref_kf.id, frame.T_cw @ invert_pose(self.ref_kf.T_cw)))
        self.last_frame = frame
        return is_kf

    def _match_by_projection(
        self, frame: Frame, pids: np.ndarray, radius: float, ratio: float = 1.0, visible: set[int] | None = None
    ) -> int:
        if len(pids) == 0:
            return 0
        already = set(frame.point_ids[frame.point_ids >= 0].tolist())
        pids = np.array([p for p in np.unique(pids) if int(p) not in already], dtype=np.int64)
        if len(pids) == 0:
            return 0
        pos, desc, valid = self.map.point_arrays(pids)
        uv, depth = project_world(self.K, frame.T_cw, pos)
        sel = valid & (depth > 0) & self.camera.in_image(uv)
        if not sel.any():
            return 0
        sel_idx = np.flatnonzero(sel)
        if visible is not None:
            visible.update(int(p) for p in pids[sel_idx])
        matches = search_by_projection(
            uv[sel_idx],
            desc[sel_idx],
            frame.keypoints,
            frame.descriptors,
            radius,
            taken=frame.point_ids >= 0,
            ratio=ratio,
            tree=frame.tree,
        )
        if len(matches):
            frame.point_ids[matches[:, 1]] = pids[sel_idx[matches[:, 0]]]
        return len(matches)

    def _optimize_frame_pose(self, frame: Frame) -> int:
        idx = frame.matched_indices
        if len(idx) == 0:
            return 0
        pos, _, valid = self.map.point_arrays(frame.point_ids[idx])
        frame.point_ids[idx[~valid]] = -1
        idx, pos = idx[valid], pos[valid]
        if len(idx) < 4:
            return 0
        T, inl = optimize_pose(self.K, frame.T_cw, pos, frame.keypoints[idx], frame.sigma2[idx])
        frame.T_cw = T
        frame.point_ids[idx[~inl]] = -1
        return int(inl.sum())

    def _track_motion_model(self, frame: Frame) -> bool:
        last = self.last_frame
        assert last is not None and last.T_cw is not None and self.velocity is not None
        frame.T_cw = orthonormalize(self.velocity @ last.T_cw)
        pids = last.point_ids[last.point_ids >= 0]
        n = self._match_by_projection(frame, pids, self.cfg.motion_radius)
        if n < 20:
            frame.point_ids[:] = -1
            n = self._match_by_projection(frame, pids, 2 * self.cfg.motion_radius)
        if n < 20:
            frame.point_ids[:] = -1
            return False
        return self._optimize_frame_pose(frame) >= 10

    def _track_reference_keyframe(self, frame: Frame) -> bool:
        kf = self.ref_kf
        if kf is None or self.last_frame is None or self.last_frame.T_cw is None:
            return False
        frame.point_ids[:] = -1
        if not self._match_keyframe(frame, kf, min_matches=15):
            return False
        frame.T_cw = self.last_frame.T_cw.copy()
        return self._optimize_frame_pose(frame) >= 10

    def _match_keyframe(self, frame: Frame, kf: KeyFrame, min_matches: int) -> bool:
        kidx = np.flatnonzero(kf.point_ids >= 0)
        if len(kidx) < min_matches:
            return False
        m = match_descriptors(kf.descriptors[kidx], frame.descriptors, ratio=0.75)
        if len(m) < min_matches:
            return False
        frame.point_ids[m[:, 1]] = kf.point_ids[kidx[m[:, 0]]]
        return True

    def _relocalize(self, frame: Frame) -> bool:
        # Candidates: keyframes that look like this frame (place recognition), then the most recent ones.
        recent = sorted(self.map.keyframes.values(), key=lambda k: -k.id)[: self.cfg.reloc_keyframes]
        similar = [
            self.map.keyframes[k]
            for k in self.loop_closer.place_candidates(frame.descriptors, 10)
            if k in self.map.keyframes
        ]
        kfs = list({k.id: k for k in similar + recent}.values())
        for kf in kfs:
            frame.point_ids[:] = -1
            if not self._match_keyframe(frame, kf, min_matches=20):
                continue
            idx = frame.matched_indices
            pos, _, valid = self.map.point_arrays(frame.point_ids[idx])
            idx, pos = idx[valid], pos[valid]
            if len(idx) < 15:
                continue
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                pos,
                frame.keypoints[idx],
                self.K,
                None,
                iterationsCount=200,
                reprojectionError=4.0,
                confidence=0.99,
                flags=cv2.SOLVEPNP_SQPNP,
            )
            if not ok or inliers is None or len(inliers) < 15:
                continue
            frame.T_cw = make_pose(cv2.Rodrigues(rvec)[0], tvec)
            keep = np.zeros(len(idx), dtype=bool)
            keep[inliers.ravel()] = True
            frame.point_ids[idx[~keep]] = -1
            if self._optimize_frame_pose(frame) < 10:
                continue
            # Recover more matches from the keyframe's neighbourhood.
            self._match_by_projection(frame, kf.tracked_point_ids, 10.0)
            if self._optimize_frame_pose(frame) >= self.cfg.min_tracked:
                log.info("Relocalised against keyframe %d", kf.id)
                self.ref_kf = kf
                return True
        frame.point_ids[:] = -1
        return False

    def _track_local_map(self, frame: Frame) -> bool:
        counts: Counter = Counter()
        for pid in frame.point_ids[frame.point_ids >= 0]:
            mp = self.map.points.get(int(pid))
            if mp is not None:
                counts.update(mp.observations.keys())
        if not counts:
            return False
        local_ids = [k for k, _ in counts.most_common(self.cfg.max_local_keyframes) if k in self.map.keyframes]
        if not local_ids:
            return False
        self.ref_kf = self.map.keyframes[local_ids[0]]
        chosen = set(local_ids)
        for kid in local_ids[:5]:
            for nb in self.map.best_covisible(self.map.keyframes[kid], 5):
                if len(chosen) >= self.cfg.max_local_keyframes:
                    break
                chosen.add(nb.id)
        pids: set[int] = set()
        for kid in chosen:
            pids.update(int(p) for p in self.map.keyframes[kid].tracked_point_ids)

        visible: set[int] = set(int(p) for p in frame.point_ids[frame.point_ids >= 0])
        self._match_by_projection(
            frame,
            np.fromiter(pids, dtype=np.int64, count=len(pids)),
            self.cfg.local_map_radius,
            ratio=0.9,
            visible=visible,
        )
        n_inliers = self._optimize_frame_pose(frame)
        for pid in visible:
            mp = self.map.points.get(pid)
            if mp is not None:
                mp.n_visible += 1
        for pid in frame.point_ids[frame.point_ids >= 0]:
            mp = self.map.points.get(int(pid))
            if mp is not None:
                mp.n_found += 1
        return n_inliers >= self.cfg.min_tracked

    # --------------------------------------------------------------- keyframes
    def _need_keyframe(self, frame: Frame) -> bool:
        assert self.ref_kf is not None
        since = frame.id - self.last_kf_frame_id
        n_tracked = frame.n_tracked
        min_obs = 3 if len(self.map.keyframes) > 2 else 2
        n_ref = sum(
            1
            for p in self.ref_kf.tracked_point_ids
            if (mp := self.map.points.get(int(p))) is not None and len(mp.observations) >= min_obs
        )
        if n_tracked <= 15:
            return False
        if since >= self.cfg.kf_max_frames:
            return True
        if since >= self.cfg.kf_min_frames and n_tracked < self.cfg.kf_tracked_ratio * n_ref:
            return True
        return since >= 1 and n_tracked < 0.4 * n_ref

    def _insert_keyframe(self, frame: Frame) -> None:
        kf = self.map.add_keyframe(frame)
        kf.point_ids = frame.point_ids.copy()
        self.mapper.process(kf)
        if len(self.map.keyframes) in self.cfg.early_global_ba_at:
            self._early_global_ba()
        self._loop_event = self.loop_closer.process(kf)
        if self._loop_event is not None:
            # The map moved under us: re-find the next frame by matching the keyframe,
            # not with a velocity measured in the old (drifted) frame.
            self.velocity = None
        frame.T_cw = kf.T_cw.copy()
        frame.point_ids = kf.point_ids.copy()
        self.ref_kf = kf
        self.last_kf_frame_id = frame.id

    def _early_global_ba(self) -> None:
        with self.map.lock:
            cams = sorted(self.map.keyframes.values(), key=lambda k: k.id)
            fixed = np.array([k.id == cams[0].id for k in cams])
            pids = {p for p, mp in self.map.points.items() if len(mp.observations) >= 2}
            if len(pids) >= 10:
                self.mapper.run_bundle_adjustment(
                    cams, fixed, pids, self.cfg.early_global_ba_iterations, "early global BA"
                )
                self.map.version += 1

    # ---------------------------------------------------------------- snapshots
    def snapshot(self, max_points: int = 8000) -> dict:
        """Copy of the map for visualisation (safe to hand to another thread)."""
        with self.map.lock:
            pts = list(self.map.points.values())
            if len(pts) > max_points:
                step = len(pts) / max_points
                pts = [pts[int(i * step)] for i in range(max_points)]
            positions = np.array([p.position for p in pts]) if pts else np.zeros((0, 3))
            colors = np.array([p.color for p in pts], dtype=np.uint8) if pts else np.zeros((0, 3), np.uint8)
            kfs = sorted(self.map.keyframes.values(), key=lambda k: k.id)
            kf_poses = np.array([invert_pose(k.T_cw) for k in kfs]) if kfs else np.zeros((0, 4, 4))
            all_pts = list(self.map.points.values())
            all_positions = np.array([p.position for p in all_pts]) if all_pts else np.zeros((0, 3))
            # Where each point was first seen from: used to ray-cast free space.
            origins = (
                np.array(
                    [
                        self.map.keyframes[p.first_kf_id].center if p.first_kf_id in self.map.keyframes else p.position
                        for p in all_pts
                    ]
                )
                if all_pts
                else np.zeros((0, 3))
            )
            version = self.map.version
            loops = [
                [*self.map.keyframes[e.keyframe_id].center, *self.map.keyframes[e.loop_keyframe_id].center]
                for e in self.loop_closer.events
                if e.keyframe_id in self.map.keyframes and e.loop_keyframe_id in self.map.keyframes
            ]
        traj = self.trajectory()
        return {
            "version": version,
            "points": positions,
            "colors": colors,
            "all_points": all_positions,
            "point_origins": origins,
            "loops": np.array(loops).reshape(-1, 6),
            "keyframe_poses": kf_poses,
            "trajectory": np.array([T[:3, 3] for _, T in traj]) if traj else np.zeros((0, 3)),
        }
