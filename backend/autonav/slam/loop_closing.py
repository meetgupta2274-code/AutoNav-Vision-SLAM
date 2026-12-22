"""Loop closing: recognise a revisited place and remove the accumulated drift.

For every new keyframe:

1. **Detect** - turn it into a bag-of-words vector and look for old keyframes
   (not its current neighbours) that look similar. A candidate must stay
   consistent for a few keyframes in a row, so one lucky look-alike is ignored.
2. **Verify** - match map points between the two places and solve the Sim3
   (rotation, translation, scale) that maps the drifted side onto the old side
   with RANSAC; then look for more matches by projection. Only a loop with
   enough inliers is accepted.
3. **Correct** - move the current keyframe and its neighbours (and their
   points) by the Sim3, merge the duplicate points of the two visits, then run
   a pose-graph optimisation over all keyframes so the correction is spread
   along the whole trajectory, and finally a global bundle adjustment.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import orthonormalize, project
from .local_mapping import LocalMapper
from .map import KeyFrame, Map
from .matching import TH_HIGH, TH_LOW, match_descriptors, search_by_projection
from .pose_graph import PoseGraphEdge, optimize_pose_graph
from .sim3 import Sim3, solve_sim3_ransac
from .vocabulary import BowVector, KeyframeDatabase, OrbVocabulary

log = logging.getLogger(__name__)

DEFAULT_VOCABULARY = Path(__file__).resolve().parents[2] / "config" / "vocabulary" / "orb_vocab.npz"


@dataclass
class LoopClosingConfig:
    enabled: bool = True
    vocabulary_path: str | None = None  # None = config/vocabulary/orb_vocab.npz
    min_keyframes: int = 12  # no loop search in a tiny map
    exclude_recent: int = 10  # the last n keyframes are never loop candidates
    consistency: int = 3  # keyframes in a row that must agree on the same place
    min_sim3_inliers: int = 20
    min_loop_matches: int = 40  # inliers + extra matches found by projection
    essential_min_shared: int = 30  # covisibility edges kept in the pose graph
    global_ba_iterations: int = 10  # 0 = skip the global bundle adjustment
    correction_window: int = 8  # keyframes before the current one moved together with it


@dataclass
class LoopEvent:
    keyframe_id: int
    loop_keyframe_id: int
    timestamp: float
    scale: float  # Sim3 scale correction (1.0 = no scale drift)
    translation: float  # size of the position correction at the current keyframe (map units)
    rotation_deg: float
    inliers: int
    matches: int
    fused_points: int
    process_ms: float

    def to_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


@dataclass
class _Group:
    members: set[int]
    count: int


@dataclass
class _Candidate:
    kf: KeyFrame
    score: float
    group: set[int] = field(default_factory=set)


class LoopCloser:
    def __init__(
        self, slam_map: Map, K: np.ndarray, mapper: LocalMapper, config: LoopClosingConfig | None = None
    ) -> None:
        self.map = slam_map
        self.K = K
        self.mapper = mapper
        self.cfg = config or LoopClosingConfig()
        self.vocabulary: OrbVocabulary | None = None
        path = Path(self.cfg.vocabulary_path) if self.cfg.vocabulary_path else DEFAULT_VOCABULARY
        if self.cfg.enabled:
            if path.exists():
                self.vocabulary = OrbVocabulary.load(path)
                log.info("Loop closing on (vocabulary: %d words)", self.vocabulary.size)
            else:
                log.warning("Loop closing disabled: vocabulary %s not found (scripts/train_vocabulary.py)", path)
        self.db = KeyframeDatabase()
        self.bow: dict[int, BowVector] = {}
        self.events: list[LoopEvent] = []
        self._groups: list[_Group] = []
        self._last_loop_kf = -(10**9)

    @property
    def active(self) -> bool:
        return self.vocabulary is not None

    def reset(self) -> None:
        self.db.clear()
        self.bow.clear()
        self.events.clear()
        self._groups.clear()
        self._last_loop_kf = -(10**9)

    # ------------------------------------------------------------------ entry
    def register(self, kf: KeyFrame) -> None:
        """Add a keyframe to the place-recognition database without looking for loops."""
        if self.vocabulary is None:
            return
        bow = self.vocabulary.transform(kf.descriptors)
        self.bow[kf.id] = bow
        self.db.add(kf.id, bow)

    def place_candidates(self, descriptors: np.ndarray, n: int = 10) -> list[int]:
        """Keyframes that look most like these descriptors (used for relocalisation)."""
        if self.vocabulary is None or not self.db.vectors:
            return []
        bow = self.vocabulary.transform(descriptors)
        return [k for k, _ in self.db.query(bow, exclude=set(), min_score=0.0)[:n]]

    def process(self, kf: KeyFrame) -> LoopEvent | None:
        if self.vocabulary is None:
            return None
        bow = self.vocabulary.transform(kf.descriptors)
        self.bow[kf.id] = bow
        event = None
        if len(self.map.keyframes) >= self.cfg.min_keyframes and kf.id - self._last_loop_kf > self.cfg.exclude_recent:
            for cand in self._detect(kf, bow):
                event = self._verify_and_correct(kf, cand)
                if event is not None:
                    self._last_loop_kf = kf.id
                    self._groups.clear()
                    break
        self.db.add(kf.id, bow)
        return event

    # -------------------------------------------------------------- detection
    def _detect(self, kf: KeyFrame, bow: BowVector) -> list[KeyFrame]:
        covisible = self.map.best_covisible(kf, 30)
        scores = [OrbVocabulary.score(bow, self.bow[c.id]) for c in covisible if c.id in self.bow]
        min_score = min(scores) if scores else 0.0
        exclude = {c.id for c in covisible} | {kf.id}
        exclude |= {k for k in self.map.keyframes if k > kf.id - self.cfg.exclude_recent}
        raw = [(k, s) for k, s in self.db.query(bow, exclude, min_score) if k in self.map.keyframes]
        if not raw:
            self._groups = []
            return []

        # Group each candidate with its neighbours and accumulate their scores (ORB-SLAM).
        score_of = dict(raw)
        groups: list[_Candidate] = []
        for k, s in raw:
            cand_kf = self.map.keyframes[k]
            members = {k}
            acc, best_k, best_s = s, k, s
            for nb in self.map.best_covisible(cand_kf, 10):
                members.add(nb.id)
                if nb.id in score_of:
                    acc += score_of[nb.id]
                    if score_of[nb.id] > best_s:
                        best_k, best_s = nb.id, score_of[nb.id]
            groups.append(_Candidate(self.map.keyframes[best_k], acc, members))
        best_acc = max(g.score for g in groups)
        groups = [g for g in groups if g.score >= 0.75 * best_acc]

        # Temporal consistency: the same place must come back for several keyframes.
        new_groups: list[_Group] = []
        accepted: list[KeyFrame] = []
        for g in groups:
            count = 0
            for prev in self._groups:
                if prev.members & g.group:
                    count = max(count, prev.count + 1)
            new_groups.append(_Group(g.group, count))
            if count >= self.cfg.consistency - 1 and g.kf not in accepted:
                accepted.append(g.kf)
        self._groups = new_groups
        return accepted

    # ----------------------------------------------------------- verification
    def _verify_and_correct(self, kf: KeyFrame, loop_kf: KeyFrame) -> LoopEvent | None:
        t0 = time.perf_counter()
        with self.map.lock:
            i1 = np.flatnonzero(kf.point_ids >= 0)
            i2 = np.flatnonzero(loop_kf.point_ids >= 0)
            m = match_descriptors(kf.descriptors[i1], loop_kf.descriptors[i2], ratio=0.75)
            if len(m) < self.cfg.min_sim3_inliers:
                return None
            a, b = i1[m[:, 0]], i2[m[:, 1]]
            p1, p2 = kf.point_ids[a], loop_kf.point_ids[b]
            X1, _, v1 = self.map.point_arrays(p1)
            X2, _, v2 = self.map.point_arrays(p2)
            ok = v1 & v2 & (p1 != p2)
            a, b, X1, X2 = a[ok], b[ok], X1[ok], X2[ok]
            res = solve_sim3_ransac(
                self.K,
                X1,
                X2,
                kf.keypoints[a],
                loop_kf.keypoints[b],
                kf.T_cw,
                loop_kf.T_cw,
                kf.sigma2[a],
                loop_kf.sigma2[b],
                min_inliers=self.cfg.min_sim3_inliers,
                seed=kf.id,
            )
            if res is None:
                log.debug("loop %d-%d rejected: no Sim3", kf.id, loop_kf.id)
                return None
            S, inl = res
            loop_matches: dict[int, int] = {int(ia): int(loop_kf.point_ids[ib]) for ia, ib in zip(a[inl], b[inl])}

            # More matches: project the loop neighbourhood into the current keyframe with the corrected pose.
            G = Sim3.from_pose(kf.T_cw) * S.inverse()  # loop-side world -> current camera
            loop_group = [loop_kf] + self.map.best_covisible(loop_kf, 10)
            loop_pids = np.array(sorted({int(p) for k in loop_group for p in k.tracked_point_ids}), dtype=np.int64)
            X, D, valid = self.map.point_arrays(loop_pids)
            Xc = G.apply(X)
            vis = valid & (Xc[:, 2] > 0)
            if vis.any():
                uv = np.full((len(X), 2), -1e6)
                uv[vis] = project(self.K, Xc[vis])
                taken = np.zeros(len(kf.keypoints), dtype=bool)
                taken[list(loop_matches)] = True
                sel = np.flatnonzero(vis)
                pm = search_by_projection(
                    uv[sel], D[sel], kf.keypoints, kf.descriptors, 10.0, taken=taken, max_distance=TH_HIGH, ratio=1.0
                )
                for pi, kp in pm:
                    loop_matches.setdefault(int(kp), int(loop_pids[sel[pi]]))
            if len(loop_matches) < self.cfg.min_loop_matches:
                log.debug("loop %d-%d rejected: %d matches", kf.id, loop_kf.id, len(loop_matches))
                return None
            c_before = kf.center
            fused = self._correct(kf, loop_kf, S, loop_matches, {k.id for k in loop_group})
            moved = float(np.linalg.norm(kf.center - c_before))
            ang = float(np.degrees(np.arccos(np.clip((np.trace(S.R) - 1) / 2, -1, 1))))
            self.map.version += 1
        ev = LoopEvent(
            kf.id,
            loop_kf.id,
            kf.timestamp,
            float(S.s),
            moved,
            ang,
            int(inl.sum()),
            len(loop_matches),
            fused,
            (time.perf_counter() - t0) * 1000,
        )
        self.events.append(ev)
        log.info(
            "Loop closed: KF %d <-> KF %d (scale %.3f, moved %.3f, %d matches, %d points merged, %.0f ms)",
            kf.id,
            loop_kf.id,
            S.s,
            moved,
            len(loop_matches),
            fused,
            ev.process_ms,
        )
        return ev

    # -------------------------------------------------------------- correction
    def _correct(
        self, kf: KeyFrame, loop_kf: KeyFrame, S: Sim3, loop_matches: dict[int, int], loop_group_ids: set[int]
    ) -> int:
        kfs = sorted(self.map.keyframes.values(), key=lambda k: k.id)
        # Graph structure from the map *before* the two places are joined.
        pre_cov = {k.id: self.map.covisibility(k) for k in kfs}
        uncorrected = {k.id: Sim3.from_pose(k.T_cw) for k in kfs}

        # 1. Move the current neighbourhood (poses and points) onto the old side.
        # Only keyframes that drifted together with the current one share its correction:
        # strong covisible links that are also recent (a long corridor makes old keyframes
        # covisible through far-away walls, but their drift is different).
        cur_group = [kf] + [
            k
            for k in self.map.best_covisible(kf, 15, min_shared=self.cfg.essential_min_shared)
            if k.id not in loop_group_ids and k.id >= kf.id - self.cfg.correction_window
        ]
        cur_ids = {k.id for k in cur_group}
        S_inv = S.inverse()
        init = dict(uncorrected)
        for k in cur_group:
            init[k.id] = uncorrected[k.id] * S_inv
        ref_kf: dict[int, int] = {}
        for k in cur_group:
            for pid in k.tracked_point_ids:
                pid = int(pid)
                mp = self.map.points.get(pid)
                if mp is not None and pid not in ref_kf:
                    mp.position = S.apply(mp.position[None])[0]
                    ref_kf[pid] = k.id
        for k in cur_group:
            k.T_cw = orthonormalize(init[k.id].to_pose())

        # 2. Merge the duplicate points of the two visits (keep the older ones).
        fused = 0
        for idx, loop_pid in loop_matches.items():
            if loop_pid not in self.map.points:
                continue
            cur_pid = int(kf.point_ids[idx])
            if cur_pid == loop_pid:
                continue
            if cur_pid >= 0:
                self.map.replace_point(cur_pid, loop_pid)
                fused += 1
            elif kf.id not in self.map.points[loop_pid].observations:
                self.map.add_observation(self.map.points[loop_pid], kf, idx)
                fused += 1
        fused += self._fuse_into_group(cur_group, loop_group_ids)

        # 3. Pose graph over all keyframes (essential graph + new loop links).
        order = [k.id for k in kfs if k.id in self.map.keyframes]
        node = {kid: i for i, kid in enumerate(order)}
        edges: list[PoseGraphEdge] = []
        seen: set[tuple[int, int]] = set()

        def add_edge(i: int, j: int, poses: dict[int, Sim3]) -> None:
            key = (min(i, j), max(i, j))
            if i == j or key in seen or i not in node or j not in node:
                return
            seen.add(key)
            edges.append(PoseGraphEdge(node[i], node[j], poses[i] * poses[j].inverse()))

        for kid in order:
            cov = pre_cov.get(kid, Counter())
            earlier = [(o, c) for o, c in cov.items() if o < kid]
            if earlier:  # spanning tree: the earlier keyframe sharing most points
                add_edge(kid, max(earlier, key=lambda x: x[1])[0], uncorrected)
            elif kid != order[0]:
                add_edge(kid, kid - 1 if kid - 1 in node else order[0], uncorrected)
            for o, c in cov.items():
                if c >= self.cfg.essential_min_shared:
                    add_edge(kid, o, uncorrected)
        for k in cur_group:  # loop links, measured with the corrected poses
            now = self.map.covisibility(k)
            for o, c in now.items():
                if o not in cur_ids and c - pre_cov.get(k.id, Counter()).get(o, 0) >= 15:
                    add_edge(k.id, o, init)
        add_edge(kf.id, loop_kf.id, init)

        nodes = [init[kid] for kid in order]
        optimized, c0, c1 = optimize_pose_graph(nodes, edges, fixed={node[loop_kf.id]})
        log.debug("pose graph: %d nodes, %d edges, cost %.4f -> %.6f", len(nodes), len(edges), c0, c1)

        # 4. Move every point with its reference keyframe, then update the poses.
        new = {kid: optimized[node[kid]] for kid in order}
        for pid, mp in self.map.points.items():
            r = ref_kf.get(pid)
            if r is None or r not in new:
                r = mp.first_kf_id if mp.first_kf_id in mp.observations else min(mp.observations, default=None)
            if r is None or r not in new:
                continue
            mp.position = new[r].inverse().apply(init[r].apply(mp.position[None]))[0]
        for kid in order:
            self.map.keyframes[kid].T_cw = orthonormalize(new[kid].to_pose())

        # 5. Global bundle adjustment polishes poses and points together.
        if self.cfg.global_ba_iterations > 0:
            cams = [self.map.keyframes[kid] for kid in order]
            # Anchor only the world origin (first keyframe), so early keyframes that were
            # estimated poorly (weak monocular start) can still be corrected.
            fixed = np.array([k.id == order[0] for k in cams])
            pids = {p for p, mp in self.map.points.items() if len(mp.observations) >= 2}
            if len(pids) >= 10:
                self.mapper.run_bundle_adjustment(cams, fixed, pids, self.cfg.global_ba_iterations, "global BA")
        return fused

    def _fuse_into_group(self, cur_group: list[KeyFrame], loop_group_ids: set[int]) -> int:
        """Project the loop neighbourhood's points into the (corrected) current keyframes."""
        loop_pids = np.array(
            sorted(
                {
                    int(p)
                    for kid in loop_group_ids
                    if kid in self.map.keyframes
                    for p in self.map.keyframes[kid].tracked_point_ids
                }
            ),
            dtype=np.int64,
        )
        if len(loop_pids) == 0:
            return 0
        fused = 0
        for k in cur_group:
            X, D, valid = self.map.point_arrays(loop_pids)
            Xc = X @ k.T_cw[:3, :3].T + k.T_cw[:3, 3]
            vis = valid & (Xc[:, 2] > 0)
            if not vis.any():
                continue
            sel = np.flatnonzero(vis)
            uv = project(self.K, Xc[sel])
            matches = search_by_projection(uv, D[sel], k.keypoints, k.descriptors, 4.0, max_distance=TH_LOW, ratio=1.0)
            for pi, kp in matches:
                lp = int(loop_pids[sel[pi]])
                if lp not in self.map.points:
                    continue
                existing = int(k.point_ids[kp])
                if existing == lp:
                    continue
                if existing >= 0 and existing in self.map.points:
                    if k.id not in self.map.points[lp].observations:
                        self.map.replace_point(existing, lp)
                        fused += 1
                elif k.id not in self.map.points[lp].observations:
                    self.map.add_observation(self.map.points[lp], k, int(kp))
                    fused += 1
        return fused
