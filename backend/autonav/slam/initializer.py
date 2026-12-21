"""Monocular map initialisation from two views.

A single camera cannot measure depth, so the first map is built from the
motion between a reference frame and a later frame:

1. match ORB features between the two frames,
2. fit both an Essential matrix (general 3-D scene) and a Homography
   (flat scene or pure rotation) with RANSAC,
3. decompose both into their candidate relative poses (4 + up to 4),
4. triangulate ALL matches for every candidate and keep the pose that puts the
   most points in front of both cameras with low reprojection error and
   enough parallax; refuse if a clearly different motion scores almost as well.

Scoring on all matches matters: a homography has a two-fold ambiguity (a
mirrored motion explains the dominant plane equally well) that only the points
off the plane can resolve. Picking the wrong one gave a mirrored first map that
tracking had to abandon later (a sudden "scale jump").

The result has an arbitrary scale; the caller normalises it so that the median
scene depth is 1.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from .frame import Frame
from .geometry import CHI2_2DOF, camera_center, make_pose, parallax_cos, reprojection_error_sq, triangulate
from .matching import match_descriptors

log = logging.getLogger(__name__)


@dataclass
class InitResult:
    T_cw: np.ndarray  # pose of the current frame (reference frame is the identity)
    matches: np.ndarray  # (N,2) keypoint indices (reference, current) of triangulated points
    points: np.ndarray  # (N,3) triangulated points in the reference camera frame
    model: str  # "essential" or "homography"
    median_parallax_deg: float


class Initializer:
    def __init__(
        self,
        K: np.ndarray,
        min_matches: int = 100,
        min_points: int = 50,
        min_parallax_deg: float = 1.0,
        max_frames_without_init: int = 30,
    ) -> None:
        self.K = K
        self.min_matches = min_matches
        self.min_points = min_points
        self.min_parallax_deg = min_parallax_deg
        self.max_frames_without_init = max_frames_without_init
        self.reference: Frame | None = None
        self._frames_since_reference = 0

    def reset(self) -> None:
        self.reference = None
        self._frames_since_reference = 0

    def _set_reference(self, frame: Frame) -> None:
        self.reference = frame
        self._frames_since_reference = 0

    def try_initialize(self, frame: Frame) -> InitResult | None:
        if self.reference is None or len(self.reference) < self.min_matches:
            if len(frame) >= self.min_matches:
                self._set_reference(frame)
            return None
        self._frames_since_reference += 1
        ref = self.reference
        matches = match_descriptors(ref.descriptors, frame.descriptors, ratio=0.8)
        if len(matches) < self.min_matches:
            # Too little overlap with the reference: start again from this frame.
            self._set_reference(frame)
            return None
        result = self._reconstruct(ref, frame, matches)
        if result is None and self._frames_since_reference > self.max_frames_without_init:
            self._set_reference(frame)
        return result

    # ------------------------------------------------------------------ internals
    def _reconstruct(self, ref: Frame, cur: Frame, matches: np.ndarray) -> InitResult | None:
        p1 = ref.keypoints[matches[:, 0]]
        p2 = cur.keypoints[matches[:, 1]]
        K = self.K

        E, mask_e = cv2.findEssentialMat(p1, p2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
        H, mask_h = cv2.findHomography(p1, p2, cv2.RANSAC, 2.0)
        n_e = int(mask_e.sum()) if mask_e is not None else 0
        n_h = int(mask_h.sum()) if mask_h is not None else 0
        if n_e + n_h == 0:
            return None
        # Candidate motions from BOTH models. A homography has a two-fold ambiguity
        # (a mirrored motion explains the dominant plane equally well), so every
        # candidate is scored on ALL matches: points off the plane (floor, far walls)
        # can only be explained by the true motion.
        candidates: list[tuple[str, np.ndarray, np.ndarray]] = []
        if H is not None and n_h >= self.min_points:
            _, Rs, ts, _ = cv2.decomposeHomographyMat(H, K)
            candidates += [("homography", R, t.ravel()) for R, t in zip(Rs, ts)]
        if E is not None and n_e >= self.min_points:
            R1, R2, t = cv2.decomposeEssentialMat(E[:3])
            t = t.ravel()
            candidates += [("essential", R, tt) for R, tt in ((R1, t), (R1, -t), (R2, t), (R2, -t))]
        if not candidates:
            return None

        sigma2_1 = ref.sigma2[matches[:, 0]]
        sigma2_2 = cur.sigma2[matches[:, 1]]
        T1 = np.eye(4)
        scored = []
        for model, R, t in candidates:
            norm = np.linalg.norm(t)
            if norm < 1e-9:
                continue
            T2 = make_pose(R, t / norm)
            X = triangulate(K, T1, T2, p1, p2)
            finite = np.all(np.isfinite(X), axis=1)
            Xs = np.where(finite[:, None], X, 0.0)
            e1, d1 = reprojection_error_sq(K, T1, Xs, p1)
            e2, d2 = reprojection_error_sq(K, T2, Xs, p2)
            cos = parallax_cos(camera_center(T1), camera_center(T2), Xs)
            fits = (
                finite
                & (e1 < CHI2_2DOF * sigma2_1)  # 95 % bound (as ORB-SLAM): a loose bound lets
                & (e2 < CHI2_2DOF * sigma2_2)  # the mirrored homography solution pass too
            )
            has_parallax = cos < 0.99998
            in_front = (d1 > 0) & (d2 > 0)
            # Vote: every point that reprojects well counts; only points with real parallax
            # may veto by depth sign (as ORB-SLAM's CheckRT). Requiring parallax for the vote
            # itself favours wrong motions, whose wrong rotation creates fake parallax.
            votes = fits & (in_front | ~has_parallax)
            good = fits & in_front & has_parallax  # these become map points
            par = np.degrees(np.arccos(np.clip(cos[good], -1, 1))) if good.any() else np.zeros(1)
            scored.append((int(votes.sum()), float(np.median(par)), T2, X, good, model))

        if not scored:
            return None
        scored.sort(key=lambda s: -s[0])
        n_best, par_best, T2, X, good, model = scored[0]

        def same_motion(Ta: np.ndarray, Tb: np.ndarray) -> bool:
            dR = Ta[:3, :3] @ Tb[:3, :3].T
            ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
            return ang < 2.0 and float(Ta[:3, 3] @ Tb[:3, 3]) > 0.98

        # If the essential matrix gives the same motion almost as well, use it: it is exact
        # for a general 3-D scene, while a homography only fits one plane.
        if model == "homography":
            for sc in scored[1:]:
                if sc[5] == "essential" and same_motion(sc[2], T2) and sc[0] >= 0.9 * n_best:
                    n_best, par_best, T2, X, good, model = sc
                    break
        # Ambiguity: other motions that explain almost as many points. Rivals that the
        # high-parallax points clearly reject (points behind a camera, e.g. the
        # sign-flipped twin) drop out; any rival that survives means "wait for more motion"
        # (e.g. the mirrored homography twin, which keeps its fake-parallax points).
        contenders = [scored_best := (n_best, par_best, T2, X, good, model)] + [
            sc for sc in scored if sc[2] is not T2 and not same_motion(sc[2], T2) and sc[0] > 0.7 * n_best
        ]
        max_good = max(int(sc[4].sum()) for sc in contenders)
        survivors = [sc for sc in contenders if int(sc[4].sum()) >= 0.3 * max_good]
        if len(survivors) > 1:
            log.debug("init ambiguous: %s", [(sc[0], int(sc[4].sum())) for sc in survivors])
            return None
        n_best, par_best, T2, X, good, model = survivors[0] if survivors else scored_best
        if n_best < self.min_points or int(good.sum()) < self.min_points:
            return None
        if par_best < self.min_parallax_deg:
            log.debug("init low parallax: %.2f deg", par_best)
            return None
        log.info("Map initialised (%s): %d points, median parallax %.1f deg", model, int(good.sum()), par_best)
        return InitResult(T2, matches[good], X[good], model, par_best)
