"""Descriptor matching: brute-force (with ratio test) and guided search by projection."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

TH_HIGH = 100  # max Hamming distance for a match found by projection
TH_LOW = 50  # max Hamming distance for a match used to create new map points

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_BF = cv2.BFMatcher(cv2.NORM_HAMMING)


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamming distance between descriptors (broadcasts over leading axes)."""
    return _POPCOUNT[np.bitwise_xor(a, b)].sum(axis=-1, dtype=np.int32)


def match_descriptors(d1: np.ndarray, d2: np.ndarray, ratio: float = 0.8, max_distance: int = TH_HIGH) -> np.ndarray:
    """Nearest-neighbour matches from d1 to d2.

    Uses Lowe's ratio test and keeps at most one match per d2 descriptor.
    Returns an (M,2) int array of (index in d1, index in d2).
    """
    if len(d1) < 2 or len(d2) < 2:
        return np.zeros((0, 2), dtype=np.int64)
    knn = _BF.knnMatch(d1, d2, k=2)
    best: dict[int, tuple[int, float]] = {}
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance > max_distance or m.distance >= ratio * n.distance:
            continue
        prev = best.get(m.trainIdx)
        if prev is None or m.distance < prev[1]:
            best[m.trainIdx] = (m.queryIdx, m.distance)
    if not best:
        return np.zeros((0, 2), dtype=np.int64)
    return np.array([(q, t) for t, (q, _) in best.items()], dtype=np.int64)


def search_by_projection(
    proj_uv: np.ndarray,
    proj_desc: np.ndarray,
    kp_uv: np.ndarray,
    kp_desc: np.ndarray,
    radius: float | np.ndarray,
    taken: np.ndarray | None = None,
    max_distance: int = TH_HIGH,
    ratio: float = 0.9,
    tree: cKDTree | None = None,
) -> np.ndarray:
    """Match projected map points to keypoints that lie within ``radius`` pixels.

    Returns an (M,2) int array of (index into proj_uv, index into kp_uv).
    Every keypoint is used at most once (the closest descriptor wins).
    """
    if len(proj_uv) == 0 or len(kp_uv) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    empty = np.zeros((0, 2), dtype=np.int64)
    if tree is None:
        tree = cKDTree(kp_uv)
    candidates = tree.query_ball_point(proj_uv, r=radius)
    lens = np.fromiter((len(c) for c in candidates), dtype=np.int64, count=len(candidates))
    if lens.sum() == 0:
        return empty
    owner = np.repeat(np.arange(len(candidates)), lens)
    kp = np.fromiter((k for c in candidates for k in c), dtype=np.int64, count=int(lens.sum()))
    if taken is not None:
        free = ~taken[kp]
        owner, kp = owner[free], kp[free]
        if len(kp) == 0:
            return empty
    dist = hamming(proj_desc[owner], kp_desc[kp])

    # Best and second-best candidate per projected point.
    order = np.lexsort((dist, owner))
    owner, kp, dist = owner[order], kp[order], dist[order]
    starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
    best_kp, best_d, best_owner = kp[starts], dist[starts], owner[starts]
    nxt = starts + 1
    has_second = (nxt < len(owner)) & (owner[np.minimum(nxt, len(owner) - 1)] == best_owner)
    second_d = np.where(has_second, dist[np.minimum(nxt, len(owner) - 1)], np.iinfo(np.int32).max)
    ok = (best_d <= max_distance) & (~has_second | (best_d <= ratio * second_d))
    best_owner, best_kp, best_d = best_owner[ok], best_kp[ok], best_d[ok]
    if len(best_kp) == 0:
        return empty

    # Each keypoint may be used once: keep the closest descriptor.
    order = np.lexsort((best_d, best_kp))
    best_owner, best_kp = best_owner[order], best_kp[order]
    first = np.r_[True, best_kp[1:] != best_kp[:-1]]
    return np.c_[best_owner[first], best_kp[first]].astype(np.int64)
