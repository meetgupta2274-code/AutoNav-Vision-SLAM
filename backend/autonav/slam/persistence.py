"""Save a SLAM map to one compressed file and load it back.

What is stored: every keyframe (pose, keypoints, descriptors, which map point
each keypoint sees) and every map point (position, descriptor, colour), plus
the camera it was built with. Observations are rebuilt from the keyframes'
point ids, so they are not stored twice.

After loading, the SLAM starts "LOST" and relocalises as soon as the camera
sees a place from the map (place recognition + PnP), then keeps extending it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .map import KeyFrame, MapPoint
from .system import SlamSystem, TrackingState

FORMAT_VERSION = 1


def save_map(slam: SlamSystem, path: str | Path) -> dict:
    """Write the map of ``slam`` to ``path`` (.npz). Returns a small summary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with slam.map.lock:
        kfs = sorted(slam.map.keyframes.values(), key=lambda k: k.id)
        pts = sorted(slam.map.points.values(), key=lambda p: p.id)
        if not kfs:
            raise ValueError("the map is empty")
        sizes = np.array([len(k.keypoints) for k in kfs], dtype=np.int64)
        meta = {
            "version": FORMAT_VERSION,
            "camera": slam.camera.to_dict(),
            "next_point_id": slam.map._next_point_id,
            "next_kf_id": slam.map._next_kf_id,
            "loops_closed": len(slam.loop_closer.events),
        }
        arrays = {
            "meta": np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
            "kf_id": np.array([k.id for k in kfs], dtype=np.int64),
            "kf_frame_id": np.array([k.frame_id for k in kfs], dtype=np.int64),
            "kf_timestamp": np.array([k.timestamp for k in kfs], dtype=np.float64),
            "kf_T_cw": np.array([k.T_cw for k in kfs], dtype=np.float64),
            "kf_offsets": np.r_[0, np.cumsum(sizes)],
            "kp": np.concatenate([k.keypoints for k in kfs]),
            "kp_raw": np.concatenate([k.keypoints_raw for k in kfs]),
            "octaves": np.concatenate([k.octaves for k in kfs]),
            "descriptors": np.concatenate([k.descriptors for k in kfs]),
            "sigma2": np.concatenate([k.sigma2 for k in kfs]),
            "colors": np.concatenate([k.colors for k in kfs]).astype(np.uint8),
            "point_ids": np.concatenate([k.point_ids for k in kfs]),
            "pt_id": np.array([p.id for p in pts], dtype=np.int64),
            "pt_position": np.array([p.position for p in pts]).reshape(-1, 3),
            "pt_descriptor": np.array([p.descriptor for p in pts], dtype=np.uint8).reshape(-1, 32),
            "pt_color": np.array([p.color for p in pts], dtype=np.uint8).reshape(-1, 3),
            "pt_first_kf": np.array([p.first_kf_id for p in pts], dtype=np.int64),
            "pt_visible": np.array([p.n_visible for p in pts], dtype=np.int64),
            "pt_found": np.array([p.n_found for p in pts], dtype=np.int64),
        }
    np.savez_compressed(path, **arrays)
    return {"keyframes": len(kfs), "map_points": len(pts), "bytes": path.stat().st_size}


def read_map_camera(path: str | Path) -> dict:
    with np.load(path) as data:
        return json.loads(bytes(data["meta"]).decode("utf-8"))["camera"]


def load_map(slam: SlamSystem, path: str | Path, check_camera: bool = True) -> dict:
    """Replace the map of ``slam`` with the one in ``path``.

    The camera must match (same image size and about the same focal length):
    a map built with other intrinsics would not line up with the new images.
    """
    with np.load(path) as data:
        meta = json.loads(bytes(data["meta"]).decode("utf-8"))
        if meta.get("version") != FORMAT_VERSION:
            raise ValueError(f"unsupported map format {meta.get('version')}")
        cam = meta["camera"]
        if check_camera:
            c = slam.camera
            if (cam["width"], cam["height"]) != (c.width, c.height) or abs(cam["fx"] - c.fx) > 0.02 * c.fx:
                raise ValueError(
                    f"map was built with camera '{cam['name']}' {cam['width']}x{cam['height']} (fx {cam['fx']:.0f}); "
                    f"the current camera is '{c.name}' {c.width}x{c.height} (fx {c.fx:.0f})"
                )
        d = {k: data[k] for k in data.files if k != "meta"}

    slam.reset()
    slam.n_resets = max(0, slam.n_resets - 1)  # loading is not a tracking failure
    m = slam.map
    with m.lock:
        offsets = d["kf_offsets"]
        for i, kid in enumerate(d["kf_id"]):
            a, b = offsets[i], offsets[i + 1]
            kf = KeyFrame.__new__(KeyFrame)
            kf.id = int(kid)
            kf.frame_id = int(d["kf_frame_id"][i])
            kf.timestamp = float(d["kf_timestamp"][i])
            kf.T_cw = d["kf_T_cw"][i].copy()
            kf.keypoints = d["kp"][a:b].copy()
            kf.keypoints_raw = d["kp_raw"][a:b].copy()
            kf.octaves = d["octaves"][a:b].copy()
            kf.descriptors = d["descriptors"][a:b].copy()
            kf.sigma2 = d["sigma2"][a:b].copy()
            kf.colors = d["colors"][a:b].copy()
            kf.point_ids = d["point_ids"][a:b].copy()
            m.keyframes[kf.id] = kf
        for i, pid in enumerate(d["pt_id"]):
            mp = MapPoint(
                int(pid),
                d["pt_position"][i].copy(),
                d["pt_descriptor"][i].copy(),
                d["pt_color"][i].copy(),
                int(d["pt_first_kf"][i]),
                {},
                int(d["pt_visible"][i]),
                int(d["pt_found"][i]),
            )
            m.points[mp.id] = mp
        for kf in m.keyframes.values():  # rebuild observations from the keyframes
            for idx in np.flatnonzero(kf.point_ids >= 0):
                mp = m.points.get(int(kf.point_ids[idx]))
                if mp is None:
                    kf.point_ids[idx] = -1
                else:
                    mp.observations[kf.id] = int(idx)
        m._next_point_id = int(meta["next_point_id"])
        m._next_kf_id = int(meta["next_kf_id"])
        m.version += 1
    for kf in sorted(m.keyframes.values(), key=lambda k: k.id):
        slam.loop_closer.register(kf)  # place recognition database, for relocalisation
    slam.state = TrackingState.LOST
    slam.keep_map_when_lost = True
    return {"keyframes": len(m.keyframes), "map_points": len(m.points), "camera": cam["name"]}
