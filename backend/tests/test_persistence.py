"""Saving a map and loading it into a fresh SLAM, which must relocalise in it."""

import numpy as np
import pytest

from autonav.sim.room import SyntheticRoom, demo_trajectory
from autonav.slam import PinholeCamera, SlamConfig, SlamSystem, TrackingState
from autonav.slam.geometry import camera_center
from autonav.slam.persistence import load_map, save_map
from tests.helpers import CAMERA


@pytest.mark.slow
def test_saved_map_reloads_and_relocalises(tmp_path):
    room = SyntheticRoom(CAMERA)
    poses = demo_trajectory(300)
    first = SlamSystem(CAMERA, SlamConfig())
    for i in range(90):
        first.process_image(room.render(poses[i]), i / 30)
    path = tmp_path / "map.npz"
    info = save_map(first, path)
    assert info["keyframes"] == len(first.map.keyframes) >= 3

    second = SlamSystem(CAMERA, SlamConfig())
    load_map(second, path)
    assert second.state == TrackingState.LOST
    assert len(second.map.points) == len(first.map.points)
    some = next(iter(first.map.points.values()))
    assert second.map.points[some.id].observations == some.observations

    # The view of frame 45 again: it must be found in the loaded map at the same place.
    old_pose = {round(ts, 4): T for ts, T in first.trajectory()}[round(45 / 30, 4)]
    r = second.process_image(room.render(poses[45]), 100.0)
    assert r.state == TrackingState.OK
    assert np.linalg.norm(camera_center(r.T_cw) - old_pose[:3, 3]) < 0.01


def test_loading_with_another_camera_is_refused(tmp_path):
    slam = SlamSystem(CAMERA, SlamConfig())
    room = SyntheticRoom(CAMERA)
    for i, T in enumerate(demo_trajectory(300)[:40]):
        slam.process_image(room.render(T), i / 30)
    save_map(slam, tmp_path / "m.npz")
    other = SlamSystem(PinholeCamera(1280, 720, 900, 900, 640, 360, name="other"), SlamConfig())
    with pytest.raises(ValueError, match="camera"):
        load_map(other, tmp_path / "m.npz")
