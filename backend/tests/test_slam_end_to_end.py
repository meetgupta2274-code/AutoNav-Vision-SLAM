"""Full pipeline on rendered images: ORB -> init -> tracking -> local mapping -> BA."""

import numpy as np
import pytest

from autonav.sim.room import SyntheticRoom, demo_trajectory
from autonav.slam import SlamConfig, SlamSystem, TrackingState
from autonav.slam.geometry import umeyama_alignment
from tests.helpers import CAMERA


@pytest.mark.slow
def test_slam_tracks_synthetic_room_accurately():
    room = SyntheticRoom(CAMERA)
    poses = demo_trajectory(300)[:110]  # about 1/3 of the loop, ~2.3 m of travel
    slam = SlamSystem(CAMERA, SlamConfig())
    states = []
    for i, T_wc in enumerate(poses):
        states.append(slam.process_image(room.render(T_wc), float(i)).state)

    assert slam.n_resets == 0
    assert states.count(TrackingState.OK) >= 0.9 * len(poses)
    assert len(slam.map.keyframes) >= 3
    assert len(slam.map.points) > 500

    traj = slam.trajectory()
    est = np.array([T[:3, 3] for _, T in traj])
    gt = np.array([poses[int(ts)][:3, 3] for ts, _ in traj])
    s, R, t = umeyama_alignment(est, gt)
    err = np.linalg.norm(s * est @ R.T + t - gt, axis=1)
    ate = float(np.sqrt(np.mean(err**2)))
    path = float(np.linalg.norm(np.diff(gt, axis=0), axis=1).sum())
    assert ate < 0.02 * path, f"ATE {ate:.3f} m on a {path:.2f} m path"
