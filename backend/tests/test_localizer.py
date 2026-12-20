import numpy as np

from autonav.perception.detector import Detection
from autonav.perception.localizer import localize_detections
from autonav.slam.system import SlamResult, TrackingState
from tests.helpers import CAMERA, observe, pose


def test_person_is_placed_at_the_depth_of_the_ground_at_their_feet():
    # Floor points 1.2 m below the camera, 2.5-6 m ahead; the camera is turned a little.
    rng = np.random.default_rng(0)
    floor = np.c_[rng.uniform(-1.5, 1.5, 1500), np.full(1500, 1.2), rng.uniform(2.5, 6, 1500)]
    T = pose([0.0, 0.1, 0.0], [0.2, 0.0, 0.0])
    uv, ok = observe(T, floor)
    result = SlamResult(
        0,
        0.0,
        TrackingState.OK,
        T,
        uv[ok],
        np.ones(int(ok.sum()), bool),
        False,
        0,
        0,
        0.0,
        0,
        tracked_xyz=floor[ok],
        tracked_uv=uv[ok],
    )
    # A person standing on the floor at world (0, *, 4): box from head to feet.
    feet_uv, _ = observe(T, np.array([[0.0, 1.2, 4.0]]))
    head_uv, _ = observe(T, np.array([[0.0, -0.5, 4.0]]))
    fx, fy = feet_uv[0]
    assert 0 < fy < CAMERA.height  # the feet are visible
    box = (int(fx - 40), int(head_uv[0][1]), int(fx + 40), int(fy))
    det = Detection(1, "person", 0.9, box)
    localize_detections([det], result, CAMERA)
    assert det.world_position is not None
    assert abs(det.world_position[2] - 4.0) < 0.25
    assert abs(det.world_position[0] - 0.0) < 0.25
