import numpy as np

from autonav.slam.features import FeatureSet
from autonav.slam.frame import Frame
from autonav.slam.initializer import Initializer
from tests.helpers import CAMERA, K, observe, pose, random_scene, rotation_error_deg


def _frame(fid: int, T: np.ndarray, X: np.ndarray, desc: np.ndarray) -> Frame:
    uv, ok = observe(T, X, noise=0.3, seed=fid)
    fs = FeatureSet(uv[ok], np.zeros(int(ok.sum()), dtype=np.int32), desc[ok])
    return Frame(fid, float(fid), CAMERA, fs)


def test_two_view_initialisation_recovers_relative_pose():
    X = random_scene(400)
    desc = np.random.default_rng(9).integers(0, 256, (len(X), 32), dtype=np.uint8)
    T2 = pose([0.01, -0.06, 0.005], [0.4, 0.02, -0.05])  # sideways motion with some rotation
    init = Initializer(K, min_matches=100, min_points=50)
    assert init.try_initialize(_frame(0, np.eye(4), X, desc)) is None  # first frame becomes the reference
    res = init.try_initialize(_frame(1, T2, X, desc))
    assert res is not None
    assert res.model == "essential"
    assert rotation_error_deg(res.T_cw[:3, :3], T2[:3, :3]) < 0.2
    t_est = res.T_cw[:3, 3] / np.linalg.norm(res.T_cw[:3, 3])
    t_true = T2[:3, 3] / np.linalg.norm(T2[:3, 3])
    assert t_est @ t_true > 0.995  # direction is right; scale is unknown in monocular SLAM
    assert len(res.points) > 300


def test_initialisation_refuses_pure_rotation():
    X = random_scene(400)
    desc = np.random.default_rng(9).integers(0, 256, (len(X), 32), dtype=np.uint8)
    init = Initializer(K, min_matches=100, min_points=50)
    init.try_initialize(_frame(0, np.eye(4), X, desc))
    assert init.try_initialize(_frame(1, pose([0.0, 0.05, 0.0], [0, 0, 0]), X, desc)) is None
