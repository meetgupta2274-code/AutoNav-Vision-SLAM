import numpy as np

from autonav.slam.geometry import (
    camera_center,
    epipolar_distance_sq,
    fundamental_from_poses,
    invert_pose,
    orthonormalize,
    triangulate,
    umeyama_alignment,
)
from tests.helpers import K, observe, pose, random_scene


def test_invert_pose_roundtrip():
    T = pose([0.1, -0.2, 0.3], [1.0, 2.0, -0.5])
    assert np.allclose(T @ invert_pose(T), np.eye(4))
    assert np.allclose(camera_center(T), invert_pose(T)[:3, 3])


def test_triangulation_recovers_points():
    X = random_scene(100)
    T1 = np.eye(4)
    T2 = pose([0.0, 0.05, 0.0], [-0.5, 0.0, 0.0])
    uv1, _ = observe(T1, X)
    uv2, _ = observe(T2, X)
    assert np.allclose(triangulate(K, T1, T2, uv1, uv2), X, atol=1e-6)


def test_epipolar_constraint_holds_for_true_matches():
    X = random_scene(50)
    T1, T2 = np.eye(4), pose([0.02, 0.1, -0.01], [-0.4, 0.05, 0.1])
    uv1, _ = observe(T1, X)
    uv2, _ = observe(T2, X)
    F = fundamental_from_poses(K, T1, T2)
    assert np.max(epipolar_distance_sq(F, uv1, uv2)) < 1e-12
    shuffled = np.roll(uv2, 7, axis=0)
    assert np.median(epipolar_distance_sq(F, uv1, shuffled)) > 1.0


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(3)
    src = rng.normal(size=(60, 3))
    T = pose([0.3, -0.4, 0.2], [1.0, -2.0, 0.5])
    dst = 2.5 * src @ T[:3, :3].T + T[:3, 3]
    s, R, t = umeyama_alignment(src, dst)
    assert np.isclose(s, 2.5)
    assert np.allclose(R, T[:3, :3])
    assert np.allclose(t, T[:3, 3])


def test_orthonormalize_fixes_drifted_rotation():
    T = pose([0.2, 0.1, -0.3], [0.0, 0.0, 1.0])
    drifted = T.copy()
    drifted[:3, :3] *= 1.01
    fixed = orthonormalize(drifted)
    R = fixed[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.allclose(R, T[:3, :3], atol=1e-9)
