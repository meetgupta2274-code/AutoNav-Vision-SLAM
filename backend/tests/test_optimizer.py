import numpy as np

from autonav.slam.optimizer import BAProblem, bundle_adjust, optimize_pose
from tests.helpers import K, observe, pose, random_scene, rotation_error_deg


def test_pose_optimisation_recovers_pose_and_rejects_outliers():
    X = random_scene(300)
    T_true = pose([0.05, -0.1, 0.02], [0.1, -0.05, 0.2])
    uv, _ = observe(T_true, X, noise=0.5)
    rng = np.random.default_rng(4)
    outliers = rng.choice(len(X), 60, replace=False)  # 20 % wrong matches
    uv[outliers] += rng.uniform(30, 80, (60, 2)) * rng.choice([-1, 1], (60, 2))
    T0 = pose([0.0, -0.05, 0.0], [0.0, 0.0, 0.0])
    T, inl = optimize_pose(K, T0, X, uv, np.ones(len(X)))
    assert rotation_error_deg(T[:3, :3], T_true[:3, :3]) < 0.1
    assert np.linalg.norm(T[:3, 3] - T_true[:3, 3]) < 0.01
    assert not inl[outliers].any()
    assert inl.sum() >= 230
    R = T[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-10)  # stays a proper rotation


def test_bundle_adjustment_corrects_a_perturbed_keyframe():
    rng = np.random.default_rng(0)
    X = random_scene(300)
    poses = [np.eye(4), pose([0, 0.05, 0], [-0.3, 0, 0]), pose([0.02, 0.1, 0], [-0.6, 0.05, 0.1])]
    cam_idx, pt_idx, uvs = [], [], []
    for c, T in enumerate(poses):
        uv, _ = observe(T, X, noise=0.5, seed=c)
        cam_idx += [c] * len(X)
        pt_idx += list(range(len(X)))
        uvs.append(uv)
    noisy = [poses[0], poses[1], poses[2] @ pose([-0.01, 0.01, 0], [0.01, -0.02, 0.02])]
    prob = BAProblem(
        poses=np.array(noisy),
        fixed=np.array([True, True, False]),
        points=X + rng.normal(0, 0.05, X.shape),
        cam_idx=np.array(cam_idx),
        pt_idx=np.array(pt_idx),
        uv=np.concatenate(uvs),
        sigma2=np.ones(len(cam_idx)),
    )
    res = bundle_adjust(K, prob, max_iterations=30)
    # Reference: the cost of the true poses and points with the same noisy observations.
    truth = BAProblem(
        np.array(poses), np.array([True, True, True]), X.copy(), prob.cam_idx, prob.pt_idx, prob.uv, prob.sigma2
    )
    truth_cost = bundle_adjust(K, truth, max_iterations=0).cost_after
    assert res.cost_after <= 1.01 * truth_cost  # reached the optimum the noise allows
    assert res.cost_after < 0.02 * res.cost_before
    start_err = rotation_error_deg(noisy[2][:3, :3], poses[2][:3, :3])
    assert rotation_error_deg(res.poses[2][:3, :3], poses[2][:3, :3]) < 0.15 * start_err
    assert np.linalg.norm(res.poses[2][:3, 3] - poses[2][:3, 3]) < 0.02
    assert np.median(np.sqrt(res.chi2)) < 1.0
