"""Loop closing: place recognition, Sim3 verification and pose-graph correction."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autonav.sim.room import SyntheticRoom, corridor_trajectory, corridor_world, demo_trajectory
from autonav.slam.features import OrbExtractor
from autonav.slam.geometry import make_pose, project_world
from autonav.slam.loop_closing import DEFAULT_VOCABULARY
from autonav.slam.pose_graph import PoseGraphEdge, optimize_pose_graph
from autonav.slam.sim3 import Sim3, solve_sim3_ransac
from autonav.slam.vocabulary import KeyframeDatabase, OrbVocabulary
from tests.helpers import CAMERA, K


def _rot_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec())))


def test_sim3_compose_and_inverse():
    a = Sim3(1.3, Rotation.from_rotvec([0.1, -0.2, 0.3]).as_matrix(), np.array([1.0, 2.0, -1.0]))
    b = Sim3(0.7, Rotation.from_rotvec([-0.3, 0.1, 0.0]).as_matrix(), np.array([0.5, 0.0, 2.0]))
    X = np.random.default_rng(0).normal(size=(10, 3))
    assert np.allclose((a * b).apply(X), a.apply(b.apply(X)))
    assert np.allclose((a * a.inverse()).apply(X), X)
    assert np.allclose(Sim3.from_vec(a.log_vec()).apply(X), a.apply(X))


def test_sim3_ransac_handles_outliers_and_far_points():
    """Corridor-like case: far points with depth noise along the ray, plus 25 % wrong matches."""
    rng = np.random.default_rng(0)
    X2 = np.c_[rng.uniform(-1.7, 1.7, 200), rng.uniform(-1.5, 1.5, 200), rng.uniform(2, 15, 200)]
    S_true = Sim3(1.07, Rotation.from_rotvec([0.0, 0.15, 0.02]).as_matrix(), np.array([0.3, -0.05, 0.1]))
    X1_clean = S_true.inverse().apply(X2)
    T1, T2 = make_pose(np.eye(3), [0.1, 0, 0]), np.eye(4)
    uv1, _ = project_world(K, T1, X1_clean)
    uv2, _ = project_world(K, T2, X2)
    ray = X1_clean + T1[:3, 3]
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    X1 = X1_clean + ray * (rng.normal(0, 0.02, 200) * X1_clean[:, 2] ** 2)[:, None]  # monocular depth noise
    out = rng.choice(200, 50, replace=False)
    X1[out] = rng.uniform([-1.7, -1.5, 2], [1.7, 1.5, 15], (50, 3))
    res = solve_sim3_ransac(K, X1, X2, uv1, uv2, T1, T2, np.ones(200), np.ones(200))
    assert res is not None
    S, inl = res
    assert _rot_deg(S.R @ S_true.R.T) < 0.5
    assert abs(S.s - 1.07) < 0.06
    assert inl[out].sum() <= 3
    assert inl.sum() >= 130


def test_pose_graph_spreads_loop_error():
    """40 poses round a circle, integrated with drift; one loop edge must pull the chain back."""
    n = 40
    true = []
    for k in range(n):
        a = 2 * np.pi * k / n
        T_wc = make_pose(Rotation.from_rotvec([0, a, 0]).as_matrix(), [2 * np.sin(a), 0, 2 - 2 * np.cos(a)])
        true.append(Sim3.from_pose(np.linalg.inv(T_wc)))
    drift = Sim3(1.004, Rotation.from_rotvec([0.0, 0.004, 0.002]).as_matrix(), np.array([0.01, 0.0, 0.0]))
    est = [true[0]]
    for k in range(n - 1):
        est.append(((true[k] * true[k + 1].inverse()) * drift).inverse() * est[k])
    edges = [PoseGraphEdge(k, k + 1, est[k] * est[k + 1].inverse()) for k in range(n - 1)]
    edges.append(PoseGraphEdge(n - 1, 0, true[n - 1] * true[0].inverse()))  # the loop
    opt, c0, c1 = optimize_pose_graph(est, edges, fixed={0})

    def closure(nodes):  # how far the last pose is from where the loop says it is
        return np.linalg.norm(
            (nodes[n - 1] * nodes[0].inverse()).inverse().t - (true[n - 1] * true[0].inverse()).inverse().t
        )

    def mean_err(nodes):
        return np.mean([np.linalg.norm(a.inverse().t - b.inverse().t) for a, b in zip(nodes, true)])

    assert closure(opt) < 0.05 * closure(est)
    assert mean_err(opt) < 0.5 * mean_err(est)
    assert c1 < 0.05 * c0


@pytest.mark.skipif(not DEFAULT_VOCABULARY.exists(), reason="vocabulary file missing")
def test_vocabulary_recognises_the_same_place():
    vocab = OrbVocabulary.load(DEFAULT_VOCABULARY)
    extractor = OrbExtractor(1000)
    room = SyntheticRoom(CAMERA)
    poses = demo_trajectory(300)
    corridor = corridor_world(CAMERA)
    other = corridor_trajectory(400)[200]
    bows = {
        name: vocab.transform(extractor.detect(img).descriptors)
        for name, img in [
            ("a", room.render(poses[10])),
            ("a_again", room.render(poses[12])),  # almost the same view
            ("elsewhere", corridor.render(other)),  # a different place
        ]
    }
    same = OrbVocabulary.score(bows["a"], bows["a_again"])
    different = OrbVocabulary.score(bows["a"], bows["elsewhere"])
    assert same > 2 * different
    db = KeyframeDatabase()
    db.add(1, bows["a_again"])
    db.add(2, bows["elsewhere"])
    hits = db.query(bows["a"], exclude=set(), min_score=0.0)
    assert hits and hits[0][0] == 1


@pytest.mark.slow
@pytest.mark.skipif(not DEFAULT_VOCABULARY.exists(), reason="vocabulary file missing")
def test_loop_closure_removes_drift_in_the_corridor():
    """Walk 1.1 times round the 40 m corridor: the loop must be found and the error stay small."""
    from autonav.slam import SlamConfig, SlamSystem
    from autonav.slam.geometry import umeyama_alignment

    world = corridor_world(CAMERA)
    poses = corridor_trajectory(1000, look_offset_deg=45)
    slam = SlamSystem(CAMERA, SlamConfig())
    for i, T_wc in enumerate(poses):
        slam.process_image(world.render(T_wc), i / 30.0)

    assert slam.n_resets == 0
    assert len(slam.loop_closer.events) >= 1
    traj = slam.trajectory()
    assert len(traj) >= 0.95 * len(poses)
    est = np.array([T[:3, 3] for _, T in traj])
    gt = np.array([poses[int(round(ts * 30))][:3, 3] for ts, _ in traj])
    s, R, t = umeyama_alignment(est, gt)
    err = np.linalg.norm(s * est @ R.T + t - gt, axis=1)
    ate = float(np.sqrt(np.mean(err**2)))
    assert ate < 0.06, f"ATE {ate:.3f} m over ~40 m"  # without loop closing this is ~0.09 m
