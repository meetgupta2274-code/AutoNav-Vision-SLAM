import numpy as np

from autonav.slam.matching import hamming, match_descriptors, search_by_projection


def _descs(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (n, 32), dtype=np.uint8)


def _flip_bits(d: np.ndarray, n_bits: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = d.copy()
    for row in out:
        for b in rng.choice(256, n_bits, replace=False):
            row[b // 8] ^= np.uint8(1 << (b % 8))
    return out


def test_hamming_distance():
    a = np.zeros(32, dtype=np.uint8)
    b = a.copy()
    b[0] = 0b1011
    b[31] = 0xFF
    assert hamming(a, b) == 11
    assert hamming(a, a) == 0


def test_match_descriptors_finds_true_pairs():
    d1 = _descs(200)
    perm = np.random.default_rng(5).permutation(200)
    d2 = _flip_bits(d1[perm], 6)
    m = match_descriptors(d1, d2, ratio=0.8)
    assert len(m) > 190
    assert np.all(perm[m[:, 1]] == m[:, 0])


def test_search_by_projection_uses_position_and_descriptor():
    kp = np.array([[100.0, 100.0], [104.0, 100.0], [300.0, 300.0]])
    kd = _descs(3, seed=2)
    proj = np.array([[102.0, 100.0], [301.0, 299.0]])
    pd = np.stack([_flip_bits(kd[1:2], 4)[0], kd[2]])
    m = search_by_projection(proj, pd, kp, kd, radius=6.0, ratio=1.0)
    assert sorted(map(tuple, m)) == [(0, 1), (1, 2)]


def test_search_by_projection_respects_taken_and_radius():
    kp = np.array([[100.0, 100.0]])
    kd = _descs(1)
    m = search_by_projection(np.array([[100.0, 100.0]]), kd, kp, kd, radius=3.0, taken=np.array([True]))
    assert len(m) == 0
    m = search_by_projection(np.array([[120.0, 100.0]]), kd, kp, kd, radius=3.0)
    assert len(m) == 0


def test_each_keypoint_used_once():
    kp = np.array([[50.0, 50.0]])
    kd = _descs(1)
    proj = np.array([[50.0, 50.0], [51.0, 50.0]])
    pd = np.stack([kd[0], _flip_bits(kd, 10)[0]])
    m = search_by_projection(proj, pd, kp, kd, radius=5.0, ratio=1.0)
    assert m.tolist() == [[0, 0]]  # the closer descriptor wins
