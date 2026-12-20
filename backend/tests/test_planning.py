import numpy as np

from autonav.perception.detector import Detection, dynamic_mask
from autonav.planning.astar import astar, cost_map, nearest_passable
from autonav.planning.navigator import Navigator
from autonav.planning.occupancy import FREE, OCCUPIED, build_occupancy


def test_astar_goes_around_a_wall():
    cells = np.full((20, 20), FREE, dtype=np.uint8)
    cells[2:18, 10] = OCCUPIED
    path = astar(cost_map(cells), (10, 2), (10, 17))
    assert path is not None
    assert path[0] == (10, 2) and path[-1] == (10, 17)
    assert all(cells[r, c] != OCCUPIED for r, c in path)
    assert min(r for r, _ in path) <= 1 or max(r for r, _ in path) >= 18  # went round an end of the wall


def test_astar_reports_no_path_when_enclosed():
    cells = np.full((10, 10), FREE, dtype=np.uint8)
    cells[3:8, 3] = cells[3:8, 7] = cells[3, 3:8] = cells[7, 3:8] = OCCUPIED
    assert astar(cost_map(cells), (0, 0), (5, 5)) is None


def test_nearest_passable_moves_goal_off_obstacle():
    cells = np.full((10, 10), FREE, dtype=np.uint8)
    cells[4:7, 4:7] = OCCUPIED
    r, c = nearest_passable(cost_map(cells), (5, 5))
    assert cells[r, c] == FREE


def _room_points(rng):
    """Floor at y=1.5, a box obstacle in front of a camera at height y=0 (y points down)."""
    floor = np.c_[rng.uniform(-2, 2, 800), np.full(800, 1.5), rng.uniform(0, 4, 800)]
    box = np.c_[rng.uniform(-0.3, 0.3, 300), rng.uniform(0.5, 1.4, 300), rng.uniform(1.8, 2.2, 300)]
    return np.r_[floor, box]


def test_occupancy_marks_obstacles_but_not_floor():
    rng = np.random.default_rng(0)
    pts = _room_points(rng)
    cams = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.2]])
    grid = build_occupancy(pts, np.repeat(cams[:1], len(pts), axis=0), cams)
    assert grid is not None
    assert abs(grid.floor_y - 1.5) < 0.05
    assert grid.cells[grid.world_to_cell(0.0, 2.0)] == OCCUPIED  # the box
    assert grid.cells[grid.world_to_cell(1.5, 1.0)] != OCCUPIED  # plain floor
    assert grid.cells[grid.world_to_cell(0.0, 0.0)] == FREE  # where the camera has been


def test_navigator_plans_around_box_to_target():
    rng = np.random.default_rng(1)
    pts = _room_points(rng)
    kf_poses = np.array([np.eye(4)])
    nav = Navigator()
    nav.update_map({"all_points": pts, "point_origins": np.zeros_like(pts), "keyframe_poses": kf_poses})
    near = Detection(1, "person", 0.9, (0, 0, 10, 10), np.array([0.0, 1.0, 3.2]))
    far = Detection(2, "person", 0.5, (0, 0, 10, 10), np.array([1.8, 1.0, 3.8]))
    plan = nav.plan(np.zeros(3), [far, near])
    assert plan.status == "PATH_FOUND"
    assert plan.target_id == 1  # higher confidence, shorter path
    straight = 3.2
    assert plan.path_length is not None and plan.path_length > straight  # had to go round the box
    nav.manual_goal = (-1.0, 1.0)
    manual = nav.plan(np.zeros(3), [near])
    assert manual.goal_source == "manual" and manual.status == "PATH_FOUND"


def test_dynamic_mask_blocks_boxes():
    mask = dynamic_mask((100, 200, 3), [(50, 20, 80, 60)], margin=5)
    assert mask is not None
    assert mask[40, 60] == 0 and mask[90, 150] == 255
    assert dynamic_mask((100, 200, 3), []) is None
