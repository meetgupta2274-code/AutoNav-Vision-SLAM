"""Run history, stop and map save/load through the real pipeline thread and API."""

import time

import cv2
import pytest
from fastapi.testclient import TestClient

from autonav.api.app import create_app
from autonav.api.schemas import SourceRequest, normalize_camera_url
from autonav.config import Settings
from autonav.sim.room import SyntheticRoom, demo_trajectory
from tests.helpers import CAMERA


def test_camera_url_normalisation():
    assert normalize_camera_url("192.168.1.5:8080") == "http://192.168.1.5:8080/video"
    assert normalize_camera_url("http://192.168.1.5:8080/") == "http://192.168.1.5:8080/video"
    assert normalize_camera_url("rtsp://cam.local/stream1") == "rtsp://cam.local/stream1"
    with pytest.raises(ValueError):
        normalize_camera_url("file:///etc/passwd")
    with pytest.raises(ValueError):
        SourceRequest(type="ip")


def _wait(client, cond, timeout=240.0, what="condition"):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = client.get("/api/status").json()
        if cond(st):
            return st
        time.sleep(0.3)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.mark.slow
def test_run_is_recorded_and_its_map_can_be_loaded_again(tmp_path):
    # A tiny TUM-format dataset of the synthetic room (with ground truth).
    seq = tmp_path / "datasets" / "room"
    (seq / "rgb").mkdir(parents=True)
    room = SyntheticRoom(CAMERA)
    rgb, gt = [], []
    for i, T in enumerate(demo_trajectory(300)[:90]):
        cv2.imwrite(str(seq / "rgb" / f"{i:04d}.png"), room.render(T))
        rgb.append(f"{i / 30:.6f} rgb/{i:04d}.png")
        gt.append(f"{i / 30:.6f} {T[0, 3]:.6f} {T[1, 3]:.6f} {T[2, 3]:.6f} 0 0 0 1")
    (seq / "rgb.txt").write_text("\n".join(rgb) + "\n")
    (seq / "groundtruth.txt").write_text("\n".join(gt) + "\n")

    settings = Settings(
        server={"autostart": True, "data_dir": str(tmp_path)},
        source={"type": "tum", "path": "datasets/room", "camera": "synthetic", "realtime": False},
        perception={"enabled": False},
    )
    with TestClient(create_app(settings)) as client:
        # 1. the dataset plays to the end -> run 1 is closed as "finished" with its map
        _wait(client, lambda s: (s.get("source") or {}).get("finished"), what="dataset end")
        run1 = _wait_run(client, 1, lambda r: r["status"] == "finished")
        assert run1["frames"] >= 80 and run1["keyframes"] >= 2 and run1["map_points"] > 100
        assert run1["map_file"] == "run_1.npz" and (tmp_path / "maps" / "run_1.npz").exists()
        assert run1["trajectory_file"] and run1["ate_rmse_m"] is not None and run1["ate_rmse_m"] < 0.05
        assert client.get("/api/runs/1/trajectory").status_code == 200

        # 2. play it again and load run 1's map: the SLAM must relocalise in it
        assert (
            client.post(
                "/api/source",
                json={"type": "tum", "path": "datasets/room", "camera": "synthetic", "realtime": False, "loop": True},
            ).status_code
            == 200
        )
        _wait(client, lambda s: s.get("run_id") == 2 and s.get("frame", 0) > 0, what="run 2")
        assert client.post("/api/runs/1/load_map").status_code == 200
        _wait(
            client,
            lambda s: s["slam"]["state"] == "OK" and s["slam"]["keyframes"] >= run1["keyframes"],
            what="relocalisation in the loaded map",
        )

        # 3. stop: camera released, run 2 saved as "stopped" and linked to run 1's map
        assert client.post("/api/stop").status_code == 200
        _wait(client, lambda s: s.get("stopped"), what="stop")
        run2 = _wait_run(client, 2, lambda r: r["status"] == "stopped")
        assert run2["loaded_map_from"] == 1 and run2["map_file"] == "run_2.npz"
        health = client.get("/api/health").json()
        assert health["stopped"] is True and health["source"] is None and health["database"] is True
        assert client.post("/api/runs/1/load_map").status_code == 409  # no source running

        # 4. delete run 1: row and files go
        assert client.delete("/api/runs/1").status_code == 200
        assert not (tmp_path / "maps" / "run_1.npz").exists()
        assert client.get("/api/runs/1").status_code == 404


def _wait_run(client, run_id, cond, timeout=60.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = client.get(f"/api/runs/{run_id}")
        if r.status_code == 200 and cond(r.json()):
            return r.json()
        time.sleep(0.3)
    raise AssertionError(f"run {run_id} did not reach the expected state: {client.get(f'/api/runs/{run_id}').json()}")
