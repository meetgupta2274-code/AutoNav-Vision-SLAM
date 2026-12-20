import pytest
from fastapi.testclient import TestClient

from autonav.api.app import create_app
from autonav.config import Settings


@pytest.fixture
def client(tmp_path):
    settings = Settings(
        server={"autostart": False, "data_dir": str(tmp_path), "max_upload_mb": 1},
        perception={"enabled": False},
    )
    (tmp_path / "clip.mp4").write_bytes(b"not really a video")
    with TestClient(create_app(settings)) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["version"] and body["pipeline_running"] is False
    assert body["perception_enabled"] is False


def test_cameras_and_datasets(client):
    cams = client.get("/api/cameras").json()["cameras"]
    assert {"synthetic", "webcam_default", "tum_fr1"} <= set(cams)
    items = client.get("/api/datasets").json()["items"]
    assert {"type": "video", "path": "clip.mp4"} in items


def test_source_validation(client):
    assert client.post("/api/source", json={"type": "video", "path": "../../etc/passwd"}).status_code == 400
    assert client.post("/api/source", json={"type": "video", "path": "missing.mp4"}).status_code == 404
    assert client.post("/api/source", json={"type": "video", "path": "clip.mp4", "camera": "nope"}).status_code == 400
    assert client.post("/api/source", json={"type": "synthetic", "camera": "synthetic"}).status_code == 200


def test_upload_rejects_bad_type_and_size(client):
    r = client.post("/api/upload", files={"file": ("evil.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 415
    big = b"0" * (1024 * 1024 + 10)
    r = client.post("/api/upload", files={"file": ("big.mp4", big, "video/mp4")})
    assert r.status_code == 413


def test_goal_and_reset_and_trajectory(client):
    assert client.post("/api/navigation/goal", json={"x": 1.0, "z": 2.0}).status_code == 200
    assert client.delete("/api/navigation/goal").status_code == 200
    assert client.post("/api/slam/reset").status_code == 200
    r = client.get("/api/trajectory")
    assert r.status_code == 200 and r.text == ""
    assert client.get("/api/map").status_code == 404  # no map before the pipeline ran


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("AUTONAV_SOURCE__TYPE", "webcam")
    monkeypatch.setenv("AUTONAV_SLAM__N_FEATURES", "900")
    s = Settings()
    assert s.source.type == "webcam"
    assert s.slam.n_features == 900
