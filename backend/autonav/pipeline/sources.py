"""Frame sources: webcam, video file, image folder, TUM RGB-D sequence, synthetic room."""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

from ..slam.camera import PinholeCamera

log = logging.getLogger(__name__)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


class FrameSource(ABC):
    kind = "base"
    is_live = False  # live sources are never paced or looped

    def __init__(self, fps: float | None = None) -> None:
        self.fps = fps
        self.finished = False
        self.frames_read = 0

    @abstractmethod
    def read(self) -> tuple[bool, np.ndarray | None, float]:
        """(ok, BGR image, timestamp in seconds)."""

    def close(self) -> None:  # noqa: B027 - optional hook
        pass

    def describe(self) -> dict:
        return {"type": self.kind, "fps": self.fps, "finished": self.finished, "frames_read": self.frames_read}


class _LatestFrameSource(FrameSource):
    """A live stream read in a background thread that always hands out the newest frame.

    Without this, OpenCV buffers frames while the SLAM is busy and the view
    lags further and further behind reality.
    """

    is_live = True

    def _start_reader(self) -> None:
        self._latest: tuple[np.ndarray, float] | None = None
        self._seq = 0
        self._consumed = 0
        self._cond = threading.Condition()
        self._running = True
        self.connected = True
        self._thread = threading.Thread(target=self._reader, name=f"{self.kind}-reader", daemon=True)
        self._thread.start()

    def _open(self) -> cv2.VideoCapture:  # pragma: no cover - overridden
        raise NotImplementedError

    def _reader(self) -> None:
        failures = 0
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                failures += 1
                if failures > 50 and self.reconnect:
                    self.connected = False
                    log.warning("%s stream lost; reconnecting", self.kind)
                    self.cap.release()
                    time.sleep(2.0)
                    self.cap = self._open()
                    failures = 0
                else:
                    time.sleep(0.02)
                continue
            failures = 0
            self.connected = True
            with self._cond:
                self._latest = (frame, time.monotonic())
                self._seq += 1
                self._cond.notify_all()

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > self._consumed, timeout=1.0):
                return False, None, 0.0
            self._consumed = self._seq
            frame, ts = self._latest  # type: ignore[misc]
        self.frames_read += 1
        return True, frame, ts

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=3.0)
        self.cap.release()


class WebcamSource(_LatestFrameSource):
    """A camera attached to this computer (0 = built-in, 1, 2 ... = USB cameras)."""

    kind = "webcam"
    reconnect = False

    def __init__(self, index: int = 0) -> None:
        super().__init__()
        self.index = index
        self.cap = self._open()
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open webcam {index} (is another program using it?)")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._start_reader()

    def _open(self) -> cv2.VideoCapture:
        backend = cv2.CAP_DSHOW if _is_windows() else cv2.CAP_ANY
        return cv2.VideoCapture(self.index, backend)

    def describe(self) -> dict:
        return {**super().describe(), "index": self.index}


class IpCameraSource(_LatestFrameSource):
    """A network camera, e.g. a phone running the IP Webcam app (http://<phone-ip>:8080/video).

    Lets the phone's back camera drive the SLAM while you walk around with it.
    The stream reconnects by itself if Wi-Fi drops for a moment.
    """

    kind = "ip"
    reconnect = True

    def __init__(self, url: str, open_timeout_s: float = 8.0) -> None:
        super().__init__()
        self.url = url
        self.open_timeout_s = open_timeout_s
        self.cap = self._open()
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Cannot open {safe_url(url)}: check the address, that the phone app is started "
                "and that phone and computer are on the same Wi-Fi"
            )
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._start_reader()

    def _open(self) -> cv2.VideoCapture:
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(self.open_timeout_s * 1000), cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000]
        return cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, params)

    def describe(self) -> dict:
        return {**super().describe(), "url": safe_url(self.url), "connected": self.connected}


def safe_url(url: str) -> str:
    """URL without a password, for logs and the dashboard."""
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(url)
    if parts.password or parts.username:
        host = parts.hostname or ""
        if parts.port:
            host += f":{parts.port}"
        parts = parts._replace(netloc=host)
    return urlunsplit(parts)


def list_webcams(max_index: int = 4, in_use: int | None = None) -> list[dict]:
    """Cameras that can be opened on this computer (index 0 is usually the built-in one).

    The camera currently used by the pipeline cannot be opened twice, so it is
    reported as in use instead of being probed.
    """
    found = []
    backend = cv2.CAP_DSHOW if _is_windows() else cv2.CAP_ANY
    previous = cv2.utils.logging.getLogLevel()
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)  # missing cameras are expected
    try:
        _probe(found, max_index, in_use, backend)
    finally:
        cv2.utils.logging.setLogLevel(previous)
    return found


def _probe(found: list[dict], max_index: int, in_use: int | None, backend: int) -> None:
    for i in range(max_index + 1):
        if i == in_use:
            found.append({"index": i, "name": f"Camera {i}", "in_use": True})
            continue
        cap = cv2.VideoCapture(i, backend)
        try:
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                    found.append({"index": i, "name": f"Camera {i}", "width": w, "height": h, "in_use": False})
        finally:
            cap.release()


class VideoFileSource(FrameSource):
    kind = "video"

    def __init__(self, path: Path, loop: bool = False) -> None:
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video {path}")
        super().__init__(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.path = path
        self.loop = loop
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._idx = 0
        self._offset = 0.0

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        ok, frame = self.cap.read()
        if not ok:
            if not self.loop:
                self.finished = True
                return False, None, 0.0
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._offset += self._idx / self.fps  # timestamps keep increasing across loops
            self._idx = 0
            ok, frame = self.cap.read()
            if not ok:
                self.finished = True
                return False, None, 0.0
        ts = self._offset + self._idx / self.fps
        self._idx += 1
        self.frames_read += 1
        return True, frame, ts

    def close(self) -> None:
        self.cap.release()

    def describe(self) -> dict:
        return {**super().describe(), "path": self.path.name, "n_frames": self.n_frames}


class ImageListSource(FrameSource):
    """A list of image files with timestamps (image folder or TUM sequence)."""

    def __init__(
        self, files: list[Path], timestamps: list[float], fps: float, loop: bool, kind: str, name: str
    ) -> None:
        super().__init__(fps)
        if not files:
            raise RuntimeError(f"No images found for {name}")
        self.files = files
        self.timestamps = timestamps
        self.loop = loop
        self.kind = kind
        self.name = name
        self._i = 0

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        if self._i >= len(self.files):
            if not self.loop:
                self.finished = True
                return False, None, 0.0
            self._i = 0
        img = cv2.imread(str(self.files[self._i]), cv2.IMREAD_COLOR)
        ts = self.timestamps[self._i]
        self._i += 1
        if img is None:
            return False, None, ts
        self.frames_read += 1
        return True, img, ts

    def describe(self) -> dict:
        return {**super().describe(), "path": self.name, "n_frames": len(self.files)}


def image_folder_source(folder: Path, fps: float, loop: bool) -> ImageListSource:
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    return ImageListSource(files, [i / fps for i in range(len(files))], fps, loop, "images", folder.name)


def read_tum_list(path: Path) -> list[tuple[float, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        rows.append((float(parts[0]), parts[1]))
    return rows


def tum_source(folder: Path, loop: bool) -> ImageListSource:
    rows = read_tum_list(folder / "rgb.txt")
    files = [folder / f for _, f in rows]
    stamps = [t for t, _ in rows]
    fps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else 30.0
    return ImageListSource(files, stamps, fps, loop, "tum", folder.name)


class SyntheticSource(FrameSource):
    """Renders the built-in textured room along a closed loop.

    Frames are rendered once in a background thread and kept JPEG-compressed
    in memory, so after the first lap the loop plays at full speed.
    """

    kind = "synthetic"

    def __init__(self, camera: PinholeCamera, n_frames: int = 600, fps: float = 30.0, loop: bool = True) -> None:
        super().__init__(fps)
        from ..sim.room import SyntheticRoom, demo_trajectory

        self.loop = loop
        self.poses = demo_trajectory(n_frames, radius=1.0)
        self._room = SyntheticRoom(camera)
        self._cache: list[bytes | None] = [None] * n_frames
        self._cond = threading.Condition()
        self._i = 0
        self._lap = 0
        self._running = True
        self._thread = threading.Thread(target=self._render_all, name="synthetic-render", daemon=True)
        self._thread.start()

    def _render_all(self) -> None:
        for i, T in enumerate(self.poses):
            if not self._running:
                return
            img = self._room.render(T)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            with self._cond:
                self._cache[i] = buf.tobytes() if ok else None
                self._cond.notify_all()

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        if self._i >= len(self.poses):
            if not self.loop:
                self.finished = True
                return False, None, 0.0
            self._i = 0
            self._lap += 1
        with self._cond:
            if not self._cond.wait_for(lambda: self._cache[self._i] is not None, timeout=2.0):
                return False, None, 0.0
            data = self._cache[self._i]
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)  # type: ignore[arg-type]
        ts = (self._lap * len(self.poses) + self._i) / self.fps
        self._i += 1
        self.frames_read += 1
        return True, img, ts

    def ground_truth(self, timestamp: float) -> np.ndarray:
        """T_wc of the frame with this timestamp (for evaluation)."""
        return self.poses[int(round(timestamp * self.fps)) % len(self.poses)]

    def close(self) -> None:
        self._running = False

    def describe(self) -> dict:
        rendered = sum(1 for c in self._cache if c is not None)
        return {**super().describe(), "n_frames": len(self.poses), "rendered": rendered}


def _is_windows() -> bool:
    import sys

    return sys.platform.startswith("win")
