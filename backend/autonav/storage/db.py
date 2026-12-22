"""SQLite database (SQLAlchemy 2.x): run history, detections and uploads.

The database stores *facts about* runs. Big data stays in files next to it:
saved maps (``data/maps/run_<id>.npz``) and trajectories
(``data/runs/run_<id>_trajectory.txt``); the run row keeps their names.

SQLite is one file and needs no server. Because only SQLAlchemy is used, a
PostgreSQL URL (``AUTONAV_SERVER__DATABASE_URL=postgresql://...``) works too.
"""

from __future__ import annotations

import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    create_engine,
    delete,
    event,
    func,
    select,
    update,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

log = logging.getLogger(__name__)


def utcnow() -> datetime:
    return datetime.now(UTC)


def iso_utc(dt: datetime | None) -> str | None:
    """ISO time marked as UTC (SQLite returns naive datetimes; the browser shows local time)."""
    if dt is None:
        return None
    return dt.isoformat() + ("Z" if dt.tzinfo is None else "")


class Base(DeclarativeBase):
    pass


class Run(Base):
    """One SLAM session: from opening a source until it is stopped, switched or finished."""

    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(
        String(16), default="running", index=True
    )  # running/stopped/finished/interrupted
    source_type: Mapped[str] = mapped_column(String(16))
    source_name: Mapped[str] = mapped_column(String(255), default="")
    camera_profile: Mapped[str] = mapped_column(String(64), default="")
    frames: Mapped[int] = mapped_column(Integer, default=0)
    tracked_frames: Mapped[int] = mapped_column(Integer, default=0)
    keyframes: Mapped[int] = mapped_column(Integer, default=0)
    map_points: Mapped[int] = mapped_column(Integer, default=0)
    loops_closed: Mapped[int] = mapped_column(Integer, default=0)
    resets: Mapped[int] = mapped_column(Integer, default=0)
    distance_travelled: Mapped[float] = mapped_column(Float, default=0.0)  # map units
    ate_rmse_m: Mapped[float | None] = mapped_column(Float)  # only when ground truth exists
    map_file: Mapped[str | None] = mapped_column(String(255))
    trajectory_file: Mapped[str | None] = mapped_column(String(255))
    loaded_map_from: Mapped[int | None] = mapped_column(Integer)  # run whose map was loaded into this one

    detections: Mapped[list[Detection]] = relationship(back_populates="run", cascade="all, delete-orphan")

    def to_dict(self, n_detections: int | None = None) -> dict[str, Any]:
        d = {c.name: getattr(self, c.name) for c in self.__table__.columns}
        for k in ("started_at", "ended_at"):
            d[k] = iso_utc(d[k])
        if d["started_at"] and d["ended_at"]:
            d["duration_s"] = round((self.ended_at - self.started_at).total_seconds(), 1)
        d["tracked_ratio"] = round(self.tracked_frames / self.frames, 3) if self.frames else None
        if n_detections is not None:
            d["detections"] = n_detections
        return d


class Detection(Base):
    """A detected target (person) placed in the map; logged at most every few seconds per track."""

    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    timestamp: Mapped[float] = mapped_column(Float)  # media time of the frame (seconds)
    track_id: Mapped[int | None] = mapped_column(Integer)
    label: Mapped[str] = mapped_column(String(32))
    confidence: Mapped[float] = mapped_column(Float)
    x: Mapped[float | None] = mapped_column(Float)
    y: Mapped[float | None] = mapped_column(Float)
    z: Mapped[float | None] = mapped_column(Float)

    run: Mapped[Run] = relationship(back_populates="detections")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "run_id": self.run_id,
            "created_at": iso_utc(self.created_at),
            "timestamp": round(self.timestamp, 3),
            "track_id": self.track_id,
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "world": None if self.x is None else [round(self.x, 3), round(self.y, 3), round(self.z, 3)],
        }


class Upload(Base):
    """A video uploaded from the dashboard (the file itself has a random name on disk)."""

    __tablename__ = "uploads"

    id: Mapped[int] = mapped_column(primary_key=True)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    original_name: Mapped[str] = mapped_column(String(255))
    stored_name: Mapped[str] = mapped_column(String(255), unique=True)
    size_bytes: Mapped[int] = mapped_column(Integer)
    camera_profile: Mapped[str] = mapped_column(String(64), default="")


class Database:
    def __init__(self, url: str) -> None:
        self.url = url
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        if url.startswith("sqlite:///"):
            Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(url, connect_args=connect_args)
        if url.startswith("sqlite"):

            @event.listens_for(self.engine, "connect")
            def _sqlite_pragmas(dbapi_conn, _record) -> None:  # noqa: ANN001
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA foreign_keys=ON")  # makes ON DELETE CASCADE work
                cur.execute("PRAGMA journal_mode=WAL")  # readers do not block the writer thread
                cur.close()

        Base.metadata.create_all(self.engine)
        self._lock = threading.Lock()  # one writer at a time (SQLite allows a single writer)

    def session(self) -> Session:
        return Session(self.engine, expire_on_commit=False)

    def ping(self) -> bool:
        try:
            with self.session() as s:
                s.execute(select(1))
            return True
        except Exception:  # pragma: no cover - reported by /api/health
            log.exception("database not reachable")
            return False

    # ---------------------------------------------------------------- runs
    def mark_interrupted(self) -> int:
        """Runs left 'running' by a crash or kill are closed as 'interrupted' at start-up."""
        with self._lock, self.session() as s:
            res = s.execute(update(Run).where(Run.status == "running").values(status="interrupted"))
            s.commit()
            return res.rowcount or 0

    def start_run(self, source_type: str, source_name: str, camera_profile: str) -> int:
        with self._lock, self.session() as s:
            run = Run(source_type=source_type, source_name=source_name[:255], camera_profile=camera_profile)
            s.add(run)
            s.commit()
            return run.id

    def update_run(self, run_id: int, **fields: Any) -> None:
        with self._lock, self.session() as s:
            s.execute(update(Run).where(Run.id == run_id).values(**fields))
            s.commit()

    def finish_run(self, run_id: int, status: str, **fields: Any) -> None:
        self.update_run(run_id, status=status, ended_at=utcnow(), **fields)

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.session() as s:
            counts = dict(
                s.execute(select(Detection.run_id, func.count(Detection.id)).group_by(Detection.run_id)).all()
            )
            runs = s.scalars(select(Run).order_by(Run.id.desc()).limit(limit)).all()
            return [r.to_dict(counts.get(r.id, 0)) for r in runs]

    def get_run(self, run_id: int) -> Run | None:
        with self.session() as s:
            return s.get(Run, run_id)

    def delete_run(self, run_id: int) -> Run | None:
        """Delete a run and its detections; returns the deleted row (for its files)."""
        with self._lock, self.session() as s:
            run = s.get(Run, run_id)
            if run is None:
                return None
            s.delete(run)
            s.commit()
            return run

    # ---------------------------------------------------------- detections
    def add_detections(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with self._lock, self.session() as s:
            s.add_all(Detection(**r) for r in rows)
            s.commit()

    def detections(self, run_id: int, limit: int = 500) -> list[dict[str, Any]]:
        with self.session() as s:
            rows = s.scalars(
                select(Detection).where(Detection.run_id == run_id).order_by(Detection.id).limit(limit)
            ).all()
            return [d.to_dict() for d in rows]

    # ------------------------------------------------------------- uploads
    def add_upload(self, original_name: str, stored_name: str, size_bytes: int, camera_profile: str) -> None:
        with self._lock, self.session() as s:
            s.add(
                Upload(
                    original_name=original_name[:255],
                    stored_name=stored_name,
                    size_bytes=size_bytes,
                    camera_profile=camera_profile,
                )
            )
            s.commit()

    def upload_name(self, stored_name: str) -> str | None:
        with self.session() as s:
            u = s.scalars(select(Upload).where(Upload.stored_name == stored_name)).first()
            return u.original_name if u else None

    def delete_uploads(self, stored_names: list[str]) -> None:
        if not stored_names:
            return
        with self._lock, self.session() as s:
            s.execute(delete(Upload).where(Upload.stored_name.in_(stored_names)))
            s.commit()
