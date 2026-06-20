"""Attendance logging helpers."""

from __future__ import annotations

import csv
import time
from datetime import datetime, timezone
from pathlib import Path

from src.paths import DATA_DIR


DEFAULT_EVENT_LOG_PATH = DATA_DIR / "attendance_events.csv"


class AttendanceLogger:
    """Append attendance decisions to CSV with simple cooldown de-duplication."""

    FIELDNAMES = [
        "timestamp",
        "camera_id",
        "person_id",
        "decision",
        "distance",
        "margin",
        "yaw",
        "pitch",
        "roll",
        "bbox",
        "det_score",
        "reject_reason",
        "recognizer",
        "snapshot_path",
    ]

    def __init__(
        self,
        output_path: str | Path | None = None,
        cooldown_seconds: float = 10.0,
        enabled: bool = True,
    ):
        self.output_path = Path(output_path) if output_path else DEFAULT_EVENT_LOG_PATH
        self.cooldown_seconds = cooldown_seconds
        self.enabled = enabled
        self._last_seen = {}

    def log_event(
        self,
        *,
        camera_id: str,
        person_id: str,
        decision: str,
        distance: float | None,
        margin: float | None,
        yaw: float,
        pitch: float,
        roll: float,
        bbox,
        det_score: float,
        reject_reason: str,
        recognizer: str,
        snapshot_path: str = "",
    ) -> bool:
        if not self.enabled:
            return False

        now = time.monotonic()
        key = (camera_id, person_id, decision, reject_reason)
        last = self._last_seen.get(key, 0.0)
        if now - last < self.cooldown_seconds:
            return False
        self._last_seen[key] = now

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.output_path.exists()
        with self.output_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            if write_header:
                writer.writeheader()
            writer.writerow(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "camera_id": camera_id,
                    "person_id": person_id,
                    "decision": decision,
                    "distance": "" if distance is None else f"{distance:.6f}",
                    "margin": "" if margin is None else f"{margin:.6f}",
                    "yaw": f"{yaw:.3f}",
                    "pitch": f"{pitch:.3f}",
                    "roll": f"{roll:.3f}",
                    "bbox": ",".join(str(int(v)) for v in bbox),
                    "det_score": f"{det_score:.6f}",
                    "reject_reason": reject_reason,
                    "recognizer": recognizer,
                    "snapshot_path": snapshot_path,
                }
            )
        return True


def log_attendance(identity: str, score: float, output_path: str = None):
    """Compatibility wrapper for older callers."""
    logger = AttendanceLogger(output_path=output_path)
    logger.log_event(
        camera_id="default",
        person_id=identity,
        decision="recognized" if identity != "Unknown" else "unknown",
        distance=score,
        margin=None,
        yaw=0.0,
        pitch=0.0,
        roll=0.0,
        bbox=(0, 0, 0, 0),
        det_score=0.0,
        reject_reason="",
        recognizer="unknown",
    )
