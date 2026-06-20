import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.logger import AttendanceLogger


def test_attendance_logger_writes_csv_and_applies_cooldown(tmp_path):
    path = tmp_path / "events.csv"
    logger = AttendanceLogger(output_path=path, cooldown_seconds=60)

    first = logger.log_event(
        camera_id="cam1",
        person_id="A",
        decision="recognized",
        distance=0.12,
        margin=0.30,
        yaw=1.0,
        pitch=-2.0,
        roll=0.5,
        bbox=(1, 2, 3, 4),
        det_score=0.9,
        reject_reason="",
        recognizer="model",
    )
    second = logger.log_event(
        camera_id="cam1",
        person_id="A",
        decision="recognized",
        distance=0.12,
        margin=0.30,
        yaw=1.0,
        pitch=-2.0,
        roll=0.5,
        bbox=(1, 2, 3, 4),
        det_score=0.9,
        reject_reason="",
        recognizer="model",
    )

    assert first is True
    assert second is False

    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["person_id"] == "A"
    assert rows[0]["decision"] == "recognized"
    assert rows[0]["bbox"] == "1,2,3,4"
