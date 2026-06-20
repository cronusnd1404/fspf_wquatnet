import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tracker_matcher import Matcher


def _unit(values):
    arr = np.asarray(values, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def test_match_accepts_when_distance_and_margin_pass():
    matcher = Matcher(threshold=0.25, min_margin=0.10)
    matcher.database = {
        "A": _unit([1, 0, 0]),
        "B": _unit([0, 1, 0]),
    }

    result = matcher.match_with_details(_unit([0.99, 0.01, 0]))

    assert result["accepted"] is True
    assert result["person_id"] == "A"
    assert result["reject_reason"] == ""
    assert result["margin"] >= 0.10


def test_match_rejects_empty_database():
    matcher = Matcher()

    result = matcher.match_with_details(_unit([1, 0, 0]))

    assert result["person_id"] == "Unknown"
    assert result["accepted"] is False
    assert result["reject_reason"] == "empty_db"


def test_match_rejects_when_second_best_is_too_close():
    matcher = Matcher(threshold=0.25, min_margin=0.20)
    matcher.database = {
        "A": _unit([1, 0, 0]),
        "B": _unit([0.98, 0.02, 0]),
    }

    result = matcher.match_with_details(_unit([1, 0, 0]))

    assert result["person_id"] == "Unknown"
    assert result["raw_best_id"] == "A"
    assert result["reject_reason"] == "margin"


def test_load_database_warns_on_recognizer_mismatch(tmp_path, capsys):
    db_path = tmp_path / "embeddings.npy"
    meta_path = tmp_path / "embeddings_meta.json"
    np.save(db_path, {"A": _unit([1, 0, 0])})
    meta_path.write_text(json.dumps({"recognizer": "old_model"}), encoding="utf-8")

    matcher = Matcher()
    matcher.load_database(
        db_path=db_path,
        expected_recognizer="new_model",
        meta_path=meta_path,
    )

    captured = capsys.readouterr()
    assert "CẢNH BÁO" in captured.out
    assert "old_model" in captured.out
    assert "new_model" in captured.out
