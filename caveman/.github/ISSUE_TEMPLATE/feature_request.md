"""Unit tests for runtime configuration loader."""

import os
from unittest import mock
from dataclasses import dataclass
from src.runtime_config import resolve_all, describe


@dataclass
class DummyConfig:
    camera_id: str = "default"
    recognizer: str = "fspf_finetune"
    det_size: int = 1280
    det_thresh: float = 0.35
    threshold: float = 0.70
    match_margin: float = 0.08
    detect_every_n_frames: int = 2
    pose_every_n_frames: int = 3
    pose_min_face_size: int = 96
    min_rec_face_size: int = 48
    disable_pose_filter: bool = False
    debug_overlay: bool = True
    event_log_path: str = "fspf_ada/data/attendance_events.csv"
    event_log_enabled: bool = True


def test_resolve_all_defaults():
    # Should resolve defaults correctly
    config = resolve_all()
    assert config["recognizer"] == "fspf_finetune"
    assert config["det_size"] in (640, 1280)  # Check expected sizes
    assert config["threshold"] == 0.70


def test_resolve_all_cli_overrides():
    # CLI overrides should take precedence
    config = resolve_all(cli_overrides={"threshold": 0.85, "camera_id": "test_cam"})
    assert config["threshold"] == 0.85
    assert config["camera_id"] == "test_cam"


def test_resolve_all_env_overrides():
    # Env variables should override defaults
    with mock.patch.dict(os.environ, {"MATCH_THRESHOLD": "0.60", "DET_SIZE": "640"}):
        config = resolve_all()
        assert config["threshold"] == 0.60
        assert config["det_size"] == 640


def test_describe():
    # Describe should output a formatted string
    cfg = DummyConfig()
    description = describe(cfg)
    assert "ATTENDANCE RUNTIME CONFIG" in description
    assert "fspf_finetune" in description
