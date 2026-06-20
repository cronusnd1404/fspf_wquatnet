"""Runtime config loader and describer."""

import json
import os
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[1] / "pipeline_config.json"


def resolve_all(cli_overrides=None):
    """Load configuration from file, override with environment, then with CLI overrides."""
    if cli_overrides is None:
        cli_overrides = {}

    config_data = {}
    if CONFIG_PATH.exists():
        try:
            config_data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"Error loading pipeline_config.json: {e}")

    detector = config_data.get("detector", {})
    runtime = config_data.get("runtime", {})
    pose_est = config_data.get("pose_estimator", {})
    rec = config_data.get("recognizers", {})

    det_size_cfg = detector.get("det_size", [1280, 1280])
    det_size_val = det_size_cfg[0] if isinstance(det_size_cfg, list) else det_size_cfg

    resolved = {
        "det_size": int(det_size_val),
        "det_thresh": float(detector.get("det_thresh", 0.35)),
        "recognizer": str(rec.get("default", "fspf_finetune")),
        "threshold": float(runtime.get("threshold", 0.70)),
        "match_margin": float(runtime.get("match_margin", 0.08)),
        "detect_every_n_frames": int(runtime.get("detect_every_n_frames", 2)),
        "pose_every_n_frames": int(pose_est.get("default_pose_every_n_frames", 3)),
        "pose_min_face_size": int(runtime.get("pose_min_face_size", 96)),
        "min_rec_face_size": int(runtime.get("min_rec_face_size", 48)),
        "disable_pose_filter": False,
        "debug_overlay": True,
        "camera_id": "default",
        "event_log_path": "fspf_ada/data/attendance_events.csv",
        "event_log_cooldown": 10.0,
        "event_log_enabled": True,
        "latency_metrics": True,
        "identity_cache_frames": int(runtime.get("identity_cache_frames", 8)),
        "track_iou_threshold": float(runtime.get("track_iou_threshold", 0.35)),
        "max_track_age": int(runtime.get("max_track_age", 20)),
    }

    env_mappings = {
        "DET_SIZE": ("det_size", int),
        "DET_THRESH": ("det_thresh", float),
        "RECOGNIZER_PRESET": ("recognizer", str),
        "MATCH_THRESHOLD": ("threshold", float),
        "MATCH_MARGIN": ("match_margin", float),
        "DETECT_EVERY_N_FRAMES": ("detect_every_n_frames", int),
        "POSE_EVERY_N_FRAMES": ("pose_every_n_frames", int),
        "POSE_MIN_FACE_SIZE": ("pose_min_face_size", int),
        "MIN_REC_FACE_SIZE": ("min_rec_face_size", int),
        "DISABLE_POSE_FILTER": ("disable_pose_filter", lambda x: x == "1"),
        "DEBUG_OVERLAY": ("debug_overlay", lambda x: x != "0"),
        "CAMERA_ID": ("camera_id", str),
        "ATTENDANCE_EVENT_LOG": ("event_log_path", str),
        "ATTENDANCE_LOG_COOLDOWN": ("event_log_cooldown", float),
        "DISABLE_ATTENDANCE_LOG": ("event_log_enabled", lambda x: x != "1"),
        "LATENCY_METRICS": ("latency_metrics", lambda x: x != "0"),
        "IDENTITY_CACHE_FRAMES": ("identity_cache_frames", int),
        "TRACK_IOU_THRESHOLD": ("track_iou_threshold", float),
        "MAX_TRACK_AGE": ("max_track_age", int),
    }

    for env_key, (config_key, cast_func) in env_mappings.items():
        if env_key in os.environ:
            try:
                resolved[config_key] = cast_func(os.environ[env_key])
            except Exception:
                pass

    for key, value in cli_overrides.items():
        if value is not None:
            resolved[key] = value

    return resolved


def describe(config):
    """Format configuration for printing."""
    desc = []
    desc.append("=========================================")
    desc.append("       ATTENDANCE RUNTIME CONFIG")
    desc.append("=========================================")
    desc.append(f"  Camera ID:             {config.camera_id}")
    desc.append(f"  Recognizer:            {config.recognizer}")
    desc.append(f"  Detector Size:         {config.det_size}x{config.det_size}")
    desc.append(f"  Detector Threshold:    {config.det_thresh:.2f}")
    desc.append(f"  Match Threshold:       {config.threshold:.2f}")
    desc.append(f"  Match Margin:          {config.match_margin:.2f}")
    desc.append(f"  Detect Every N Frames: {config.detect_every_n_frames}")
    desc.append(f"  Pose Every N Frames:   {config.pose_every_n_frames}")
    desc.append(f"  Min Face Size (Pose):  {config.pose_min_face_size} px")
    desc.append(f"  Min Face Size (Rec):   {config.min_rec_face_size} px")
    desc.append(f"  Disable Pose Filter:   {config.disable_pose_filter}")
    desc.append(f"  Debug Overlay:         {config.debug_overlay}")
    desc.append(f"  Event Log Path:        {config.event_log_path}")
    desc.append(f"  Event Log Enabled:     {config.event_log_enabled}")
    desc.append("=========================================")
    return "\n".join(desc)
