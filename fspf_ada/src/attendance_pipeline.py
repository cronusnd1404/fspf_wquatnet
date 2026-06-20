"""Shared attendance pipeline for CLI and GUI callers."""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path

from src import overlay
from src.detector import FaceDetector
from src.pose_estimator import PoseEstimator
from src.recognizer_factory import create_recognizer
from src.runtime_config import describe as describe_config
from src.runtime_config import resolve_all
from src.runtime_stats import RuntimeStats
from src.tracker_matcher import Matcher


def _load_attendance_logger():
    """Load utils/logger.py by path.

    `recognizer`/`pose_estimator` chèn `src/AdaFace` và `src/WQuatNet` (đều có `utils.py`)
    vào sys.path[0], che mất package `utils/` cục bộ. Import theo file path để né xung đột.
    """
    logger_path = Path(__file__).resolve().parents[1] / "utils" / "logger.py"
    spec = importlib.util.spec_from_file_location("attendance_utils_logger", logger_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AttendanceLogger


AttendanceLogger = _load_attendance_logger()


@dataclass
class AttendanceConfig:
    det_size: int = int(os.environ.get("DET_SIZE", "1280"))
    det_thresh: float = float(os.environ.get("DET_THRESH", "0.35"))
    recognizer: str = os.environ.get("RECOGNIZER_PRESET", "fspf_finetune")
    threshold: float = float(os.environ.get("MATCH_THRESHOLD", "0.70"))
    match_margin: float = float(os.environ.get("MATCH_MARGIN", "0.08"))
    detect_every_n_frames: int = int(os.environ.get("DETECT_EVERY_N_FRAMES", "2"))
    pose_every_n_frames: int = int(os.environ.get("POSE_EVERY_N_FRAMES", "3"))
    pose_min_face_size: int = int(os.environ.get("POSE_MIN_FACE_SIZE", "96"))
    min_rec_face_size: int = int(os.environ.get("MIN_REC_FACE_SIZE", "48"))
    disable_pose_filter: bool = os.environ.get("DISABLE_POSE_FILTER") == "1"
    debug_overlay: bool = os.environ.get("DEBUG_OVERLAY", "1") != "0"
    camera_id: str = os.environ.get("CAMERA_ID", "default")
    event_log_path: str = os.environ.get("ATTENDANCE_EVENT_LOG", "fspf_ada/data/attendance_events.csv")
    event_log_cooldown: float = float(os.environ.get("ATTENDANCE_LOG_COOLDOWN", "10"))
    event_log_enabled: bool = os.environ.get("DISABLE_ATTENDANCE_LOG") != "1"
    latency_metrics: bool = os.environ.get("LATENCY_METRICS", "1") != "0"
    identity_cache_frames: int = int(os.environ.get("IDENTITY_CACHE_FRAMES", "8"))
    track_iou_threshold: float = float(os.environ.get("TRACK_IOU_THRESHOLD", "0.35"))
    max_track_age: int = int(os.environ.get("MAX_TRACK_AGE", "20"))

    @classmethod
    def resolved(cls, **cli_overrides):
        """Build config theo thứ tự ưu tiên CLI > env > pipeline_config.json > default."""
        values = resolve_all(cli_overrides)
        valid = {k: v for k, v in values.items() if k in cls.__dataclass_fields__}
        for key, value in cli_overrides.items():
            if value is not None and key in cls.__dataclass_fields__:
                valid[key] = value
        return cls(**valid)


class AttendancePipeline:
    """Detect, estimate pose, recognize, match, log, and optionally draw."""

    DEFAULT_POSE = (0.0, -15.0, 0.0)

    def __init__(self, config: AttendanceConfig | None = None):
        self.config = config or AttendanceConfig()
        self.detector = FaceDetector(
            gpu_id=0,
            det_size=(self.config.det_size, self.config.det_size),
            det_thresh=self.config.det_thresh,
        )
        self.pose_estimator = PoseEstimator()
        self.recognizer = create_recognizer(self.config.recognizer, strict=True)
        self.matcher = Matcher(
            threshold=self.config.threshold,
            min_margin=self.config.match_margin,
        )
        self.matcher.load_database(expected_recognizer=self.recognizer.preset)
        self.event_logger = AttendanceLogger(
            output_path=self.config.event_log_path,
            cooldown_seconds=self.config.event_log_cooldown,
            enabled=self.config.event_log_enabled,
        )
        self.stats = RuntimeStats(enabled=self.config.latency_metrics)

        # Warmup: forward ảnh giả để init CUDA kernel trước frame thật.
        self.recognizer.warmup(n=2)

        print(describe_config(self.config))

        self.frame_index = 0
        self.next_track_id = 1
        self.tracks = {}
        self._last_faces = []

    @staticmethod
    def _should_detect(frame_index: int, interval: int, has_last: bool) -> bool:
        """Chạy detector ở frame đầu mỗi chu kỳ, hoặc khi chưa có detection cũ."""
        interval = max(1, interval)
        return (not has_last) or (frame_index % interval == 1) or interval == 1

    def process(self, frame, draw: bool = True):
        """Process a BGR frame in-place and return `(frame, results)`."""
        self.frame_index += 1
        # Detect mỗi N frame; frame giữa tái dùng bbox cũ (pose/recog đã cache theo track).
        if self._should_detect(self.frame_index, self.config.detect_every_n_frames, bool(self._last_faces)):
            with self.stats.stage("detect"):
                faces = self.detector.detect(frame)
            self._last_faces = faces
        else:
            faces = self._last_faces

        face_items = self._build_face_items(frame, faces)
        self._assign_tracks(face_items)
        self._update_poses(face_items)

        # Phase 1: quyết định nhanh (nhỏ/pose/cache); gom mặt cần trích embedding.
        pending = []
        for item in face_items:
            pre = self._pre_decision(item)
            if pre is not None:
                item["result"] = pre
            else:
                pending.append(item)

        # Phase 2: trích embedding theo batch cho các mặt còn lại.
        if pending:
            inputs = [
                (frame, item["landmarks_5"])
                if item["landmarks_5"] is not None
                else (item["face_img"], None)
                for item in pending
            ]
            with self.stats.stage("recognize"):
                embeddings = self.recognizer.extract_features_batch(inputs)
            for item, embedding in zip(pending, embeddings):
                item["result"] = self._finalize_match(item, embedding)

        # Phase 3: log + draw theo thứ tự gốc.
        results = []
        for item in face_items:
            result = item["result"]
            results.append(result)
            self._log_result(item, result)
            if draw:
                self._draw_result(frame, item, result)

        self._prune_tracks()
        self.stats.maybe_report(prefix="[AttendancePipeline]")
        return frame, results

    def _build_face_items(self, frame, faces):
        h, w = frame.shape[:2]
        items = []
        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            face_img = frame[y1:y2, x1:x2]
            if face_img.size == 0:
                continue

            items.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "face_img": face_img,
                    "landmarks_5": getattr(face, "kps", None),
                    "det_score": float(getattr(face, "det_score", 0.0)),
                }
            )
        return items

    def _assign_tracks(self, items):
        used_tracks = set()
        for item in items:
            best_track_id = None
            best_iou = 0.0
            for track_id, track in self.tracks.items():
                if track_id in used_tracks:
                    continue
                iou = _bbox_iou(item["bbox"], track["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_track_id = track_id

            if best_track_id is None or best_iou < self.config.track_iou_threshold:
                best_track_id = self.next_track_id
                self.next_track_id += 1
                self.tracks[best_track_id] = {}

            used_tracks.add(best_track_id)
            item["track_id"] = best_track_id
            track = self.tracks[best_track_id]
            track["bbox"] = item["bbox"]
            track["last_seen"] = self.frame_index

    def _update_poses(self, items):
        pose_interval = max(1, self.config.pose_every_n_frames)
        needs_pose = []
        for item in items:
            track = self.tracks[item["track_id"]]
            pose_frame = track.get("pose_frame", -pose_interval)
            pose_missing = "pose" not in track
            if pose_missing or self.frame_index - pose_frame >= pose_interval:
                needs_pose.append(item)

        if needs_pose:
            with self.stats.stage("pose"):
                poses = self.pose_estimator.estimate_batch(
                    [item["face_img"] for item in needs_pose]
                )
            for item, pose in zip(needs_pose, poses):
                track = self.tracks[item["track_id"]]
                track["pose"] = pose
                track["pose_frame"] = self.frame_index

        for item in items:
            item["pose"] = self.tracks[item["track_id"]].get("pose", self.DEFAULT_POSE)

    def _pre_decision(self, item):
        """Trả về decision ngay nếu mặt quá nhỏ / pose xấu / có cache; else None."""
        cfg = self.config
        x1, y1, x2, y2 = item["bbox"]
        yaw, pitch, roll = item["pose"]
        face_size = min(x2 - x1, y2 - y1)
        pose_filter_enabled = (
            not cfg.disable_pose_filter
            and face_size >= cfg.pose_min_face_size
        )

        if face_size < cfg.min_rec_face_size:
            return self._decision(
                label="Unknown (small)",
                color=overlay.color_for("too_small"),
                decision="too_small",
                event_person_id="Unknown",
                reject_reason="small",
            )

        if pose_filter_enabled and (abs(yaw) > 90 or pitch < -60 or pitch > 45):
            return self._decision(
                label="Goc qua khuat",
                color=overlay.color_for("pose_rejected"),
                decision="pose_rejected",
                event_person_id="Unknown",
                reject_reason="pose",
            )

        track = self.tracks[item["track_id"]]
        cached = track.get("result")
        cache_age = self.frame_index - track.get("result_frame", -10**9)
        if cached and cache_age < max(1, cfg.identity_cache_frames):
            result = dict(cached)
            result["cached"] = True
            return result

        return None

    def _finalize_match(self, item, embedding):
        with self.stats.stage("match"):
            match_result = self.matcher.match_with_details(embedding)

        track = self.tracks[item["track_id"]]
        person_id = match_result["person_id"]
        distance = match_result["distance"]
        margin = match_result["margin"]
        reject_reason = match_result["reject_reason"]
        decision = "recognized" if person_id != "Unknown" else "unknown"
        event_person_id = (
            person_id if person_id != "Unknown" else match_result.get("raw_best_id", "Unknown")
        )

        color = overlay.color_for(decision)
        if person_id == "Unknown" and match_result.get("raw_best_id"):
            label = f"Unknown/{match_result['raw_best_id']} ({distance:.2f})"
        else:
            label = f"{person_id} ({distance:.2f})"

        result = self._decision(
            label=label,
            color=color,
            decision=decision,
            event_person_id=event_person_id,
            reject_reason=reject_reason,
            distance=distance,
            margin=margin,
        )
        track["result"] = dict(result)
        track["result_frame"] = self.frame_index
        return result

    @staticmethod
    def _decision(
        *,
        label,
        color,
        decision,
        event_person_id,
        reject_reason,
        distance=None,
        margin=None,
    ):
        return {
            "label": label,
            "color": color,
            "decision": decision,
            "event_person_id": event_person_id,
            "reject_reason": reject_reason,
            "distance": distance,
            "margin": margin,
            "cached": False,
        }

    def _log_result(self, item, result):
        yaw, pitch, roll = item["pose"]
        with self.stats.stage("event_log"):
            self.event_logger.log_event(
                camera_id=self.config.camera_id,
                person_id=result["event_person_id"],
                decision=result["decision"],
                distance=result["distance"],
                margin=result["margin"],
                yaw=yaw,
                pitch=pitch,
                roll=roll,
                bbox=item["bbox"],
                det_score=item["det_score"],
                reject_reason=result["reject_reason"],
                recognizer=self.recognizer.preset,
            )

    def _draw_result(self, frame, item, result):
        with self.stats.stage("draw"):
            overlay.draw_face(
                frame,
                item["bbox"],
                result,
                item["pose"],
                debug=self.config.debug_overlay,
                det_score=item["det_score"],
            )

    def _prune_tracks(self):
        max_age = max(1, self.config.max_track_age)
        stale = [
            track_id
            for track_id, track in self.tracks.items()
            if self.frame_index - track.get("last_seen", self.frame_index) > max_age
        ]
        for track_id in stale:
            self.tracks.pop(track_id, None)


def _bbox_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0
