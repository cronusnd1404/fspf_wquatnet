"""Live pipeline runner for the Flask dashboard.

Runs the AttendancePipeline on camera frames in a background thread
and encodes output frames to JPEG for MJPEG streaming.
"""

from __future__ import annotations

import os
import threading
import time
import cv2

from src.attendance_pipeline import AttendanceConfig, AttendancePipeline
from src.video_source import VideoSource
from src.threaded_capture import ThreadedVideoSource


class LivePipelineRunner:
    """Thread-safe runner for AttendancePipeline on camera/RTSP stream."""

    def __init__(self, config: AttendanceConfig | None = None):
        self.config = config or AttendanceConfig.resolved()
        self.pipeline = None
        self.source = None
        self.running = False
        
        self._thread = None
        self._lock = threading.Lock()
        
        self.latest_jpeg = None
        self.fps = 0.0
        self.frame_count = 0
        self.status_msg = "Initialized"

        # MJPEG settings from environment
        self.jpeg_quality = int(os.environ.get("MJPEG_QUALITY", "80"))
        self.jpeg_scale = float(os.environ.get("MJPEG_SCALE", "1.0"))

    def start(self, camera_index: int | None = None, rtsp_url: str | None = None) -> bool:
        """Start the runner background thread."""
        with self._lock:
            if self.running:
                return True
            
            self.status_msg = "Starting models..."
            try:
                self.pipeline = AttendancePipeline(self.config)
            except Exception as e:
                self.status_msg = f"Failed to initialize models: {e}"
                print(self.status_msg)
                return False

            self.status_msg = "Opening camera..."
            # Setup video source
            if camera_index is None and os.environ.get("CAMERA_INDEX"):
                camera_index = int(os.environ.get("CAMERA_INDEX"))
            
            raw_source = VideoSource.from_env_or_args(
                camera_index=camera_index,
                rtsp_url=rtsp_url,
                reconnect_delay=float(os.environ.get("RECONNECT_DELAY", "1.0")),
            )
            
            # Always wrap in ThreadedVideoSource to avoid slow-downs/freezes
            self.source = ThreadedVideoSource(raw_source)
            if not self.source.open():
                self.status_msg = "Failed to open camera/RTSP stream"
                print(self.status_msg)
                self.source.release()
                self.source = None
                self.pipeline = None
                return False
                
            self.running = True
            self.status_msg = f"Running ({self.source.source_label})"
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()
            return True

    def stop(self):
        """Stop the background runner and release resources."""
        with self._lock:
            if not self.running:
                return
            self.running = False
            self.status_msg = "Stopping..."
            
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
            
        with self._lock:
            if self.source:
                self.source.release()
                self.source = None
            self.pipeline = None
            self.latest_jpeg = None
            self.fps = 0.0
            self.frame_count = 0
            self.status_msg = "Stopped"

    def _run_loop(self):
        """Background thread main processing loop."""
        fps_frame_count = 0
        fps_last_time = time.perf_counter()

        while self.running:
            try:
                ret, frame = self.source.read()
                if not ret or frame is None:
                    time.sleep(0.01)
                    continue

                # Process through pipeline
                with self.pipeline.stats.stage("process_and_draw"):
                    frame, _ = self.pipeline.process(frame, draw=True)

                # Draw UI details
                self.frame_count += 1
                fps_frame_count += 1
                
                now = time.perf_counter()
                elapsed = now - fps_last_time
                if elapsed >= 0.5:
                    self.fps = fps_frame_count / elapsed
                    fps_frame_count = 0
                    fps_last_time = now

                # Resize if scaling is requested
                if self.jpeg_scale != 1.0:
                    h, w = frame.shape[:2]
                    new_w = int(w * self.jpeg_scale)
                    new_h = int(h * self.jpeg_scale)
                    frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

                # Encode to JPEG
                success, encoded = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
                )
                if success:
                    with self._lock:
                        self.latest_jpeg = encoded.tobytes()
                        
            except Exception as e:
                print(f"Error in runner loop: {e}")
                time.sleep(0.1)

    def get_jpeg_frame(self) -> bytes | None:
        """Thread-safe helper to get the latest encoded JPEG frame bytes."""
        with self._lock:
            return self.latest_jpeg

    def update_config(self, new_config: dict):
        """Thread-safe update of pipeline configurations on the fly."""
        with self._lock:
            if not self.running or not self.pipeline:
                return
            
            for k, v in new_config.items():
                if hasattr(self.pipeline.config, k):
                    orig_val = getattr(self.pipeline.config, k)
                    try:
                        if isinstance(orig_val, float):
                            val = float(v)
                        elif isinstance(orig_val, int):
                            val = int(v)
                        elif isinstance(orig_val, bool):
                            val = bool(int(v) if str(v).isdigit() else v)
                        else:
                            val = v
                        setattr(self.pipeline.config, k, val)
                    except Exception as e:
                        print(f"Error casting {k} value {v}: {e}")

            # Update critical runtime parameters directly
            if "threshold" in new_config:
                self.pipeline.matcher.threshold = float(new_config["threshold"])
            if "match_margin" in new_config:
                self.pipeline.matcher.min_margin = float(new_config["match_margin"])
            if "det_thresh" in new_config:
                self.pipeline.detector.det_thresh = float(new_config["det_thresh"])
            if "event_log_cooldown" in new_config:
                self.pipeline.event_logger.cooldown_seconds = float(new_config["event_log_cooldown"])

    def get_status(self) -> dict:
        """Get thread-safe status of the runner."""
        with self._lock:
            if not self.running or not self.pipeline:
                return {
                    "live": False,
                    "status": self.status_msg,
                    "fps": 0.0,
                    "camera": None,
                    "recognizer": self.config.recognizer,
                    "event_counts": {"recognized": 0, "unknown": 0, "too_small": 0, "pose_rejected": 0},
                }

            # Gather event summary counts
            # Avoid direct filesystem query if we can, query the events log counts.
            from webapp.data_access import event_summary
            counts = event_summary()

            return {
                "live": True,
                "status": self.status_msg,
                "fps": round(self.fps, 1),
                "camera": self.source.source_label if self.source else None,
                "recognizer": self.config.recognizer,
                "event_counts": counts,
            }
