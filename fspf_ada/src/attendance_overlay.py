"""Reusable attendance overlay for live camera frames."""

import time

import cv2

from src.attendance_pipeline import AttendanceConfig, AttendancePipeline


class AttendanceOverlay:
    """Thin GUI wrapper around the shared attendance pipeline."""

    def __init__(self, config: AttendanceConfig | None = None):
        self.pipeline = AttendancePipeline(config or AttendanceConfig(camera_id="ptz_gui"))
        self.fps_display = 0.0
        self.fps_frame_count = 0
        self.fps_last_time = time.perf_counter()

    def process(self, frame):
        """Draw attendance labels on a BGR frame and return the same frame."""
        frame, _ = self.pipeline.process(frame, draw=True)
        self._draw_status(frame)
        return frame

    def _draw_status(self, frame):
        self.fps_frame_count += 1
        now = time.perf_counter()
        elapsed = now - self.fps_last_time
        if elapsed >= 0.5:
            self.fps_display = self.fps_frame_count / elapsed
            self.fps_frame_count = 0
            self.fps_last_time = now

        cv2.putText(
            frame,
            f"Attendance FPS: {self.fps_display:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
        )
