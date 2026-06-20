"""OpenCV video source with RTSP reconnect support."""

from __future__ import annotations

import os
import time

import cv2

from src.camera_config import default_rtsp_url, env_int


class VideoSource:
    """Camera/RTSP reader that can reopen streams after frame loss."""

    def __init__(
        self,
        *,
        camera_index: int | None = None,
        rtsp_url: str | None = None,
        latency_ms: int = 100,
        codec: str | None = None,
        reconnect_delay: float = 1.0,
        use_gstreamer: bool = True,
    ):
        self.camera_index = camera_index
        self.rtsp_url = rtsp_url or ""
        self.latency_ms = latency_ms
        self.codec = (codec or _detect_codec(self.rtsp_url)).lower()
        self.reconnect_delay = reconnect_delay
        self.use_gstreamer = use_gstreamer
        self.cap = None
        self.source_label = ""

    @classmethod
    def from_env_or_args(
        cls,
        *,
        camera_index: int | None = None,
        rtsp_url: str | None = None,
        reconnect_delay: float = 1.0,
    ):
        if camera_index is None:
            camera_index = env_int("CAMERA_INDEX", None)
        
        if camera_index is None:
            rtsp_url = rtsp_url if rtsp_url is not None else default_rtsp_url()

        return cls(
            camera_index=camera_index,
            rtsp_url=rtsp_url,
            latency_ms=env_int("RTSP_LATENCY_MS", 100) or 100,
            codec=os.environ.get("RTSP_CODEC"),
            reconnect_delay=reconnect_delay,
            use_gstreamer=os.environ.get("DISABLE_GSTREAMER") != "1",
        )

    def open(self) -> bool:
        self.release()
        if self.camera_index is not None:
            self.source_label = f"camera_index:{self.camera_index}"
            self.cap = cv2.VideoCapture(self.camera_index)
        elif self.rtsp_url:
            self.source_label = "rtsp"
            self.cap = self._open_rtsp()
        else:
            self.source_label = "camera_index:0"
            self.cap = cv2.VideoCapture(0)
        return self.is_opened()

    def _open_rtsp(self):
        if self.use_gstreamer:
            pipeline = self._gst_pipeline()
            cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(self.rtsp_url)

    def _gst_pipeline(self) -> str:
        if self.codec == "h264":
            depay = "rtph264depay"
            parse = "h264parse"
            decoder = os.environ.get("GST_H264_DECODER", "nvh264dec")
        else:
            depay = "rtph265depay"
            parse = "h265parse"
            decoder = os.environ.get("GST_H265_DECODER", "nvh265dec")
        return (
            f"rtspsrc location={self.rtsp_url} latency={self.latency_ms} protocols=tcp ! "
            f"{depay} ! "
            f"{parse} ! "
            f"{decoder} ! "
            "videoconvert ! "
            "appsink drop=true sync=false"
        )

    def read(self):
        if not self.is_opened() and not self.open():
            return False, None

        ret, frame = self.cap.read()
        if ret:
            return ret, frame

        self.release()
        if self.reconnect_delay > 0:
            time.sleep(self.reconnect_delay)
        if not self.open():
            return False, None
        return self.cap.read()

    def get(self, prop):
        if not self.cap:
            return 0
        return self.cap.get(prop)

    def is_opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def _detect_codec(url: str) -> str:
    lower = (url or "").lower()
    if "h264" in lower or "264" in lower:
        return "h264"
    return "h265"
