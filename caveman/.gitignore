"""Camera and RTSP stream configurations."""

import os


def default_rtsp_url() -> str:
    """Return default RTSP URL for development/production."""
    return os.environ.get("RTSP_URL", "rtsp://admin:@192.168.0.101:554/h265/ch1/main")


def env_int(key: str, default=None) -> int | None:
    """Safely get integer from environment variable."""
    val = os.environ.get(key)
    if val is None:
        return default
    try:
        return int(val)
    except ValueError:
        return default
