#!/usr/bin/env python3
"""
PTZ Tutorial: Click-to-Aim
=============================
Display live RTSP stream. Click anywhere on the video and the camera
will pan/tilt to center that point, then zoom in.

FOV math model (from GUI.py):
  hfov = 60°,  vfov = 34°
  delta_pan  = (dx / frame_w) * hfov
  delta_tilt = (dy / frame_h) * vfov

Usage:
    python ptz_click_to_aim.py
    python ptz_click_to_aim.py --ip camera-host
"""

import sys
import time
import threading
import argparse
import os
# (uses local mtrpc_client.py)
import cv2


from mtrpc_client import MTRPCClient

# FOV parameters (degrees)
HFOV = 60.0
VFOV = 34.0

# Speed model (degrees per second at step=3)
PAN_DEG_PER_SEC = 40.0
TILT_DEG_PER_SEC = 30.0


def _send(client, cmd, operate, step=3):
    data = {
        "cmd": cmd, "operate": operate, "channel": 0,
        "step": step, "preset": 0, "zoom": 0, "patrol": 0,
        "position_3d": {"x": 0, "y": 0, "width": 0, "height": 0},
        "auto_scan": 0, "mode_path": 0, "preset_name": "",
    }
    client._send_request(
        "Control.DoPtz", {"data": data, "session_id": client.session_id}
    )


def click_to_aim(client, click_x, click_y, frame_w, frame_h):
    """
    Calculate angular offset from click position to frame center,
    then move camera to center that point.
    """
    dx = click_x - frame_w / 2
    dy = click_y - frame_h / 2

    delta_pan = (dx / frame_w) * HFOV
    delta_tilt = (dy / frame_h) * VFOV

    print(f"  Click ({click_x:.0f},{click_y:.0f})  "
          f"offset=({dx:.0f},{dy:.0f})px  "
          f"delta=({delta_pan:.1f}°, {delta_tilt:.1f}°)")

    if abs(delta_pan) < 1.0 and abs(delta_tilt) < 1.0:
        print("  → Too close to center, skipping")
        return

    def do_aim():
        # Pan
        if abs(delta_pan) >= 1.0:
            cmd = "kCmdRight" if delta_pan > 0 else "kCmdLeft"
            t = abs(delta_pan) / PAN_DEG_PER_SEC
            _send(client, cmd, "kOperateStart")
            time.sleep(t)
            _send(client, cmd, "kOperateStop")
            time.sleep(0.3)

        # Tilt
        if abs(delta_tilt) >= 1.0:
            cmd = "kCmdDown" if delta_tilt > 0 else "kCmdUp"
            t = abs(delta_tilt) / TILT_DEG_PER_SEC
            _send(client, cmd, "kOperateStart")
            time.sleep(t)
            _send(client, cmd, "kOperateStop")
            time.sleep(0.3)

        # Zoom in briefly
        _send(client, "kCmdZoomTele", "kOperateStart", step=5)
        time.sleep(1.5)
        _send(client, "kCmdZoomTele", "kOperateStop", step=5)
        print("  ✅ Aim complete")

    threading.Thread(target=do_aim, daemon=True).start()


# Global reference for mouse callback
_client_ref = None
_frame_size = (1280, 720)


def _on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and _client_ref:
        click_to_aim(_client_ref, x, y, _frame_size[0], _frame_size[1])


def main():
    global _client_ref, _frame_size

    p = argparse.ArgumentParser(description="PTZ — Click-to-Aim")
    p.add_argument("--ip", default=os.environ.get("CAMERA_HOST", "192.168.0.101"))
    p.add_argument("--rtsp-port", type=int, default=554)
    p.add_argument("--user", default=os.environ.get("CAMERA_USER", "admin"))
    p.add_argument("--password", default=os.environ.get("CAMERA_PASSWORD", ""))
    args = p.parse_args()

    if not args.ip:
        print("❌ Missing --ip/CAMERA_HOST for PTZ control")
        sys.exit(1)

    # MTRPC login
    client = MTRPCClient(host=args.ip, port=80)
    if not client.login(args.user, args.password):
        print("❌ Login failed"); sys.exit(1)
    _client_ref = client

    # RTSP stream
    if os.environ.get("RTSP_URL"):
        url = os.environ["RTSP_URL"]
    elif args.password:
        url = (f"rtsp://{args.user}:{args.password}"
               f"@{args.ip}:{args.rtsp_port}/h265/ch1/main/av_stream")
    else:
        url = (f"rtsp://{args.user}:@{args.ip}:{args.rtsp_port}"
               f"/h265/ch1/main/av_stream")

    print("=" * 50)
    print("  PTZ Tutorial: Click-to-Aim")
    print("=" * 50)
    print(f"  Click on the video to aim the camera.")
    print(f"  Press 'q' or ESC to quit.")
    print("=" * 50)

    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        print("❌ Cannot open stream"); client.logout(); sys.exit(1)

    win = "Click-to-Aim"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    cv2.setMouseCallback(win, _on_mouse)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                cap.release()
                cap = cv2.VideoCapture(url)
                continue

            h, w = frame.shape[:2]
            _frame_size = (w, h)

            # Draw crosshair at center
            cx, cy = w // 2, h // 2
            cv2.line(frame, (cx - 20, cy), (cx + 20, cy), (0, 255, 0), 1)
            cv2.line(frame, (cx, cy - 20), (cx, cy + 20), (0, 255, 0), 1)
            cv2.putText(frame, "Click to aim", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow(win, frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        client.logout()
        print("✅ Done")


if __name__ == "__main__":
    main()
