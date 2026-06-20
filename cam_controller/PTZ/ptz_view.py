#!/usr/bin/env python3
"""
PTZ Tutorial: Live RTSP Stream Viewer
========================================
View the camera's H265 RTSP stream using OpenCV (no GTK needed).

Usage:
    python ptz_view.py
    python ptz_view.py --ip camera-host
    python ptz_view.py --ip camera-host --user admin --password ""

Controls:
    q / ESC  — Quit
    f        — Toggle fullscreen
"""

import sys
import argparse
import os
import cv2


def main():
    p = argparse.ArgumentParser(description="PTZ — Live RTSP Viewer")
    p.add_argument("--ip", default=os.environ.get("CAMERA_HOST", "192.168.0.101"), help="Camera IP")
    p.add_argument("--rtsp-port", type=int, default=554)
    p.add_argument("--user", default=os.environ.get("CAMERA_USER", "admin"))
    p.add_argument("--password", default=os.environ.get("CAMERA_PASSWORD", ""))
    p.add_argument("--width", type=int, default=1280,
                   help="Display width (default: 1280)")
    p.add_argument("--height", type=int, default=720,
                   help="Display height (default: 720)")
    args = p.parse_args()

    # Build RTSP URL
    if os.environ.get("RTSP_URL"):
        url = os.environ["RTSP_URL"]
    elif args.password:
        url = (f"rtsp://{args.user}:{args.password}"
               f"@{args.ip}:{args.rtsp_port}/h265/ch1/main/av_stream")
    else:
        url = (f"rtsp://{args.user}:@{args.ip}:{args.rtsp_port}"
               f"/h265/ch1/main/av_stream")
    if not args.ip and not os.environ.get("RTSP_URL"):
        print("❌ Missing RTSP_URL or --ip/CAMERA_HOST")
        sys.exit(1)

    print("=" * 50)
    print("  PTZ Tutorial: Live RTSP Stream")
    print("=" * 50)
    print(f"  URL: {url}")
    print("  Press 'q' or ESC to quit, 'f' for fullscreen")
    print("=" * 50)

    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        print("❌ Cannot open RTSP stream")
        sys.exit(1)

    print("✅ Stream opened")
    window_name = "PTZ Camera Stream"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, args.width, args.height)
    fullscreen = False

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠ Lost frame, retrying …")
            cap.release()
            cap = cv2.VideoCapture(url)
            continue

        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):  # q or ESC
            break
        elif key == ord("f"):
            fullscreen = not fullscreen
            prop = (cv2.WINDOW_FULLSCREEN if fullscreen
                    else cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(window_name,
                                  cv2.WND_PROP_FULLSCREEN, prop)

    cap.release()
    cv2.destroyAllWindows()
    print("✅ Viewer closed")


if __name__ == "__main__":
    main()
