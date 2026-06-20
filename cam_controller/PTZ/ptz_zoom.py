#!/usr/bin/env python3
"""
PTZ Tutorial: Zoom Control
============================
Zoom the camera in (Tele) or out (Wide) for a specified duration and speed.

Usage:
    python ptz_zoom.py --action in  --duration 1.5 --speed 5
    python ptz_zoom.py --action out --duration 2   --speed 3

Actions: in (Tele), out (Wide)
Speed: 1 (slowest) – 8 (fastest)
"""

import sys
import time
import argparse
import os
# (uses local mtrpc_client.py)


from mtrpc_client import MTRPCClient

ZOOM_MAP = {
    "in":  "kCmdZoomTele",
    "out": "kCmdZoomWide",
}


def zoom(client, action, duration, speed):
    """
    Send zoom command, wait `duration` seconds, then stop.

    Args:
        client:   Authenticated MTRPCClient
        action:   'in' or 'out'
        duration: Seconds to hold the zoom
        speed:    Step speed 1-8
    """
    cmd = ZOOM_MAP[action]

    ptz_data = {
        "cmd": cmd,
        "operate": "kOperateStart",
        "channel": 0,
        "step": speed,
        "preset": 0,
        "zoom": 1,
        "patrol": 0,
        "position_3d": {"x": 0, "y": 0, "width": 0, "height": 0},
        "auto_scan": 0,
        "mode_path": 0,
        "preset_name": "",
    }

    label = "ZOOM IN (Tele)" if action == "in" else "ZOOM OUT (Wide)"
    print(f"🔍 {label}  speed={speed}  duration={duration}s …")

    # Start
    client._send_request("Control.DoPtz",
                          {"data": ptz_data, "session_id": client.session_id})
    time.sleep(duration)

    # Stop
    ptz_data["operate"] = "kOperateStop"
    client._send_request("Control.DoPtz",
                          {"data": ptz_data, "session_id": client.session_id})

    print("⏹ Zoom stopped.")


def main():
    parser = argparse.ArgumentParser(description="PTZ Camera — Zoom Control")
    parser.add_argument("--ip", default=os.environ.get("CAMERA_HOST", "192.168.0.101"), help="Camera IP")
    parser.add_argument("--port", type=int, default=80)
    parser.add_argument("--user", default=os.environ.get("CAMERA_USER", "admin"))
    parser.add_argument("--password", default=os.environ.get("CAMERA_PASSWORD", ""))
    parser.add_argument("--action", "-a", required=True,
                        choices=["in", "out"],
                        help="Zoom action: in (Tele) or out (Wide)")
    parser.add_argument("--duration", "-t", type=float, default=1.0,
                        help="Duration in seconds (default: 1.0)")
    parser.add_argument("--speed", "-s", type=int, default=3,
                        choices=range(1, 9), metavar="[1-8]",
                        help="Step speed 1-8 (default: 3)")
    args = parser.parse_args()

    client = MTRPCClient(host=args.ip, port=args.port)
    if not client.login(args.user, args.password):
        print("❌ Login failed"); sys.exit(1)

    try:
        zoom(client, args.action, args.duration, args.speed)
    finally:
        client.logout()


if __name__ == "__main__":
    main()
