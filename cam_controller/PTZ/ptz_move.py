#!/usr/bin/env python3
"""
PTZ Tutorial: Pan / Tilt Control
==================================
Move the camera Up, Down, Left, or Right for a specified duration and speed.

Usage:
    python ptz_move.py --direction up --duration 2 --speed 3
    python ptz_move.py --direction left --duration 1.5 --speed 5
    python ptz_move.py --direction right  (uses defaults: 1s, speed 2)

Directions: up, down, left, right
Speed: 1 (slowest) – 8 (fastest)
"""

import sys
import time
import argparse
import os
# (uses local mtrpc_client.py)


from mtrpc_client import MTRPCClient

DIRECTION_MAP = {
    "up":    "kCmdUp",
    "down":  "kCmdDown",
    "left":  "kCmdLeft",
    "right": "kCmdRight",
}


def move(client, direction, duration, speed):
    """
    Send PTZ move command, wait `duration` seconds, then stop.

    Args:
        client:    Authenticated MTRPCClient
        direction: One of 'up', 'down', 'left', 'right'
        duration:  Seconds to hold the movement
        speed:     Step speed 1-8
    """
    cmd = DIRECTION_MAP[direction]

    ptz_data = {
        "cmd": cmd,
        "operate": "kOperateStart",
        "channel": 0,
        "step": speed,
        "preset": 0,
        "zoom": 0,
        "patrol": 0,
        "position_3d": {"x": 0, "y": 0, "width": 0, "height": 0},
        "auto_scan": 0,
        "mode_path": 0,
        "preset_name": "",
    }

    print(f"▶ Moving {direction.upper()} (speed={speed}) for {duration}s …")

    # Start
    client._send_request("Control.DoPtz",
                          {"data": ptz_data, "session_id": client.session_id})

    time.sleep(duration)

    # Stop
    ptz_data["operate"] = "kOperateStop"
    client._send_request("Control.DoPtz",
                          {"data": ptz_data, "session_id": client.session_id})

    print(f"⏹ Stopped.")


def main():
    parser = argparse.ArgumentParser(description="PTZ Camera — Pan / Tilt")
    parser.add_argument("--ip", default=os.environ.get("CAMERA_HOST", "192.168.0.101"), help="Camera IP")
    parser.add_argument("--port", type=int, default=80)
    parser.add_argument("--user", default=os.environ.get("CAMERA_USER", "admin"))
    parser.add_argument("--password", default=os.environ.get("CAMERA_PASSWORD", ""))
    parser.add_argument("--direction", "-d", required=True,
                        choices=["up", "down", "left", "right"],
                        help="Movement direction")
    parser.add_argument("--duration", "-t", type=float, default=1.0,
                        help="Duration in seconds (default: 1.0)")
    parser.add_argument("--speed", "-s", type=int, default=2,
                        choices=range(1, 9), metavar="[1-8]",
                        help="Step speed 1-8 (default: 2)")
    args = parser.parse_args()

    client = MTRPCClient(host=args.ip, port=args.port)
    if not client.login(args.user, args.password):
        print("❌ Login failed"); sys.exit(1)

    try:
        move(client, args.direction, args.duration, args.speed)
    finally:
        client.logout()


if __name__ == "__main__":
    main()
