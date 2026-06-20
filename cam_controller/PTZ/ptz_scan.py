#!/usr/bin/env python3
"""
PTZ Tutorial: Scan & Patrol
==============================
Continuous rotation (patrol) or left-right sweep within an angle.

Usage:
    python ptz_scan.py --patrol --direction right --speed 3 --duration 10
    python ptz_scan.py --sweep  --angle 60 --speed 2 --cycles 3
"""

import sys
import time
import argparse
import os
# (uses local mtrpc_client.py)


from mtrpc_client import MTRPCClient


def _send(client, cmd, operate, step=2):
    data = {
        "cmd": cmd, "operate": operate, "channel": 0,
        "step": step, "preset": 0, "zoom": 0, "patrol": 0,
        "position_3d": {"x": 0, "y": 0, "width": 0, "height": 0},
        "auto_scan": 0, "mode_path": 0, "preset_name": "",
    }
    client._send_request(
        "Control.DoPtz", {"data": data, "session_id": client.session_id}
    )


def patrol(client, direction, speed, duration):
    """Continuous rotation in one direction for `duration` seconds."""
    cmd = "kCmdRight" if direction == "right" else "kCmdLeft"
    print(f"🔄 Patrol {direction.upper()} speed={speed} for {duration}s …")

    _send(client, cmd, "kOperateStart", speed)

    # Keep-alive every 5s (camera may auto-stop)
    elapsed = 0.0
    while elapsed < duration:
        wait = min(5.0, duration - elapsed)
        time.sleep(wait)
        elapsed += wait
        if elapsed < duration:
            _send(client, cmd, "kOperateStart", speed)

    _send(client, cmd, "kOperateStop", speed)
    print("⏹ Patrol stopped.")


def sweep(client, angle, speed, cycles):
    """
    Sweep left-right within ±angle/2 degrees.

    Model: speed=2 ≈ 18 deg/sec (calibrated from GUI.py).
    """
    deg_per_sec = 18.0  # approximate at step=2
    half = angle / 2.0
    one_side = half / deg_per_sec
    full = angle / deg_per_sec

    print(f"↔ Sweep ±{half:.0f}° ({angle:.0f}° total)  speed={speed}  "
          f"cycles={cycles}")
    print(f"  Timing: one_side={one_side:.2f}s  full={full:.2f}s")

    for c in range(1, cycles + 1):
        print(f"  Cycle {c}/{cycles}")

        # Go left (half)
        _send(client, "kCmdLeft", "kOperateStart", speed)
        time.sleep(one_side)
        _send(client, "kCmdLeft", "kOperateStop", speed)
        time.sleep(0.2)

        # Go right (full)
        _send(client, "kCmdRight", "kOperateStart", speed)
        time.sleep(full)
        _send(client, "kCmdRight", "kOperateStop", speed)
        time.sleep(0.2)

        # Return to center (half left)
        _send(client, "kCmdLeft", "kOperateStart", speed)
        time.sleep(one_side)
        _send(client, "kCmdLeft", "kOperateStop", speed)
        time.sleep(0.3)

    print("⏹ Sweep complete.")


def main():
    p = argparse.ArgumentParser(description="PTZ — Scan & Patrol")
    p.add_argument("--ip", default=os.environ.get("CAMERA_HOST", "192.168.0.101"))
    p.add_argument("--port", type=int, default=80)
    p.add_argument("--user", default=os.environ.get("CAMERA_USER", "admin"))
    p.add_argument("--password", default=os.environ.get("CAMERA_PASSWORD", ""))

    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--patrol", action="store_true",
                      help="Continuous rotation")
    mode.add_argument("--sweep", action="store_true",
                      help="Left-right sweep")

    p.add_argument("--direction", choices=["left", "right"], default="right",
                   help="Patrol direction (default: right)")
    p.add_argument("--speed", "-s", type=int, default=2,
                   choices=range(1, 9), metavar="[1-8]")
    p.add_argument("--duration", "-t", type=float, default=10.0,
                   help="Patrol duration in seconds (default: 10)")
    p.add_argument("--angle", type=float, default=60.0,
                   help="Total sweep angle in degrees (default: 60)")
    p.add_argument("--cycles", type=int, default=3,
                   help="Number of sweep cycles (default: 3)")
    args = p.parse_args()

    c = MTRPCClient(host=args.ip, port=args.port)
    if not c.login(args.user, args.password):
        print("❌ Login failed"); sys.exit(1)
    try:
        if args.patrol:
            patrol(c, args.direction, args.speed, args.duration)
        else:
            sweep(c, args.angle, args.speed, args.cycles)
    finally:
        c.logout()


if __name__ == "__main__":
    main()
