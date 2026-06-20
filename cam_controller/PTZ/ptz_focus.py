#!/usr/bin/env python3
"""
PTZ Tutorial: Focus Control
==============================
Manual focus (Near / Far) and Auto-focus / Manual-focus mode toggle.

Usage:
    python ptz_focus.py --action near --duration 0.5 --speed 2
    python ptz_focus.py --action far  --duration 1.0
    python ptz_focus.py --auto          # Switch to auto-focus
    python ptz_focus.py --manual        # Switch to manual focus

Actions: near, far
"""

import sys
import time
import argparse
import os
# (uses local mtrpc_client.py)


from mtrpc_client import MTRPCClient

FOCUS_MAP = {
    "near": "kCmdFocusNear",
    "far":  "kCmdFocusFar",
}


def _send_ptz(client, cmd, operate, step=2, zoom_flag=0):
    """Helper to send a Control.DoPtz request."""
    data = {
        "cmd": cmd,
        "operate": operate,
        "channel": 0,
        "step": step,
        "preset": 0,
        "zoom": zoom_flag,
        "patrol": 0,
        "position_3d": {"x": 0, "y": 0, "width": 0, "height": 0},
        "auto_scan": 0,
        "mode_path": 0,
        "preset_name": "",
    }
    return client._send_request(
        "Control.DoPtz",
        {"data": data, "session_id": client.session_id}
    )


def focus_manual(client, action, duration, speed):
    """
    Adjust focus Near or Far for `duration` seconds.

    Args:
        client:   Authenticated MTRPCClient
        action:   'near' or 'far'
        duration: Seconds to hold the adjustment
        speed:    Step speed 1-8
    """
    cmd = FOCUS_MAP[action]
    label = "FOCUS NEAR (◀)" if action == "near" else "FOCUS FAR (▶)"
    print(f"🎯 {label}  speed={speed}  duration={duration}s …")

    _send_ptz(client, cmd, "kOperateStart", step=speed)
    time.sleep(duration)
    _send_ptz(client, cmd, "kOperateStop", step=speed)

    print("⏹ Focus adjustment stopped.")


def set_focus_mode(client, auto=True):
    """
    Toggle between auto-focus and manual-focus.

    Args:
        client: Authenticated MTRPCClient
        auto:   True = auto-focus,  False = manual focus
    """
    cmd = "kCmdFocusAuto" if auto else "kCmdFocusManual"
    mode_text = "AUTO" if auto else "MANUAL"

    print(f"🎯 Setting focus mode → {mode_text} …")
    result = _send_ptz(client, cmd, "kOperateStart", step=0)

    if result is not None:
        print(f"✅ Focus mode set to {mode_text}")
    else:
        print(f"❌ Failed to set focus mode to {mode_text}")


def main():
    parser = argparse.ArgumentParser(description="PTZ Camera — Focus Control")
    parser.add_argument("--ip", default=os.environ.get("CAMERA_HOST", "192.168.0.101"), help="Camera IP")
    parser.add_argument("--port", type=int, default=80)
    parser.add_argument("--user", default=os.environ.get("CAMERA_USER", "admin"))
    parser.add_argument("--password", default=os.environ.get("CAMERA_PASSWORD", ""))

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--action", "-a", choices=["near", "far"],
                       help="Manual focus direction: near or far")
    group.add_argument("--auto", action="store_true",
                       help="Switch to auto-focus mode")
    group.add_argument("--manual", action="store_true",
                       help="Switch to manual-focus mode")

    parser.add_argument("--duration", "-t", type=float, default=0.5,
                        help="Duration for manual focus (default: 0.5s)")
    parser.add_argument("--speed", "-s", type=int, default=2,
                        choices=range(1, 9), metavar="[1-8]",
                        help="Step speed 1-8 (default: 2)")
    args = parser.parse_args()

    client = MTRPCClient(host=args.ip, port=args.port)
    if not client.login(args.user, args.password):
        print("❌ Login failed"); sys.exit(1)

    try:
        if args.auto:
            set_focus_mode(client, auto=True)
        elif args.manual:
            set_focus_mode(client, auto=False)
        else:
            focus_manual(client, args.action, args.duration, args.speed)
    finally:
        client.logout()


if __name__ == "__main__":
    main()
