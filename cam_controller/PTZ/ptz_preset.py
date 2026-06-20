#!/usr/bin/env python3
"""
PTZ Tutorial: Preset Management
==================================
Save, goto, or delete camera presets.

Usage:
    python ptz_preset.py --set 1  --name "Entrance"
    python ptz_preset.py --goto 1
    python ptz_preset.py --delete 5
    python ptz_preset.py --goto 255   # Go to HOME
"""

import sys
import time
import argparse
import os
# (uses local mtrpc_client.py)


from mtrpc_client import MTRPCClient


def _send_ptz(client, cmd, preset_num, preset_name=""):
    data = {
        "cmd": cmd, "operate": "kOperateStart", "channel": 0,
        "step": 0, "preset": preset_num, "zoom": 0, "patrol": 0,
        "position_3d": {"x": 0, "y": 0, "width": 0, "height": 0},
        "auto_scan": 0, "mode_path": 0, "preset_name": preset_name,
    }
    return client._send_request(
        "Control.DoPtz", {"data": data, "session_id": client.session_id}
    )


def set_preset(client, num, name=""):
    print(f"💾 Saving preset #{num} (name='{name}') …")
    r = _send_ptz(client, "kCmdSetPreset", num, name)
    print("✅ Saved!" if r is not None else "❌ Failed")


def goto_preset(client, num, repeat=5):
    print(f"📍 Going to preset #{num} …")
    for i in range(repeat):
        r = _send_ptz(client, "kCmdGotoPreset", num)
        if i < repeat - 1:
            time.sleep(0.8)
    print("✅ Done" if r is not None else "❌ Failed")


def delete_preset(client, num):
    print(f"🗑  Deleting preset #{num} …")
    r = _send_ptz(client, "kCmdClearPreset", num)
    print("✅ Deleted" if r is not None else "❌ Failed")


def main():
    p = argparse.ArgumentParser(description="PTZ — Preset Management")
    p.add_argument("--ip", default=os.environ.get("CAMERA_HOST", "192.168.0.101"))
    p.add_argument("--port", type=int, default=80)
    p.add_argument("--user", default=os.environ.get("CAMERA_USER", "admin"))
    p.add_argument("--password", default=os.environ.get("CAMERA_PASSWORD", ""))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--set", type=int, metavar="N")
    g.add_argument("--goto", type=int, metavar="N")
    g.add_argument("--delete", type=int, metavar="N")
    p.add_argument("--name", default="")
    p.add_argument("--repeat", type=int, default=5)
    args = p.parse_args()

    c = MTRPCClient(host=args.ip, port=args.port)
    if not c.login(args.user, args.password):
        print("❌ Login failed"); sys.exit(1)
    try:
        if args.set is not None:
            set_preset(c, args.set, args.name)
        elif args.goto is not None:
            goto_preset(c, args.goto, args.repeat)
        elif args.delete is not None:
            delete_preset(c, args.delete)
    finally:
        c.logout()


if __name__ == "__main__":
    main()
