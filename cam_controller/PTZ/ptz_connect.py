#!/usr/bin/env python3
"""
PTZ Tutorial: Connect / Disconnect
===================================
Demonstrates MTRPC Digest Authentication login and logout.

Usage:
    python ptz_connect.py
    python ptz_connect.py --ip camera-host --user admin --password ""
"""

import sys
import argparse
import os
# (uses local mtrpc_client.py)

# Import mtrpc_client from app/

from mtrpc_client import MTRPCClient


def main():
    parser = argparse.ArgumentParser(
        description="PTZ Camera — Connect / Disconnect demo"
    )
    parser.add_argument("--ip", default=os.environ.get("CAMERA_HOST", "192.168.0.101"),
                        help="Camera IP address (or CAMERA_HOST env)")
    parser.add_argument("--port", type=int, default=80,
                        help="MTRPC HTTP port (default: 80)")
    parser.add_argument("--user", default=os.environ.get("CAMERA_USER", "admin"),
                        help="Username (default: admin)")
    parser.add_argument("--password", default=os.environ.get("CAMERA_PASSWORD", ""),
                        help="Password (or CAMERA_PASSWORD env)")
    args = parser.parse_args()

    print("=" * 50)
    print("  PTZ Tutorial: Connect / Disconnect")
    print("=" * 50)
    print(f"  Camera : {args.ip}:{args.port}")
    print(f"  User   : {args.user}")
    print("=" * 50)

    # --- Step 1: Create client ---
    client = MTRPCClient(host=args.ip, port=args.port)
    print(f"\n[1] MTRPCClient created  →  base_url = {client.base_url}")

    # --- Step 2: Login (Digest auth) ---
    print("\n[2] Logging in …")
    ok = client.login(username=args.user, password=args.password)

    if ok:
        print(f"\n✅ Login SUCCESS — session_id = {client.session_id}")
    else:
        print("\n❌ Login FAILED")
        sys.exit(1)

    # --- Step 3: Logout ---
    print("\n[3] Logging out …")
    client.logout()
    print("✅ Logout complete")


if __name__ == "__main__":
    main()
