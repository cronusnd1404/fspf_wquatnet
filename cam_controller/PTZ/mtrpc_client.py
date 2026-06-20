"""
MTRPC Client for PTZ Camera (Tutorial — Self-contained)
=========================================================
Supports Digest Authentication over HTTP JSON-RPC.

Protocol:
    1. Auth.LoginChallenge  → get nonce/realm/qop
    2. Auth.Login           → send digest response → get session_id
    3. Control.DoPtz        → send PTZ commands with session_id
    4. Auth.Logout          → end session
"""

import requests
import json
import hashlib
import uuid


class MTRPCClient:
    """MTRPC client for PTZ camera control via HTTP JSON-RPC."""

    def __init__(self, host, port=80):
        """
        Args:
            host: Camera IP address
            port: HTTP port (default: 80)
        """
        self.host = host
        self.port = port
        self.base_url = f"http://{host}:{port}/mtrpc"
        self.session_id = "0"
        self.message_id = 0

    def _get_message_id(self):
        self.message_id += 1
        return self.message_id

    def _send_request(self, method, params=None):
        """
        Send a JSON-RPC request to the camera.

        Args:
            method: RPC method name (e.g. "Control.DoPtz")
            params: Dict of parameters

        Returns:
            Result dict or None on error
        """
        payload = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params or {},
            "id": self._get_message_id(),
            "session": self.session_id,
        }

        try:
            resp = requests.post(self.base_url, json=payload, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                if "result" in data:
                    return data["result"]
                elif "error" in data:
                    print(f"RPC Error: {data['error']}")
            else:
                print(f"HTTP Error: {resp.status_code}")
        except Exception as e:
            print(f"Connection error: {e}")
        return None

    def _calculate_response(self, username, password, nonce, realm, qop):
        """Calculate Digest auth response (MD5-based)."""
        ha1 = hashlib.md5(f"{username}:{realm}:{password}".encode()).hexdigest()
        ha2 = hashlib.md5("POST:/mtrpc".encode()).hexdigest()
        nc = "00000001"
        cnonce = str(uuid.uuid4())
        response = hashlib.md5(
            f"{ha1}:{nonce}:{nc}:{cnonce}:{qop}:{ha2}".encode()
        ).hexdigest()
        return response, cnonce, nc

    def login(self, username="admin", password=""):
        """
        Authenticate with the camera (2-step Digest auth).

        Args:
            username: Camera username (default: admin)
            password: Camera password (default: empty)

        Returns:
            True if login succeeded
        """
        # Step 1: LoginChallenge
        challenge = self._send_request("Auth.LoginChallenge", {
            "data": {
                "encrypt_type": "kEncryptDigest",
                "login_type": "kLoginWeb",
                "username": username,
            }
        })
        if not challenge:
            print("✗ LoginChallenge failed")
            return False

        session = challenge.get("session_id")
        digest = challenge.get("data", {}).get("digest", {})
        nonce = digest.get("nonce")
        realm = digest.get("realm")
        qop = digest.get("qop")

        if not all([session, nonce, realm, qop]):
            print("✗ Missing digest info")
            return False

        # Step 2: Login with digest response
        response, cnonce, nc = self._calculate_response(
            username, password, nonce, realm, qop
        )

        login_result = self._send_request("Auth.Login", {
            "data": {
                "digest": {
                    "cnonce": cnonce, "nc": nc, "nonce": nonce,
                    "qop": qop, "realm": realm,
                    "response": response, "uri": "/mtrpc",
                },
                "encrypt_type": "kEncryptDigest",
                "login_type": "kLoginWeb",
                "username": username,
            },
            "session_id": session,
        })

        if not login_result:
            print("✗ Login failed")
            return False

        new_session = login_result.get("data", {}).get("session_id")
        if not new_session:
            print("✗ No session_id in login response")
            return False

        self.session_id = new_session
        print(f"✓ Logged in — session: {self.session_id}")
        return True

    def connect(self, username="admin", password=""):
        """Alias for login()."""
        return self.login(username, password)

    def ptz_control(self, cmd, operate="kOperateStart", step=5):
        """
        Send a PTZ command.

        Args:
            cmd:     Command string (kCmdUp, kCmdDown, kCmdLeft, kCmdRight,
                     kCmdZoomTele, kCmdZoomWide, kCmdFocusNear, kCmdFocusFar,
                     kCmdFocusAuto, kCmdFocusManual, kCmdSetPreset,
                     kCmdGotoPreset, kCmdClearPreset)
            operate: "kOperateStart" or "kOperateStop"
            step:    Speed 1-8

        Returns:
            True if command succeeded
        """
        data = {
            "cmd": cmd,
            "operate": operate,
            "channel": 0,
            "step": step,
            "preset": 0,
            "zoom": 1 if "Zoom" in cmd else 0,
            "patrol": 0,
            "position_3d": {"x": 0, "y": 0, "width": 0, "height": 0},
            "auto_scan": 0,
            "mode_path": 0,
            "preset_name": "",
        }
        result = self._send_request("Control.DoPtz", {
            "data": data,
            "session_id": self.session_id,
        })
        return result is not None

    def ptz_preset(self, cmd, preset_num, preset_name=""):
        """
        Preset-specific PTZ command (set, goto, clear).

        Args:
            cmd:         "kCmdSetPreset", "kCmdGotoPreset", "kCmdClearPreset"
            preset_num:  Preset number (0-255)
            preset_name: Human-readable name (for set only)

        Returns:
            Result dict or None
        """
        data = {
            "cmd": cmd,
            "operate": "kOperateStart",
            "channel": 0,
            "step": 0,
            "preset": preset_num,
            "zoom": 0,
            "patrol": 0,
            "position_3d": {"x": 0, "y": 0, "width": 0, "height": 0},
            "auto_scan": 0,
            "mode_path": 0,
            "preset_name": preset_name,
        }
        return self._send_request("Control.DoPtz", {
            "data": data,
            "session_id": self.session_id,
        })

    def logout(self):
        """End the session."""
        if self.session_id and self.session_id != "0":
            try:
                self._send_request("Auth.Logout", {
                    "session_id": self.session_id
                })
                print("✓ Logged out")
            except Exception:
                pass
            self.session_id = "0"
