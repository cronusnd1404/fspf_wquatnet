#!/usr/bin/env python3
"""
PTZ Controller — Unified GUI Tutorial
All PTZ functions in one window: Connect, Move, Zoom, Focus, Preset, Scan, Click-to-Aim.
Usage: python ptz_controller.py
"""
import gi
gi.require_version('Gtk','3.0')
from gi.repository import Gtk, GLib, Gdk, GdkPixbuf
import os, sys, time, threading, cv2, numpy as np
from pathlib import Path

PTZ_DIR = Path(__file__).resolve().parent
REPO_DIR = Path(__file__).resolve().parents[2]
WQUATNET_DIR = REPO_DIR / "wquatnet_ada"
if str(PTZ_DIR) not in sys.path:
    sys.path.insert(0, str(PTZ_DIR))
if str(WQUATNET_DIR) not in sys.path:
    sys.path.insert(0, str(WQUATNET_DIR))

from mtrpc_client import MTRPCClient
from src.camera_config import build_rtsp_url
from src.video_source import VideoSource

try:
    from src.attendance_overlay import AttendanceOverlay
except Exception as exc:
    AttendanceOverlay = None
    ATTENDANCE_IMPORT_ERROR = exc
else:
    ATTENDANCE_IMPORT_ERROR = None

HFOV, VFOV = 60.0, 34.0
PAN_DPS, TILT_DPS = 40.0, 30.0

class PTZController:
    def __init__(self):
        self.client = None
        self.connected = False
        self.video_cap = None
        self.video_running = False
        self.attendance_overlay = None
        self.build_ui()

    def _ptz(self, cmd, op, step=2):
        if not self.connected: return
        d = {"cmd":cmd,"operate":op,"channel":0,"step":step,"preset":0,
             "zoom":1 if "Zoom" in cmd else 0,"patrol":0,
             "position_3d":{"x":0,"y":0,"width":0,"height":0},
             "auto_scan":0,"mode_path":0,"preset_name":""}
        self.client._send_request("Control.DoPtz",{"data":d,"session_id":self.client.session_id})

    def _ptz_preset(self, cmd, num, name=""):
        if not self.connected: return
        d = {"cmd":cmd,"operate":"kOperateStart","channel":0,"step":0,"preset":num,
             "zoom":0,"patrol":0,"position_3d":{"x":0,"y":0,"width":0,"height":0},
             "auto_scan":0,"mode_path":0,"preset_name":name}
        return self.client._send_request("Control.DoPtz",{"data":d,"session_id":self.client.session_id})

    def build_ui(self):
        self.win = Gtk.Window(title="PTZ Controller Tutorial")
        self.win.set_default_size(1200,700)
        self.win.connect("destroy", self.on_quit)
        main = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        main.set_margin_top(8); main.set_margin_bottom(8)
        main.set_margin_start(8); main.set_margin_end(8)
        self.win.add(main)

        # LEFT: Video
        left = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        main.pack_start(left, True, True, 0)
        lbl = Gtk.Label(); lbl.set_markup("<b>Live Stream (click to aim)</b>")
        left.pack_start(lbl, False, False, 4)
        self.img = Gtk.Image()
        evbox = Gtk.EventBox()
        evbox.add(self.img)
        evbox.add_events(Gdk.EventMask.BUTTON_PRESS_MASK)
        evbox.connect("button-press-event", self.on_video_click)
        frame = Gtk.Frame(); frame.set_shadow_type(Gtk.ShadowType.IN)
        frame.add(evbox)
        left.pack_start(frame, True, True, 0)
        hb = Gtk.Box(spacing=4)
        left.pack_start(hb, False, False, 0)
        self.btn_stream = Gtk.Button(label="▶ Start Stream")
        self.btn_stream.connect("clicked", self.on_toggle_stream)
        hb.pack_start(self.btn_stream, True, True, 0)
        self.stream_lbl = Gtk.Label(label="Stream: Off")
        hb.pack_start(self.stream_lbl, True, True, 0)
        self.attendance_lbl = Gtk.Label(label="Attendance: Not loaded")
        hb.pack_start(self.attendance_lbl, True, True, 0)

        # RIGHT: Controls
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_size_request(370, -1)
        main.pack_start(scroll, False, False, 0)
        right = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        scroll.add(right)

        # -- Connection --
        cf = Gtk.Frame(label=" Connection ")
        right.pack_start(cf, False, False, 0)
        cb = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        cb.set_margin_top(6); cb.set_margin_bottom(6); cb.set_margin_start(6); cb.set_margin_end(6)
        cf.add(cb)
        self.ip_entry = self._labeled_entry(cb, "IP:", os.environ.get("CAMERA_HOST", "192.168.0.101"))
        self.user_entry = self._labeled_entry(cb, "User:", os.environ.get("CAMERA_USER", "admin"))
        self.pass_entry = self._labeled_entry(cb, "Pass:", os.environ.get("CAMERA_PASSWORD", ""))
        self.btn_conn = Gtk.Button(label="Connect")
        self.btn_conn.connect("clicked", self.on_connect)
        cb.pack_start(self.btn_conn, False, False, 4)
        self.status_lbl = Gtk.Label()
        self.status_lbl.set_markup("<span foreground='red'>Disconnected</span>")
        cb.pack_start(self.status_lbl, False, False, 0)

        # -- PTZ Direction --
        pf = Gtk.Frame(label=" Pan / Tilt ")
        right.pack_start(pf, False, False, 0)
        pb = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        pb.set_margin_top(6); pb.set_margin_bottom(6); pb.set_margin_start(6); pb.set_margin_end(6)
        pf.add(pb)
        g = Gtk.Grid(row_spacing=4, column_spacing=4)
        g.set_halign(Gtk.Align.CENTER)
        pb.pack_start(g, False, False, 0)
        for label, cmd, col, row in [("↑","kCmdUp",1,0),("←","kCmdLeft",0,1),
                                      ("→","kCmdRight",2,1),("↓","kCmdDown",1,2)]:
            b = Gtk.Button(label=label); b.set_size_request(70,50)
            b.connect("button-press-event", lambda w,e,c=cmd: self.start_move(c))
            b.connect("button-release-event", lambda w,e,c=cmd: self.stop_move(c))
            g.attach(b, col, row, 1, 1)
        c_lbl = Gtk.Label(label="⊙"); c_lbl.set_size_request(70,50)
        g.attach(c_lbl, 1, 1, 1, 1)
        # Speed
        sb = Gtk.Box(spacing=4)
        pb.pack_start(sb, False, False, 0)
        sb.pack_start(Gtk.Label(label="Speed:"), False, False, 0)
        self.speed_spin = Gtk.SpinButton()
        self.speed_spin.set_range(1,8); self.speed_spin.set_increments(1,2); self.speed_spin.set_value(2)
        sb.pack_start(self.speed_spin, False, False, 0)

        # -- Zoom --
        zf = Gtk.Frame(label=" Zoom ")
        right.pack_start(zf, False, False, 0)
        zb = Gtk.Box(spacing=4)
        zb.set_margin_top(6); zb.set_margin_bottom(6); zb.set_margin_start(6); zb.set_margin_end(6)
        zf.add(zb)
        for label, cmd in [("🔍+ Zoom In","kCmdZoomTele"),("🔍- Zoom Out","kCmdZoomWide")]:
            b = Gtk.Button(label=label); b.set_size_request(120,45)
            b.connect("button-press-event", lambda w,e,c=cmd: self.start_move(c))
            b.connect("button-release-event", lambda w,e,c=cmd: self.stop_move(c))
            zb.pack_start(b, True, True, 0)

        # -- Focus --
        ff = Gtk.Frame(label=" Focus ")
        right.pack_start(ff, False, False, 0)
        fb = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        fb.set_margin_top(6); fb.set_margin_bottom(6); fb.set_margin_start(6); fb.set_margin_end(6)
        ff.add(fb)
        frow = Gtk.Box(spacing=4)
        fb.pack_start(frow, False, False, 0)
        for label, cmd in [("◀ Near","kCmdFocusNear"),("▶ Far","kCmdFocusFar")]:
            b = Gtk.Button(label=label); b.set_size_request(120,45)
            b.connect("button-press-event", lambda w,e,c=cmd: self.start_move(c))
            b.connect("button-release-event", lambda w,e,c=cmd: self.stop_move(c))
            frow.pack_start(b, True, True, 0)
        frow2 = Gtk.Box(spacing=4)
        fb.pack_start(frow2, False, False, 0)
        for label, cmd in [("Auto Focus","kCmdFocusAuto"),("Manual Focus","kCmdFocusManual")]:
            b = Gtk.Button(label=label)
            b.connect("clicked", lambda w,c=cmd: threading.Thread(target=lambda: self._ptz(c,"kOperateStart",0), daemon=True).start())
            frow2.pack_start(b, True, True, 0)

        # -- Presets --
        prf = Gtk.Frame(label=" Presets ")
        right.pack_start(prf, False, False, 0)
        prb = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        prb.set_margin_top(6); prb.set_margin_bottom(6); prb.set_margin_start(6); prb.set_margin_end(6)
        prf.add(prb)
        nrow = Gtk.Box(spacing=4)
        prb.pack_start(nrow, False, False, 0)
        nrow.pack_start(Gtk.Label(label="Preset #:"), False, False, 0)
        self.preset_spin = Gtk.SpinButton()
        self.preset_spin.set_range(0,255); self.preset_spin.set_increments(1,10); self.preset_spin.set_value(1)
        nrow.pack_start(self.preset_spin, False, False, 0)
        nrow.pack_start(Gtk.Label(label="Name:"), False, False, 4)
        self.preset_name = Gtk.Entry(); self.preset_name.set_width_chars(10)
        nrow.pack_start(self.preset_name, True, True, 0)
        brow = Gtk.Box(spacing=4)
        prb.pack_start(brow, False, False, 0)
        for label, fn in [("💾 Set", self.on_preset_set),("📍 Goto", self.on_preset_goto),("🗑 Delete", self.on_preset_delete)]:
            b = Gtk.Button(label=label); b.connect("clicked", fn); brow.pack_start(b, True, True, 0)
        self.preset_status = Gtk.Label(label="")
        prb.pack_start(self.preset_status, False, False, 0)

        # -- HOME Position --
        hf = Gtk.Frame(label=" HOME Position (Preset #255) ")
        right.pack_start(hf, False, False, 0)
        hb = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        hb.set_margin_top(6); hb.set_margin_bottom(6); hb.set_margin_start(6); hb.set_margin_end(6)
        hf.add(hb)
        self.home_lbl = Gtk.Label()
        self.home_lbl.set_markup("<span foreground='gray'>HOME: unknown</span>")
        self.home_lbl.set_xalign(0)
        hb.pack_start(self.home_lbl, False, False, 0)
        hrow = Gtk.Box(spacing=4)
        hb.pack_start(hrow, False, False, 0)
        btn_set_home = Gtk.Button(label="🏠 Set as HOME")
        btn_set_home.connect("clicked", self.on_set_home)
        hrow.pack_start(btn_set_home, True, True, 0)
        btn_goto_home = Gtk.Button(label="↩ Go to HOME")
        btn_goto_home.connect("clicked", self.on_goto_home)
        hrow.pack_start(btn_goto_home, True, True, 0)

        # -- Scan / Patrol --
        sf = Gtk.Frame(label=" Scan / Patrol ")
        right.pack_start(sf, False, False, 0)
        svb = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        svb.set_margin_top(6); svb.set_margin_bottom(6); svb.set_margin_start(6); svb.set_margin_end(6)
        sf.add(svb)
        # Sweep config
        sr1 = Gtk.Box(spacing=4)
        svb.pack_start(sr1, False, False, 0)
        sr1.pack_start(Gtk.Label(label="Angle:"), False, False, 0)
        self.angle_spin = Gtk.SpinButton()
        self.angle_spin.set_range(10,180); self.angle_spin.set_increments(5,10); self.angle_spin.set_value(60)
        sr1.pack_start(self.angle_spin, False, False, 0)
        sr1.pack_start(Gtk.Label(label="Cycles:"), False, False, 4)
        self.cycles_spin = Gtk.SpinButton()
        self.cycles_spin.set_range(1,50); self.cycles_spin.set_increments(1,5); self.cycles_spin.set_value(3)
        sr1.pack_start(self.cycles_spin, False, False, 0)
        # Patrol config
        sr2 = Gtk.Box(spacing=4)
        svb.pack_start(sr2, False, False, 0)
        sr2.pack_start(Gtk.Label(label="Dir:"), False, False, 0)
        self.dir_combo = Gtk.ComboBoxText()
        self.dir_combo.append_text("Right"); self.dir_combo.append_text("Left"); self.dir_combo.set_active(0)
        sr2.pack_start(self.dir_combo, False, False, 0)
        sr2.pack_start(Gtk.Label(label="Dur(s):"), False, False, 4)
        self.dur_spin = Gtk.SpinButton()
        self.dur_spin.set_range(1,300); self.dur_spin.set_increments(1,10); self.dur_spin.set_value(10)
        sr2.pack_start(self.dur_spin, False, False, 0)
        # Buttons
        sr3 = Gtk.Box(spacing=4)
        svb.pack_start(sr3, False, False, 0)
        self.btn_sweep = Gtk.Button(label="↔ Sweep")
        self.btn_sweep.connect("clicked", self.on_sweep)
        sr3.pack_start(self.btn_sweep, True, True, 0)
        self.btn_patrol = Gtk.Button(label="🔄 Patrol")
        self.btn_patrol.connect("clicked", self.on_patrol)
        sr3.pack_start(self.btn_patrol, True, True, 0)
        self.btn_stop_scan = Gtk.Button(label="⏹ Stop")
        self.btn_stop_scan.connect("clicked", self.on_stop_scan)
        sr3.pack_start(self.btn_stop_scan, True, True, 0)
        self.scan_lbl = Gtk.Label(label="Idle")
        svb.pack_start(self.scan_lbl, False, False, 0)
        self.scan_running = False

        self.win.connect('key-press-event', self.on_key_press)
        self.win.connect('key-release-event', self.on_key_release)
        self.win.show_all()

    def _labeled_entry(self, parent, label, default):
        box = Gtk.Box(spacing=4)
        parent.pack_start(box, False, False, 0)
        l = Gtk.Label(label=label); l.set_width_chars(5); l.set_xalign(0)
        box.pack_start(l, False, False, 0)
        e = Gtk.Entry(); e.set_text(default)
        box.pack_start(e, True, True, 0)
        return e

    # --- Connection ---
    def on_connect(self, w):
        if self.connected:
            self.client.logout(); self.connected = False; self.client = None
            self.btn_conn.set_label("Connect")
            self.status_lbl.set_markup("<span foreground='red'>Disconnected</span>")
            return
        ip = self.ip_entry.get_text().strip()
        user = self.user_entry.get_text().strip()
        pw = self.pass_entry.get_text()
        def do():
            self.client = MTRPCClient(ip, 80)
            ok = self.client.login(user, pw)
            GLib.idle_add(self._conn_done, ok)
        threading.Thread(target=do, daemon=True).start()
        self.status_lbl.set_markup("<span foreground='orange'>Connecting…</span>")

    def _conn_done(self, ok):
        if ok:
            self.connected = True
            self.btn_conn.set_label("Disconnect")
            self.status_lbl.set_markup("<span foreground='green'>✓ Connected</span>")
        else:
            self.status_lbl.set_markup("<span foreground='red'>✗ Failed</span>")

    # --- Move / Zoom / Focus (press-release) ---
    def start_move(self, cmd):
        s = int(self.speed_spin.get_value())
        threading.Thread(target=lambda: self._ptz(cmd,"kOperateStart",s), daemon=True).start()

    def stop_move(self, cmd):
        s = int(self.speed_spin.get_value())
        threading.Thread(target=lambda: self._ptz(cmd,"kOperateStop",s), daemon=True).start()

    # --- Presets ---
    def on_preset_set(self, w):
        n = int(self.preset_spin.get_value()); nm = self.preset_name.get_text().strip()
        def do():
            r = self._ptz_preset("kCmdSetPreset", n, nm)
            GLib.idle_add(self.preset_status.set_text, f"{'✓ Set' if r else '✗ Failed'} #{n}")
        threading.Thread(target=do, daemon=True).start()

    def on_preset_goto(self, w):
        n = int(self.preset_spin.get_value())
        def do():
            for i in range(5):
                self._ptz_preset("kCmdGotoPreset", n); time.sleep(0.8)
            GLib.idle_add(self.preset_status.set_text, f"✓ Goto #{n}")
        threading.Thread(target=do, daemon=True).start()

    def on_preset_delete(self, w):
        n = int(self.preset_spin.get_value())
        def do():
            r = self._ptz_preset("kCmdClearPreset", n)
            GLib.idle_add(self.preset_status.set_text, f"{'✓ Deleted' if r else '✗ Failed'} #{n}")
        threading.Thread(target=do, daemon=True).start()

    # --- HOME Position ---
    def on_set_home(self, w):
        """Save current position as HOME (preset #255)."""
        def do():
            r = self._ptz_preset("kCmdSetPreset", 255, "HOME")
            if r is not None:
                GLib.idle_add(self.home_lbl.set_markup,
                              "<span foreground='green'>✓ HOME set</span>")
            else:
                GLib.idle_add(self.home_lbl.set_markup,
                              "<span foreground='red'>✗ Set failed</span>")
        threading.Thread(target=do, daemon=True).start()

    def on_goto_home(self, w):
        """Move camera to HOME (preset #255)."""
        def do():
            for _ in range(5):
                self._ptz_preset("kCmdGotoPreset", 255)
                time.sleep(0.8)
            GLib.idle_add(self.home_lbl.set_markup,
                          "<span foreground='green'>✓ At HOME</span>")
        threading.Thread(target=do, daemon=True).start()

    # --- Sweep / Patrol ---
    def on_sweep(self, w):
        if self.scan_running: return
        angle = self.angle_spin.get_value()
        cycles = int(self.cycles_spin.get_value())
        spd = int(self.speed_spin.get_value())
        self.scan_running = True
        def do():
            dps = 18.0; half = angle/2; t1 = half/dps; t2 = angle/dps
            for c in range(1, cycles+1):
                if not self.scan_running: break
                GLib.idle_add(self.scan_lbl.set_text, f"Sweep {c}/{cycles}")
                self._ptz("kCmdLeft","kOperateStart",spd); time.sleep(t1)
                self._ptz("kCmdLeft","kOperateStop",spd); time.sleep(0.2)
                if not self.scan_running: break
                self._ptz("kCmdRight","kOperateStart",spd); time.sleep(t2)
                self._ptz("kCmdRight","kOperateStop",spd); time.sleep(0.2)
                if not self.scan_running: break
                self._ptz("kCmdLeft","kOperateStart",spd); time.sleep(t1)
                self._ptz("kCmdLeft","kOperateStop",spd); time.sleep(0.3)
            self.scan_running = False
            GLib.idle_add(self.scan_lbl.set_text, "Idle")
        threading.Thread(target=do, daemon=True).start()

    def on_patrol(self, w):
        if self.scan_running: return
        d = "kCmdRight" if self.dir_combo.get_active()==0 else "kCmdLeft"
        spd = int(self.speed_spin.get_value())
        dur = self.dur_spin.get_value()
        self.scan_running = True
        def do():
            GLib.idle_add(self.scan_lbl.set_text, "Patrol…")
            self._ptz(d,"kOperateStart",spd); elapsed=0
            while elapsed < dur and self.scan_running:
                w2 = min(5, dur-elapsed); time.sleep(w2); elapsed+=w2
                if self.scan_running and elapsed<dur: self._ptz(d,"kOperateStart",spd)
            self._ptz(d,"kOperateStop",spd)
            self.scan_running = False
            GLib.idle_add(self.scan_lbl.set_text, "Idle")
        threading.Thread(target=do, daemon=True).start()

    def on_stop_scan(self, w):
        self.scan_running = False
        for cmd in ["kCmdLeft","kCmdRight"]: self._ptz(cmd,"kOperateStop",2)

    # --- Video Stream ---
    def on_toggle_stream(self, w):
        if self.video_running:
            self.video_running = False; self.btn_stream.set_label("▶ Start Stream")
            self.stream_lbl.set_text("Stream: Off"); return
        ip = self.ip_entry.get_text().strip()
        user = self.user_entry.get_text().strip()
        pw = self.pass_entry.get_text()
        url = os.environ.get("RTSP_URL", "").strip()
        if not url:
            url = build_rtsp_url(
                ip,
                user=user,
                password=pw,
                path=os.environ.get("CAMERA_RTSP_PATH", "/h265/ch1/main/av_stream"),
            )
        if not url:
            self.stream_lbl.set_text("Stream: Missing CAMERA_HOST/RTSP_URL")
            return
        self.video_running = True
        self.btn_stream.set_label("⏹ Stop Stream")
        self.stream_lbl.set_text("Stream: Connecting…")
        def cap_loop():
            source = VideoSource(
                rtsp_url=url,
                reconnect_delay=float(os.environ.get("RECONNECT_DELAY", "1.0")),
            )
            if not source.open():
                GLib.idle_add(self.stream_lbl.set_text, "Stream: Failed")
                self.video_running = False; return
            GLib.idle_add(self.stream_lbl.set_text, "Stream: Live")
            overlay = self._get_attendance_overlay()
            while self.video_running:
                ret, frame = source.read()
                if not ret: time.sleep(0.5); continue
                self._cur_frame_size = (frame.shape[1], frame.shape[0])
                if overlay is not None:
                    try:
                        frame = overlay.process(frame)
                    except Exception as exc:
                        GLib.idle_add(
                            self.attendance_lbl.set_text,
                            f"Attendance: Error ({exc})",
                        )
                        overlay = None
                frame = cv2.resize(frame, (800,450))
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h,w,c = frame_rgb.shape
                pb = GdkPixbuf.Pixbuf.new_from_data(frame_rgb.tobytes(), GdkPixbuf.Colorspace.RGB, False, 8, w, h, w*c)
                GLib.idle_add(self.img.set_from_pixbuf, pb)
            source.release()
            GLib.idle_add(self.stream_lbl.set_text, "Stream: Off")
        self._cur_frame_size = (800,450)
        threading.Thread(target=cap_loop, daemon=True).start()

    def _get_attendance_overlay(self):
        if self.attendance_overlay is not None:
            return self.attendance_overlay
        if AttendanceOverlay is None:
            GLib.idle_add(
                self.attendance_lbl.set_text,
                f"Attendance: Import failed ({ATTENDANCE_IMPORT_ERROR})",
            )
            return None

        GLib.idle_add(self.attendance_lbl.set_text, "Attendance: Loading models...")
        try:
            self.attendance_overlay = AttendanceOverlay()
        except Exception as exc:
            GLib.idle_add(self.attendance_lbl.set_text, f"Attendance: Failed ({exc})")
            return None

        GLib.idle_add(self.attendance_lbl.set_text, "Attendance: Live")
        return self.attendance_overlay

    # --- Click-to-Aim ---
    def on_video_click(self, widget, event):
        if not self.connected or not self.video_running: return
        fw, fh = 800, 450
        dx = event.x - fw/2; dy = event.y - fh/2
        dp = (dx/fw)*HFOV; dt = (dy/fh)*VFOV
        if abs(dp)<1 and abs(dt)<1: return
        spd = int(self.speed_spin.get_value())
        def do():
            if abs(dp)>=1:
                c = "kCmdRight" if dp>0 else "kCmdLeft"
                self._ptz(c,"kOperateStart",spd+1); time.sleep(abs(dp)/PAN_DPS)
                self._ptz(c,"kOperateStop",spd+1); time.sleep(0.2)
            if abs(dt)>=1:
                c = "kCmdDown" if dt>0 else "kCmdUp"
                self._ptz(c,"kOperateStart",spd+1); time.sleep(abs(dt)/TILT_DPS)
                self._ptz(c,"kOperateStop",spd+1); time.sleep(0.2)
            self._ptz("kCmdZoomTele","kOperateStart",5); time.sleep(1.5)
            self._ptz("kCmdZoomTele","kOperateStop",5)
        threading.Thread(target=do, daemon=True).start()

    # --- Keyboard ---
    def on_key_press(self, w, event):
        k = Gdk.keyval_name(event.keyval)
        m = {"Up":"kCmdUp","Down":"kCmdDown","Left":"kCmdLeft","Right":"kCmdRight",
             "plus":"kCmdZoomTele","minus":"kCmdZoomWide"}
        if k in m: self.start_move(m[k])

    def on_key_release(self, w, event):
        k = Gdk.keyval_name(event.keyval)
        m = {"Up":"kCmdUp","Down":"kCmdDown","Left":"kCmdLeft","Right":"kCmdRight",
             "plus":"kCmdZoomTele","minus":"kCmdZoomWide"}
        if k in m: self.stop_move(m[k])

    def on_quit(self, w):
        self.video_running = False; self.scan_running = False
        if self.connected and self.client: self.client.logout()
        Gtk.main_quit()

    def run(self):
        Gtk.main()

if __name__ == "__main__":
    import signal
    signal.signal(signal.SIGINT, lambda s,f: Gtk.main_quit())
    PTZController().run()
