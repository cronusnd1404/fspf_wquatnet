#!/usr/bin/env python3
"""
Camera Universal (Pure GStreamer) - HW-Accelerated RTSP Streaming
=================================================================
- NVDEC hardware decode (nvh264dec / nvh265dec) — GPU only
- CUDA-accelerated scale + color convert per stream
- Auto-detect H264 vs H265 from URL pattern
- Auto grid layout + single-camera bypass
- FPS monitoring

Pipeline (PC NVIDIA):
  rtspsrc → depay → parse → queue → nvh26xdec → cudaconvertscale
  → (CUDA,RGBA,WxH) → cudadownload → videoconvert → compositor → sink

Pipeline (Jetson):
  rtspsrc → depay → parse → queue → nvv4l2decoder → nvvidconv → (NVMM,RGBA,WxH) → nvcompositor → sink
"""

import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
import math
import os
import time
import threading
import sys
import signal
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
WQUATNET_DIR = REPO_DIR / "wquatnet_ada"
if str(WQUATNET_DIR) not in sys.path:
    sys.path.insert(0, str(WQUATNET_DIR))

from src.camera_config import camera_list_from_env

# ============================================================
# CONFIG
# ============================================================
CAMERA_LIST = camera_list_from_env()

TARGET_WIDTH = 1920
TARGET_HEIGHT = 1080
LATENCY = 100           # ms
USE_TCP = True
SHOW_DISPLAY = True


# ============================================================
# PLUGIN DETECTION — GPU-only
# ============================================================

def _has(name):
    """Check if a GStreamer element factory exists."""
    return Gst.ElementFactory.find(name) is not None


def detect_codec_from_url(url):
    """Detect H264/H265 from RTSP URL pattern."""
    url_lower = url.lower()
    if "h264" in url_lower or "264" in url_lower:
        return "h264"
    # Default to H265 for most modern cameras
    return "h265"


def detect_plugins():
    """
    Probe GPU plugins. Raise if no hardware decoder found.
    Jetson NVMM:  nvv4l2decoder + nvvidconv + nvcompositor
    PC NVIDIA:    nvh26xdec + cudaconvertscale + cudadownload
    """
    is_jetson = _has("nvv4l2decoder") and _has("nvvidconv")

    if is_jetson:
        h265_dec = "nvv4l2decoder"
        h264_dec = "nvv4l2decoder"
        compositor = "nvcompositor" if _has("nvcompositor") else "compositor"
        display_sink = "fpsdisplaysink" if _has("fpsdisplaysink") else "nv3dsink" if _has("nv3dsink") else "autovideosink"
        use_nvmm = True
        use_cuda = False
    elif _has("nvh265dec") and _has("nvh264dec"):
        h265_dec = "nvh265dec"
        h264_dec = "nvh264dec"
        use_cuda = _has("cudaconvertscale") and _has("cudadownload")
        compositor = "compositor"
        display_sink = "fpsdisplaysink" if _has("fpsdisplaysink") else "autovideosink"
        use_nvmm = False
    else:
        raise RuntimeError(
            "❌ No NVDEC hardware decoder found!\n"
            "   Need: nvh265dec + nvh264dec (PC) or nvv4l2decoder + nvvidconv (Jetson)"
        )

    plugins = {
        'h265_dec': h265_dec, 'h264_dec': h264_dec,
        'compositor': compositor, 'display_sink': display_sink,
        'use_nvmm': use_nvmm, 'use_cuda': use_cuda, 'is_jetson': is_jetson,
    }

    platform = "Jetson (NVMM)" if is_jetson else f"PC NVIDIA ({'CUDA' if use_cuda else 'system'})"
    print(f"🔍 Plugin scan — {platform}")
    print(f"   H265: {h265_dec} | H264: {h264_dec}")
    print(f"   CUDA: {'✅' if use_cuda else '❌'} | Compositor: {compositor}")

    return plugins


# ============================================================
# AUTO GRID
# ============================================================

def calculate_grid(num_cameras, target_w=1920, target_h=1080):
    """Auto-calculate optimal grid layout. Cell dims always even."""
    if num_cameras <= 1:
        return 1, 1, target_w & ~1, target_h & ~1

    target_aspect = target_w / target_h
    best_cols, best_score = 1, float('inf')

    for cols in range(1, num_cameras + 1):
        rows = math.ceil(num_cameras / cols)
        cell_aspect = (target_w / cols) / (target_h / rows)
        score = abs(cell_aspect - target_aspect) / target_aspect + \
                (cols * rows - num_cameras) / num_cameras * 0.5
        if score < best_score:
            best_score, best_cols = score, cols

    best_rows = math.ceil(num_cameras / best_cols)
    return best_cols, best_rows, (target_w // best_cols) & ~1, (target_h // best_rows) & ~1


# ============================================================
# PIPELINE
# ============================================================

class CameraGridPipeline:
    """
    Pure GStreamer pipeline with static element construction.
    All elements built at init → rtspsrc pad-added only links to pre-built depay.
    """

    def __init__(self, cameras, plugins, grid_cols, grid_rows,
                 cell_w, cell_h, target_w, target_h,
                 latency_ms, use_tcp, show_display):
        self.cameras = cameras
        self.plugins = plugins
        self.grid_cols = grid_cols
        self.grid_rows = grid_rows
        self.cell_w = cell_w
        self.cell_h = cell_h
        self.target_w = target_w
        self.target_h = target_h
        self.latency_ms = latency_ms
        self.protocol = "tcp" if use_tcp else "udp"
        self.show_display = show_display

        self.pipeline = None
        self.loop = None
        self.running = False
        self.single_cam = len(cameras) == 1

        # FPS tracking
        self.frame_counts = {}
        self.fps_values = {}
        self.fps_lock = threading.Lock()
        self.fps_start = time.time()

    # ---------- Helpers ----------

    def _make(self, factory, name):
        elem = Gst.ElementFactory.make(factory, name)
        if not elem:
            raise RuntimeError(f"Cannot create: {factory} ({name})")
        return elem

    def _try_set(self, elem, prop, val):
        try:
            elem.set_property(prop, val)
        except TypeError:
            pass

    def _request_pad(self, compositor, idx):
        try:
            return compositor.request_pad_simple(f"sink_{idx}")
        except AttributeError:
            return compositor.get_request_pad(f"sink_{idx}")
    def _make_display_sink(self, name):
        """Create display sink — use autovideosink directly.
        Note: fpsdisplaysink breaks caps negotiation with compositor + CUDA,
        causing 'Internal data stream error'. FPS is tracked via pad probes.
        """
        sink = self._make("autovideosink", name)
        sink.set_property("sync", False)
        return sink

    # ---------- Build ----------

    def build(self):
        """Build complete static pipeline."""
        self.pipeline = Gst.Pipeline.new("camera-grid")

        if self.single_cam:
            return self._build_single_cam()
        else:
            return self._build_grid()

    def _build_decode_chain(self, idx, codec, target_w, target_h):
        """
        Build static decode chain. Returns (depay, last_element).
        All elements added to self.pipeline.

        Verified pipeline:
          depay → parse → queue → decoder → cudaconvertscale
          → (CUDA,RGBA,WxH) → cudadownload → videoconvert
        """
        plugins = self.plugins
        is_h265 = (codec == "h265")

        # Depay + Parse
        if is_h265:
            depay = self._make("rtph265depay", f"depay_{idx}")
            parse = self._make("h265parse", f"parse_{idx}")
            decoder = self._make(plugins['h265_dec'], f"dec_{idx}")
        else:
            depay = self._make("rtph264depay", f"depay_{idx}")
            parse = self._make("h264parse", f"parse_{idx}")
            decoder = self._make(plugins['h264_dec'], f"dec_{idx}")

        # Decoder tuning
        if plugins['is_jetson']:
            self._try_set(decoder, "enable-max-performance", True)
            self._try_set(decoder, "disable-dpb", True)
        else:
            self._try_set(decoder, "num-output-surfaces", 2)

        # Queue (drop old frames)
        queue = self._make("queue", f"q_{idx}")
        queue.set_property("max-size-buffers", 1)
        queue.set_property("max-size-bytes", 0)
        queue.set_property("max-size-time", 0)
        queue.set_property("leaky", 2)

        # Output caps
        caps = self._make("capsfilter", f"caps_{idx}")

        # Build element list and add to pipeline
        elems = [depay, parse, queue, decoder]

        if plugins['use_cuda']:
            # Single cudaconvertscale replaces cudaconvert + cudascale
            convscale = self._make("cudaconvertscale", f"convscale_{idx}")
            ccaps = self._make("capsfilter", f"ccaps_{idx}")
            ccaps.set_property("caps", Gst.Caps.from_string(
                f"video/x-raw(memory:CUDAMemory),format=RGBA,"
                f"width={target_w},height={target_h}"))
            dl = self._make("cudadownload", f"dl_{idx}")
            vconv = self._make("videoconvert", f"vconv_{idx}")
            vconv_caps = self._make("capsfilter", f"vconv_caps_{idx}")
            vconv_caps.set_property("caps", Gst.Caps.from_string(
                "video/x-raw,format=RGBA"))
            elems.extend([convscale, ccaps, dl, vconv, vconv_caps])

        elif plugins['use_nvmm']:
            conv = self._make("nvvidconv", f"conv_{idx}")
            caps.set_property("caps", Gst.Caps.from_string(
                f"video/x-raw(memory:NVMM),format=RGBA,"
                f"width={target_w},height={target_h}"))
            elems.extend([conv, caps])

        else:
            conv = self._make("videoconvert", f"conv_{idx}")
            scale = self._make("videoscale", f"scale_{idx}")
            caps.set_property("caps", Gst.Caps.from_string(
                f"video/x-raw,format=RGBA,width={target_w},height={target_h}"))
            elems.extend([conv, scale, caps])

        for elem in elems:
            self.pipeline.add(elem)

        # Link: depay → parse → queue → decoder → ...
        depay.link(parse)
        parse.link(queue)
        queue.link(decoder)

        if plugins['use_cuda']:
            decoder.link(convscale)
            convscale.link(ccaps)
            ccaps.link(dl)
            dl.link(vconv)
            vconv.link(vconv_caps)
            last_elem = vconv_caps
        elif plugins['use_nvmm']:
            dec_caps = Gst.Caps.from_string("video/x-raw(memory:NVMM),format=NV12")
            decoder.link_filtered(conv, dec_caps)
            conv.link(caps)
            last_elem = caps
        else:
            decoder.link(conv)
            conv.link(scale)
            scale.link(caps)
            last_elem = caps

        codec_label = "H265" if is_h265 else "H264"
        dec_name = plugins['h265_dec'] if is_h265 else plugins['h264_dec']
        mode = 'CUDA' if plugins['use_cuda'] else 'NVMM' if plugins['use_nvmm'] else 'CPU'
        print(f"  🎬 [{idx+1:2d}] {codec_label} → {dec_name} ({mode})")

        # Install FPS probe on last element's src pad
        src_pad = last_elem.get_static_pad("src")
        if src_pad:
            src_pad.add_probe(Gst.PadProbeType.BUFFER, self._fps_probe, idx)

        return depay, last_elem

    def _build_single_cam(self):
        """Single camera bypass: src → decode chain → queue → sink."""
        cam = self.cameras[0]
        codec = detect_codec_from_url(cam['url'])

        src = self._make("rtspsrc", "src_0")
        self._configure_rtspsrc(src, cam['url'])
        self.pipeline.add(src)

        depay, caps_elem = self._build_decode_chain(
            0, codec, self.target_w, self.target_h)

        queue_out = self._make("queue", "q_out")
        queue_out.set_property("max-size-buffers", 2)
        queue_out.set_property("leaky", 2)
        self.pipeline.add(queue_out)

        # videoconvert: decode chain outputs RGBA, display sinks need BGRx/I420
        vconv_out = self._make("videoconvert", "vconv_out")
        self.pipeline.add(vconv_out)

        if self.show_display:
            sink = self._make_display_sink("sink")
        else:
            sink = self._make("fakesink", "sink")
            sink.set_property("sync", False)
        self.pipeline.add(sink)

        # Static links: caps → queue → videoconvert → sink
        caps_elem.link(queue_out)
        queue_out.link(vconv_out)
        vconv_out.link(sink)

        # Dynamic: rtspsrc pad → depay (only link)
        src.connect("pad-added", self._on_pad_added, depay)

        self.frame_counts[0] = 0
        self.fps_values[0] = 0.0
        print(f"  📷 [ 1] {cam['name']:12s} → single-cam {self.target_w}×{self.target_h}")
        return True

    def _build_grid(self):
        """Multi-camera: sources → compositor → display."""
        compositor = self._make(self.plugins['compositor'], "comp")
        self._try_set(compositor, "background", 0)
        self.pipeline.add(compositor)

        # Output chain
        queue_out = self._make("queue", "q_out")
        queue_out.set_property("max-size-buffers", 2)
        queue_out.set_property("leaky", 2)
        self.pipeline.add(queue_out)

        comp_is_nv = self.plugins['compositor'] == 'nvcompositor'
        if comp_is_nv:
            conv_out = self._make("nvvidconv", "conv_out")
            self.pipeline.add(conv_out)
            comp_caps = Gst.Caps.from_string(
                f"video/x-raw(memory:NVMM),format=RGBA,"
                f"width={self.target_w},height={self.target_h}")
            compositor.link_filtered(conv_out, comp_caps)
            conv_out.link(queue_out)
        else:
            compositor.link(queue_out)

        # videoconvert: compositor outputs RGBA, display sinks need BGRx/I420
        vconv_out = self._make("videoconvert", "vconv_out")
        self.pipeline.add(vconv_out)

        if self.show_display:
            sink = self._make_display_sink("sink")
        else:
            sink = self._make("fakesink", "sink")
            sink.set_property("sync", False)
        self.pipeline.add(sink)
        queue_out.link(vconv_out)
        vconv_out.link(sink)

        # Add cameras
        ok = 0
        for idx, cam in enumerate(self.cameras):
            try:
                self._add_camera(idx, cam, compositor)
                ok += 1
            except Exception as e:
                print(f"  ⚠️  {cam['name']}: {e}")
            time.sleep(0.05)

        print(f"\n✅ Cameras: {ok}/{len(self.cameras)}")
        return ok > 0

    def _configure_rtspsrc(self, src, url):
        """Configure rtspsrc with hardened settings."""
        src.set_property("location", url)
        src.set_property("latency", self.latency_ms)
        src.set_property("protocols", self.protocol)
        src.set_property("timeout", 5000000)
        src.set_property("tcp-timeout", 3000000)
        src.set_property("retry", 3)
        src.set_property("ntp-sync", False)

    def _add_camera(self, idx, cam, compositor):
        """Add one camera: src + static decode chain → compositor pad."""
        row, col = idx // self.grid_cols, idx % self.grid_cols
        xpos, ypos = col * self.cell_w, row * self.cell_h
        codec = detect_codec_from_url(cam['url'])

        src = self._make("rtspsrc", f"src_{idx}")
        self._configure_rtspsrc(src, cam['url'])
        self.pipeline.add(src)

        depay, caps_elem = self._build_decode_chain(
            idx, codec, self.cell_w, self.cell_h)

        # Link to compositor pad
        comp_pad = self._request_pad(compositor, idx)
        comp_pad.set_property("xpos", xpos)
        comp_pad.set_property("ypos", ypos)
        comp_pad.set_property("width", self.cell_w)
        comp_pad.set_property("height", self.cell_h)
        caps_elem.get_static_pad("src").link(comp_pad)

        # Dynamic: rtspsrc pad → depay
        src.connect("pad-added", self._on_pad_added, depay)

        self.frame_counts[idx] = 0
        self.fps_values[idx] = 0.0
        print(f"  📷 [{idx+1:2d}] {cam['name']:12s} → grid[{row},{col}] "
              f"pos({xpos},{ypos}) {self.cell_w}×{self.cell_h}")

    # ---------- Callbacks ----------

    def _on_pad_added(self, element, pad, depay):
        """Link rtspsrc video pad → pre-built depay element."""
        caps = pad.get_current_caps()
        if not caps:
            caps = pad.query_caps(None)
        if not caps or caps.get_size() == 0:
            return

        struct = caps.get_structure(0)
        name = struct.get_name()

        # Only link video RTP pads
        if "application/x-rtp" not in name:
            return
        media = struct.get_string("media")
        if media and media != "video":
            return

        sink_pad = depay.get_static_pad("sink")
        if sink_pad and not sink_pad.is_linked():
            pad.link(sink_pad)

    def _on_bus_message(self, bus, msg):
        """Handle GStreamer bus messages."""
        t = msg.type
        if t == Gst.MessageType.EOS:
            print("📛 End of stream")
            self.stop()
        elif t == Gst.MessageType.ERROR:
            err, debug = msg.parse_error()
            src_name = msg.src.get_name() if msg.src else "?"
            # Window closed → sink error → stop pipeline
            if "sink" in src_name or "output-window" in str(debug).lower():
                print("🪟 Window closed")
                self.stop()
            else:
                print(f"❌ [{src_name}] {err}")
        elif t == Gst.MessageType.WARNING:
            err, _ = msg.parse_warning()
            src_name = msg.src.get_name() if msg.src else "?"
            print(f"⚠️  [{src_name}] {err}")
        elif t == Gst.MessageType.ELEMENT:
            struct = msg.get_structure()
            if struct and struct.get_name() == "GstNavigationMessage":
                nav_type = struct.get_string("type")
                if nav_type == "event":
                    event = struct.get_value("event")
                    if event and event.get_structure().get_name() == "application/x-gst-navigation":
                        nav_event = event.get_structure().get_string("event")
                        if nav_event == "key-press":
                            key = event.get_structure().get_string("key")
                            if key in ("q", "Q", "Escape"):
                                print(f"🪟 Key '{key}' pressed — stopping")
                                self.stop()

    # ---------- FPS ----------

    def _fps_probe(self, pad, info, idx):
        """Pad probe callback to count frames."""
        with self.fps_lock:
            self.frame_counts[idx] = self.frame_counts.get(idx, 0) + 1
        return Gst.PadProbeReturn.OK

    def _print_fps(self):
        """Periodic FPS report."""
        if not self.running:
            return False

        now = time.time()
        elapsed = now - self.fps_start
        if elapsed < 1.0:
            return True

        with self.fps_lock:
            fps_strs = []
            for idx in sorted(self.frame_counts.keys()):
                fps = self.frame_counts[idx] / elapsed
                self.fps_values[idx] = fps
                name = self.cameras[idx]['name'] if idx < len(self.cameras) else f"cam_{idx}"
                fps_strs.append(f"{name}:{fps:.1f}")
                self.frame_counts[idx] = 0
            self.fps_start = now

        if fps_strs:
            avg = sum(self.fps_values.values()) / max(len(self.fps_values), 1)
            print(f"📊 FPS | {' | '.join(fps_strs)} | avg:{avg:.1f}")

        return True

    # ---------- Start / Stop ----------

    def start(self):
        """Start pipeline + GLib main loop."""
        if not self.build():
            return False

        print("\n🎬 Starting pipeline...")

        ret = self.pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            print("❌ Pipeline failed to start")
            return False

        self.running = True

        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self._on_bus_message)

        GLib.timeout_add_seconds(3, self._print_fps)

        self.loop = GLib.MainLoop()
        self.loop_thread = threading.Thread(target=self.loop.run, daemon=True)
        self.loop_thread.start()

        print("✅ Pipeline running!")
        return True

    def stop(self):
        """Stop pipeline."""
        if not self.running:
            return
        print("\n🛑 Stopping pipeline...")
        self.running = False
        if self.pipeline:
            self.pipeline.set_state(Gst.State.NULL)
        if self.loop and self.loop.is_running():
            self.loop.quit()
        print("✅ Stopped")


# ============================================================
# MAIN
# ============================================================

def main():
    Gst.init(None)

    plugins = detect_plugins()

    num_cams = len(CAMERA_LIST)
    if num_cams == 0:
        print("❌ CAMERA_LIST empty!")
        return

    cols, rows, cell_w, cell_h = calculate_grid(num_cams, TARGET_WIDTH, TARGET_HEIGHT)
    grid_w, grid_h = cols * cell_w, rows * cell_h

    print(f"\n{'='*55}")
    print(f"  🚀 Camera Universal (HW-Accelerated)")
    print(f"{'='*55}")
    print(f"  🎮 H265: {plugins['h265_dec']} | H264: {plugins['h264_dec']}")
    print(f"  🧩 Compositor:  {plugins['compositor']}")
    print(f"  📡 Protocol:    {'TCP' if USE_TCP else 'UDP'} | Latency: {LATENCY}ms")
    print(f"  📷 Cameras:     {num_cams}")
    if num_cams == 1:
        print(f"  🎯 Mode:        Single-cam bypass")
    else:
        print(f"  📺 Grid:        {rows}×{cols} | Cell: {cell_w}×{cell_h}")
    print(f"  🖥️  Output:      {grid_w}×{grid_h}")
    print(f"{'='*55}\n")

    pipe = CameraGridPipeline(
        cameras=CAMERA_LIST, plugins=plugins,
        grid_cols=cols, grid_rows=rows,
        cell_w=cell_w, cell_h=cell_h,
        target_w=grid_w, target_h=grid_h,
        latency_ms=LATENCY, use_tcp=USE_TCP,
        show_display=SHOW_DISPLAY,
    )

    if not pipe.start():
        print("❌ Failed to start pipeline")
        return

    def on_signal(sig, frame):
        pipe.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    print("▶️  Running... Press Ctrl+C to stop\n")

    try:
        while pipe.running:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        pipe.stop()


if __name__ == "__main__":
    main()
