"""Flask dashboard application for face recognition and attendance tracking.

Supports All-in-One local execution and distributed client-proxy mode.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from flask import Flask, Response, jsonify, redirect, render_template, request, url_for

# Add parent path to import src modules
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests
from webapp import data_access
from webapp.remote_data_access import RemoteDataAccess
from webapp.runner import LivePipelineRunner
from src.paths import PROJECT_DIR, REFERENCE_FACES_DIR
from src.attendance_pipeline import AttendanceConfig
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Global variables
client_mode = False
remote_db = None
runner = None
jetson_host = None
jetson_port = 8000
api_token = os.environ.get("API_TOKEN")
cli_camera_index = None
cli_rtsp_url = None


@app.route("/")
def index():
    """Serve the dashboard UI page."""
    return render_template("index.html", client_mode=client_mode, jetson_host=jetson_host)


@app.route("/api/status", methods=["GET"])
def api_status():
    """Get overall pipeline status (local or remote)."""
    if client_mode:
        summary = remote_db.event_summary()
        try:
            url = f"http://{jetson_host}:{jetson_port}/api/status"
            headers = {"Authorization": f"Bearer {api_token}"} if api_token else {}
            r = requests.get(url, headers=headers, timeout=2.0)
            if r.status_code == 200:
                data = r.json()
                return jsonify(data)
        except Exception as e:
            return jsonify({
                "live": False,
                "status": f"Failed to connect to Jetson Edge: {e}",
                "fps": 0.0,
                "camera": None,
                "recognizer": "unknown",
                "event_counts": summary
            })
    else:
        status = runner.get_status() if runner else {"live": False, "status": "Not initialized"}
        return jsonify(status)


@app.route("/api/config/apply", methods=["POST"])
def api_config_apply():
    """Apply configurations (local or proxy to remote)."""
    data = request.get_json() or {}
    if client_mode:
        try:
            url = f"http://{jetson_host}:{jetson_port}/api/config/apply"
            headers = {"Authorization": f"Bearer {api_token}"} if api_token else {}
            r = requests.post(url, json=data, headers=headers, timeout=2.0)
            return (r.text, r.status_code, r.headers.items())
        except Exception as e:
            return jsonify({"error": f"Failed to proxy to Jetson: {e}"}), 502
    else:
        if runner:
            runner.update_config(data)
            return jsonify({"status": "applied", "config": data})
        return jsonify({"error": "Runner is not initialized"}), 400


@app.route("/api/pipeline/control", methods=["POST"])
def api_pipeline_control():
    """Control pipeline execution (local or proxy to remote)."""
    data = request.get_json() or {}
    if client_mode:
        try:
            url = f"http://{jetson_host}:{jetson_port}/api/pipeline/control"
            headers = {"Authorization": f"Bearer {api_token}"} if api_token else {}
            r = requests.post(url, json=data, headers=headers, timeout=3.0)
            return (r.text, r.status_code, r.headers.items())
        except Exception as e:
            return jsonify({"error": f"Failed to proxy to Jetson: {e}"}), 502
    else:
        if not runner:
            return jsonify({"error": "Runner is not initialized"}), 400
        command = data.get("command")
        if command == "start":
            success = runner.start(camera_index=cli_camera_index, rtsp_url=cli_rtsp_url)
            return jsonify({"status": "started" if success else "failed"})
        elif command == "stop":
            runner.stop()
            return jsonify({"status": "stopped"})
        elif command == "restart":
            runner.stop()
            success = runner.start(camera_index=cli_camera_index, rtsp_url=cli_rtsp_url)
            return jsonify({"status": "restarted" if success else "failed"})
        else:
            return jsonify({"error": f"Unknown command: {command}"}), 400


@app.route("/api/rebuild", methods=["POST"])
def api_rebuild():
    """Trigger facial database build (local or proxy)."""
    if client_mode:
        try:
            url = f"http://{jetson_host}:{jetson_port}/api/rebuild"
            headers = {"Authorization": f"Bearer {api_token}"} if api_token else {}
            r = requests.post(url, headers=headers, timeout=3.0)
            return (r.text, r.status_code, r.headers.items())
        except Exception as e:
            return jsonify({"error": f"Failed to proxy to Jetson: {e}"}), 502
    else:
        try:
            interpreter = sys.executable or "python3"
            script_path = str(PROJECT_DIR / "register_faces.py")
            subprocess.Popen([interpreter, script_path, "--recognizer", "fspf_finetune"])
            return jsonify({"status": "rebuilding"})
        except Exception as e:
            return jsonify({"error": f"Failed to start rebuilding: {e}"}), 500


@app.route("/api/persons", methods=["GET"])
def api_persons():
    """Get list of registered persons."""
    if client_mode:
        return jsonify(remote_db.list_persons())
    else:
        return jsonify(data_access.list_persons())


@app.route("/api/persons/add", methods=["POST"])
def api_persons_add():
    """Add a new registered person (saves image and rebuilds db)."""
    person_id = request.form.get("person_id")
    if not person_id:
        return jsonify({"error": "person_id is required"}), 400
    if "image" not in request.files:
        return jsonify({"error": "image file is required"}), 400
        
    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "empty filename"}), 400

    if client_mode:
        # Proxy file upload to Jetson Edge Service
        try:
            url = f"http://{jetson_host}:{jetson_port}/api/persons/add"
            headers = {"Authorization": f"Bearer {api_token}"} if api_token else {}
            
            # Re-read file stream to send
            files = {"image": (file.filename, file.stream, file.mimetype)}
            data = {"person_id": person_id}
            r = requests.post(url, data=data, files=files, headers=headers, timeout=10.0)
            return (r.text, r.status_code, r.headers.items())
        except Exception as e:
            return jsonify({"error": f"Failed to upload to Jetson: {e}"}), 502
    else:
        safe_pid = secure_filename(person_id)
        target_dir = REFERENCE_FACES_DIR / safe_pid
        target_dir.mkdir(parents=True, exist_ok=True)
        
        filename = secure_filename(file.filename)
        dest_path = target_dir / filename
        file.save(str(dest_path))
        
        # Trigger register_faces.py in background
        interpreter = sys.executable or "python3"
        script_path = str(PROJECT_DIR / "register_faces.py")
        subprocess.Popen([interpreter, script_path, "--recognizer", "fspf_finetune"])
        
        return jsonify({"status": "added", "person_id": person_id, "file_saved": filename})


@app.route("/api/events", methods=["GET"])
def api_events():
    """Get log of attendance events."""
    limit = int(request.args.get("limit", 50))
    decision = request.args.get("decision", "all")
    if client_mode:
        return jsonify(remote_db.read_events(limit=limit, decision=decision))
    else:
        return jsonify(data_access.read_events(limit=limit, decision=decision))


@app.route("/api/ptz", methods=["POST"])
def api_ptz():
    """PTZ control proxy or local subprocess call."""
    data = request.get_json() or {}
    if client_mode:
        try:
            url = f"http://{jetson_host}:{jetson_port}/api/ptz"
            headers = {"Authorization": f"Bearer {api_token}"} if api_token else {}
            r = requests.post(url, json=data, headers=headers, timeout=5.0)
            return (r.text, r.status_code, r.headers.items())
        except Exception as e:
            return jsonify({"error": f"Failed to proxy to Jetson: {e}"}), 502
    else:
        # Run local PTZ scripts inside workspace
        ptz_dir = PROJECT_DIR.parent / "cam_controller" / "PTZ"
        if not ptz_dir.exists():
            return jsonify({"error": "cam_controller/PTZ directory not found"}), 404
            
        action = data.get("action")
        speed = int(data.get("speed", 2))
        duration = float(data.get("duration", 0.5))
        interpreter = sys.executable or "python3"
        
        try:
            if action in ["up", "down", "left", "right"]:
                script = ptz_dir / "ptz_move.py"
                cmd_args = [interpreter, str(script), "--direction", action, "--speed", str(speed), "--duration", str(duration)]
            elif action in ["in", "out"]:
                script = ptz_dir / "ptz_zoom.py"
                cmd_args = [interpreter, str(script), "--action", action, "--speed", str(speed), "--duration", str(duration)]
            elif action in ["near", "far"]:
                script = ptz_dir / "ptz_focus.py"
                cmd_args = [interpreter, str(script), "--action", action, "--speed", str(speed), "--duration", str(duration)]
            elif action == "auto":
                script = ptz_dir / "ptz_focus.py"
                cmd_args = [interpreter, str(script), "--auto"]
            elif action == "manual":
                script = ptz_dir / "ptz_focus.py"
                cmd_args = [interpreter, str(script), "--manual"]
            else:
                return jsonify({"error": f"Invalid PTZ action: {action}"}), 400
                
            subprocess.Popen(cmd_args, cwd=str(ptz_dir))
            return jsonify({"status": "executing", "action": action})
        except Exception as e:
            return jsonify({"error": f"Failed to execute PTZ: {e}"}), 500


@app.route("/video_feed")
def video_feed():
    """Stream camera output."""
    if client_mode:
        # Proxies stream from Jetson
        def stream_proxy():
            url = f"http://{jetson_host}:{jetson_port}/video_feed"
            params = {}
            if api_token:
                params["token"] = api_token
            try:
                r = requests.get(url, params=params, stream=True, timeout=5.0)
                for chunk in r.iter_content(chunk_size=4096):
                    yield chunk
            except Exception as e:
                # Return placeholder empty bytes
                pass
        return Response(stream_proxy(), mimetype="multipart/x-mixed-replace; boundary=frame")
    else:
        # Stream locally
        def mjpeg_generator():
            while True:
                if not runner or not runner.running:
                    black_frame_path = PROJECT_DIR / "webapp" / "templates" / "idle.jpg"
                    if black_frame_path.exists():
                        frame_bytes = black_frame_path.read_bytes()
                    else:
                        frame_bytes = b""
                    if frame_bytes:
                        yield (b"--frame\r\n"
                               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
                    import time
                    time.sleep(1.0)
                    continue
                frame_bytes = runner.get_jpeg_frame()
                if frame_bytes is None:
                    import time
                    time.sleep(0.03)
                    continue
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
        return Response(mjpeg_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")


def main():
    global client_mode, remote_db, runner, jetson_host, jetson_port
    
    parser = argparse.ArgumentParser(description="Webapp Attendance Dashboard")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--jetson-host", default=os.environ.get("JETSON_HOST"))
    parser.add_argument("--jetson-port", type=int, default=int(os.environ.get("JETSON_PORT", "8000")))
    parser.add_argument("--no-live", action="store_true", help="Do not open local camera on startup")
    
    # Forward pipeline config arguments
    parser.add_argument("--recognizer", default=os.environ.get("RECOGNIZER_PRESET", "fspf_finetune"))
    parser.add_argument("--threshold", type=float, default=float(os.environ.get("MATCH_THRESHOLD", "0.70")))
    parser.add_argument("--match-margin", type=float, default=float(os.environ.get("MATCH_MARGIN", "0.08")))
    parser.add_argument("--det-size", type=int, default=int(os.environ.get("DET_SIZE", "1280")))
    parser.add_argument("--det-thresh", type=float, default=float(os.environ.get("DET_THRESH", "0.35")))
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument("--rtsp-url", default=None)
    args = parser.parse_args()
    
    jetson_host = args.jetson_host
    jetson_port = args.jetson_port
    
    global cli_camera_index, cli_rtsp_url
    cli_camera_index = args.camera_index
    cli_rtsp_url = args.rtsp_url
    
    if jetson_host:
        client_mode = True
        print(f"Client mode: proxying to Jetson Edge node at http://{jetson_host}:{jetson_port}")
        remote_db = RemoteDataAccess(jetson_host, jetson_port, api_token)
    else:
        client_mode = False
        print("All-in-One mode: running local pipeline")
        config = AttendanceConfig(
            recognizer=args.recognizer,
            threshold=args.threshold,
            match_margin=args.match_margin,
            det_size=args.det_size,
            det_thresh=args.det_thresh,
        )
        runner = LivePipelineRunner(config=config)
        if not args.no_live:
            runner.start(camera_index=cli_camera_index, rtsp_url=cli_rtsp_url)
            
    print(f"Dashboard listening on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
