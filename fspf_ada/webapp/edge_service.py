"""Edge service — headless Flask application running on the Jetson AGX edge node."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from flask import Flask, Response, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename

# Add parent path to import src modules
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from webapp.runner import LivePipelineRunner
from webapp import data_access
from src.paths import REFERENCE_FACES_DIR, PROJECT_DIR
from src.attendance_pipeline import AttendanceConfig

app = Flask(__name__)

runner = None
api_token = os.environ.get("API_TOKEN")
cli_camera_index = None
cli_rtsp_url = None


def check_auth():
    """Helper to check Bearer token auth if API_TOKEN is configured."""
    if not api_token:
        return True
    
    # Check Header
    auth_header = request.headers.get("Authorization")
    if auth_header and auth_header.startswith("Bearer "):
        token = auth_header.split(" ")[1]
        if token == api_token:
            return True
            
    # Check query string (useful for <img> tag video feeds)
    token_param = request.args.get("token")
    if token_param == api_token:
        return True
        
    return False


@app.before_request
def before_request_hook():
    """Intercept and authenticate request."""
    if request.path.startswith("/api/") or request.path == "/video_feed":
        if not check_auth():
            return jsonify({"error": "Unauthorized"}), 401


@app.route("/api/status", methods=["GET"])
def api_status():
    """Get status of the live pipeline runner."""
    status = runner.get_status() if runner else {"live": False, "status": "Not initialized"}
    return jsonify(status)


@app.route("/api/config/apply", methods=["POST"])
def api_config_apply():
    """Hot-reload pipeline configurations on the fly."""
    if not runner:
        return jsonify({"error": "Pipeline runner is not initialized"}), 400
    
    data = request.get_json() or {}
    runner.update_config(data)
    return jsonify({"status": "applied", "config": data})


@app.route("/api/pipeline/control", methods=["POST"])
def api_pipeline_control():
    """Start, stop, or restart the pipeline runner."""
    if not runner:
        return jsonify({"error": "Pipeline runner is not initialized"}), 400
        
    data = request.get_json() or {}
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
    """Rebuild reference embeddings by triggering register_faces.py in background."""
    try:
        interpreter = sys.executable or "python3"
        script_path = str(PROJECT_DIR / "register_faces.py")
        # Run in background to not block Flask thread
        subprocess.Popen([interpreter, script_path, "--recognizer", "fspf_finetune"])
        return jsonify({"status": "rebuilding"})
    except Exception as e:
        return jsonify({"error": f"Failed to start rebuilding: {e}"}), 500


@app.route("/api/persons", methods=["GET"])
def api_persons():
    """List registered people."""
    persons = data_access.list_persons()
    return jsonify(persons)


@app.route("/api/persons/add", methods=["POST"])
def api_persons_add():
    """Register a new person by saving their upload photo to reference_faces directory."""
    person_id = request.form.get("person_id")
    if not person_id:
        return jsonify({"error": "person_id is required"}), 400
        
    if "image" not in request.files:
        return jsonify({"error": "image file is required"}), 400
        
    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "empty filename"}), 400
        
    # Safe path creation
    safe_pid = secure_filename(person_id)
    target_dir = REFERENCE_FACES_DIR / safe_pid
    target_dir.mkdir(parents=True, exist_ok=True)
    
    filename = secure_filename(file.filename)
    dest_path = target_dir / filename
    file.save(str(dest_path))
    
    # Auto rebuild embeddings database in background
    interpreter = sys.executable or "python3"
    script_path = str(PROJECT_DIR / "register_faces.py")
    subprocess.Popen([interpreter, script_path, "--recognizer", "fspf_finetune"])
    
    return jsonify({"status": "added", "person_id": person_id, "file_saved": filename})


@app.route("/api/events", methods=["GET"])
def api_events():
    """List logged events."""
    limit = int(request.args.get("limit", 50))
    decision = request.args.get("decision", "all")
    events = data_access.read_events(limit=limit, decision=decision)
    return jsonify(events)


@app.route("/api/ptz", methods=["POST"])
def api_ptz():
    """Control PTZ camera pan, tilt, zoom, and focus."""
    data = request.get_json() or {}
    action = data.get("action")
    speed = int(data.get("speed", 2))
    duration = float(data.get("duration", 0.5))
    
    # Path to PTZ scripts inside workspace
    ptz_dir = PROJECT_DIR.parent / "cam_controller" / "PTZ"
    if not ptz_dir.exists():
        return jsonify({"error": "cam_controller/PTZ directory not found"}), 404
        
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
            
        # Run PTZ operation in background
        subprocess.Popen(cmd_args, cwd=str(ptz_dir))
        return jsonify({"status": "executing", "action": action})
    except Exception as e:
        return jsonify({"error": f"Failed to execute PTZ command: {e}"}), 500


def mjpeg_generator():
    """Yield MJPEG frames from the runner."""
    while True:
        if not runner or not runner.running:
            # When stream is idle, yield a black spacer frame every 1s
            black_frame_path = PROJECT_DIR / "webapp" / "templates" / "idle.jpg"
            if black_frame_path.exists():
                frame_bytes = black_frame_path.read_bytes()
            else:
                # Fallback to plain bytes or sleep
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
            time.sleep(0.03) # ~30 FPS polling
            continue
            
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")


@app.route("/video_feed")
def video_feed():
    """Stream MJPEG video stream."""
    return Response(mjpeg_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")


def main():
    global runner
    parser = argparse.ArgumentParser(description="Jetson Headless Edge Service")
    parser.add_argument("--host", default=os.environ.get("EDGE_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("EDGE_PORT", "8000")))
    parser.add_argument("--no-live", action="store_true", help="Do not open camera on startup")
    
    # Forward pipeline config arguments
    parser.add_argument("--recognizer", default=os.environ.get("RECOGNIZER_PRESET", "fspf_finetune"))
    parser.add_argument("--threshold", type=float, default=float(os.environ.get("MATCH_THRESHOLD", "0.70")))
    parser.add_argument("--match-margin", type=float, default=float(os.environ.get("MATCH_MARGIN", "0.08")))
    parser.add_argument("--det-size", type=int, default=int(os.environ.get("DET_SIZE", "1280")))
    parser.add_argument("--det-thresh", type=float, default=float(os.environ.get("DET_THRESH", "0.35")))
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument("--rtsp-url", default=None)
    args = parser.parse_args()
    
    global cli_camera_index, cli_rtsp_url
    cli_camera_index = args.camera_index
    cli_rtsp_url = args.rtsp_url
    
    config = AttendanceConfig(
        recognizer=args.recognizer,
        threshold=args.threshold,
        match_margin=args.match_margin,
        det_size=args.det_size,
        det_thresh=args.det_thresh,
    )
    runner = LivePipelineRunner(config=config)
    if not args.no_live:
        print("Starting camera pipeline...")
        runner.start(camera_index=cli_camera_index, rtsp_url=cli_rtsp_url)
        
    print(f"Edge service listening on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
