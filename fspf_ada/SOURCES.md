# Codebase Structure

This file documents the structure and responsibility of the source files in `fspf_ada`.

## Core Source Directory (`src/`)

- `camera_config.py`: Camera indexes, RTSP URLs, and helper configuration functions.
- `camera.py`: Camera frames grabbing and decoding helpers.
- `video_source.py`: RTSP/camera wrapper utilizing GStreamer/OpenCV with auto-reconnection logic.
- `threaded_capture.py`: Producer-consumer thread wrapper that reads frames in parallel to reduce processing latency.
- `detector.py`: InsightFace SCRFD face detector module loading `buffalo_l` weights.
- `pose_estimator.py`: WQuatNet head pose estimation wrapper utilizing CMU_WQuatNet weights.
- `recognizer.py`: Base recognizer alignment functions (standard 5-point ArcFace face alignment).
- `fspf_recognizer.py`: Feature-Space Pose Frontalization (FSPF) model interface loading FSPF checkpoints and HopeNet weights.
- `recognizer_factory.py`: Instantiates `fspf_finetune` recognizer.
- `face_quality.py`: Evaluates face resolution, detection confidence, and image blur (Laplacian variance).
- `face_database.py`: Enrolls, loads, and manages face embeddings database saved in compressed numpy/JSON formats.
- `tracker_matcher.py`: Multi-face association (IOU tracking) and cosine similarity identity matching.
- `overlay.py`: Bounding box rendering, pose indicator, and quality metadata draw helper.
- `attendance_overlay.py`: Overlay wrapper class for attendance processing in live feeds.
- `attendance_pipeline.py`: Unified pipeline linking detection, pose estimation, quality checks, tracking, matching, and logging.
- `runtime_config.py`: Priority loader (CLI > environment > config.json) for global options.
- `runtime_stats.py`: Latency tracking metrics and execution profiling tool.
- `paths.py`: Configures project root, model directories, and dataset file paths.

## Tests (`tests/`)

- `test_ann_index.py`: Tests ANN index searches.
- `test_attendance_logger.py`: Tests logging events.
- `test_detect_skip.cpython-312-pytest-9.0.3.pyc`: Binary artifact helper.
- `test_face_database.py`: Tests face database saving/loading.
- `test_face_quality.py`: Tests face quality assessments.
- `test_overlay.py`: Tests BGR canvas annotation overlays.
- `test_recognizer_batch.py`: Tests batch feature extraction in FSPF recognizer.
- `test_recognizer_factory.py`: Tests the recognizer factory factory method.
- `test_runtime_config.py`: Tests priority overrides in configuration loader.
- `test_threaded_capture.py`: Tests parallel threaded frame captures.
- `test_tracker_matcher.py`: Tests IOU tracking association and vectorized matching.

## Web application (`webapp/`)

- `app.py`: Web interface (Flask/Dashboard UI) serving stream visualization and configs.
- `edge_service.py`: Web service API run on edge nodes (e.g. Jetson).
- `remote_data_access.py`: Gateway for communication between PC and Jetson control nodes.
- `runner.py`: Stream manager executing pipeline iterations.
