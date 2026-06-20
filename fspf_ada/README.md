# Face Attendance Recognition Pipeline (FSPF + WQuatNet)

This pipeline integrates **InsightFace SCRFD** (detection), **WQuatNet** (head pose estimation & filtering), and **FSPF (Feature-Space Pose Frontalization)** (recognition).

---

## 1. Installation & Environment Check

First, verify that your environment satisfies all dependencies:

```bash
python3 check_environment.py
```

Ensure the correct model weights are placed under `fspf_ada/weights/` as outlined in `WEIGHTS_MANIFEST.md`.

---

## 2. Register Reference Faces

Collect reference images for each student/employee inside:
`fspf_ada/data/reference_faces/<person_id>/*.jpg`

Then, run the registration pipeline using the FSPF recognizer:

```bash
python3 register_faces.py --recognizer fspf_finetune
```

*This generates a multi-embedding database `embeddings.npz` and a legacy backward-compatible `embeddings.npy` in `fspf_ada/data/database/`.*

### Tunable Registration Flags:
- `--keep-low-quality`: Register faces even if they fail quality thresholds (blur, size, etc.).
- `--min-blur`: Minimum Laplacian variance (default: `40.0`).
- `--min-face-size`: Minimum face box size in pixels (default: `50`).

---

## 3. Run Pipeline via CLI

To launch the attendance pipeline on a live camera stream or RTSP feed:

```bash
python3 main.py \
  --recognizer fspf_finetune \
  --threshold 0.70 \
  --match-margin 0.08 \
  --det-size 1280 \
  --det-thresh 0.35 \
  --pose-every-n-frames 3
```

### Key Parameters:
- `--threshold`: Maximum cosine distance to match (lower is more strict).
- `--match-margin`: Margin difference between top 1st and 2nd matched identities (higher is safer).
- `--pose-every-n-frames`: Pose estimation interval (increase to speed up processing).
- `--record-path`: Optional file path to output recorded stream video.

---

## 4. Run Dashboard Web Application (All-in-One Mode)

For a real-time web dashboard displaying the video stream and registered attendance events locally:

```bash
.venv/bin/python fspf_ada/webapp/app.py --recognizer fspf_finetune --port 8080
```

---

## 5. Distributed Deployment (Jetson AGX Edge + PC Control Plane)

To split the workload, run the lightweight face detector/recognizer on the Jetson edge device and view the telemetry/dashboard on a remote PC.

### Step 5a: Jetson Node (Edge Service)
On the Jetson AGX machine:

```bash
.venv/bin/python fspf_ada/webapp/edge_service.py --host 0.0.0.0 --port 8000
```

### Step 5b: PC Node (Control Plane Dashboard)
On the remote PC machine, set the target Jetson host environment variable and run the app:

```bash
export JETSON_HOST="192.168.0.107"
export JETSON_PORT=8000
.venv/bin/python fspf_ada/webapp/app.py --port 8080
```
