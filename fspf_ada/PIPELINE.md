# fspf_ada Pipeline

Runtime scope: all code edits stay inside `fspf_ada`.

## Default Pipeline

1. Camera/RTSP input via OpenCV/GStreamer.
2. Face detection with InsightFace SCRFD `buffalo_l` from `fspf_ada/weights`.
3. Head pose estimation with WQuatNet from `fspf_ada/weights/wquatnet/CMU_WQuatNet.pth`.
4. Face alignment with SCRFD 5-point landmarks.
5. Face embedding extraction using `fspf_finetune`: Feature-Space Pose Frontalization (FSPF) recognizer using fine-tuned model weights from `../feature-space-pose-frontalization/models/fine-tuning.pt` and HopeNet pose embedding from `../feature-space-pose-frontalization/models/hopenet_robust_alpha1.pkl`.
6. Match embeddings against `fspf_ada/data/database/embeddings.npy` (or `fspf_ada/data/database/embeddings.npz`).

## Commands

Run default FSPF accuracy pipeline:

```bash
python3 fspf_ada/main.py
```

Register reference faces:

```bash
python3 fspf_ada/register_faces.py --recognizer fspf_finetune
```

Reference images must be stored as:

```text
fspf_ada/data/reference_faces/<person_id>/*.jpg
```

The recognizer used for registration must match the recognizer used by `main.py`.

## Tunable Runtime Options

```bash
python3 fspf_ada/main.py \
  --recognizer fspf_finetune \
  --threshold 0.70 \
  --match-margin 0.08 \
  --det-size 1280 \
  --det-thresh 0.35 \
  --pose-every-n-frames 3 \
  --record-path fspf_ada/output_record.mp4
```

Use `--pose-every-n-frames 1` for exact pose every frame, or raise it to improve FPS.

For far faces around 10m, keep `--det-size 1280`. The yellow debug line shows:

- `d`: best cosine distance, lower is better.
- `m`: margin between best and second-best identity, higher is safer.

If `m` is small, the system returns `Unknown` instead of guessing the wrong ID.
Collect reference images from the same camera/distance when `d` is high.

