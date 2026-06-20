# Model Weights Manifest

This file documents the weight checkpoints required to run the `fspf_ada` face recognition pipeline.

## 1. Face Detector (SCRFD)
- **Model**: InsightFace SCRFD Buffalo_L
- **Path**: `fspf_ada/weights/det_10g.onnx`
- **Purpose**: Detect faces and output bounding boxes and 5-point facial landmarks.

## 2. Head Pose Estimator (WQuatNet)
- **Model**: CMU WQuatNet (Weakly-supervised Quaternion Network)
- **Path**: `fspf_ada/weights/wquatnet/CMU_WQuatNet.pth`
- **Purpose**: Fast 3D head pose estimation (yaw, pitch, roll angles) for filtering non-frontal faces.

## 3. Face Recognizer (FSPF)
- **Model**: FSPF (Feature-Space Pose Frontalization) Backbone
- **Path**: `feature-space-pose-frontalization/models/fine-tuning.pt`
- **Pose Embedding Backbone**: HopeNet Pose
- **HopeNet Path**: `feature-space-pose-frontalization/models/hopenet_robust_alpha1.pkl`
- **Purpose**: Transform pose-variant face crops into frontalized embeddings for robust high-accuracy matching.
