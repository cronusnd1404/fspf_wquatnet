"""
inference_video.py  –  Run face recognition on a video using the
Feature-Space Pose Frontalization (FSPF) model.

Usage:
    python inference_video.py \
        --video_input   input.mp4 \
        --video_output  output.mp4 \
        --gallery_dir   ./gallery \
        --model_config_file ./config/model_config.yaml \
        --model_path    ./models/out_dir_fine_tune/Epoch_17.pt \
        --hopenet_path  /path/to/hopenet_alpha2.pkl \
        --device        cuda:0

Gallery folder structure
------------------------
gallery/
  Alice/
      img1.jpg
      img2.jpg
  Bob/
      img1.jpg
  ...

Each subfolder name becomes the identity label shown on the video.
If --gallery_dir is not given, bounding boxes are drawn without a label.
"""

import os
import sys
import argparse
import logging
import numpy as np

import cv2
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image

# ── Project imports ──────────────────────────────────────────────────────────
from core.model.factory import ModelFactory
from core.model.loader import ModelLoader

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(asctime)s %(filename)s [%(lineno)d]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
FACE_SIZE = 112          # expected input size for the backbone
HOPENET_SIZE = 224       # expected input size for HopeNet
HOPENET_MEAN = [0.485, 0.456, 0.406]
HOPENET_STD  = [0.229, 0.224, 0.225]
BACKBONE_MEAN = [0.5, 0.5, 0.5]
BACKBONE_STD  = [0.5, 0.5, 0.5]


# ─────────────────────────────────────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────────────────────────────────────
backbone_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(BACKBONE_MEAN, BACKBONE_STD),
])

hopenet_transform = transforms.Compose([
    transforms.Resize((HOPENET_SIZE, HOPENET_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(HOPENET_MEAN, HOPENET_STD),
])


# ─────────────────────────────────────────────────────────────────────────────
# Face detector / aligner  ←  insightface  (pip install insightface onnxruntime)
# ─────────────────────────────────────────────────────────────────────────────
def load_face_analyzer(device: torch.device):
    try:
        import insightface
        from insightface.app import FaceAnalysis
    except ImportError:
        logger.error(
            "insightface is not installed.  Run:\n"
            "  pip install insightface onnxruntime\n"
            "and re-run the script."
        )
        sys.exit(1)

    ctx_id = device.index if device.type == "cuda" else -1
    app = FaceAnalysis(allowed_modules=["detection"])
    app.prepare(ctx_id=ctx_id, det_size=(640, 640))
    logger.info("insightface FaceAnalysis loaded (detection only).")
    return app


def align_face_insightface(bgr_frame: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """
    Warp the face region to ArcFace standard 112×112 using
    the 5 landmarks returned by insightface.

    Parameters
    ----------
    bgr_frame : H×W×3 BGR numpy array
    kps       : (5, 2) float32 array of x, y keypoints
                [left_eye, right_eye, nose, left_mouth, right_mouth]

    Returns
    -------
    aligned : 112×112×3 BGR numpy array
    """
    try:
        from insightface.utils import face_align
        aligned = face_align.norm_crop(bgr_frame, kps, image_size=FACE_SIZE)
        return aligned
    except Exception as e:
        logger.warning(f"face_align.norm_crop failed ({e}), falling back to simple crop.")
        # Simple fallback: crop bounding box and resize
        x1 = max(0, int(kps[:, 0].min()))
        y1 = max(0, int(kps[:, 1].min()))
        x2 = min(bgr_frame.shape[1], int(kps[:, 0].max()))
        y2 = min(bgr_frame.shape[0], int(kps[:, 1].max()))
        crop = bgr_frame[y1:y2, x1:x2]
        return cv2.resize(crop, (FACE_SIZE, FACE_SIZE))


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction helpers
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def extract_pose_embedding(
    face_bgr: np.ndarray,
    hopenet: torch.nn.Module,
    device: torch.device,
) -> torch.Tensor:
    """Return a (2048,) hopenet embedding for a single face crop."""
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(face_rgb)
    tensor = hopenet_transform(pil_img).unsqueeze(0).to(device)  # (1, 3, 224, 224)
    embedding = hopenet(tensor)                                   # (1, 2048)
    return embedding.squeeze(0).cpu()                            # (2048,)


@torch.no_grad()
def extract_face_feature(
    face_bgr: np.ndarray,
    pose_emb: torch.Tensor,
    face_model: torch.nn.Module,
    device: torch.device,
) -> torch.Tensor:
    """Return an L2-normalised (512,) face feature vector."""
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(face_rgb)
    img_tensor = backbone_transform(pil_img).unsqueeze(0).to(device)      # (1, 3, 112, 112)
    pose_tensor = pose_emb.unsqueeze(0).to(device)                        # (1, 2048)
    feature, _ = face_model(img_tensor, pose_tensor, None)                # (1, 512)
    feature = F.normalize(feature, p=2, dim=1)
    return feature.squeeze(0).cpu()                                       # (512,)


# ─────────────────────────────────────────────────────────────────────────────
# Gallery
# ─────────────────────────────────────────────────────────────────────────────
def build_gallery(
    gallery_dir: str,
    hopenet: torch.nn.Module,
    face_model: torch.nn.Module,
    face_analyzer,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """
    Returns {identity_name: mean_feature_vector} for every person in
    gallery_dir.  Only images for which ≥1 face is detected are used.
    """
    logger.info(f"Building gallery from: {gallery_dir}")
    gallery: dict[str, list[torch.Tensor]] = {}

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for person_name in sorted(os.listdir(gallery_dir)):
        person_dir = os.path.join(gallery_dir, person_name)
        if not os.path.isdir(person_dir):
            continue

        features = []
        for fname in sorted(os.listdir(person_dir)):
            if os.path.splitext(fname)[1].lower() not in image_extensions:
                continue
            img_path = os.path.join(person_dir, fname)
            bgr = cv2.imread(img_path)
            if bgr is None:
                logger.warning(f"Cannot read {img_path}, skipping.")
                continue

            faces = face_analyzer.get(bgr)
            if len(faces) == 0:
                logger.warning(f"No face detected in {img_path}, skipping.")
                continue
            if len(faces) > 1:
                logger.warning(f"Multiple faces in {img_path}, using the first one.")

            face = faces[0]
            face_crop = align_face_insightface(bgr, face.kps)
            pose_emb = extract_pose_embedding(face_crop, hopenet, device)
            feat  = extract_face_feature(face_crop, pose_emb, face_model, device)
            features.append(feat)

        if features:
            avg_feat = torch.stack(features).mean(dim=0)
            gallery[person_name] = F.normalize(avg_feat.unsqueeze(0), p=2, dim=1).squeeze(0)
            logger.info(f"  [{person_name}] enrolled with {len(features)} image(s).")
        else:
            logger.warning(f"  [{person_name}] has no usable gallery images – skipped.")

    logger.info(f"Gallery built: {len(gallery)} identity(ies).")
    return gallery


def recognize(
    feature: torch.Tensor,
    gallery: dict[str, torch.Tensor],
    threshold: float,
) -> tuple[str, float]:
    """
    Cosine similarity with all gallery identities.
    Returns (name, score).  Returns ("Unknown", best_score) if below threshold.
    """
    if not gallery:
        return "Unknown", 0.0

    names = list(gallery.keys())
    gallery_mat = torch.stack([gallery[n] for n in names])   # (N, 512)
    scores = (gallery_mat @ feature).tolist()                # cosine sims
    best_idx = int(np.argmax(scores))
    best_score = scores[best_idx]

    if best_score >= threshold:
        return names[best_idx], best_score
    return "Unknown", best_score


# ─────────────────────────────────────────────────────────────────────────────
# Drawing utilities
# ─────────────────────────────────────────────────────────────────────────────
COLOR_KNOWN   = (0, 220, 0)     # green
COLOR_UNKNOWN = (0, 60, 220)    # red (BGR)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_face(
    frame: np.ndarray,
    bbox: np.ndarray,
    label: str,
    score: float,
    yaw: float,
    pitch: float,
    roll: float,
) -> None:
    x1, y1, x2, y2 = map(int, bbox[:4])
    color = COLOR_KNOWN if label != "Unknown" else COLOR_UNKNOWN
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    text_id    = f"{label} ({score:.2f})"
    text_pose  = f"Y:{yaw:.0f} P:{pitch:.0f} R:{roll:.0f}"

    y_off = max(y1 - 5, 14)
    cv2.putText(frame, text_id,   (x1, y_off),      FONT, 0.55, color, 2, cv2.LINE_AA)
    cv2.putText(frame, text_pose, (x1, y_off + 18), FONT, 0.45, (200, 200, 200), 1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
# Main inference loop
# ─────────────────────────────────────────────────────────────────────────────
def run_inference(args):
    device = torch.device(args.device)

    # ── 1. Load models ────────────────────────────────────────────────────────
    logger.info("Loading models …")

    face_analyzer = load_face_analyzer(device)

    logger.info(f"Loading HopeNet from: {args.hopenet_path}")
    from core.model.hopenet import Hopenet
    hopenet = Hopenet()
    state_dict = torch.load(args.hopenet_path, map_location=device, weights_only=False)
    # pkl có thể chứa state_dict trực tiếp hoặc bọc trong key 'state_dict'
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    hopenet.load_state_dict(state_dict, strict=False)
    hopenet.eval().to(device)

    logger.info(f"Loading FaceModel (id=test_model) from: {args.model_path}")
    model_factory = ModelFactory(args.model_config_file)
    face_model = model_factory.create_model("test_model")
    ModelLoader.load_model(face_model, args.model_path)
    face_model.eval().to(device)

    # ── 2. Build gallery (if provided) ───────────────────────────────────────
    gallery: dict[str, torch.Tensor] = {}
    if args.gallery_dir and os.path.isdir(args.gallery_dir):
        gallery = build_gallery(
            args.gallery_dir, hopenet, face_model, face_analyzer, device
        )
    else:
        logger.warning("No gallery_dir provided or directory not found.  Will draw bounding boxes only.")

    # ── 3. Open video I/O ─────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.video_input)
    if not cap.isOpened():
        logger.error(f"Cannot open video: {args.video_input}")
        sys.exit(1)

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_dir = os.path.dirname(args.video_output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    writer = cv2.VideoWriter(args.video_output, fourcc, fps, (width, height))
    logger.info(f"Input : {args.video_input}  ({width}×{height} @ {fps:.1f} fps, {total} frames)")
    logger.info(f"Output: {args.video_output}")

    # ── 4. Frame loop ─────────────────────────────────────────────────────────
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = face_analyzer.get(frame)

        for face in faces:
            bbox = face.bbox                         # (x1, y1, x2, y2)
            kps  = face.kps                          # (5, 2)

            face_crop = align_face_insightface(frame, kps)

            # pose
            pose_emb = extract_pose_embedding(face_crop, hopenet, device)
            with torch.no_grad():
                pose_tensor = pose_emb.unsqueeze(0).to(device)
                yaw_val, pitch_val, roll_val = hopenet.predict_angles(pose_tensor)
                yaw   = float(yaw_val[0])
                pitch = float(pitch_val[0])
                roll  = float(roll_val[0])

            # recognition feature
            feat = extract_face_feature(face_crop, pose_emb, face_model, device)

            # match against gallery
            label, score = recognize(feat, gallery, args.threshold)

            draw_face(frame, bbox, label, score, yaw, pitch, roll)

        writer.write(frame)
        frame_idx += 1

        if frame_idx % 100 == 0:
            logger.info(f"Processed {frame_idx}/{total if total > 0 else '?'} frames …")

    cap.release()
    writer.release()
    logger.info(f"Done.  Output written to: {args.video_output}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Face recognition inference on a video using the FSPF model."
    )
    parser.add_argument(
        "--video_input", type=str, required=True,
        help="Path to the input video file."
    )
    parser.add_argument(
        "--video_output", type=str, required=True,
        help="Path to save the output annotated video file."
    )
    parser.add_argument(
        "--gallery_dir", type=str, default=None,
        help=(
            "Directory of reference images.  Each sub-folder is one identity.\n"
            "Example: gallery/Alice/  gallery/Bob/\n"
            "If omitted, bounding boxes are drawn without recognition labels."
        )
    )
    parser.add_argument(
        "--model_config_file", type=str,
        default="./config/model_config.yaml",
        help="Path to the model configuration YAML file."
    )
    parser.add_argument(
        "--model_path", type=str, required=True,
        help="Path to the trained FaceModel checkpoint (.pt file)."
    )
    parser.add_argument(
        "--hopenet_path", type=str, required=True,
        help="Path to the HopeNet pose model checkpoint (.pkl file)."
    )
    parser.add_argument(
        "--threshold", type=float, default=0.30,
        help=(
            "Cosine similarity threshold for recognition.  "
            "A face is matched to a gallery identity only if its cosine "
            "similarity is >= threshold.  Default: 0.30"
        )
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0",
        help="Torch device string, e.g. 'cuda:0' or 'cpu'.  Default: cuda:0"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(args)
