"""Register faces from data/reference_faces into database embeddings.

Đầu ra:
- `embeddings.npz` + `embeddings.json` (schema mới, đa-embedding + metadata + quality).
- `embeddings.npy` + `embeddings_meta.json` (legacy avg-embedding, tương thích ngược).

Mỗi ảnh được chấm chất lượng (size/det_score/blur); ảnh kém bị loại và báo cáo rõ.
"""
import argparse
import glob
import json
import os
from datetime import datetime, timezone

import cv2
import numpy as np
from tqdm import tqdm

from src.detector import FaceDetector
from src.face_database import FaceDatabase
from src.face_quality import QualityThresholds, assess_quality
from src.paths import (
    DATABASE_DIR,
    EMBEDDINGS_META_PATH,
    EMBEDDINGS_PATH,
    RECOGNIZER_CHOICES,
    REFERENCE_FACES_DIR,
)
from src.recognizer_factory import create_recognizer


def parse_args():
    parser = argparse.ArgumentParser(description="Register reference faces")
    parser.add_argument(
        "--recognizer",
        default="fspf_finetune",
        choices=RECOGNIZER_CHOICES,
        help="Must match the recognizer used by main.py.",
    )
    parser.add_argument("--det-size", type=int, default=1280)
    parser.add_argument("--det-thresh", type=float, default=0.20)
    parser.add_argument("--min-face-size", type=int, default=50)
    parser.add_argument("--min-det-score", type=float, default=0.50)
    parser.add_argument("--min-blur", type=float, default=40.0)
    parser.add_argument(
        "--keep-low-quality",
        action="store_true",
        help="Vẫn nhận ảnh kém chất lượng (chỉ cảnh báo, không loại).",
    )
    return parser.parse_args()


def _image_variants(img):
    return [
        ("orig", img),
        ("rot90ccw", cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)),
        ("rot90cw", cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)),
        ("rot180", cv2.rotate(img, cv2.ROTATE_180)),
    ]


def _find_best_face(detector, img):
    best = None
    for variant_name, variant_img in _image_variants(img):
        faces = detector.detect(variant_img)
        for face in faces:
            x1, y1, x2, y2 = face.bbox
            area = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
            score = float(getattr(face, "det_score", 0.0))
            quality = area * max(score, 0.01)
            if best is None or quality > best["quality"]:
                best = {
                    "variant_name": variant_name,
                    "img": variant_img,
                    "face": face,
                    "quality": quality,
                    "score": score,
                }
    return best


def main():
    args = parse_args()
    ref_dir = REFERENCE_FACES_DIR

    if not os.path.exists(ref_dir):
        print(f"Thư mục {ref_dir} không tồn tại. Đang tạo...")
        os.makedirs(ref_dir, exist_ok=True)
        print("Vui lòng thêm ảnh vào các thư mục con tương ứng với MSSV/Tên.")
        return

    os.makedirs(DATABASE_DIR, exist_ok=True)

    print("Khởi tạo models...")
    detector = FaceDetector(
        gpu_id=0,
        det_size=(args.det_size, args.det_size),
        det_thresh=args.det_thresh,
    )
    recognizer = create_recognizer(args.recognizer, strict=True)

    thresholds = QualityThresholds(
        min_face_size=args.min_face_size,
        min_det_score=args.min_det_score,
        min_blur=args.min_blur,
    )

    fdb = FaceDatabase(
        recognizer=recognizer.preset,
        model_version=recognizer.preset,
        created_at=datetime.now(timezone.utc).isoformat(),
        embedding_dim=512,
    )
    legacy_db = {}

    person_dirs = [
        d for d in os.listdir(ref_dir) if os.path.isdir(os.path.join(ref_dir, d))
    ]
    if not person_dirs:
        print(f"Chưa có ảnh nào trong {ref_dir}. Cấu trúc: {ref_dir}/[MSSV]/photo.jpg")
        return

    print(f"Đang xử lý {len(person_dirs)} người...")
    for person_id in tqdm(sorted(person_dirs)):
        person_path = os.path.join(ref_dir, person_id)
        image_files = []
        for ext in ("*.jpg", "*.png", "*.jpeg", "*.JPG", "*.PNG", "*.JPEG"):
            image_files.extend(glob.glob(os.path.join(person_path, ext)))

        person_embeddings = []
        used, rejected = [], []
        for img_path in sorted(image_files):
            img = cv2.imread(img_path)
            if img is None:
                rejected.append((os.path.basename(img_path), "unreadable"))
                continue

            best = _find_best_face(detector, img)
            if best is None:
                rejected.append((os.path.basename(img_path), "no_face"))
                continue

            img = best["img"]
            face = best["face"]
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = bbox
            h, w = img.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            face_img = img[y1:y2, x1:x2]
            if face_img.size == 0:
                rejected.append((os.path.basename(img_path), "empty_crop"))
                continue

            face_size = min(x2 - x1, y2 - y1)
            quality = assess_quality(
                face_img=face_img,
                det_score=best["score"],
                face_size=face_size,
                thresholds=thresholds,
            )
            if not quality["accepted"] and not args.keep_low_quality:
                rejected.append((os.path.basename(img_path), ",".join(quality["reasons"])))
                continue

            landmarks_5 = getattr(face, "kps", None)
            if landmarks_5 is not None:
                emb = recognizer.extract_feature(img, landmarks_5)
            else:
                emb = recognizer.extract_feature(face_img, None)

            person_embeddings.append(emb)
            fdb.add_sample(
                person_id,
                emb,
                sample_meta={
                    "image_path": os.path.relpath(img_path, ref_dir),
                    "variant": best["variant_name"],
                    **{k: quality[k] for k in ("quality_score", "blur", "det_score", "face_size")},
                },
            )
            used.append((os.path.basename(img_path), quality["quality_score"]))

        if person_embeddings:
            avg_emb = np.mean(person_embeddings, axis=0)
            avg_emb = avg_emb / (np.linalg.norm(avg_emb) + 1e-8)
            legacy_db[person_id] = avg_emb.astype(np.float32)
            print(f"\n[{person_id}] dùng {len(used)} ảnh, loại {len(rejected)} ảnh.")
        else:
            print(f"\n[{person_id}] CẢNH BÁO: không có ảnh hợp lệ. Loại: {rejected}")
        for name, reason in rejected:
            print(f"    - loại {name}: {reason}")

    if not legacy_db:
        print("\nKhông có khuôn mặt nào được đăng ký thành công.")
        return

    # Schema mới (đa-embedding + metadata).
    npz_path = EMBEDDINGS_PATH.with_suffix(".npz")
    fdb.save(npz_path)
    # Legacy (avg-embedding) cho code cũ.
    np.save(EMBEDDINGS_PATH, legacy_db)
    EMBEDDINGS_META_PATH.write_text(
        json.dumps(
            {"recognizer": recognizer.preset, "num_people": len(legacy_db)},
            ensure_ascii=False,
            indent=2,
        )
    )
    print(
        f"\nĐăng ký thành công {fdb.num_people()} người, {fdb.num_samples()} embeddings."
    )
    print(f"  - schema mới: {npz_path} (+ .json)")
    print(f"  - legacy avg: {EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()
