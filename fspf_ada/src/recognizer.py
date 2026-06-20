"""Recognizer helper functions including face alignment."""

import cv2
import numpy as np


def _align_face(face_img, landmarks_5):
    """Warp the face region to ArcFace standard 112x112 using 5 landmarks."""
    try:
        from insightface.utils import face_align

        aligned = face_align.norm_crop(face_img, landmarks_5, image_size=112)
        return aligned
    except Exception as e:
        print(
            f"face_align.norm_crop failed ({e}), falling back to simple crop."
        )
        if landmarks_5 is not None:
            x1 = max(0, int(landmarks_5[:, 0].min()))
            y1 = max(0, int(landmarks_5[:, 1].min()))
            x2 = min(face_img.shape[1], int(landmarks_5[:, 0].max()))
            y2 = min(face_img.shape[0], int(landmarks_5[:, 1].max()))
            crop = face_img[y1:y2, x1:x2]
            if crop.size > 0:
                return cv2.resize(crop, (112, 112))
        return cv2.resize(face_img, (112, 112))
