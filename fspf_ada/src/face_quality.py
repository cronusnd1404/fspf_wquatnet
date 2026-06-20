"""Face quality assessment (blur, size, and detection score)."""

import cv2


class QualityThresholds:
    """Thresholds for face quality filtering."""

    def __init__(self, min_face_size=50, min_det_score=0.50, min_blur=40.0):
        self.min_face_size = min_face_size
        self.min_det_score = min_det_score
        self.min_blur = min_blur


def assess_quality(face_img, det_score, face_size, thresholds):
    """Assess face quality and return accepted status + reasons."""
    # Compute blur score using Laplacian variance
    gray = (
        cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        if face_img.ndim == 3
        else face_img
    )
    blur = cv2.Laplacian(gray, cv2.CV_64F).var() if gray.size > 0 else 0.0

    reasons = []
    if face_size < thresholds.min_face_size:
        reasons.append(f"face_size({face_size}) < {thresholds.min_face_size}")
    if det_score < thresholds.min_det_score:
        reasons.append(
            f"det_score({det_score:.2f}) < {thresholds.min_det_score}"
        )
    if blur < thresholds.min_blur:
        reasons.append(f"blur({blur:.1f}) < {thresholds.min_blur}")

    accepted = len(reasons) == 0

    # Heuristic quality score
    quality_score = float(det_score * (face_size / 100.0) * (blur / 50.0))

    return {
        "accepted": accepted,
        "reasons": reasons,
        "quality_score": quality_score,
        "blur": float(blur),
        "det_score": float(det_score),
        "face_size": int(face_size),
    }
