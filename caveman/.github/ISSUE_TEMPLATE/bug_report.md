"""Unit tests for face quality assessment."""

import numpy as np
from src.face_quality import QualityThresholds, assess_quality


def test_assess_quality_accepted():
    # Make a dummy face image (non-empty)
    face_img = np.ones((100, 100, 3), dtype=np.uint8) * 128
    thresholds = QualityThresholds(
        min_face_size=50, min_det_score=0.50, min_blur=10.0
    )

    # Let's mock a scenario with high detail/contrast to pass Laplacian var
    # Adding noise/texture to avoid Laplacian var being 0
    face_img[::2, ::2] = 0

    result = assess_quality(
        face_img=face_img, det_score=0.90, face_size=80, thresholds=thresholds
    )
    assert result["accepted"] is True
    assert result["face_size"] == 80
    assert result["det_score"] == 0.90
    assert len(result["reasons"]) == 0


def test_assess_quality_rejected():
    # Flat face image will have blur/Laplacian var = 0
    face_img = np.ones((40, 40, 3), dtype=np.uint8) * 128
    thresholds = QualityThresholds(
        min_face_size=50, min_det_score=0.50, min_blur=40.0
    )

    result = assess_quality(
        face_img=face_img, det_score=0.30, face_size=40, thresholds=thresholds
    )
    assert result["accepted"] is False
    assert len(result["reasons"]) == 3  # Failed size, score, and blur
