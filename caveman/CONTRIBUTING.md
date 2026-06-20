"""Unit tests for batch features extraction in FSPFRecognizer."""

from unittest import mock
import numpy as np
from src.fspf_recognizer import FSPFRecognizer


def test_extract_features_batch_empty():
    # Mocking FSPFRecognizer without loading actual weights
    rec = FSPFRecognizer(strict=False)
    # When input is empty list, it should return shape (0, 512)
    feats = rec.extract_features_batch([])
    assert feats.shape == (0, 512)


def test_extract_features_batch_with_mock():
    rec = FSPFRecognizer(strict=False)
    rec._model_loaded = True

    # Mock extract_feature to return a dummy vector
    dummy_feat = np.ones((512,), dtype=np.float32) / np.sqrt(512)
    with mock.patch.object(
        rec, "extract_feature", return_value=dummy_feat
    ) as mock_extract:
        img = np.zeros((112, 112, 3), dtype=np.uint8)
        inputs = [(img, None), (img, None)]

        feats = rec.extract_features_batch(inputs)
        assert feats.shape == (2, 512)
        assert mock_extract.call_count == 2
        np.testing.assert_allclose(feats[0], dummy_feat)
        np.testing.assert_allclose(feats[1], dummy_feat)
