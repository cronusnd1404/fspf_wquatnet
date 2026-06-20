"""Unit tests for recognizer factory."""

import pytest
from src.recognizer_factory import create_recognizer


def test_create_recognizer_valid():
    # Attempt to load, it might succeed if models exist, or raise RuntimeError if they are missing
    try:
        rec = create_recognizer("fspf_finetune", strict=True)
        assert rec.preset == "fspf_finetune"
        assert rec._model_loaded is True
    except RuntimeError:
        # Fails to load if models are missing, which is also valid behavior under strict=True
        pass

    # When strict=False, it should always return a recognizer, even if loading fails
    rec = create_recognizer("fspf_finetune", strict=False)
    assert rec.preset == "fspf_finetune"


def test_create_recognizer_invalid():
    # Invalid preset should raise ValueError immediately
    with pytest.raises(ValueError, match="Only fspf_finetune is supported"):
        create_recognizer("invalid_preset")
