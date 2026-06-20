"""Recognizer factory for runtime presets."""

from src.paths import RECOGNIZER_CHOICES


def create_recognizer(preset: str = "fspf_finetune", *, strict: bool = True):
    """Create recognizer implementation matching a runtime preset."""
    if preset != "fspf_finetune":
        raise ValueError(f"Only fspf_finetune is supported now. Received: {preset}")
    from src.fspf_recognizer import FSPFRecognizer
    return FSPFRecognizer(strict=strict)
