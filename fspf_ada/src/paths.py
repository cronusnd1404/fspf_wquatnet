"""Centralized paths for the fspf_ada runtime."""

from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PROJECT_DIR.parent

DATA_DIR = PROJECT_DIR / "data"
REFERENCE_FACES_DIR = DATA_DIR / "reference_faces"
DATABASE_DIR = DATA_DIR / "database"
EMBEDDINGS_PATH = DATABASE_DIR / "embeddings.npy"
EMBEDDINGS_META_PATH = DATABASE_DIR / "embeddings_meta.json"

WEIGHTS_DIR = PROJECT_DIR / "weights"
WQUATNET_WEIGHT_PATH = WEIGHTS_DIR / "wquatnet" / "CMU_WQuatNet.pth"

FSPF_DIR = REPO_DIR / "feature-space-pose-frontalization"
FSPF_MODEL_PATH = FSPF_DIR / "models" / "fine-tuning.pt"
FSPF_HOPENET_PATH = FSPF_DIR / "models" / "hopenet_robust_alpha1.pkl"

OUTPUT_RECORD_PATH = PROJECT_DIR / "output_record.mp4"


RECOGNIZER_CHOICES = (
    "fspf_finetune",
)

RECOGNIZER_PRESETS = {
    "fspf_finetune": {
        "architecture": "fspf_finetune",
        "weight_path": FSPF_MODEL_PATH,
        "hopenet_path": FSPF_HOPENET_PATH,
        "color_order": "rgb",
        "description": "FSPF fine-tuning.pt + HopeNet pose embedding",
    },
}


def existing_recognizer_preset(preferred="fspf_finetune"):
    """Return the best available recognizer preset without touching external files."""
    return "fspf_finetune", RECOGNIZER_PRESETS["fspf_finetune"]
