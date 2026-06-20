"""
benchmark_comparison.py
-----------------------
So sánh model gốc InsightFace (buffalo_l) với model FSPF fine-tuned
trên các tập eval chuẩn (LFW protocol, .bin files). Chỉ tính Accuracy.

Usage:
    python -m scripts.benchmark_comparison \\
        --dataset_config_file ./config/data_config.yaml \\
        --model_config_file   ./config/model_config.yaml \\
        --fspf_model_path     ./models/fine-tuning.pt \\
        --insightface_name    buffalo_l \\
        --test_set_ids        cplfw cfp_fp lfw calfw agedb30 \\
        --batch_size          512 \\
        --device              cuda:0

Hai pipeline hoàn toàn độc lập:
  • InsightFace: dùng FaceAnalysis với recognition module.
  • FSPF: backbone ResNet50 + FeatureSpacePoseFrontalization (PyTorch).
"""

import numpy as np
np.bool = np.bool_  # compatibility fix

import os
import sys
import argparse
import logging as logger
import pickle
from tqdm import tqdm

import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from scipy.spatial import distance
from prettytable import PrettyTable

import mxnet as mx  # needed by BinImageDataset

from core.data.factory import DatasetFactory
from core.model.factory import ModelFactory
from core.model.loader import ModelLoader
from core.evaluate.feature_extractor import PairExtractor
from core.evaluate.lfw_evaluator import LFWEvaluator

logger.basicConfig(
    level=logger.INFO,
    format="%(levelname)s %(asctime)s %(filename)s [%(lineno)d]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


# ─────────────────────────────────────────────────────────────────────────────
# Shared: load raw .bin data  (same format as BinImageDataset)
# ─────────────────────────────────────────────────────────────────────────────

def load_bin(bin_path: str):
    """Return (image_list: list[np.ndarray HWC-RGB], issame_list: list[bool])."""
    with open(bin_path, "rb") as f:
        bins, issame_list = pickle.load(f, encoding="bytes")
    images = []
    for idx in tqdm(range(len(issame_list) * 2), desc=f"Loading {os.path.basename(bin_path)}"):
        arr = mx.image.imdecode(bins[idx]).asnumpy()   # HWC RGB uint8
        images.append(arr)
    return images, list(issame_list)


# ─────────────────────────────────────────────────────────────────────────────
# Shared: LFW-protocol evaluation (10-fold cross-validation)
# ─────────────────────────────────────────────────────────────────────────────

def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - distance.cosine(a, b)


def _best_threshold(train_scores: np.ndarray, train_labels: np.ndarray, n: int = 1000) -> float:
    lo, hi = train_scores.min(), train_scores.max()
    thresholds = lo + (hi - lo) / n * np.arange(1, n + 1)
    pos = train_scores[train_labels == 1]
    neg = train_scores[train_labels == 0]
    best_thr = thresholds[np.argmax(
        np.array([np.sum(pos >= t) / pos.size for t in thresholds]) -
        np.array([np.sum(neg >= t) / neg.size for t in thresholds])
    )]
    return float(best_thr)


def _calc_eer(fpr: np.ndarray, tpr: np.ndarray) -> float:
    min_dis, eer = 100.0, 1.0
    for i in range(fpr.size):
        if fpr[i] + tpr[i] > 1.0:
            break
        d = abs(fpr[i] + tpr[i] - 1.0)
        if d < min_dis:
            min_dis, eer = d, fpr[i]
    return eer


def lfw_evaluate(features_left: np.ndarray, features_right: np.ndarray,
                 labels: np.ndarray, group_number: int = 10) -> dict:
    """
    features_left/right : (N, D)  —  already flat, will be reshaped to (G, N//G, D)
    labels              : (N,)    —  0/1
    Returns accuracy (10-fold mean ± std).
    """
    N = features_left.shape[0]
    per_group = N // group_number

    fl = features_left.reshape(group_number, per_group, -1)
    fr = features_right.reshape(group_number, per_group, -1)
    lb = labels.reshape(group_number, per_group)

    pair_scores = np.array([
        [_cosine_sim(fl[g, i], fr[g, i]) for i in range(per_group)]
        for g in range(group_number)
    ], dtype=np.float32)  # (G, per_group)

    accs = []
    for g in range(group_number):
        train_mask = np.arange(group_number) != g
        train_s = pair_scores[train_mask].flatten()
        train_l = lb[train_mask].flatten().astype(int)
        thr = _best_threshold(train_s, train_l)

        test_s = pair_scores[g]
        test_l = lb[g].astype(int)
        tp = np.sum((test_s >= thr) & (test_l == 1))
        tn = np.sum((test_s <  thr) & (test_l == 0))
        accs.append((tp + tn) / per_group)

    return {
        "accuracy":     float(np.mean(accs)),
        "accuracy_std": float(np.std(accs, ddof=1) / np.sqrt(group_number)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline A: InsightFace  (buffalo_l or any pack name)
# Load FaceAnalysis with both detection + recognition to satisfy the internal
# assertion. Feature extraction still calls rec_model.get_feat() directly on
# the pre-aligned 112×112 images from .bin files (no detection needed).
# ─────────────────────────────────────────────────────────────────────────────

def load_insightface_rec_model(pack_name: str, device: torch.device):
    """
    Load InsightFace FaceAnalysis with detection + recognition modules.
    Returns the app and is ready to use rec_model.get_feat() directly.
    """
    try:
        from insightface.app import FaceAnalysis
    except ImportError:
        logger.error("insightface not installed. Run: pip install insightface onnxruntime")
        sys.exit(1)

    ctx_id = device.index if device.type == "cuda" else -1
    app = FaceAnalysis(name=pack_name, allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=ctx_id, det_size=(640, 640))
    logger.info(f"InsightFace loaded (pack={pack_name}, detection + recognition).")
    return app


def extract_insightface_embedding(rgb_img: np.ndarray, app) -> np.ndarray:
    """
    rgb_img: already-aligned 112×112 RGB HWC uint8 numpy array.
    Calls recognition model directly (no detection). Returns L2-norm (512,) float32.
    """
    bgr = rgb_img[:, :, ::-1].astype(np.float32)   # RGB → BGR

    rec_model = app.models.get("recognition")
    if rec_model is None:
        logger.error("Recognition model not found in InsightFace app.")
        return np.zeros(512, dtype=np.float32)

    # get_feat expects BGR HWC uint8; insightface normalises internally
    emb = rec_model.get_feat(bgr.astype(np.uint8))  # (1, 512)
    emb = emb.flatten().astype(np.float32)
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm
    return emb



def evaluate_insightface(
    bin_path: str, app, group_number: int = 10
) -> dict:
    """Evaluate InsightFace on a .bin dataset using direct recognition inference."""
    images, issame_list = load_bin(bin_path)
    labels = np.array(issame_list, dtype=np.int32)  # (N_pairs,)

    feats_left, feats_right = [], []
    for idx in tqdm(range(len(issame_list)), desc="InsightFace feature extraction"):
        img_l = images[idx * 2]       # HWC RGB
        img_r = images[idx * 2 + 1]

        emb_l = extract_insightface_embedding(img_l, app)
        emb_r = extract_insightface_embedding(img_r, app)

        feats_left.append(emb_l)
        feats_right.append(emb_r)

    feats_left  = np.stack(feats_left,  axis=0)   # (N, 512)
    feats_right = np.stack(feats_right, axis=0)

    return lfw_evaluate(feats_left, feats_right, labels, group_number)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline B: FSPF model  (PyTorch backbone + frontalization + precomputed pose)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_fspf(
    model_config_file: str,
    dataset_config_file: str,
    dataset_id: str,
    fspf_model_path: str,
    add_flip: bool,
    normalize_features: bool,
    batch_size: int,
    device: torch.device,
    bin_path_override: str = None,
    pose_batch_size: int = 256,
) -> dict:
    """Evaluate the FSPF model using the existing pipeline (BinImageDataset + LFWEvaluator)."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    model_factory = ModelFactory(model_config_file)

    # Patch bin_file path and pose batch size in dataset config if override provided
    if bin_path_override is not None:
        import re
        from core.utils.data import load_yaml
        data_dir = os.environ.get("DATA_DIR", "/data")
        raw_cfg = load_yaml(dataset_config_file)
        def _resolve(v):
            return re.sub(r"\$\{DATA_DIR\}", data_dir, v) if isinstance(v, str) else v
        patched_cfg = {}
        for ds_id, ds_val in raw_cfg.items():
            patched_cfg[ds_id] = {}
            for k, v in ds_val.items():
                patched_cfg[ds_id][k] = {kk: _resolve(vv) for kk, vv in v.items()} if isinstance(v, dict) else _resolve(v)
        if dataset_id in patched_cfg:
            ds = patched_cfg[dataset_id]
            if "image" in ds:
                ds["image"]["bin_file"] = bin_path_override
            if "pose" in ds:
                ds["pose"]["eval_batch_size"] = pose_batch_size  # reduce VRAM usage
        # Write patched config to a temp yaml for DatasetFactory
        import tempfile, yaml
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as tmp:
            yaml.dump(patched_cfg, tmp)
            tmp_path = tmp.name
        dataset_config_file = tmp_path


    dataset_factory = DatasetFactory(dataset_config_file, transform, model_factory, device)

    feature_extractor = PairExtractor(add_flip, normalize_features, device)
    evaluator = LFWEvaluator(feature_extractor)

    model = model_factory.create_model("test_model")
    ModelLoader.load_model(model, fspf_model_path)
    model = model.to(device)
    model.eval()

    dataset = dataset_factory.create_single_dataset(dataset_id)
    data_loader = DataLoader(dataset, batch_size=batch_size, num_workers=4, shuffle=False)
    group_number = dataset.options.get("group_number", 10)

    result_raw = evaluator.evaluate(
        model, data_loader, group_number,
        compute_metrics=["accuracy"],
    )

    return {
        "accuracy":     result_raw["accuracy"]["mean"],
        "accuracy_std": result_raw["accuracy"]["std"],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Comparison table
# ─────────────────────────────────────────────────────────────────────────────

def _delta_str(v_new: float, v_base: float) -> str:
    delta = v_new - v_base
    sign  = "+" if delta >= 0 else ""
    tag   = "▲" if delta >= 0 else "▼"
    return f"{tag} {sign}{delta:.4f}"


def print_comparison(test_set_ids, results_if, results_fspf,
                     insightface_label: str, fspf_label: str) -> None:
    cols = [
        "Dataset",
        f"InsightFace ({insightface_label})",
        f"FSPF ({fspf_label})",
        "Δ (FSPF − InsightFace)",
    ]
    table = PrettyTable(cols)
    table.align = "l"

    for dataset_id in test_set_ids:
        v_if   = results_if.get(dataset_id, {}).get("accuracy", float("nan"))
        v_fspf = results_fspf.get(dataset_id, {}).get("accuracy", float("nan"))
        delta  = _delta_str(v_fspf, v_if) if not (np.isnan(v_if) or np.isnan(v_fspf)) else "N/A"
        table.add_row([
            dataset_id,
            f"{v_if:.4f}" if not np.isnan(v_if) else "N/A",
            f"{v_fspf:.4f}" if not np.isnan(v_fspf) else "N/A",
            delta,
        ])

    print(f"\n=== Accuracy Comparison: InsightFace vs FSPF Fine-tuned ===\n{table}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

# Mapping từ dataset_id → tên file .bin trong val_dir
BIN_FILENAME_MAP = {
    "cplfw":   "cplfw.bin",
    "cfp_fp":  "cfp_fp.bin",
    "cfp_ff":  "cfp_ff.bin",
    "lfw":     "lfw.bin",
    "calfw":   "calfw.bin",
    "agedb30": "agedb_30.bin",
    "vgg2_fp": "vgg2_fp.bin",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark InsightFace (baseline) vs FSPF fine-tuned model (accuracy only)."
    )
    parser.add_argument(
        "--val_dir", type=str, required=True,
        help="Thư mục chứa các file .bin eval (cplfw.bin, cfp_fp.bin, lfw.bin, ...)."
    )
    parser.add_argument("--dataset_config_file", type=str, default="./config/data_config.yaml",
                        help="Dùng cho FSPF pipeline (pose embeddings).")
    parser.add_argument("--model_config_file",   type=str, default="./config/model_config.yaml")
    parser.add_argument("--fspf_model_path", type=str, required=True,
                        help="Path to the FSPF fine-tuned checkpoint (.pt).")
    parser.add_argument("--insightface_name", type=str, default="buffalo_l",
                        help="InsightFace model pack name. Default: buffalo_l")
    parser.add_argument("--test_set_ids", type=str, nargs="+",
                        default=["cplfw", "cfp_fp", "lfw", "calfw", "agedb30"])
    parser.add_argument("--add_flip", action="store_true", default=False)
    parser.add_argument("--normalize_features", action="store_true", default=False)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda:0"))
    return parser.parse_args()


def main():
    args = parse_args()

    # ── 1. Collect valid datasets ─────────────────────────────────────────────
    valid_datasets = {}  # dataset_id → bin_path
    for dataset_id in args.test_set_ids:
        bin_fname = BIN_FILENAME_MAP.get(dataset_id)
        if bin_fname is None:
            logger.warning(f"No bin filename mapping for '{dataset_id}' — skipping.")
            continue
        bin_path = os.path.join(args.val_dir, bin_fname)
        if not os.path.isfile(bin_path):
            logger.error(f"Bin file not found: {bin_path} — skipping {dataset_id}.")
            continue
        valid_datasets[dataset_id] = bin_path

    # ── 2. InsightFace: evaluate ALL datasets, then free GPU ──────────────────
    logger.info(f"Loading InsightFace model: {args.insightface_name}")
    rec_info = load_insightface_rec_model(args.insightface_name, args.device)

    results_if = {}
    for dataset_id, bin_path in valid_datasets.items():
        logger.info(f"[InsightFace] Evaluating on {dataset_id} …")
        results_if[dataset_id] = evaluate_insightface(bin_path, rec_info, group_number=10)
        logger.info(f"[InsightFace] {dataset_id}: accuracy={results_if[dataset_id]['accuracy']:.4f}")

    # Free InsightFace from GPU before FSPF runs
    logger.info("Freeing InsightFace from GPU memory …")
    del rec_info
    import gc
    gc.collect()
    if args.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    logger.info(f"GPU memory after cleanup: "
                f"{torch.cuda.memory_allocated(args.device) / 1e9:.2f} GB allocated")

    # ── 3. FSPF: evaluate ALL datasets ───────────────────────────────────────
    results_fspf = {}
    for dataset_id, bin_path in valid_datasets.items():
        logger.info(f"[FSPF] Evaluating on {dataset_id} …")
        results_fspf[dataset_id] = evaluate_fspf(
            model_config_file=args.model_config_file,
            dataset_config_file=args.dataset_config_file,
            dataset_id=dataset_id,
            fspf_model_path=args.fspf_model_path,
            add_flip=args.add_flip,
            normalize_features=args.normalize_features,
            batch_size=args.batch_size,
            device=args.device,
            bin_path_override=bin_path,
            pose_batch_size=256,
        )
        logger.info(f"[FSPF] {dataset_id}: accuracy={results_fspf[dataset_id]['accuracy']:.4f}")

    # ── 4. Print comparison table ─────────────────────────────────────────────
    print_comparison(
        test_set_ids=args.test_set_ids,
        results_if=results_if,
        results_fspf=results_fspf,
        insightface_label=args.insightface_name,
        fspf_label=os.path.basename(args.fspf_model_path),
    )


if __name__ == "__main__":
    main()
