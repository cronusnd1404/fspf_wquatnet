"""FSPF recognizer wrapper (ML-03, EXPERIMENTAL — chưa verify trên máy có GPU).

FSPF (feature-space-pose-frontalization) trích embedding 512-d bằng:
    pose_emb (2048) = HopeNet(face_224)
    feature (512)   = face_model(face_112, pose_emb, None)   rồi L2-normalize

Module này bọc FSPF theo cùng interface với `FaceRecognizer`:
    .preset, .extract_feature(face_bgr, landmarks_5), .extract_features_batch(inputs), .warmup()

CÒN LẠI để chốt DONE (cần máy thật):
  1. Có `feature-space-pose-frontalization/models/fine-tuning.pt` + `hopenet_robust_alpha1.pkl`.
  2. Build gallery/database bằng chính FSPF embedding (register_faces với recognizer này).
  3. So sánh FPS/accuracy với adadistill_iresnet18 trên camera/valset pose.

Import FSPF được nạp lazy trong __init__ để file này luôn py_compile được.
"""

from __future__ import annotations

import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.paths import FSPF_DIR, FSPF_HOPENET_PATH, FSPF_MODEL_PATH
from src.recognizer import _align_face

_FACE_MEAN = (0.5, 0.5, 0.5)
_FACE_STD = (0.5, 0.5, 0.5)
_HOPENET_SIZE = 224
_HOPENET_MEAN = (0.485, 0.456, 0.406)
_HOPENET_STD = (0.229, 0.224, 0.225)


class FSPFRecognizer:
    preset = "fspf_finetune"

    def __init__(
        self,
        model_path=None,
        hopenet_path=None,
        model_config_file=None,
        strict: bool = True,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.strict = strict
        self._model_loaded = False
        self.color_order = "rgb"

        model_path = str(model_path or FSPF_MODEL_PATH)
        hopenet_path = str(hopenet_path or FSPF_HOPENET_PATH)
        if model_config_file is None:
            model_config_file = str(FSPF_DIR / "config" / "model_config.yaml")

        if str(FSPF_DIR) not in sys.path:
            sys.path.insert(0, str(FSPF_DIR))

        try:
            from core.model.factory import ModelFactory
            from core.model.loader import ModelLoader

            factory = ModelFactory(model_config_file)
            self.face_model = factory.create_model("test_model")
            ModelLoader.load_model(self.face_model, model_path)
            self.face_model.to(self.device).eval()

            self.hopenet = self._load_hopenet(hopenet_path)
            self._model_loaded = True
            print(f"[FSPFRecognizer] đã tải FSPF + HopeNet ({self.device})")
        except Exception as e:
            print(f"[FSPFRecognizer] Lỗi tải FSPF: {e}")
            if self.strict:
                raise RuntimeError("Không thể tải FSPF recognizer.") from e

    def _load_hopenet(self, hopenet_path):
        # HopeNet kiến trúc nằm trong FSPF core; load weights .pkl.
        from core.model.hopenet import Hopenet

        hopenet = Hopenet()
        state = torch.load(hopenet_path, map_location=self.device, weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        hopenet.load_state_dict(state, strict=False)
        return hopenet.to(self.device).eval()

    def _face_tensor(self, aligned_bgr):
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - np.array(_FACE_MEAN)) / np.array(_FACE_STD)
        return torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).float()

    def _hopenet_tensor(self, aligned_bgr):
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (_HOPENET_SIZE, _HOPENET_SIZE)).astype(np.float32) / 255.0
        rgb = (rgb - np.array(_HOPENET_MEAN)) / np.array(_HOPENET_STD)
        return torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).float()

    @torch.no_grad()
    def extract_feature(self, face_img, landmarks_5=None):
        if not self._model_loaded:
            raise RuntimeError("FSPF chưa load.")
        aligned = (
            _align_face(face_img, landmarks_5)
            if landmarks_5 is not None and getattr(landmarks_5, "shape", None) == (5, 2)
            else cv2.resize(face_img, (112, 112))
        )
        pose_emb = self.hopenet(self._hopenet_tensor(aligned).to(self.device))
        feature, _ = self.face_model(self._face_tensor(aligned).to(self.device), pose_emb, None)
        feature = F.normalize(feature, p=2, dim=1)
        return feature.squeeze(0).cpu().numpy().astype(np.float32)

    def extract_features_batch(self, inputs):
        if not inputs:
            return np.zeros((0, 512), dtype=np.float32)
        return np.stack([self.extract_feature(img, lm) for img, lm in inputs])

    def warmup(self, n: int = 1) -> bool:
        if not self._model_loaded:
            return False
        try:
            self.extract_feature(np.zeros((112, 112, 3), np.uint8), None)
            return True
        except Exception:
            return False
