"""Embedding matching and attendance decision logic.

Vectorized matcher: stack mọi embedding (kể cả nhiều embedding/người) thành ma trận
`(T, D)` rồi tính cosine distance bằng một phép matmul. Margin tính giữa hai *người*
khác nhau (không phải hai embedding cùng người).

Database hỗ trợ 2 dạng:
- `self.database` dict: {person_id: ndarray (D,)} hoặc {person_id: ndarray (K, D)}.
- File `.npz` mới (FaceDatabase) đa-embedding + metadata; ưu tiên nếu tồn tại.
- File `.npy` cũ {person_id: avg_embedding} vẫn đọc được.
"""

import json
from pathlib import Path

import numpy as np

from src.ann_index import AnnIndex
from src.paths import EMBEDDINGS_META_PATH, EMBEDDINGS_PATH


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / (norms + 1e-8)


class Matcher:
    def __init__(self, threshold: float = 0.45, min_margin: float = 0.08):
        # Ngưỡng (Threshold): Càng nhỏ càng khắt khe. Cần tinh chỉnh thực tế.
        self.threshold = threshold
        self.min_margin = min_margin
        self.database = {}
        # Vectorized index (numpy hoặc FAISS), rebuilt lazily khi database đổi.
        self._index_labels: list[str] = []
        self._ann = AnnIndex()
        self._indexed_obj_id = None

    # ----------------------------------------------------------------- loading
    def load_database(self, db_path=None, expected_recognizer=None, meta_path=None):
        if db_path is None:
            db_path = EMBEDDINGS_PATH
        if meta_path is None:
            meta_path = EMBEDDINGS_META_PATH
        db_path = Path(db_path)

        # Ưu tiên file .npz đa-embedding (cùng tên, đuôi .npz) nếu có.
        npz_path = db_path if db_path.suffix == ".npz" else db_path.with_suffix(".npz")
        try:
            if npz_path.exists():
                from src.face_database import FaceDatabase

                fdb = FaceDatabase.load(npz_path)
                self.database = fdb.to_grouped()
                print(
                    f"Đã tải database (npz): {fdb.num_people()} người, "
                    f"{fdb.num_samples()} embeddings từ {npz_path}"
                )
                if expected_recognizer and fdb.recognizer not in (None, "", "unknown"):
                    self._warn_recognizer(expected_recognizer, fdb.recognizer)
                self._invalidate_index()
                return

            self.database = np.load(str(db_path), allow_pickle=True).item()
            print(f"Đã tải database học sinh: {len(self.database)} người từ {db_path}")
            if expected_recognizer:
                self._warn_if_recognizer_mismatch(expected_recognizer, meta_path)
        except FileNotFoundError:
            print(f"Không tìm thấy database tại {db_path}. Vui lòng chạy register_faces.py trước.")
            self.database = {}
        except Exception as e:
            print(f"Lỗi khi tải database: {e}")
            self.database = {}
        self._invalidate_index()

    def _warn_if_recognizer_mismatch(self, expected_recognizer, meta_path=EMBEDDINGS_META_PATH):
        meta_path = Path(meta_path)
        if not meta_path.exists():
            print(
                "[Matcher] CẢNH BÁO: database chưa có metadata recognizer. "
                "Nếu bạn vừa đổi model, hãy chạy lại register_faces.py."
            )
            return

        try:
            meta = json.loads(meta_path.read_text())
        except Exception as e:
            print(f"[Matcher] CẢNH BÁO: không đọc được metadata database: {e}")
            return

        self._warn_recognizer(expected_recognizer, meta.get("recognizer"))

    def _warn_recognizer(self, expected_recognizer, db_recognizer):
        if db_recognizer and db_recognizer != expected_recognizer:
            print(
                "[Matcher] CẢNH BÁO: database được tạo bằng "
                f"'{db_recognizer}', nhưng pipeline đang dùng "
                f"'{expected_recognizer}'. Hãy chạy lại register_faces.py "
                "với cùng --recognizer để tránh match sai."
            )

    # ------------------------------------------------------------------- index
    def _invalidate_index(self):
        self._indexed_obj_id = None

    def _ensure_index(self):
        # Rebuild nếu database object đổi (test gán trực tiếp self.database = {...}).
        if self._indexed_obj_id == id(self.database):
            return
        labels: list[str] = []
        rows: list[np.ndarray] = []
        for person_id, emb in self.database.items():
            arr = np.asarray(emb, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            for row in arr:
                labels.append(person_id)
                rows.append(row)
        self._index_labels = labels
        if rows:
            matrix = _l2_normalize_rows(np.stack(rows).astype(np.float32))
        else:
            matrix = np.zeros((0, 0), dtype=np.float32)
        self._ann.build(matrix)
        self._indexed_obj_id = id(self.database)

    @property
    def backend(self) -> str:
        self._ensure_index()
        return self._ann.backend

    # ------------------------------------------------------------------- match
    def match(self, target_embedding):
        result = self.match_with_details(target_embedding)
        return result["person_id"], result["distance"]

    def match_with_details(self, target_embedding):
        self._ensure_index()

        if not self._index_labels:
            return {
                "person_id": "Unknown",
                "raw_best_id": None,
                "distance": float("inf"),
                "second_distance": float("inf"),
                "margin": 0.0,
                "accepted": False,
                "reject_reason": "empty_db",
            }

        query = np.asarray(target_embedding, dtype=np.float32).reshape(-1)
        query = query / (np.linalg.norm(query) + 1e-8)
        # Top-k candidate (k>=64 hoặc toàn bộ nếu DB nhỏ -> đủ để có >=2 người cho margin).
        k = min(len(self._index_labels), max(64, 2))
        idxs, dists = self._ann.search(query, k=k)

        # Khoảng cách nhỏ nhất theo *người* (gộp nhiều embedding cùng người).
        person_best: dict[str, float] = {}
        for idx, dist in zip(idxs, dists):
            label = self._index_labels[int(idx)]
            d = float(dist)
            if label not in person_best or d < person_best[label]:
                person_best[label] = d

        ranked = sorted(person_best.items(), key=lambda kv: kv[1])
        best_match_id, min_dist = ranked[0]
        second_dist = ranked[1][1] if len(ranked) > 1 else float("inf")
        margin = float(second_dist - min_dist)

        accepted = bool(min_dist <= self.threshold and margin >= self.min_margin)
        reject_reason = ""
        if min_dist > self.threshold:
            reject_reason = "distance"
        elif margin < self.min_margin:
            reject_reason = "margin"

        return {
            "person_id": best_match_id if accepted else "Unknown",
            "raw_best_id": best_match_id,
            "distance": float(min_dist),
            "second_distance": float(second_dist),
            "margin": margin,
            "accepted": accepted,
            "reject_reason": reject_reason,
        }
