"""ANN / vector index abstraction cho matcher.

Mặc định: brute-force numpy (chính xác, đủ nhanh tới hàng nghìn vector).
Nếu cài `faiss` và bật `USE_FAISS=1`: dùng FAISS IndexFlatIP để search top-k nhanh.

Vector ĐÃ L2-normalize -> inner product = cosine similarity -> cosine distance = 1 - IP.
"""

from __future__ import annotations

import os

import numpy as np


def _faiss_enabled() -> bool:
    if os.environ.get("USE_FAISS") not in ("1", "true", "True"):
        return False
    try:
        import faiss  # noqa: F401

        return True
    except Exception:
        return False


class AnnIndex:
    """Top-k nearest search trên ma trận embedding đã chuẩn hóa."""

    def __init__(self, use_faiss: bool | None = None):
        self.use_faiss = _faiss_enabled() if use_faiss is None else use_faiss
        self._matrix = np.zeros((0, 0), dtype=np.float32)
        self._faiss_index = None
        self.backend = "numpy"

    def build(self, matrix: np.ndarray) -> None:
        self._matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        self._faiss_index = None
        self.backend = "numpy"
        if self.use_faiss and self._matrix.shape[0] > 0:
            try:
                import faiss

                index = faiss.IndexFlatIP(self._matrix.shape[1])
                index.add(self._matrix)
                self._faiss_index = index
                self.backend = "faiss"
            except Exception:
                self._faiss_index = None
                self.backend = "numpy"

    def search(self, query: np.ndarray, k: int = 5):
        """Trả về (indices, distances) cho top-k, distance = cosine distance."""
        if self._matrix.shape[0] == 0:
            return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float32)

        q = np.ascontiguousarray(query, dtype=np.float32).reshape(1, -1)
        k = min(k, self._matrix.shape[0])

        if self._faiss_index is not None:
            sims, idxs = self._faiss_index.search(q, k)
            return idxs[0].astype(np.int64), (1.0 - sims[0]).astype(np.float32)

        sims = (self._matrix @ q[0]).astype(np.float32)
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return top.astype(np.int64), (1.0 - sims[top]).astype(np.float32)
