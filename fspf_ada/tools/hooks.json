"""Face database manager for saving and loading embeddings."""

import json
from pathlib import Path
import numpy as np


class FaceDatabase:
    """Manages enrolled face embeddings and metadata."""

    def __init__(
        self,
        recognizer="unknown",
        model_version="unknown",
        created_at=None,
        embedding_dim=512,
    ):
        self.recognizer = recognizer
        self.model_version = model_version
        self.created_at = created_at
        self.embedding_dim = embedding_dim
        self.samples = []

    def add_sample(self, person_id, embedding, sample_meta=None):
        """Add an embedding sample for a person ID."""
        emb = np.asarray(embedding, dtype=np.float32)
        self.samples.append(
            {"person_id": person_id, "embedding": emb, "meta": sample_meta or {}}
        )

    def num_people(self):
        """Get number of unique people enrolled."""
        return len(set(s["person_id"] for s in self.samples))

    def num_samples(self):
        """Get total number of embedding samples."""
        return len(self.samples)

    def to_grouped(self):
        """Group samples by person ID, return dict {person_id: matrix (K, D)}."""
        grouped = {}
        for s in self.samples:
            pid = s["person_id"]
            emb = s["embedding"]
            if pid not in grouped:
                grouped[pid] = []
            grouped[pid].append(emb)
        return {pid: np.stack(embs) for pid, embs in grouped.items()}

    def save(self, npz_path):
        """Save database to .npz and accompanying metadata to .json."""
        npz_path = Path(npz_path)
        embeddings = (
            np.stack([s["embedding"] for s in self.samples])
            if self.samples
            else np.zeros((0, self.embedding_dim), dtype=np.float32)
        )
        person_ids = [s["person_id"] for s in self.samples]
        metas = [s["meta"] for s in self.samples]

        np.savez_compressed(
            npz_path,
            embeddings=embeddings,
            person_ids=np.array(person_ids, dtype=object),
        )

        json_path = npz_path.with_suffix(".json")
        meta_data = {
            "recognizer": self.recognizer,
            "model_version": self.model_version,
            "created_at": self.created_at,
            "embedding_dim": self.embedding_dim,
            "metas": metas,
            "person_ids": person_ids,
        }
        json_path.write_text(
            json.dumps(meta_data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, npz_path):
        """Load database from .npz and .json."""
        npz_path = Path(npz_path)
        json_path = npz_path.with_suffix(".json")

        with np.load(npz_path, allow_pickle=True) as data:
            embeddings = data["embeddings"]
            person_ids = data["person_ids"]

        if json_path.exists():
            meta_data = json.loads(json_path.read_text(encoding="utf-8"))
            recognizer = meta_data.get("recognizer", "unknown")
            model_version = meta_data.get("model_version", "unknown")
            created_at = meta_data.get("created_at")
            embedding_dim = meta_data.get("embedding_dim", 512)
            metas = meta_data.get("metas", [{} for _ in person_ids])
        else:
            recognizer = "unknown"
            model_version = "unknown"
            created_at = None
            embedding_dim = embeddings.shape[1] if len(embeddings) > 0 else 512
            metas = [{} for _ in person_ids]

        db = cls(recognizer, model_version, created_at, embedding_dim)
        for pid, emb, meta in zip(person_ids, embeddings, metas):
            db.add_sample(str(pid), emb, meta)
        return db
