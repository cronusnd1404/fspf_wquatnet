"""Unit tests for FaceDatabase."""

import tempfile
from pathlib import Path
import numpy as np
from src.face_database import FaceDatabase


def test_face_database_flow():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_db.npz"

        # Create database
        db = FaceDatabase(
            recognizer="fspf_finetune",
            model_version="v1",
            created_at="2026-06-19",
            embedding_dim=4,
        )

        # Add samples
        emb1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        emb2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        emb3 = np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32)

        db.add_sample("student_1", emb1, {"quality": 0.8})
        db.add_sample("student_2", emb2, {"quality": 0.9})
        db.add_sample("student_1", emb3, {"quality": 0.75})

        assert db.num_people() == 2
        assert db.num_samples() == 3

        # Grouping
        grouped = db.to_grouped()
        assert "student_1" in grouped
        assert grouped["student_1"].shape == (2, 4)
        assert grouped["student_2"].shape == (1, 4)

        # Save and Load
        db.save(db_path)
        assert db_path.exists()
        assert db_path.with_suffix(".json").exists()

        loaded_db = FaceDatabase.load(db_path)
        assert loaded_db.recognizer == "fspf_finetune"
        assert loaded_db.num_people() == 2
        assert loaded_db.num_samples() == 3

        loaded_grouped = loaded_db.to_grouped()
        np.testing.assert_allclose(loaded_grouped["student_1"][0], emb1)
        np.testing.assert_allclose(loaded_grouped["student_2"][0], emb2)
