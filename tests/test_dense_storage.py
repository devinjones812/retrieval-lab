"""Tests for retrieval_lab.dense.storage."""

import json
from pathlib import Path

import numpy as np
import pytest

from retrieval_lab.dense.storage import (
    METADATA_FILE,
    VECTORS_FILE,
    embeddings_directory,
    load_embeddings,
    save_embeddings,
)


def test_embeddings_directory_names():
    root = Path("data/embeddings")
    model = "sentence-transformers/all-MiniLM-L6-v2"

    assert embeddings_directory(root, "scifact", model, 256) == (
        root / "scifact" / "all-MiniLM-L6-v2_maxlen-256"
    )
    assert embeddings_directory(root, "scifact", model, 256, chunked=True) == (
        root / "scifact" / "all-MiniLM-L6-v2_maxlen-256_chunked"
    )


def save_example(directory, doc_ids=None, vectors=None):
    doc_ids = doc_ids if doc_ids is not None else ["4983", "5836"]
    vectors = vectors if vectors is not None else np.array([[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
    save_embeddings(directory, doc_ids, vectors, model_name="test-model", max_length=256)


def test_round_trip_preserves_ids_vectors_and_settings(tmp_path):
    vectors = np.array([[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    save_example(tmp_path, vectors=vectors)

    doc_ids, loaded, metadata = load_embeddings(tmp_path)

    assert doc_ids == ["4983", "5836"]
    assert np.array_equal(loaded, vectors)
    assert loaded.dtype == np.float32
    assert metadata["model_name"] == "test-model"
    assert metadata["max_length"] == 256
    assert metadata["dimension"] == 3


def test_save_writes_vectors_and_metadata_files(tmp_path):
    save_example(tmp_path / "scifact")

    assert (tmp_path / "scifact" / VECTORS_FILE).is_file()
    assert (tmp_path / "scifact" / METADATA_FILE).is_file()


def test_mismatched_ids_and_vectors_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="one vector per document"):
        save_example(tmp_path, doc_ids=["4983"])


def test_unknown_format_version_is_rejected(tmp_path):
    save_example(tmp_path)
    metadata_path = tmp_path / METADATA_FILE
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["format_version"] = 999
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported embeddings format version"):
        load_embeddings(tmp_path)


def test_vectors_that_do_not_match_metadata_are_rejected(tmp_path):
    save_example(tmp_path)
    np.save(tmp_path / VECTORS_FILE, np.zeros((5, 3), dtype=np.float32))

    with pytest.raises(ValueError, match="do not match"):
        load_embeddings(tmp_path)
