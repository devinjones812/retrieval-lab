"""Save and load corpus embeddings so each corpus is encoded only once."""

import json
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
METADATA_FILE = "metadata.json"
VECTORS_FILE = "vectors.npy"


def embeddings_directory(
    root: Path, dataset: str, model_name: str, max_length: int, chunked: bool = False
) -> Path:
    """Return the cache directory for one dataset, model, and chunking setting."""
    model_key = model_name.split("/")[-1]
    suffix = "_chunked" if chunked else ""
    return root / dataset / f"{model_key}_maxlen-{max_length}{suffix}"


def save_embeddings(
    directory: Path,
    doc_ids: list[str],
    vectors: np.ndarray,
    *,
    model_name: str,
    max_length: int,
) -> None:
    """Write one vector per document, with the settings that produced them."""
    if vectors.shape[0] != len(doc_ids):
        raise ValueError("need exactly one vector per document id")

    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / VECTORS_FILE, vectors.astype(np.float32))

    metadata = {
        "format_version": FORMAT_VERSION,
        "model_name": model_name,
        "max_length": max_length,
        "dimension": vectors.shape[1],
        "doc_ids": doc_ids,
    }
    (directory / METADATA_FILE).write_text(
        json.dumps(metadata, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


def load_embeddings(directory: Path) -> tuple[list[str], np.ndarray, dict]:
    """Return ``(doc_ids, vectors, metadata)`` written by :func:`save_embeddings`."""
    metadata = json.loads((directory / METADATA_FILE).read_text(encoding="utf-8"))
    if metadata.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported embeddings format version: {metadata.get('format_version')}")

    doc_ids = metadata["doc_ids"]
    vectors = np.load(directory / VECTORS_FILE)
    if vectors.shape != (len(doc_ids), metadata["dimension"]):
        raise ValueError("vectors do not match the document ids or dimension in metadata")

    return doc_ids, vectors, metadata
