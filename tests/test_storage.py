"""Tests for compact inverted-index persistence."""

import json
from pathlib import Path

import pytest

from retrieval_lab.lexical.bm25 import BM25
from retrieval_lab.lexical.index import InvertedIndex
from retrieval_lab.lexical.storage import (
    METADATA_FILE,
    POSTINGS_FILE,
    index_directory,
    load_index,
    save_index,
)
from retrieval_lab.lexical.tokenizer import Tokenizer


def test_index_directory_names():
    root = Path("data/indexes")

    assert index_directory(root, "scifact", Tokenizer()) == (
        root / "scifact" / "format-1_lowercase-1_stopwords-1_stem-1"
    )
    assert index_directory(root, "scifact", Tokenizer(stem=False)) == (
        root / "scifact" / "format-1_lowercase-1_stopwords-1_stem-0"
    )


def build_index(corpus: dict[str, str]) -> InvertedIndex:
    tokenizer = Tokenizer(lowercase=True, remove_stopwords=False, stem=False)
    index = InvertedIndex(tokenizer)
    index.build(corpus)
    return index


def test_index_round_trip_preserves_data_and_tokenizer_configuration(tmp_path):
    original = build_index(
        {
            "external-a": "cat cat mouse",
            "external-b": "cat dog dog",
        }
    )

    save_index(original, tmp_path)
    loaded = load_index(tmp_path)

    assert loaded.doc_ids == original.doc_ids
    assert loaded.doc_lengths == original.doc_lengths
    assert loaded.avg_doc_length == original.avg_doc_length
    assert loaded.postings == original.postings
    assert loaded.tokenizer.lowercase is True
    assert loaded.tokenizer.remove_stopwords is False
    assert loaded.tokenizer.stem is False


def test_loaded_index_produces_identical_bm25_results(tmp_path):
    original = build_index({"d1": "rare common", "d2": "common common"})
    save_index(original, tmp_path)
    loaded = load_index(tmp_path)

    assert BM25(loaded).search("rare common") == BM25(original).search("rare common")


def test_round_trip_handles_multibyte_document_gaps_and_frequencies(tmp_path):
    corpus = {f"d{i}": "" for i in range(200)}
    corpus["d199"] = "term " * 200
    original = build_index(corpus)

    save_index(original, tmp_path)
    loaded = load_index(tmp_path)

    assert loaded.postings["term"] == [(199, 200)]


def test_save_creates_metadata_and_binary_postings_files(tmp_path):
    save_index(build_index({"d1": "term"}), tmp_path / "index")

    assert (tmp_path / "index" / METADATA_FILE).is_file()
    assert (tmp_path / "index" / POSTINGS_FILE).is_file()


def test_empty_index_round_trip(tmp_path):
    original = build_index({})
    save_index(original, tmp_path)

    loaded = load_index(tmp_path)
    assert loaded.doc_ids == []
    assert loaded.doc_lengths == []
    assert loaded.postings == {}
    assert loaded.avg_doc_length == 0.0


def test_unknown_format_version_is_rejected(tmp_path):
    save_index(build_index({"d1": "term"}), tmp_path)
    metadata_path = tmp_path / METADATA_FILE
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["format_version"] = 999
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported index format version"):
        load_index(tmp_path)


def test_truncated_postings_data_is_rejected(tmp_path):
    original = build_index({"d1": "term " * 200})
    save_index(original, tmp_path)
    postings_path = tmp_path / POSTINGS_FILE
    postings_path.write_bytes(postings_path.read_bytes()[:-1])

    with pytest.raises(ValueError):
        load_index(tmp_path)
