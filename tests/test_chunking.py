import re

import pytest

from retrieval_lab.dense.chunking import chunk_text, max_per_document, windows


def whitespace_tokenizer(text, **_kwargs):
    return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}


def test_short_document_is_one_window():
    assert windows(5, size=10, overlap=2) == [(0, 5)]


def test_windows_overlap_and_cover_the_tail():
    assert windows(10, size=4, overlap=1) == [(0, 4), (3, 7), (6, 10)]


def test_empty_document_is_one_empty_window():
    assert windows(0, size=4, overlap=1) == [(0, 0)]


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        windows(10, size=4, overlap=4)


def test_chunk_text_cuts_original_string_at_token_boundaries():
    text = "one  two three four five"

    chunks = chunk_text(text, whitespace_tokenizer, size=3, overlap=1)

    assert chunks == ["one  two three", "three four five"]


def test_chunk_text_keeps_empty_text():
    assert chunk_text("", whitespace_tokenizer, size=3, overlap=1) == [""]


def test_max_per_document_keeps_best_chunk_and_top_k():
    hits = [("a", 0.2), ("b", 0.9), ("a", 0.7), ("c", 0.5), ("b", 0.1)]

    assert max_per_document(hits, k=2) == [("b", 0.9), ("a", 0.7)]
