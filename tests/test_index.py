"""Tests for retrieval_lab.lexical.index."""

import pytest

from retrieval_lab.lexical.index import InvertedIndex
from retrieval_lab.lexical.tokenizer import Tokenizer


def plain_tokenizer() -> Tokenizer:
    return Tokenizer(lowercase=True, remove_stopwords=False, stem=False)


def test_build_records_document_ids_lengths_and_average():
    index = InvertedIndex(plain_tokenizer())
    index.build(
        {
            "external-a": "cats cats chase mice",
            "external-b": "a cat sleeps",
        }
    )

    assert index.doc_ids == ["external-a", "external-b"]
    assert index.doc_lengths == [4, 3]
    assert index.avg_doc_length == 3.5
    assert index.num_documents == 2


def test_postings_store_internal_document_numbers_and_term_frequencies():
    index = InvertedIndex(plain_tokenizer())
    index.build(
        {
            "external-a": "cat cat mouse",
            "external-b": "cat dog dog dog",
        }
    )

    assert index.postings["cat"] == [(0, 2), (1, 1)]
    assert index.postings["mouse"] == [(0, 1)]
    assert index.postings["dog"] == [(1, 3)]


def test_read_accessors_mirror_index_state():
    index = InvertedIndex(plain_tokenizer())
    index.build(
        {
            "external-a": "cat cat mouse",
            "external-b": "cat",
        }
    )

    assert index.get_postings("cat") == [(0, 2), (1, 1)]
    assert index.get_postings("absent") == []
    assert index.document_frequency("cat") == 2
    assert index.document_frequency("absent") == 0
    assert index.document_length(0) == 3
    assert index.document_length(1) == 1
    assert index.external_id(0) == "external-a"
    assert index.external_id(1) == "external-b"


def test_default_tokenizer_is_applied_while_indexing():
    index = InvertedIndex()
    index.build({"d1": "The investors are retrieving bonds"})

    assert set(index.postings) == {"investor", "retriev", "bond"}
    assert index.doc_lengths == [3]


def test_empty_document_is_retained_without_postings():
    index = InvertedIndex(plain_tokenizer())
    index.build({"empty": "", "nonempty": "term"})

    assert index.doc_ids == ["empty", "nonempty"]
    assert index.doc_lengths == [0, 1]
    assert index.postings == {"term": [(1, 1)]}
    assert index.avg_doc_length == 0.5


def test_empty_corpus_builds_empty_index():
    index = InvertedIndex()
    index.build({})

    assert index.postings == {}
    assert index.doc_ids == []
    assert index.doc_lengths == []
    assert index.avg_doc_length == 0.0
    assert index.num_documents == 0


def test_rebuilding_replaces_existing_state():
    index = InvertedIndex(plain_tokenizer())
    index.build({"old": "old term"})
    index.build({"new": "new"})

    assert index.doc_ids == ["new"]
    assert index.doc_lengths == [1]
    assert index.postings == {"new": [(0, 1)]}


def test_postings_are_in_ascending_internal_document_order():
    index = InvertedIndex(plain_tokenizer())
    index.build({"d1": "shared", "d2": "shared", "d3": "shared"})

    doc_numbers = [doc_num for doc_num, _frequency in index.postings["shared"]]
    assert doc_numbers == [0, 1, 2]


def test_average_document_length_can_be_fractional():
    index = InvertedIndex(plain_tokenizer())
    index.build({"short": "one", "long": "one two"})

    assert index.avg_doc_length == pytest.approx(1.5)
