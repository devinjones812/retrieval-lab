"""Tests for retrieval_lab.lexical.bm25."""

from math import log

import pytest

from retrieval_lab.lexical.bm25 import BM25
from retrieval_lab.lexical.index import InvertedIndex
from retrieval_lab.lexical.tokenizer import Tokenizer


def build_plain_index(corpus: dict[str, str]) -> InvertedIndex:
    tokenizer = Tokenizer(lowercase=True, remove_stopwords=False, stem=False)
    index = InvertedIndex(tokenizer)
    index.build(corpus)
    return index


def test_defaults_match_elasticsearch_bm25_parameters():
    bm25 = BM25(build_plain_index({}))
    assert bm25.k1 == 1.2
    assert bm25.b == 0.75


def test_single_document_score_matches_formula():
    bm25 = BM25(build_plain_index({"d1": "term"}), k1=0.9, b=0.4)

    [(doc_id, score)] = bm25.search("term")

    assert doc_id == "d1"
    assert score == pytest.approx(log(1 + 0.5 / 1.5))


def test_term_frequency_increases_score_with_saturation():
    bm25 = BM25(
        build_plain_index(
            {
                "once": "term filler filler",
                "twice": "term term filler",
            }
        )
    )

    results = dict(bm25.search("term"))
    assert results["twice"] > results["once"]
    assert results["twice"] < 2 * results["once"]


def test_length_normalization_favors_shorter_document():
    bm25 = BM25(
        build_plain_index(
            {
                "short": "term",
                "long": "term filler filler",
            }
        ),
        b=1.0,
    )

    results = dict(bm25.search("term"))
    assert results["short"] > results["long"]


def test_rare_term_has_higher_inverse_document_frequency():
    bm25 = BM25(
        build_plain_index(
            {
                "d1": "common rare",
                "d2": "common",
                "d3": "common",
            }
        )
    )

    assert bm25.inverse_document_frequency("rare") > bm25.inverse_document_frequency("common")


def test_repeated_query_term_is_scored_once():
    bm25 = BM25(build_plain_index({"d1": "term"}))
    assert bm25.search("term term term") == bm25.search("term")


def test_equal_scores_break_ties_by_document_id_descending():
    bm25 = BM25(build_plain_index({"aaa": "term", "zzz": "term"}))
    assert [doc_id for doc_id, _score in bm25.search("term")] == ["zzz", "aaa"]


def test_search_respects_cutoff_and_returns_only_matching_documents():
    bm25 = BM25(build_plain_index({"d1": "alpha", "d2": "alpha", "d3": "beta"}))

    assert len(bm25.search("alpha", k=1)) == 1
    assert bm25.search("missing") == []
    assert bm25.search("alpha", k=0) == []


@pytest.mark.parametrize(
    ("k1", "b"),
    [
        (0.0, 0.4),
        (-1.0, 0.4),
        (0.9, -0.1),
        (0.9, 1.1),
    ],
)
def test_invalid_parameters_are_rejected(k1: float, b: float):
    with pytest.raises(ValueError):
        BM25(build_plain_index({}), k1=k1, b=b)


def test_negative_cutoff_is_rejected():
    bm25 = BM25(build_plain_index({"d1": "term"}))
    with pytest.raises(ValueError, match="non-negative"):
        bm25.search("term", k=-1)
