"""Tests for the BEIR loaders in retrieval_lab.eval.data.

Two layers. The unit tests build tiny files in tmp_path and pin the parsing decisions --
title+text joining, whitespace stripping, the header row, dropping grades <= 0. They run
anywhere. The integration tests check the real corpora against counts read off the files
themselves, and skip when data/beir is absent (a clone without the datasets downloaded).
"""

import json
from pathlib import Path

import pytest

from retrieval_lab.eval.data import load_corpus, load_qrels, load_queries

BEIR = Path(__file__).resolve().parents[1] / "data" / "beir"

# (name, corpus lines, queries.jsonl lines, distinct test query ids, judged pairs after filtering,
#  documents whose title+text is empty)
DATASETS = [
    ("scifact", 5183, 1109, 300, 339, 0),
    ("nfcorpus", 3633, 3237, 323, 12334, 0),
    ("fiqa", 57638, 6648, 648, 1706, 38),
    ("trec-covid", 171332, 50, 50, 24673, 1),
]


def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def write_qrels(path: Path, rows: list[tuple[str, str, int]]) -> Path:
    lines = ["query-id\tcorpus-id\tscore"]
    lines += [f"{q}\t{d}\t{s}" for q, d, s in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class TestLoadCorpus:
    def test_joins_title_and_text_with_one_space(self, tmp_path):
        path = write_jsonl(
            tmp_path / "corpus.jsonl",
            [{"_id": "d1", "title": "Cardiac arrest", "text": "A study of outcomes."}],
        )
        assert load_corpus(path) == {"d1": "Cardiac arrest A study of outcomes."}

    def test_empty_title_leaves_no_leading_space(self, tmp_path):
        """Every one of FiQA's 57,638 documents has an empty title."""
        path = write_jsonl(
            tmp_path / "corpus.jsonl", [{"_id": "d1", "title": "", "text": "Bond yields fell."}]
        )
        assert load_corpus(path) == {"d1": "Bond yields fell."}

    def test_ids_stay_strings(self, tmp_path):
        """SciFact ids look numeric; TREC-COVID's and NFCorpus's do not. Never cast."""
        path = write_jsonl(
            tmp_path / "corpus.jsonl",
            [
                {"_id": "4983", "title": "t", "text": "x"},
                {"_id": "ug7v899j", "title": "t", "text": "x"},
                {"_id": "MED-10", "title": "t", "text": "x"},
            ],
        )
        assert set(load_corpus(path)) == {"4983", "ug7v899j", "MED-10"}

    def test_ignores_metadata_key(self, tmp_path):
        path = write_jsonl(
            tmp_path / "corpus.jsonl",
            [{"_id": "d1", "title": "t", "text": "x", "metadata": {"url": "http://example.com"}}],
        )
        assert load_corpus(path) == {"d1": "t x"}


class TestLoadQueries:
    def test_returns_every_query_in_the_file(self, tmp_path):
        """The loader does not filter by split; that's the caller's job via the qrels keys."""
        path = write_jsonl(
            tmp_path / "queries.jsonl",
            [
                {"_id": "q1", "text": "what is scurvy", "metadata": {}},
                {"_id": "q2", "text": "how do bonds work", "metadata": {}},
            ],
        )
        assert load_queries(path) == {"q1": "what is scurvy", "q2": "how do bonds work"}


class TestLoadQrels:
    def test_skips_the_header_row(self, tmp_path):
        path = write_qrels(tmp_path / "test.tsv", [("q1", "d1", 1)])
        assert load_qrels(path) == {"q1": {"d1": 1}}

    def test_keeps_graded_judgments_as_ints(self, tmp_path):
        path = write_qrels(tmp_path / "test.tsv", [("q1", "d1", 2), ("q1", "d2", 1)])
        assert load_qrels(path) == {"q1": {"d1": 2, "d2": 1}}

    def test_drops_grade_zero(self, tmp_path):
        """41,661 of TREC-COVID's 66,336 test rows are explicit 'judged not relevant'."""
        path = write_qrels(tmp_path / "test.tsv", [("q1", "d1", 1), ("q1", "d2", 0)])
        assert load_qrels(path) == {"q1": {"d1": 1}}

    def test_drops_negative_grades(self, tmp_path):
        """TREC-COVID has two rows graded -1, which would contribute negative gain to DCG."""
        path = write_qrels(tmp_path / "test.tsv", [("q1", "d1", 1), ("q1", "d2", -1)])
        assert load_qrels(path) == {"q1": {"d1": 1}}

    def test_query_with_no_positive_judgments_is_absent(self, tmp_path):
        """A query left with zero relevant docs must not appear as an empty dict -- metrics
        average over these keys, and an empty one would silently contribute a zero."""
        path = write_qrels(tmp_path / "test.tsv", [("q1", "d1", 1), ("q2", "d2", 0)])
        assert load_qrels(path) == {"q1": {"d1": 1}}

    def test_groups_multiple_docs_per_query(self, tmp_path):
        path = write_qrels(
            tmp_path / "test.tsv", [("q1", "d1", 1), ("q2", "d2", 1), ("q1", "d3", 2)]
        )
        assert load_qrels(path) == {"q1": {"d1": 1, "d3": 2}, "q2": {"d2": 1}}


@pytest.mark.skipif(not BEIR.is_dir(), reason="BEIR datasets not downloaded")
@pytest.mark.parametrize(
    ("name", "n_docs", "n_queries", "n_test_q", "n_pairs", "n_blank"), DATASETS
)
class TestRealDatasets:
    """Counts come from the files, so these check the loader rather than its own output."""

    def test_counts(self, name, n_docs, n_queries, n_test_q, n_pairs, n_blank):
        root = BEIR / name
        corpus = load_corpus(root / "corpus.jsonl")
        queries = load_queries(root / "queries.jsonl")
        qrels = load_qrels(root / "qrels" / "test.tsv")

        assert len(corpus) == n_docs
        assert len(queries) == n_queries
        assert len(qrels) == n_test_q
        assert sum(len(d) for d in qrels.values()) == n_pairs

    def test_no_non_positive_grade_survives(
        self, name, n_docs, n_queries, n_test_q, n_pairs, n_blank
    ):
        qrels = load_qrels(BEIR / name / "qrels" / "test.tsv")
        assert all(grade > 0 for docs in qrels.values() for grade in docs.values())

    def test_every_qrels_query_is_in_queries_jsonl(
        self, name, n_docs, n_queries, n_test_q, n_pairs, n_blank
    ):
        queries = load_queries(BEIR / name / "queries.jsonl")
        qrels = load_qrels(BEIR / name / "qrels" / "test.tsv")
        assert set(qrels) <= set(queries)

    def test_every_judged_doc_is_in_the_corpus(
        self, name, n_docs, n_queries, n_test_q, n_pairs, n_blank
    ):
        """A judged doc missing from the corpus would sit in recall's denominator while being
        impossible to retrieve, capping recall below 1.0 invisibly."""
        corpus = load_corpus(BEIR / name / "corpus.jsonl")
        qrels = load_qrels(BEIR / name / "qrels" / "test.tsv")
        missing = {d for docs in qrels.values() for d in docs if d not in corpus}
        assert not missing

    def test_blank_document_count_is_unchanged(
        self, name, n_docs, n_queries, n_test_q, n_pairs, n_blank
    ):
        """Some documents have both an empty title and empty text, so they are unretrievable by
        any method. FiQA has 38 and TREC-COVID has 1. Pinned rather than forbidden: the count
        changing means the loader changed, since the files won't.
        """
        corpus = load_corpus(BEIR / name / "corpus.jsonl")
        blank = [doc_id for doc_id, text in corpus.items() if not text.strip()]
        assert len(blank) == n_blank


@pytest.mark.skipif(not BEIR.is_dir(), reason="BEIR datasets not downloaded")
def test_fiqa_has_one_unretrievable_relevant_document():
    """FiQA doc 117276 is judged relevant to test query 5206 and is completely empty, so no
    retriever can ever return it. Recall@k on FiQA is therefore capped at 0.9997, not 1.0.
    Documented here so a Recall@100 that plateaus just below 1.0 isn't read as a bug.
    """
    corpus = load_corpus(BEIR / "fiqa" / "corpus.jsonl")
    qrels = load_qrels(BEIR / "fiqa" / "qrels" / "test.tsv")

    assert corpus["117276"] == ""
    assert qrels["5206"]["117276"] == 1

    blank = {doc_id for doc_id, text in corpus.items() if not text.strip()}
    unreachable = {qid: blank & set(docs) for qid, docs in qrels.items() if blank & set(docs)}
    assert set(unreachable) == {"5206"}

    ceiling = sum(
        (len(docs) - len(blank & set(docs))) / len(docs) for docs in qrels.values()
    ) / len(qrels)
    assert ceiling == pytest.approx(0.99974, abs=1e-5)
