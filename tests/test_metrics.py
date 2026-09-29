"""Unit tests for the ranking metrics in retrieval_lab.eval.metrics."""

from math import log2

import pytrec_eval
import pytest

from retrieval_lab.eval.metrics import (
    EXPONENTIAL_GAIN,
    LINEAR_GAIN,
    evaluate,
    mrr_at_k,
    ndcg_at_k,
    rank_documents,
    recall_at_k,
)


def test_gain_functions():
    assert LINEAR_GAIN(2) == 2.0
    assert EXPONENTIAL_GAIN(2) == 3.0


def test_perfect_graded_ranking_has_ndcg_one():
    relevant = {"d1": 3, "d2": 2, "d3": 1}
    assert ndcg_at_k(["d1", "d2", "d3"], relevant, k=3) == 1.0


def test_ndcg_uses_linear_gain_and_rank_discount():
    relevant = {"a": 2, "b": 1, "c": 1}
    ranked = ["b", "a", "unjudged-1", "unjudged-2", "c"]

    dcg = 1 / log2(2) + 2 / log2(3) + 1 / log2(6)
    idcg = 2 / log2(2) + 1 / log2(3) + 1 / log2(4)

    assert ndcg_at_k(ranked, relevant, k=5) == pytest.approx(dcg / idcg)


def test_ndcg_truncates_ideal_ranking_at_k():
    relevant = {f"d{i}": 1 for i in range(5)}
    assert ndcg_at_k(["d0", "d1", "d2"], relevant, k=3) == 1.0


def test_relevant_document_beyond_cutoff_scores_zero_for_every_metric():
    relevant = {"relevant": 1}
    ranked = ["unjudged-1", "unjudged-2", "relevant"]

    assert ndcg_at_k(ranked, relevant, k=2) == 0.0
    assert recall_at_k(ranked, relevant, k=2) == 0.0
    assert mrr_at_k(ranked, relevant, k=2) == 0.0


def test_ranking_shorter_than_k_is_supported():
    relevant = {"relevant": 1}
    ranked = ["relevant"]

    assert ndcg_at_k(ranked, relevant, k=10) == 1.0
    assert recall_at_k(ranked, relevant, k=10) == 1.0
    assert mrr_at_k(ranked, relevant, k=10) == 1.0


def test_recall_uses_all_relevant_documents_as_denominator():
    relevant = {"d1": 1, "d2": 1, "d3": 1, "d4": 1}
    assert recall_at_k(["d1", "d2"], relevant, k=2) == 0.5


def test_mrr_uses_rank_of_first_relevant_document():
    relevant = {"relevant-1": 1, "relevant-2": 2}
    ranked = ["unjudged", "relevant-1", "relevant-2"]

    assert mrr_at_k(ranked, relevant, k=1) == 0.0
    assert mrr_at_k(ranked, relevant, k=3) == 0.5


def test_empty_relevance_judgments_score_zero():
    assert ndcg_at_k(["d1"], {}, k=10) == 0.0
    assert recall_at_k(["d1"], {}, k=10) == 0.0
    assert mrr_at_k(["d1"], {}, k=10) == 0.0


def test_rank_documents_sorts_by_score_then_document_id_descending():
    scored = [("aaa", 1.0), ("highest", 2.0), ("zzz", 1.0)]
    assert rank_documents(scored) == ["highest", "zzz", "aaa"]


def test_evaluate_omits_query_missing_from_run():
    qrels = {
        "returned": {"d1": 1},
        "missing": {"d2": 1},
    }
    run = {"returned": [("d1", 1.0)]}

    assert evaluate(run, qrels, ks=(1,)) == {
        "ndcg@1": 1.0,
        "recall@1": 1.0,
        "mrr@1": 1.0,
    }


def test_evaluate_counts_empty_run_entry_as_zero():
    qrels = {
        "returned": {"d1": 1},
        "empty": {"d2": 1},
    }
    run = {"returned": [("d1", 1.0)], "empty": []}

    assert evaluate(run, qrels, ks=(1,)) == {
        "ndcg@1": 0.5,
        "recall@1": 0.5,
        "mrr@1": 0.5,
    }


def test_evaluate_rejects_empty_qrels():
    with pytest.raises(ValueError, match="qrels is empty"):
        evaluate({}, {})


def test_evaluate_rejects_empty_intersection():
    with pytest.raises(ValueError, match="no queries in both qrels and run"):
        evaluate({}, {"q1": {"d1": 1}})


def test_metrics_agree_with_pytrec_eval_on_graded_data():
    qrels = {"q1": {"a": 2, "b": 1, "c": 1}}
    reference_run = {
        "q1": {
            "unjudged-1": 5.0,
            "unjudged-2": 4.0,
            "b": 3.0,
            "a": 2.0,
            "c": 1.0,
        }
    }
    ranked = rank_documents(list(reference_run["q1"].items()))

    evaluator = pytrec_eval.RelevanceEvaluator(
        qrels,
        {"ndcg_cut.5", "recall.5", "recip_rank"},
    )
    reference = evaluator.evaluate(reference_run)["q1"]

    assert ndcg_at_k(ranked, qrels["q1"], k=5) == pytest.approx(
        reference["ndcg_cut_5"],
        abs=1e-12,
    )
    assert recall_at_k(ranked, qrels["q1"], k=5) == pytest.approx(
        reference["recall_5"],
        abs=1e-12,
    )
    assert mrr_at_k(ranked, qrels["q1"], k=5) == pytest.approx(
        reference["recip_rank"],
        abs=1e-12,
    )
