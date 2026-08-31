"""Ranking metrics, matching trec_eval's conventions so pytrec_eval can act as the standard. 
"""

from collections.abc import Callable
from math import log2

# Callable that takes an int param and returns a float.
# Our Gain functions will take a relevance score, and return Gain for nDCG
Gain = Callable[[int], float]

# Default for trec_eval. The gain simply = the grade
def LINEAR_GAIN(grade: int) -> float:
    return float(grade)

# The standard way to calculate exponential gain. Used frequently in literature, but not trec_eval.
# Would have no impact on an all-grade-1 dataset like NFCorpus and TREC-COVID.
def EXPONENTIAL_GAIN(grade: int) -> float:
    return float(2**grade - 1)

def ndcg_at_k(
    ranked: list[str], # List of document ID strings ranked in descending score order (tiebroken) for query
    relevant: dict[str, int], # Dict of doc IDs to relevance grades for a given query (from qrels)
    k: int, # Cutoff rank (ex. 10 for nDCG@10)
    gain: Gain = LINEAR_GAIN,
) -> float:

    if not relevant:
        return 0.0
    
    dcg = sum(
        gain(relevant.get(doc_id, 0)) / log2(rank + 1) # Apply discount
        for rank, doc_id in enumerate(ranked[:k], start = 1)
    )

    ideal_grades = sorted(relevant.values(), reverse=True) [:k]
    idcg = sum(gain(grade) / log2(rank +1) for rank, grade in enumerate(ideal_grades, start = 1))

    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    """Fraction of this query's total relevant docs appearing in the top k ranked docs."""
    if not relevant:
        return 0.0
    return sum(1 for doc_id in ranked[:k] if doc_id in relevant) / len(relevant)

def mrr_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    """Returns the reciprocal of the position of the first doc in ranked that is also in relevant"""
    for rank, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0

def rank_documents(scored: list[tuple[str, float]]) -> list[str]:
    ranked_pairs = sorted(
        scored,
        key=lambda pair: (pair[1], pair[0]),
        reverse=True,  # Score descending, then document ID descending to break ties.
    )
    return [doc_id for doc_id, _score in ranked_pairs]




def evaluate(
    run: dict[str, list[tuple[str, float]]],
    qrels: dict[str, dict[str, int]],
    ks: tuple[int, ...] = (10, 100),
    gain: Gain = LINEAR_GAIN,
) -> dict[str, float]:
    """Mean of each metric over the queries in `qrels`, keyed `"<metric>@<k>"`.

    Averages over `qrels` keys, not `run` keys: a query with no run entry scores 0.0 on every
    metric and is still counted. That is the honest choice -- a retriever returning nothing for a
    hard query should be punished, not excused -- and it will happen from Day 2, when a query whose
    every term is a stopword yields no postings at all. Note that pytrec_eval instead omits such
    queries entirely, so comparisons must average over the same query set.

    Callers writing results JSON should record `len(qrels)` alongside these numbers; evaluating the
    wrong query set is a silent error that the metrics themselves cannot reveal.
    """
    if not qrels:
        raise ValueError("qrels is empty; nothing to evaluate")

    totals = {f"{name}@{k}": 0.0 for k in ks for name in ("ndcg", "recall", "mrr")}

    for query_id, relevant in qrels.items():
        ranked = rank_documents(run.get(query_id, []))
        for k in ks:
            totals[f"ndcg@{k}"] += ndcg_at_k(ranked, relevant, k, gain)
            totals[f"recall@{k}"] += recall_at_k(ranked, relevant, k)
            totals[f"mrr@{k}"] += mrr_at_k(ranked, relevant, k)

    n_queries = len(qrels)
    return {name: total / n_queries for name, total in totals.items()}
