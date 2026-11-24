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
    """Mean ``ndcg`` / ``recall`` / ``mrr`` at each ``k``, keyed ``"<metric>@<k>"``.

    Averages over `qrels ∩ run` (pytrec_eval default). Missing run keys are skipped;
    empty hit lists still score 0.0.
    """
    if not qrels:
        raise ValueError("qrels is empty; nothing to evaluate")

    totals = {f"{name}@{k}": 0.0 for k in ks for name in ("ndcg", "recall", "mrr")}
    n_queries = 0

    for query_id, relevant in qrels.items():
        if query_id not in run:
            continue
        n_queries += 1
        ranked = rank_documents(run[query_id])
        for k in ks:
            totals[f"ndcg@{k}"] += ndcg_at_k(ranked, relevant, k, gain)
            totals[f"recall@{k}"] += recall_at_k(ranked, relevant, k)
            totals[f"mrr@{k}"] += mrr_at_k(ranked, relevant, k)

    if n_queries == 0:
        raise ValueError("no queries in both qrels and run; nothing to evaluate")

    return {name: total / n_queries for name, total in totals.items()}


def ndcg_per_query(
    run: dict[str, list[tuple[str, float]]],
    qrels: dict[str, dict[str, int]],
    k: int = 10,
) -> dict[str, float]:
    """nDCG@k for each query in both 'run' and 'qrels', for paired significance tests."""
    return {
        query_id: ndcg_at_k(rank_documents(hits), qrels[query_id], k)
        for query_id, hits in run.items()
        if query_id in qrels
    }
