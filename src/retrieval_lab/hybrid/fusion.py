"""Combine ranked lists from different retrievers using only their ranks."""

from retrieval_lab.eval.metrics import rank_documents


def reciprocal_rank_fusion(
    result_lists: list[list[tuple[str, float]]],
    k_rrf: int = 60,
    depth: int = 100,
) -> list[tuple[str, float]]:
    """Score each document by the sum of '1 / (k_rrf + rank)' over the lists it appears in
    Ranks start at 1 and only the top 'depth' of each list counts. Raw scores are used only to
    order each list, so BM25 and cosine scores don't need to share a scale. Returns
    unsorted '(doc_id, fused_score)' pairs, like 'search'"""

    fused: dict[str, float] = {}
    for results in result_lists:
        for rank, doc_id in enumerate(rank_documents(results)[:depth], start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k_rrf + rank)
    return list(fused.items())


def overlap_at_k(a: list[tuple[str, float]], b: list[tuple[str, float]], k: int) -> float:
    """Fraction of the top 'k' documents that both lists share"""
    top_a = set(rank_documents(a)[:k])
    top_b = set(rank_documents(b)[:k])
    return len(top_a & top_b) / k