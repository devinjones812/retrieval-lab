from pytest import approx

from retrieval_lab.hybrid.fusion import overlap_at_k, reciprocal_rank_fusion


def test_rrf_sums_reciprocal_ranks():
    bm25 = [("a", 12.0), ("b", 9.0)]
    dense = [("b", 0.8), ("c", 0.6)]

    fused = dict(reciprocal_rank_fusion([bm25, dense], k_rrf=60))

    assert fused["a"] == approx(1 / 61)
    assert fused["b"] == approx(1 / 62 + 1 / 61)
    assert fused["c"] == approx(1 / 62)


def test_rrf_ignores_score_scale():
    small = [("a", 0.9), ("b", 0.1)]
    large = [("a", 900.0), ("b", 100.0)]

    assert reciprocal_rank_fusion([small]) == reciprocal_rank_fusion([large])


def test_rrf_counts_only_top_depth():
    results = [("a", 3.0), ("b", 2.0), ("c", 1.0)]

    assert set(dict(reciprocal_rank_fusion([results], depth=2))) == {"a", "b"}


def test_overlap_at_k():
    a = [("x", 3.0), ("y", 2.0), ("z", 1.0)]
    b = [("y", 3.0), ("w", 2.0), ("x", 1.0)]

    assert overlap_at_k(a, b, k=2) == 0.5
