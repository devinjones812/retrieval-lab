"""Tests for retrieval_lab.eval.significance."""

import pytest

from retrieval_lab.eval.significance import paired_randomization_test


def test_identical_runs_are_not_significant():
    scores = {str(i): i / 10 for i in range(10)}

    difference, p_value = paired_randomization_test(scores, scores)

    assert difference == 0.0
    assert p_value == 1.0


def test_consistent_gain_is_significant():
    a = {str(i): 0.6 for i in range(50)}
    b = {str(i): 0.4 for i in range(50)}

    difference, p_value = paired_randomization_test(a, b)

    assert difference == pytest.approx(0.2)
    assert p_value < 0.001


def test_mixed_differences_are_not_significant():
    a = {"q1": 1.0, "q2": 0.0, "q3": 1.0, "q4": 0.0}
    b = {"q1": 0.0, "q2": 1.0, "q3": 0.0, "q4": 1.0}

    _, p_value = paired_randomization_test(a, b)

    assert p_value > 0.5


def test_only_shared_queries_count():
    a = {"q1": 0.5, "only_a": 1.0}
    b = {"q1": 0.5, "only_b": 0.0}

    difference, _ = paired_randomization_test(a, b)

    assert difference == 0.0


def test_no_shared_queries_raises():
    with pytest.raises(ValueError):
        paired_randomization_test({"q1": 1.0}, {"q2": 1.0})


def test_same_seed_gives_same_p_value():
    a = {str(i): (i % 3) / 2 for i in range(30)}
    b = {str(i): (i % 2) / 2 for i in range(30)}

    assert paired_randomization_test(a, b) == paired_randomization_test(a, b)
