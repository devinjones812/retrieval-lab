"""Paired randomization test: could the difference between two runs be random?"""

import numpy as np


def paired_randomization_test(
    a: dict[str, float],
    b: dict[str, float],
    trials: int = 10_000,
    seed: int = 0,
) -> tuple[float, float]:
    """Return (mean of a - b, two-sided p-value) over the queries both runs scored.
    Each trial flips the sign of each query's difference at random, which is what swapping the
    two runs' labels on that query does. The p-value is the fraction of trials whose mean
    difference is at least as far from zero as the real one."""
    query_ids = sorted(a.keys() & b.keys())
    if not query_ids:
        raise ValueError("no queries in common")

    diffs = np.array([a[query_id] - b[query_id] for query_id in query_ids])
    observed = diffs.mean()

    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(trials, len(diffs)))
    shuffled = (signs * diffs).mean(axis=1)
    # +1 counts the real assignment as one of the trials, so p is never exactly 0.
    extreme = np.count_nonzero(np.abs(shuffled) >= abs(observed) - 1e-12)
    return float(observed), (extreme + 1) / (trials + 1)
