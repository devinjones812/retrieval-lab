"""Shared details every experiment script records: datasets, code revision, latency, memory."""

import math
import resource
import subprocess
import sys

DATASETS = ("scifact", "nfcorpus", "fiqa", "trec-covid")


def git_revision() -> tuple[str, bool]:
    """Return the short commit hash and whether the working tree has uncommitted changes."""
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    return commit, dirty


def percentile(sorted_values: list[float], fraction: float) -> float:
    """Return the smallest sample at or above the given fraction of the distribution."""
    position = math.ceil(fraction * len(sorted_values)) - 1
    return sorted_values[max(0, position)]


def peak_rss_bytes() -> int:
    """Return the process's peak resident set size in bytes."""
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kibibytes.
    return max_rss if sys.platform == "darwin" else max_rss * 1024
