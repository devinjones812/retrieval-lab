"""Test whether the nDCG@10 differences between pipeline stages could be random."""

import json
from pathlib import Path

from retrieval_lab.eval.report import DATASETS
from retrieval_lab.eval.significance import paired_randomization_test

# (results file prefix, run a, run b): each row asks "is a better than b?"
COMPARISONS = (
    ("hybrid", "hybrid", "bm25"),
    ("hybrid", "hybrid", "dense"),
    ("hybrid", "dense_chunked", "dense"),
    ("hybrid", "hybrid_chunked", "hybrid"),
    ("rerank", "reranked", "hybrid"),
)


def main() -> None:
    results = {}
    print(f"{'dataset':<11} {'comparison':<26} {'diff':>7} {'p':>7}")
    for dataset in DATASETS:
        results[dataset] = {}
        for prefix, a, b in COMPARISONS:
            path = Path("results") / f"{prefix}_{dataset}.json"
            per_query = json.loads(path.read_text(encoding="utf-8"))["per_query_ndcg@10"]
            difference, p_value = paired_randomization_test(per_query[a], per_query[b])
            name = f"{a} vs {b}"
            results[dataset][name] = {"difference": difference, "p_value": p_value}
            flag = "*" if p_value < 0.05 else ""
            print(f"{dataset:<11} {name:<26} {difference:+7.3f} {p_value:7.4f} {flag}")

    output = Path("results") / "significance.json"
    output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
