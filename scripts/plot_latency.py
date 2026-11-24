"""Plot per-query p50 latency of each pipeline stage on each dataset, from the rerank results."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from retrieval_lab.eval.report import DATASETS

STAGES = ("query_encoding", "dense_search", "bm25", "fusion", "rerank")


def main() -> None:
    p50 = {
        dataset: json.loads((Path("results") / f"rerank_{dataset}.json").read_text())["latency_ms"]
        for dataset in DATASETS
    }

    x = np.arange(len(DATASETS))
    width = 0.16
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, stage in enumerate(STAGES):
        values = [p50[dataset][stage]["p50"] for dataset in DATASETS]
        ax.bar(x + (i - 2) * width, values, width, label=stage.replace("_", " "))

    ax.set_yscale("log")
    ax.set_ylabel("p50 latency per query (ms, log scale)")
    ax.set_xticks(x, DATASETS)
    ax.set_title("Per-query latency by pipeline stage (Apple Silicon, MPS)")
    ax.legend(ncols=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
    fig.tight_layout()

    output = Path("plots") / "latency_by_stage.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    print(output)


if __name__ == "__main__":
    main()
