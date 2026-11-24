"""Draw the README plots: nDCG@10 by pipeline stage, and per-query latency by stage."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from retrieval_lab.eval.report import DATASETS

QUALITY_RUNS = (
    ("BM25", "hybrid", "bm25"),
    ("dense", "hybrid", "dense"),
    ("hybrid", "hybrid", "hybrid"),
    ("hybrid + rerank", "rerank", "reranked"),
)
LATENCY_STAGES = ("query_encoding", "dense_search", "bm25", "fusion", "rerank")


def load(prefix: str, dataset: str) -> dict:
    return json.loads((Path("results") / f"{prefix}_{dataset}.json").read_text(encoding="utf-8"))


def grouped_bars(ax, series: dict[str, list[float]], fmt: str | None = None) -> None:
    x = np.arange(len(DATASETS))
    width = 0.8 / len(series)
    for i, (label, values) in enumerate(series.items()):
        bars = ax.bar(x + (i - (len(series) - 1) / 2) * width, values, width, label=label)
        if fmt:
            ax.bar_label(bars, fmt=fmt, fontsize=7, padding=2)
    ax.set_xticks(x, DATASETS)
    ax.legend(ncols=len(series), loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)


def save(fig, name: str) -> None:
    output = Path("plots") / name
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    print(output)


def plot_quality() -> None:
    series = {
        label: [load(prefix, dataset)["quality"][run]["ndcg@10"] for dataset in DATASETS]
        for label, prefix, run in QUALITY_RUNS
    }
    fig, ax = plt.subplots(figsize=(9, 4.5))
    grouped_bars(ax, series, fmt="%.2f")
    ax.set_ylabel("nDCG@10")
    ax.set_ylim(0, 0.85)
    ax.set_title("Retrieval quality by pipeline stage")
    save(fig, "ndcg_by_stage.png")


def plot_latency() -> None:
    series = {
        stage.replace("_", " "): [
            load("rerank", dataset)["latency_ms"][stage]["p50"] for dataset in DATASETS
        ]
        for stage in LATENCY_STAGES
    }
    fig, ax = plt.subplots(figsize=(9, 4.5))
    grouped_bars(ax, series)
    ax.set_yscale("log")
    ax.set_ylabel("p50 latency per query (ms, log scale)")
    ax.set_title("Per-query latency by pipeline stage (Apple Silicon, MPS)")
    save(fig, "latency_by_stage.png")


def main() -> None:
    plot_quality()
    plot_latency()


if __name__ == "__main__":
    main()
