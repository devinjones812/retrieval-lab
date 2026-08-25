# Retrieval Lab

A complete information retrieval system built from the index up over ~238k BEIR documents, in
four layers: a hand-written inverted index with BM25, a fine-tuned dense retriever trained with
contrastive learning and hard-negative mining, approximate nearest neighbor indexes (HNSW and
IVF-PQ) benchmarked against exact search, and incremental index updates. Every layer is measured
on BEIR with nDCG@10, Recall@100, and MRR.

The metrics, index, BM25 scoring, training loop, negative mining, and ANN structures are hand-written, then checked against `pytrec_eval`,
`faiss`, and `hnswlib`.

**Status:** setup complete, all four BEIR datasets downloaded, no retrieval code written yet.
Next is the evaluation harness.

## Docs

| | |
| --- | --- |
| [`docs/project-overview.md`](docs/project-overview.md) | Start here. Core concepts, settled decisions, repo configuration, data layout, and the four-week plan. |
| [`docs/writeup.md`](docs/writeup.md) | What this is and why, including scope limits. |
| [`docs/reading-list.md`](docs/reading-list.md) | Background papers and articles, ordered by week. |
| [`docs/LOG.md`](docs/LOG.md) | Daily notes, numbers, and surprises. |

## Running things

```bash
uv sync                              # install/refresh the venv
uv run python scripts/download_data.py
uv run pytest
uv run ruff format . && uv run ruff check .
```

Results land in `results/` as JSON and `plots/` as PNGs, both committed — the numbers are the
artifact. This README gets rewritten at the end with the final results table.
