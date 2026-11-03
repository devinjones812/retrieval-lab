# Retrieval Lab

A learning-focused information retrieval system built from first principles over four BEIR
datasets (~238k documents).

The four datasets — SciFact, NFCorpus, FiQA, and TREC-COVID — were chosen to span corpus scale
(3.6k–171k documents), domain, query style, and qrels depth under single-machine constraints.
Results are reported per dataset against published per-dataset baselines, not as a BEIR suite
average.

Pipeline:

1. Evaluation, inverted index, and BM25
2. Dense retrieval with a pretrained encoder and exact vector search
3. Hybrid search with reciprocal rank fusion
4. Cross-encoder reranking

Metrics, the inverted index, BM25, exact search, and fusion are hand-written. Metrics are checked
against `pytrec_eval`, and the encoder wrapper against `sentence-transformers`.

## Status

Completed:

- Downloaded SciFact, NFCorpus, FiQA, and TREC-COVID.
- Implemented BEIR corpus, query, and qrels loaders.
- Implemented nDCG@k, Recall@k, MRR@k, and evaluation aggregation.
- Implemented a configurable tokenizer, inverted index, BM25, compact index persistence, and
  automatic index reuse.
- Evaluated BM25 on all four datasets with recorded configuration and timings.
- Added 82 passing tests, including graded metric agreement with `pytrec_eval`.

Next: establish an exact dense-retrieval baseline.

## Commands

```bash
uv sync
uv run python scripts/download_data.py
uv run pytest
uv run python scripts/run_bm25.py scifact
```

Downloaded data and model checkpoints are untracked. Results and plots will be committed as the
measured evidence for each phase.
