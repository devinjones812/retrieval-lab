# Retrieval Lab

A retrieval pipeline built from first principles and measured on four BEIR datasets
(~238k documents): BM25, dense retrieval, hybrid fusion, and cross-encoder reranking.

Hand-written: evaluation metrics, tokenizer, inverted index, BM25, exact vector search, chunking
with max-passage scoring, reciprocal rank fusion, the cross-encoder wrapper, and a paired
significance test. Checked against references: metrics against `pytrec_eval`, the encoder
against `sentence-transformers`, BM25 and dense scores against published BEIR numbers.

## Pipeline

1. **BM25** over an inverted index (`k1=1.2`, `b=0.75`).
2. **Dense**: `all-MiniLM-L6-v2` embeddings, exact dot-product search. Optional chunking:
   254-token windows with 50-token overlap, document score = best chunk (MaxP).
3. **Hybrid**: reciprocal rank fusion of BM25 and dense top 100 (`k=60`).
4. **Rerank**: `cross-encoder/ms-marco-MiniLM-L-6-v2` rescores the hybrid top 100.

No setting was tuned on test data. All values are standard defaults.

## Results

nDCG@10 / Recall@100 / MRR@10 per dataset. Datasets are never averaged.

| Stage | SciFact | NFCorpus | FiQA | TREC-COVID |
|---|---|---|---|---|
| BM25 | 0.688 / 0.921 / 0.652 | 0.322 / 0.248 / 0.526 | 0.250 / 0.552 / 0.310 | 0.603 / 0.112 / 0.880 |
| Dense | 0.645 / 0.925 / 0.605 | 0.315 / 0.312 / 0.502 | 0.369 / 0.706 / 0.445 | 0.474 / 0.085 / 0.724 |
| Dense, chunked | 0.651 / 0.930 / 0.607 | 0.320 / 0.313 / 0.517 | 0.373 / 0.710 / 0.447 | 0.498 / 0.091 / 0.721 |
| Hybrid | **0.716** / 0.955 / 0.684 | **0.354** / 0.323 / 0.555 | 0.366 / 0.705 / 0.439 | 0.667 / 0.108 / 0.876 |
| Hybrid, chunked | 0.709 / 0.959 / 0.673 | 0.354 / 0.325 / 0.558 | 0.365 / 0.707 / 0.433 | 0.664 / 0.111 / 0.889 |
| Hybrid + rerank | 0.687 / 0.955 / 0.657 | 0.352 / 0.323 / 0.578 | **0.370** / 0.705 / 0.439 | **0.734** / 0.108 / 0.857 |

Test queries: SciFact 300, NFCorpus 323, FiQA 648, TREC-COVID 50.

### Which differences are real

Paired randomization test on per-query nDCG@10 (10,000 trials, `scripts/compare_runs.py`).

| Comparison | SciFact | NFCorpus | FiQA | TREC-COVID |
|---|---|---|---|---|
| Hybrid vs BM25 | +0.028 (p=0.02) | +0.031 (p<0.001) | +0.116 (p<0.001) | +0.063 (p=0.02) |
| Hybrid vs dense | +0.071 (p<0.001) | +0.038 (p<0.001) | −0.003 (p=0.73) | +0.193 (p<0.001) |
| Chunked vs truncated dense | +0.006 (p=0.56) | +0.005 (p=0.46) | +0.004 (p=0.34) | +0.025 (p=0.04) |
| Hybrid chunked vs hybrid | −0.008 (p=0.30) | +0.001 (p=0.85) | −0.001 (p=0.78) | −0.002 (p=0.81) |
| Rerank vs hybrid | −0.029 (p=0.06) | −0.002 (p=0.74) | +0.004 (p=0.61) | +0.068 (p=0.06) |

20 tests at p < 0.05 would give about one false positive by chance alone. With a Bonferroni
correction (p < 0.0025), only the p < 0.001 results hold.

### What the results show

- **Hybrid beats each retriever alone**, clearly, on every dataset except FiQA, where BM25 is
  much weaker and its equal RRF vote cancels the gain.
- **Chunking does not matter here.** The documents are abstracts that state their topic early.
  After fusion the effect is zero, because BM25 already reads the full text.
- **Reranking is not a free win.** It added +0.068 on TREC-COVID (natural questions, like the
  MS MARCO training data) and −0.029 on SciFact (claims, not questions). Neither is significant
  with 50 and 300 queries. The SciFact score matches the published BEIR number for the same
  reranker (0.688).
- **TREC-COVID dense scores are a lower bound.** 39% of the dense top 10 was never judged,
  versus 13% for BM25: the 2020 judgment pools came from lexical systems.

### Latency

![Per-query p50 latency by pipeline stage](plots/latency_by_stage.png)

Per-query p50 on Apple Silicon (MPS, fp16). Reranking 100 candidates costs 146–207 ms, the
largest cost on every dataset. Query encoding is a flat ~4 ms. Exact dense search grows with corpus size but
stays under 4 ms at 171k documents, so approximate search is not needed at this scale. The
pure-Python BM25 is the second cost on large corpora (75 ms on TREC-COVID). Sorting rerank
candidates by length before batching cut padding and rerank time by up to 35% with identical
scores.

## Limitations

- ~238k documents on one laptop. Conclusions may not hold at web scale.
- MiniLM (2021) is a small, older encoder. Newer models score higher.
- TREC-COVID has 50 queries and incomplete judgments.
- BEIR judges whole documents, so chunk-level retrieval quality is not measured.

## Commands

```bash
uv sync
uv run python scripts/download_data.py
uv run pytest                              # 126 tests; -m "not slow" skips model downloads
uv run python scripts/run_bm25.py          # builds and caches inverted indexes
uv run python scripts/encode_corpus.py     # add --chunk for chunk vectors
uv run python scripts/run_dense.py         # add --chunk for MaxP
uv run python scripts/run_hybrid.py
uv run python scripts/run_rerank.py
uv run python scripts/compare_runs.py
uv run python scripts/plot_latency.py
```

Each runner takes dataset names (default: all four) and writes `results/<stage>_<dataset>.json`
with the git commit, configuration, metrics, and latency.

Setup notes:

- Hugging Face downloads are slow by default. Set `HF_XET_HIGH_PERFORMANCE=1`.
- `.env` is not loaded automatically. `hf auth login` stores the token.

Data and model checkpoints are untracked. Result JSON and plots are committed.

More: `docs/project-overview.md` (plan and rules), `docs/LOG.md` (daily log),
`docs/interview-notes.md`, `docs/next-steps.md` (expansion options).
