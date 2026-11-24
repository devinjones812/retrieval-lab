"""Rerank the hybrid (BM25 + dense) top documents with a cross-encoder, and time every stage."""

import argparse
import json
import time
from pathlib import Path

from tqdm import tqdm

from retrieval_lab.dense.encoder import DEFAULT_MODEL, Encoder
from retrieval_lab.dense.index import search
from retrieval_lab.dense.storage import embeddings_directory, load_embeddings
from retrieval_lab.eval.data import load_corpus, load_qrels, load_queries
from retrieval_lab.eval.metrics import evaluate, ndcg_at_k, rank_documents
from retrieval_lab.eval.report import DATASETS, git_revision, percentile
from retrieval_lab.hybrid.fusion import reciprocal_rank_fusion
from retrieval_lab.lexical.bm25 import BM25
from retrieval_lab.lexical.storage import index_directory, load_index
from retrieval_lab.lexical.tokenizer import Tokenizer
from retrieval_lab.rerank.cross_encoder import DEFAULT_MODEL as RERANK_MODEL
from retrieval_lab.rerank.cross_encoder import CrossEncoder, rerank

RUNS = ("bm25", "dense", "hybrid", "reranked")
STAGES = ("query_encoding", "dense_search", "bm25", "fusion", "rerank")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", help=f"default: all of {', '.join(DATASETS)}")
    parser.add_argument("--depth", type=int, default=100, help="hybrid documents to rerank")
    parser.add_argument("--k-rrf", type=int, default=60)
    parser.add_argument("--ks", type=int, nargs="+", default=[10, 100])
    args = parser.parse_args()
    unknown = set(args.datasets) - set(DATASETS)
    if unknown:
        parser.error(f"unknown datasets: {', '.join(sorted(unknown))}")
    args.datasets = args.datasets or list(DATASETS)
    return args


def main() -> None:
    args = parse_args()
    ks = tuple(args.ks)
    encoder = Encoder(DEFAULT_MODEL)
    cross_encoder = CrossEncoder(RERANK_MODEL)
    commit, dirty = git_revision()

    datasets_bar = tqdm(args.datasets, desc="datasets", unit="dataset", position=0)
    for dataset in datasets_bar:
        datasets_bar.set_postfix_str(dataset)
        dataset_path = Path("data/beir") / dataset
        corpus = load_corpus(dataset_path / "corpus.jsonl")
        queries = load_queries(dataset_path / "queries.jsonl")
        qrels = load_qrels(dataset_path / "qrels" / "test.tsv")

        bm25 = BM25(load_index(index_directory(Path("data/indexes"), dataset, Tokenizer())))
        doc_ids, doc_vectors, _ = load_embeddings(
            embeddings_directory(Path("data/embeddings"), dataset, DEFAULT_MODEL, encoder.max_length)
        )

        runs = {name: {} for name in RUNS}
        seconds = {stage: [] for stage in STAGES}
        for query_id in tqdm(qrels, desc=dataset, unit="query", position=1, leave=False):
            text = queries[query_id]

            start = time.perf_counter()
            query_vector = encoder.encode([text])[0]
            seconds["query_encoding"].append(time.perf_counter() - start)

            start = time.perf_counter()
            dense_hits = search(query_vector, doc_vectors, doc_ids, k=args.depth)
            seconds["dense_search"].append(time.perf_counter() - start)

            start = time.perf_counter()
            bm25_hits = bm25.search(text, k=args.depth)
            seconds["bm25"].append(time.perf_counter() - start)

            start = time.perf_counter()
            hybrid_hits = reciprocal_rank_fusion(
                [bm25_hits, dense_hits], k_rrf=args.k_rrf, depth=args.depth
            )
            candidates = rank_documents(hybrid_hits)[: args.depth]
            seconds["fusion"].append(time.perf_counter() - start)

            start = time.perf_counter()
            reranked_hits = rerank(cross_encoder, text, candidates, corpus)
            seconds["rerank"].append(time.perf_counter() - start)

            runs["bm25"][query_id] = bm25_hits
            runs["dense"][query_id] = dense_hits
            runs["hybrid"][query_id] = hybrid_hits
            runs["reranked"][query_id] = reranked_hits

        quality = {name: evaluate(run, qrels, ks=ks) for name, run in runs.items()}
        # Kept so a paired significance test can compare runs without rerunning the models.
        per_query_ndcg10 = {
            name: {
                query_id: ndcg_at_k(rank_documents(hits), qrels[query_id], 10)
                for query_id, hits in run.items()
            }
            for name, run in runs.items()
        }
        latency_ms = {}
        for stage, values in seconds.items():
            ordered = sorted(values)
            latency_ms[stage] = {
                "p50": 1000 * percentile(ordered, 0.50),
                "p95": 1000 * percentile(ordered, 0.95),
            }

        result = {
            "dataset": dataset,
            "git": {"commit": commit, "dirty": dirty},
            "config": {
                "model": DEFAULT_MODEL,
                "rerank_model": RERANK_MODEL,
                "rerank_max_length": cross_encoder.max_length,
                "device": cross_encoder.device,
                "k_rrf": args.k_rrf,
                "depth": args.depth,
                "ks": ks,
            },
            "queries": len(qrels),
            "quality": quality,
            "latency_ms": latency_ms,
            "per_query_ndcg@10": per_query_ndcg10,
        }
        output = Path("results") / f"rerank_{dataset}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        ndcg = "  ".join(f"{name}={quality[name]['ndcg@10']:.3f}" for name in RUNS)
        rerank_ms = latency_ms["rerank"]
        tqdm.write(
            f"{dataset}: nDCG@10 {ndcg}  "
            f"rerank p50={rerank_ms['p50']:.0f}ms p95={rerank_ms['p95']:.0f}ms"
        )


if __name__ == "__main__":
    main()
