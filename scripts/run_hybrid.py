"""Fuse BM25 with dense retrieval (truncated and chunked) using RRF, and evaluate every run."""

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from retrieval_lab.dense.chunking import CHUNK_DEPTH, max_per_document
from retrieval_lab.dense.encoder import DEFAULT_MODEL, Encoder
from retrieval_lab.dense.index import search
from retrieval_lab.dense.storage import embeddings_directory, load_embeddings
from retrieval_lab.eval.data import load_qrels, load_queries
from retrieval_lab.eval.metrics import evaluate, ndcg_per_query
from retrieval_lab.eval.report import DATASETS, git_revision
from retrieval_lab.hybrid.fusion import overlap_at_k, reciprocal_rank_fusion
from retrieval_lab.lexical.bm25 import BM25
from retrieval_lab.lexical.storage import index_directory, load_index
from retrieval_lab.lexical.tokenizer import Tokenizer

RUNS = ("bm25", "dense", "dense_chunked", "hybrid", "hybrid_chunked")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", help=f"default: all of {', '.join(DATASETS)}")
    parser.add_argument("--k-rrf", type=int, default=60)
    parser.add_argument("--depth", type=int, default=100, help="documents per run before fusion")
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
    embeddings_root = Path("data/embeddings")
    commit, dirty = git_revision()

    datasets_bar = tqdm(args.datasets, desc="datasets", unit="dataset", position=0)
    for dataset in datasets_bar:
        datasets_bar.set_postfix_str(dataset)
        dataset_path = Path("data/beir") / dataset
        queries = load_queries(dataset_path / "queries.jsonl")
        qrels = load_qrels(dataset_path / "qrels" / "test.tsv")

        bm25 = BM25(load_index(index_directory(Path("data/indexes"), dataset, Tokenizer())))
        doc_ids, doc_vectors, _ = load_embeddings(
            embeddings_directory(embeddings_root, dataset, DEFAULT_MODEL, encoder.max_length)
        )
        chunk_ids, chunk_vectors, _ = load_embeddings(
            embeddings_directory(
                embeddings_root, dataset, DEFAULT_MODEL, encoder.max_length, chunked=True
            )
        )

        runs = {name: {} for name in RUNS}
        overlaps = {"dense": [], "dense_chunked": []}
        for query_id in tqdm(qrels, desc=dataset, unit="query", position=1, leave=False):
            text = queries[query_id]
            query_vector = encoder.encode([text])[0]

            bm25_hits = bm25.search(text, k=args.depth)
            dense_hits = search(query_vector, doc_vectors, doc_ids, k=args.depth)
            chunked_hits = max_per_document(
                search(query_vector, chunk_vectors, chunk_ids, k=CHUNK_DEPTH), k=args.depth
            )

            runs["bm25"][query_id] = bm25_hits
            runs["dense"][query_id] = dense_hits
            runs["dense_chunked"][query_id] = chunked_hits
            runs["hybrid"][query_id] = reciprocal_rank_fusion(
                [bm25_hits, dense_hits], k_rrf=args.k_rrf, depth=args.depth
            )
            runs["hybrid_chunked"][query_id] = reciprocal_rank_fusion(
                [bm25_hits, chunked_hits], k_rrf=args.k_rrf, depth=args.depth
            )
            overlaps["dense"].append(overlap_at_k(bm25_hits, dense_hits, args.depth))
            overlaps["dense_chunked"].append(overlap_at_k(bm25_hits, chunked_hits, args.depth))

        quality = {name: evaluate(run, qrels, ks=ks) for name, run in runs.items()}
        result = {
            "dataset": dataset,
            "git": {"commit": commit, "dirty": dirty},
            "config": {
                "model": DEFAULT_MODEL,
                "k_rrf": args.k_rrf,
                "depth": args.depth,
                "chunk_depth": CHUNK_DEPTH,
                "ks": ks,
            },
            "queries": len(qrels),
            "quality": quality,
            "per_query_ndcg@10": {name: ndcg_per_query(run, qrels) for name, run in runs.items()},
            f"bm25_overlap@{args.depth}": {
                name: sum(values) / len(values) for name, values in overlaps.items()
            },
        }
        output = Path("results") / f"hybrid_{dataset}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        ndcg = "  ".join(f"{name}={quality[name]['ndcg@10']:.3f}" for name in RUNS)
        overlap = result[f"bm25_overlap@{args.depth}"]["dense"]
        tqdm.write(f"{dataset}: nDCG@10 {ndcg}  overlap@{args.depth}={overlap:.3f}")


if __name__ == "__main__":
    main()
