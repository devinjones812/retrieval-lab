"""Evaluate exact dense search on one BEIR dataset, using cached corpus embeddings."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from retrieval_lab.dense.chunking import CHUNK_DEPTH, max_per_document
from retrieval_lab.dense.encoder import DEFAULT_MODEL, Encoder
from retrieval_lab.dense.index import search
from retrieval_lab.dense.storage import embeddings_directory, load_embeddings
from retrieval_lab.eval.data import load_qrels, load_queries
from retrieval_lab.eval.metrics import evaluate
from retrieval_lab.eval.report import DATASETS, git_revision, peak_rss_bytes, percentile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", help="default: mps (fp16) if available, else cpu (fp32)")
    parser.add_argument("--ks", type=int, nargs="+", default=[10, 100])
    parser.add_argument("--chunk", action="store_true", help="score documents by their best chunk")
    parser.add_argument("--embeddings", type=Path, help="default: the encode_corpus.py cache")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def latency_summary(latencies_ms: list[float]) -> dict[str, float]:
    ordered = sorted(latencies_ms)
    return {
        "mean_ms": sum(ordered) / len(ordered),
        "p50_ms": percentile(ordered, 0.50),
        "p95_ms": percentile(ordered, 0.95),
    }


def main() -> None:
    args = parse_args()
    ks = tuple(args.ks)
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("--ks must contain positive integers")

    dataset_path = Path("data/beir") / args.dataset
    queries = load_queries(dataset_path / "queries.jsonl")
    qrels = load_qrels(dataset_path / "qrels" / "test.tsv")

    embeddings_dir = args.embeddings or embeddings_directory(
        Path("data/embeddings"), args.dataset, args.model, args.max_length, args.chunk
    )
    load_started = perf_counter()
    doc_ids, doc_vectors, metadata = load_embeddings(embeddings_dir)
    load_seconds = perf_counter() - load_started
    if (metadata["model_name"], metadata["max_length"]) != (args.model, args.max_length):
        raise ValueError("cached embeddings were made with a different model or max_length")

    encoder = Encoder(args.model, max_length=args.max_length, device=args.device)
    encoder.encode(["warm-up"])  # The first call compiles GPU kernels; keep it out of the timings.

    # One query at a time, the way a live search system receives them.
    run = {}
    encode_ms = []
    search_ms = []
    for query_id in qrels:
        started = perf_counter()
        query_vector = encoder.encode([queries[query_id]])[0]
        encoded = perf_counter()
        if args.chunk:
            hits = search(query_vector, doc_vectors, doc_ids, k=CHUNK_DEPTH)
            run[query_id] = max_per_document(hits, k=max(ks))
        else:
            run[query_id] = search(query_vector, doc_vectors, doc_ids, k=max(ks))
        searched = perf_counter()
        encode_ms.append((encoded - started) * 1000)
        search_ms.append((searched - encoded) * 1000)

    metrics = evaluate(run, qrels, ks=ks)
    commit, dirty = git_revision()
    result = {
        "dataset": args.dataset,
        "git": {"commit": commit, "dirty": dirty},
        "config": {
            "model": args.model,
            "max_length": args.max_length,
            "device": encoder.device,
            "chunk": args.chunk,
            "embeddings": str(embeddings_dir),
            "ks": ks,
        },
        "counts": {
            "documents": len(set(doc_ids)),
            "vectors": len(doc_ids),
            "queries": len(qrels),
            "short_runs": sum(len(hits) < max(ks) for hits in run.values()),
            "dimension": doc_vectors.shape[1],
        },
        "quality": metrics,
        "timing": {
            "load_seconds": load_seconds,
            "encode": latency_summary(encode_ms),
            "search": latency_summary(search_ms),
            "total": latency_summary([e + s for e, s in zip(encode_ms, search_ms)]),
        },
        "memory": {
            "peak_rss_bytes": peak_rss_bytes(),
            "vectors_bytes": doc_vectors.nbytes,
        },
    }

    name = "dense_chunked" if args.chunk else "dense"
    output = args.output or Path("results") / f"{name}_{args.dataset}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    timing = result["timing"]
    print(f"{args.dataset}: {metrics}")
    print(
        f"encode p50={timing['encode']['p50_ms']:.2f}ms p95={timing['encode']['p95_ms']:.2f}ms, "
        f"search p50={timing['search']['p50_ms']:.2f}ms p95={timing['search']['p95_ms']:.2f}ms, "
        f"vectors={doc_vectors.nbytes / 2**20:.0f}MiB, result={output}"
    )


if __name__ == "__main__":
    main()
