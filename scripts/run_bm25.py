"""Build an in-memory BM25 index and evaluate it on one BEIR dataset."""

import argparse
import json
import math
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from retrieval_lab.eval.data import load_corpus, load_qrels, load_queries
from retrieval_lab.eval.metrics import evaluate
from retrieval_lab.lexical.bm25 import BM25
from retrieval_lab.lexical.index import InvertedIndex
from retrieval_lab.lexical.storage import (
    FORMAT_VERSION,
    METADATA_FILE,
    POSTINGS_FILE,
    load_index,
    save_index,
)
from retrieval_lab.lexical.tokenizer import Tokenizer


DATASETS = ("scifact", "nfcorpus", "fiqa", "trec-covid")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--ks", type=int, nargs="+", default=[10, 100])
    parser.add_argument("--no-stemming", action="store_true")
    parser.add_argument("--keep-stopwords", action="store_true")
    parser.add_argument("--preserve-case", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--index-cache-root", type=Path, default=Path("data/indexes"))
    parser.add_argument("--rebuild-index", action="store_true")
    return parser.parse_args()


def percentile(sorted_values: list[float], fraction: float) -> float:
    """Return the smallest sample at or above the given fraction of the distribution."""
    position = math.ceil(fraction * len(sorted_values)) - 1
    return sorted_values[max(0, position)]


def peak_rss_bytes() -> int:
    """Return the process's peak resident set size in bytes."""
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kibibytes.
    return max_rss if sys.platform == "darwin" else max_rss * 1024


def git_revision() -> tuple[str, bool]:
    commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"],
        text=True,
    ).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain"],
            text=True,
        ).strip()
    )
    return commit, dirty


def main() -> None:
    args = parse_args()
    ks = tuple(args.ks)
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("--ks must contain positive integers")

    dataset_path = Path("data/beir") / args.dataset

    load_started = perf_counter()
    queries = load_queries(dataset_path / "queries.jsonl")
    qrels = load_qrels(dataset_path / "qrels" / "test.tsv")
    load_seconds = perf_counter() - load_started

    tokenizer = Tokenizer(
        lowercase=not args.preserve_case,
        remove_stopwords=not args.keep_stopwords,
        stem=not args.no_stemming,
    )
    cache_name = (
        f"format-{FORMAT_VERSION}_"
        f"lowercase-{int(tokenizer.lowercase)}_"
        f"stopwords-{int(tokenizer.remove_stopwords)}_"
        f"stem-{int(tokenizer.stem)}"
    )
    cache_directory = args.index_cache_root / args.dataset / cache_name
    cache_exists = (
        (cache_directory / METADATA_FILE).is_file()
        and (cache_directory / POSTINGS_FILE).is_file()
    )

    index_started = perf_counter()
    if cache_exists and not args.rebuild_index:
        index = load_index(cache_directory)
        requested_config = (tokenizer.lowercase, tokenizer.remove_stopwords, tokenizer.stem)
        cached_config = (
            index.tokenizer.lowercase,
            index.tokenizer.remove_stopwords,
            index.tokenizer.stem,
        )
        if cached_config != requested_config:
            raise ValueError("cached index tokenizer configuration does not match this run")
        index_action = "loaded"
    else:
        corpus_started = perf_counter()
        corpus = load_corpus(dataset_path / "corpus.jsonl")
        load_seconds += perf_counter() - corpus_started
        index = InvertedIndex(tokenizer)
        index.build(corpus)
        save_index(index, cache_directory)
        index_action = "built"
    index_seconds = perf_counter() - index_started

    retriever = BM25(index, k1=args.k1, b=args.b)
    run = {}
    query_latencies_ms = []
    for query_id in qrels:
        query_started = perf_counter()
        run[query_id] = retriever.search(queries[query_id], k=max(ks))
        query_latencies_ms.append((perf_counter() - query_started) * 1000)
    retrieval_seconds = sum(query_latencies_ms) / 1000
    latencies = sorted(query_latencies_ms)

    metrics = evaluate(run, qrels, ks=ks)
    commit, dirty = git_revision()
    documents = index.num_documents
    postings_count = sum(len(postings) for postings in index.postings.values())
    index_bytes = sum(
        (cache_directory / name).stat().st_size for name in (METADATA_FILE, POSTINGS_FILE)
    )
    result = {
        "dataset": args.dataset,
        "git": {"commit": commit, "dirty": dirty},
        "config": {
            "k1": args.k1,
            "b": args.b,
            "lowercase": tokenizer.lowercase,
            "remove_stopwords": tokenizer.remove_stopwords,
            "stem": tokenizer.stem,
            "ks": ks,
        },
        "counts": {
            "documents": documents,
            "queries": len(qrels),
            "terms": len(index.postings),
            "postings": postings_count,
        },
        "quality": metrics,
        "timing": {
            "load_seconds": load_seconds,
            "index_action": index_action,
            "index_seconds": index_seconds,
            "retrieval_seconds": retrieval_seconds,
            "query_mean_ms": retrieval_seconds * 1000 / len(latencies),
            "query_p50_ms": percentile(latencies, 0.50),
            "query_p95_ms": percentile(latencies, 0.95),
            "queries_per_second": len(latencies) / retrieval_seconds,
        },
        "memory": {
            "peak_rss_bytes": peak_rss_bytes(),
        },
        "storage": {
            "cache_directory": str(cache_directory),
            "index_bytes": index_bytes,
            "bytes_per_document": index_bytes / documents,
            "bytes_per_posting": index_bytes / postings_count,
        },
    }

    output = args.output or Path("results") / f"bm25_{args.dataset}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"{args.dataset}: {metrics}")
    print(
        f"index {index_action}={index_seconds:.3f}s, "
        f"query mean={result['timing']['query_mean_ms']:.3f}ms "
        f"p95={result['timing']['query_p95_ms']:.3f}ms, "
        f"peak_rss={result['memory']['peak_rss_bytes'] / 2**20:.0f}MiB, "
        f"result={output}"
    )


if __name__ == "__main__":
    main()
