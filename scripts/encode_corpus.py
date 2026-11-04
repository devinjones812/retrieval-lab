"""Encode BEIR corpora with the dense encoder and cache the vectors on disk."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from tqdm import tqdm

from retrieval_lab.dense.encoder import DEFAULT_MODEL, Encoder
from retrieval_lab.dense.storage import METADATA_FILE, save_embeddings
from retrieval_lab.eval.data import load_corpus

DATASETS = ("scifact", "nfcorpus", "fiqa", "trec-covid")
PROGRESS_STEP = 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", help=f"default: all of {', '.join(DATASETS)}")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cache-root", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    unknown = set(args.datasets) - set(DATASETS)
    if unknown:
        parser.error(f"unknown datasets: {', '.join(sorted(unknown))}")
    args.datasets = args.datasets or list(DATASETS)
    return args


def cache_directory(root: Path, dataset: str, model_name: str, max_length: int) -> Path:
    model_key = model_name.split("/")[-1]
    return root / dataset / f"{model_key}_maxlen-{max_length}"


def main() -> None:
    args = parse_args()
    encoder = Encoder(args.model, max_length=args.max_length)
    print(f"model={args.model} device={encoder.device} max_length={args.max_length}")

    datasets_bar = tqdm(args.datasets, desc="datasets", unit="dataset", position=0)
    for dataset in datasets_bar:
        datasets_bar.set_postfix_str(dataset)
        directory = cache_directory(args.cache_root, dataset, args.model, args.max_length)
        if (directory / METADATA_FILE).is_file() and not args.rebuild:
            tqdm.write(f"{dataset}: cached at {directory}, skipping")
            continue

        corpus = load_corpus(Path("data/beir") / dataset / "corpus.jsonl")
        doc_ids = list(corpus)
        texts = list(corpus.values())

        # Longest first, so similar lengths share a batch and padding shrinks (FiQA: 256 -> 142
        # tokens per batch, ~1.6x faster). Longest first also hits any out-of-memory error early.
        order = np.argsort([-len(text) for text in texts])
        sorted_texts = [texts[i] for i in order]

        started = perf_counter()
        parts = []
        with tqdm(total=len(texts), desc=dataset, unit="doc", position=1, leave=False) as docs_bar:
            for start in range(0, len(texts), PROGRESS_STEP):
                part = sorted_texts[start : start + PROGRESS_STEP]
                parts.append(encoder.encode(part, batch_size=args.batch_size))
                docs_bar.update(len(part))
        vectors = np.empty((len(texts), encoder.dimension), dtype=np.float32)
        vectors[order] = np.concatenate(parts)
        seconds = perf_counter() - started

        save_embeddings(
            directory, doc_ids, vectors, model_name=args.model, max_length=args.max_length
        )
        tqdm.write(
            f"{dataset}: {len(doc_ids):,} docs in {seconds:.1f}s "
            f"({len(doc_ids) / seconds:,.0f} docs/s), {vectors.nbytes / 2**20:.1f} MiB -> {directory}"
        )


if __name__ == "__main__":
    main()
