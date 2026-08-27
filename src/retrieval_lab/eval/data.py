"""Loaders for the BEIR datasets under data/beir/<name>/.

The only module that knows BEIR's on-disk formats. Everything above it works with plain dicts
keyed on BEIR's string ids, and nothing here tokenizes, filters by split, or assigns the integer
document numbers the index layer uses.
"""

import json
from pathlib import Path


def load_corpus(path: Path) -> dict[str, str]:
    corpus: dict[str, str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            corpus[doc["_id"]] = f"{doc['title']} {doc['text']}".strip()
    return corpus


def load_queries(path: Path) -> dict[str, str]:
    queries: dict[str, str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            query = json.loads(line)
            queries[query["_id"]] = query["text"]
    return queries


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8") as f:
        next(f)  # skips header
        for line in f:
            query_id, doc_id, score = line.rstrip("\n").split("\t")
            grade = int(score)
            if grade <= 0:
                continue
            qrels.setdefault(query_id, {})[doc_id] = grade
    return qrels
