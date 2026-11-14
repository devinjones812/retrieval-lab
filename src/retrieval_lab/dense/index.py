"""Exact dense search: score every document against the query, keep the top k."""

import numpy as np

def search(
    query_vector: np.ndarray,
    doc_vectors: np.ndarray,
    doc_ids: list[str],
    k: int = 100,
) -> list[tuple[str, float]]:

    """Return the k best (doc_id, score) pairs, unsorted
    Vectors must be unit length, so the dot product is cosine similarity
    Shapes: (dim) and (n_docs, dim)"""

    scores = doc_vectors @ query_vector
    k = min(k, len(scores))
    top = np.argpartition(-scores, k - 1)[:k]
    return [(doc_ids[i], float(scores[i])) for i in top]
