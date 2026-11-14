import numpy as np

from retrieval_lab.dense.index import search


def test_returns_closest_docs():
    doc_vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32)
    query = np.array([1.0, 0.0], dtype=np.float32)

    results = dict(search(query, doc_vectors, ["a", "b", "c"], k=2))

    assert set(results) == {"a", "c"}
    assert results["a"] == 1.0
    assert abs(results["c"] - 0.6) < 1e-6


def test_k_larger_than_corpus_returns_all():
    doc_vectors = np.eye(3, dtype=np.float32)
    query = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    assert len(search(query, doc_vectors, ["a", "b", "c"], k=10)) == 3
