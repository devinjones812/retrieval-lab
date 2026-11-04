"""Tests for retrieval_lab.dense.encoder."""

import numpy as np
import pytest
import torch

from retrieval_lab.dense.encoder import Encoder, l2_normalize, mean_pool


def test_mean_pool_ignores_padding_tokens():
    hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])

    pooled = mean_pool(hidden, mask)

    assert torch.allclose(pooled, torch.tensor([[2.0, 3.0]]))


def test_mean_pool_handles_each_row_separately():
    hidden = torch.tensor(
        [
            [[2.0], [4.0]],
            [[6.0], [0.0]],
        ]
    )
    mask = torch.tensor([[1, 1], [1, 0]])

    assert torch.allclose(mean_pool(hidden, mask), torch.tensor([[3.0], [6.0]]))


def test_l2_normalize_produces_unit_rows():
    vectors = torch.tensor([[3.0, 4.0], [0.0, 2.0]])

    normalized = l2_normalize(vectors)

    assert torch.allclose(normalized, torch.tensor([[0.6, 0.8], [0.0, 1.0]]))


def test_l2_normalize_leaves_zero_vector_at_zero():
    assert torch.equal(l2_normalize(torch.zeros(1, 3)), torch.zeros(1, 3))


@pytest.fixture(scope="module")
def encoder() -> Encoder:
    return Encoder(device="cpu")


@pytest.mark.slow
def test_encode_returns_unit_float32_rows(encoder: Encoder):
    vectors = encoder.encode(["a short text", "another text"])

    assert vectors.shape == (2, encoder.dimension)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


@pytest.mark.slow
def test_encode_empty_list_returns_empty_matrix(encoder: Encoder):
    assert encoder.encode([]).shape == (0, encoder.dimension)


@pytest.mark.slow
def test_encode_matches_sentence_transformers(encoder: Encoder):
    from sentence_transformers import SentenceTransformer

    texts = [
        "BM25 ranks documents by term frequency.",
        "Dense retrieval compares embeddings.",
        "short",
    ]
    reference = SentenceTransformer(encoder.model_name, device="cpu")
    reference.max_seq_length = encoder.max_length

    ours = encoder.encode(texts, batch_size=2)
    theirs = reference.encode(texts, normalize_embeddings=True)

    cosine = (ours * theirs).sum(axis=1)
    assert np.all(cosine > 0.999)


@pytest.mark.slow
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple GPU")
def test_fp16_on_mps_matches_fp32_on_cpu(encoder: Encoder):
    texts = [
        "Statins reduce stroke risk in older adults.",
        "Vitamin D supplementation lowers fracture risk.",
    ]
    gpu = Encoder(device="mps")

    cosine = (gpu.encode(texts) * encoder.encode(texts)).sum(axis=1)
    assert np.all(cosine > 0.999)
