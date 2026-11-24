"""Tests for retrieval_lab.rerank.cross_encoder."""

import numpy as np
import pytest
import torch

from retrieval_lab.rerank.cross_encoder import CrossEncoder, rerank

QUERY = "what causes loss of smell in covid"
RELEVANT = "SARS-CoV-2 infects olfactory support cells, which explains anosmia in COVID-19 patients."
IRRELEVANT = "The stock market closed higher on Friday after strong earnings reports."


@pytest.fixture(scope="module")
def cross_encoder() -> CrossEncoder:
    return CrossEncoder(device="cpu")


@pytest.mark.slow
def test_score_returns_one_float32_per_document(cross_encoder: CrossEncoder):
    scores = cross_encoder.score(QUERY, [RELEVANT, IRRELEVANT, "short"], batch_size=2)

    assert scores.shape == (3,)
    assert scores.dtype == np.float32


@pytest.mark.slow
def test_score_empty_list_returns_empty_array(cross_encoder: CrossEncoder):
    assert cross_encoder.score(QUERY, []).shape == (0,)


@pytest.mark.slow
def test_relevant_document_scores_higher(cross_encoder: CrossEncoder):
    relevant, irrelevant = cross_encoder.score(QUERY, [RELEVANT, IRRELEVANT])

    assert relevant > irrelevant


@pytest.mark.slow
def test_scores_come_back_in_input_order(cross_encoder: CrossEncoder):
    documents = ["short", RELEVANT + " " + IRRELEVANT, IRRELEVANT, RELEVANT]

    batched = cross_encoder.score(QUERY, documents, batch_size=2)
    one_at_a_time = [cross_encoder.score(QUERY, [document])[0] for document in documents]

    assert np.allclose(batched, one_at_a_time, atol=1e-4)


@pytest.mark.slow
def test_long_document_keeps_the_query(cross_encoder: CrossEncoder):
    long_doc = RELEVANT + " filler" * 2000
    batch = cross_encoder.tokenizer(
        QUERY, long_doc, truncation="only_second", max_length=cross_encoder.max_length
    )

    assert len(batch["input_ids"]) == cross_encoder.max_length
    assert cross_encoder.tokenizer.decode(batch["input_ids"]).startswith("[CLS] " + QUERY)


@pytest.mark.slow
def test_matches_sentence_transformers(cross_encoder: CrossEncoder):
    from sentence_transformers import CrossEncoder as Reference

    reference = Reference(cross_encoder.model_name, device="cpu")
    theirs = reference.predict([(QUERY, RELEVANT), (QUERY, IRRELEVANT)], activation_fn=torch.nn.Identity())
    ours = cross_encoder.score(QUERY, [RELEVANT, IRRELEVANT])

    assert np.allclose(ours, theirs, atol=1e-4)


@pytest.mark.slow
def test_rerank_pairs_ids_with_scores(cross_encoder: CrossEncoder):
    texts = {"a": RELEVANT, "b": IRRELEVANT}

    results = rerank(cross_encoder, QUERY, ["b", "a"], texts)

    assert [doc_id for doc_id, _ in results] == ["b", "a"]
    assert dict(results)["a"] > dict(results)["b"]


@pytest.mark.slow
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple GPU")
def test_fp16_on_mps_matches_fp32_on_cpu(cross_encoder: CrossEncoder):
    gpu = CrossEncoder(device="mps")

    ours = gpu.score(QUERY, [RELEVANT, IRRELEVANT])
    reference = cross_encoder.score(QUERY, [RELEVANT, IRRELEVANT])

    assert np.allclose(ours, reference, atol=0.05)
