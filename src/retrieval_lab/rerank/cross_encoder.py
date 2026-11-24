"""Score (query, document) pairs by reading both texts together in one transformer pass."""

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoder:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        max_length: int = 512,
        device: str | None = None,
    ) -> None:

        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"

        self.model_name = model_name
        self.max_length = max_length
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
        if device == "mps":
            self._model.half()

    @torch.inference_mode()
    def score(self, query: str, documents: list[str], *, batch_size: int = 32) -> np.ndarray:
        """Return one relevance logit per document, as a float32 array.
        Logits are unbounded and only meaningful for ordering, like BM25 scores"""
        if not documents:
            return np.empty(0, dtype=np.float32)

        # Longest first, so similar lengths share a batch and padding shrinks (see encode_corpus.py).
        order = np.argsort([-len(document) for document in documents])
        sorted_docs = [documents[i] for i in order]

        scores = []
        for start in range(0, len(sorted_docs), batch_size):
            batch_docs = sorted_docs[start : start + batch_size]
            batch = self.tokenizer(
                [query] * len(batch_docs),
                batch_docs,
                padding=True,
                # Cut the document, never the query
                truncation="only_second",
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self._model(**batch).logits
            scores.append(logits.squeeze(-1).float().cpu().numpy())

        result = np.empty(len(documents), dtype=np.float32)
        result[order] = np.concatenate(scores)
        return result


def rerank(
    cross_encoder: CrossEncoder,
    query: str,
    candidates: list[str],
    texts: dict[str, str],
) -> list[tuple[str, float]]:
    """Rescore candidate document ids with the cross-encoder
    Returns unsorted '(doc_id, score)' pairs, like 'search'"""
    scores = cross_encoder.score(query, [texts[doc_id] for doc_id in candidates])
    return list(zip(candidates, scores.tolist()))
