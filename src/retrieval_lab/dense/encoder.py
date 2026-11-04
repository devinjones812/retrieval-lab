"""Turn text into unit-length vectors with a pretrained transformer."""

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Average token vectors, ignoring padding.

    Shapes: ``(batch, tokens, dim)`` and ``(batch, tokens)`` -> ``(batch, dim)``.
    """
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1)
    return summed / counts


def l2_normalize(vectors: torch.Tensor) -> torch.Tensor:
    """Scale each row to length 1, so dot product equals cosine similarity."""
    norms = vectors.norm(dim=1, keepdim=True).clamp(min=1e-12)
    return vectors / norms


class Encoder:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        max_length: int = 256,
        device: str | None = None,
    ) -> None:

        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        
        self.model_name = model_name
        self.max_length = max_length
        self.device = device
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name).to(device).eval()
        if device == "mps":
            # fp16 on the GPU: ~1.2x faster, cosine >= 0.9995 vs fp32 (encode() pools in fp32).
            self._model.half()
        self.dimension = self._model.config.hidden_size

    @torch.inference_mode()
    # No gradient tracking: on my MPS: ~2x faster, and ~4x less memory!!
    def encode(self, texts: list[str], *, batch_size: int = 64) -> np.ndarray:
        """Return a ``(len(texts), dimension)`` float32 array of unit vectors."""
        batches = []
        for start in range(0, len(texts), batch_size):
            batch = self._tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            output = self._model(**batch)
            pooled = mean_pool(output.last_hidden_state.float(), batch["attention_mask"])
            batches.append(l2_normalize(pooled).cpu().numpy())

        if not batches:
            return np.empty((0, self.dimension), dtype=np.float32)
        
        return np.concatenate(batches).astype(np.float32)
    