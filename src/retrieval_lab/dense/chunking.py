"""Split long documents into overlapping token windows, and score each document by its best window."""

from transformers import PreTrainedTokenizerFast

# 254 content tokens + [CLS] + [SEP] = the encoder's 256-token limit.
CHUNK_TOKENS = 254
OVERLAP_TOKENS = 50
# Several top chunks can share a document, so search this many chunks to keep 100 documents.
CHUNK_DEPTH = 1000


def windows(n_tokens: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Return (start, end) token spans of at most 'size' tokens.
    Neighbors share 'overlap' tokens, and the last span ends at 'n_tokens',
    so no tail is lost"""

    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")

    stride = size - overlap
    spans = []
    start = 0

    while True:
        end = min(start + size, n_tokens)
        spans.append((start, end))
        if end == n_tokens:
            return spans
        start += stride


def chunk_text(
    text: str,
    tokenizer: PreTrainedTokenizerFast,
    size: int = CHUNK_TOKENS,
    overlap: int = OVERLAP_TOKENS,
) -> list[str]:
    """Split 'text' into pieces of at most 'size' tokens, cut from the original string"""

    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    if not offsets:
        return [text]
    return [
        text[offsets[start][0] : offsets[end - 1][1]]
        for start, end in windows(len(offsets), size, overlap)
    ]


def max_per_document(hits: list[tuple[str, float]], k: int) -> list[tuple[str, float]]:
    """Collapse chunk hits, labeled with their document id, to each document's best score (MaxP)
    Returns the top 'k' documents, ordered like 'rank_documents'."""

    best: dict[str, float] = {}
    for doc_id, score in hits:
        if score > best.get(doc_id, float("-inf")):
            best[doc_id] = score
    return sorted(best.items(), key=lambda pair: (pair[1], pair[0]), reverse=True)[:k]