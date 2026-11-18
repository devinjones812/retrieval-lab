"""Compact persistence for an in-memory inverted index."""

import json
from pathlib import Path

from retrieval_lab.lexical.index import InvertedIndex
from retrieval_lab.lexical.tokenizer import Tokenizer


FORMAT_VERSION = 1
METADATA_FILE = "metadata.json"
POSTINGS_FILE = "postings.bin"


def index_directory(root: Path, dataset: str, tokenizer: Tokenizer) -> Path:
    """Return the cache directory for one dataset and tokenizer configuration."""
    return root / dataset / (
        f"format-{FORMAT_VERSION}_"
        f"lowercase-{int(tokenizer.lowercase)}_"
        f"stopwords-{int(tokenizer.remove_stopwords)}_"
        f"stem-{int(tokenizer.stem)}"
    )


def _encode_varint(value: int) -> bytes:
    """Encode a non-negative integer with unsigned variable-byte encoding."""
    if value < 0:
        raise ValueError("varint cannot encode a negative value")

    encoded = bytearray()
    while value >= 128:
        encoded.append((value & 0x7F) | 0x80)
        value >>= 7
    encoded.append(value)
    return bytes(encoded)


def _decode_varints(data: bytes) -> list[int]:
    """Decode all unsigned variable-byte integers in a byte string."""
    values: list[int] = []
    value = 0
    shift = 0

    for byte in data:
        value |= (byte & 0x7F) << shift
        if byte & 0x80:
            shift += 7
        else:
            values.append(value)
            value = 0
            shift = 0

    if shift:
        raise ValueError("truncated varint in postings data")

    return values


def save_index(index: InvertedIndex, directory: Path) -> None:
    """Write index metadata and delta-encoded postings to a directory."""
    directory.mkdir(parents=True, exist_ok=True)
    term_dictionary: dict[str, list[int]] = {}

    with (directory / POSTINGS_FILE).open("wb") as postings_file:
        for term in sorted(index.postings):
            offset = postings_file.tell()
            previous_doc_num = 0

            for doc_num, term_frequency in index.postings[term]:
                doc_gap = doc_num - previous_doc_num
                postings_file.write(_encode_varint(doc_gap))
                postings_file.write(_encode_varint(term_frequency))
                previous_doc_num = doc_num

            length = postings_file.tell() - offset
            term_dictionary[term] = [offset, length, len(index.postings[term])]

    metadata = {
        "format_version": FORMAT_VERSION,
        "tokenizer": {
            "lowercase": index.tokenizer.lowercase,
            "remove_stopwords": index.tokenizer.remove_stopwords,
            "stem": index.tokenizer.stem,
        },
        "doc_ids": index.doc_ids,
        "doc_lengths": index.doc_lengths,
        "terms": term_dictionary,
    }
    (directory / METADATA_FILE).write_text(
        json.dumps(metadata, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


def load_index(directory: Path) -> InvertedIndex:
    """Load an index previously written by :func:`save_index`."""
    metadata = json.loads((directory / METADATA_FILE).read_text(encoding="utf-8"))
    if metadata.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported index format version: {metadata.get('format_version')}")

    tokenizer = Tokenizer(**metadata["tokenizer"])
    index = InvertedIndex(tokenizer)
    index.doc_ids = metadata["doc_ids"]
    index.doc_lengths = metadata["doc_lengths"]
    if index.doc_lengths:
        index.avg_doc_length = sum(index.doc_lengths) / index.num_documents

    with (directory / POSTINGS_FILE).open("rb") as postings_file:
        for term, (offset, length, document_frequency) in metadata["terms"].items():
            postings_file.seek(offset)
            encoded = postings_file.read(length)
            values = _decode_varints(encoded)
            if len(values) != document_frequency * 2:
                raise ValueError(f"corrupt postings data for term {term!r}")

            postings: list[tuple[int, int]] = []
            previous_doc_num = 0
            for position in range(0, len(values), 2):
                doc_num = previous_doc_num + values[position]
                term_frequency = values[position + 1]
                postings.append((doc_num, term_frequency))
                previous_doc_num = doc_num

            index.postings[term] = postings

    return index
