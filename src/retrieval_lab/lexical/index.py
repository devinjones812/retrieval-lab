"""In-memory inverted index used by lexical retrievers."""

from collections import Counter

from retrieval_lab.lexical.tokenizer import Tokenizer

class InvertedIndex:
    """Map terms to the documents containing them and their term frequencies."""

    def __init__(self, tokenizer: Tokenizer | None = None) -> None:
        self.tokenizer = tokenizer if tokenizer is not None else Tokenizer()
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.doc_ids: list[str] = []
        self.doc_lengths: list[int] = []
        self.avg_doc_length = 0.0

    @property
    def num_documents(self) -> int:
        return len(self.doc_ids)

    def get_postings(self, term: str) -> list[tuple[int, int]]:
        """Return ``(doc_num, term_frequency)`` pairs for a term, empty if absent."""
        return self.postings.get(term, [])

    def document_frequency(self, term: str) -> int:
        """Return the number of documents containing a term."""
        return len(self.postings.get(term, ()))

    def document_length(self, doc_num: int) -> int:
        """Return the token count of a document by internal number."""
        return self.doc_lengths[doc_num]

    def external_id(self, doc_num: int) -> str:
        """Return the external docID for an internal doc number."""
        return self.doc_ids[doc_num]

    def build(self, corpus: dict[str, str]) -> None:
        """Build the index from a mapping of external docIDs to text."""
        self.postings.clear()
        self.doc_ids.clear()
        self.doc_lengths.clear()
        self.avg_doc_length = 0.0

        for doc_id, text in corpus.items():
            doc_num = len(self.doc_ids)
            tokens = self.tokenizer.tokenize(text)
            term_frequencies = Counter(tokens)

            self.doc_ids.append(doc_id)
            self.doc_lengths.append(len(tokens))

            for term, frequency in term_frequencies.items():
                self.postings.setdefault(term, []).append((doc_num, frequency))

        if self.doc_lengths:
            self.avg_doc_length = sum(self.doc_lengths) / self.num_documents
