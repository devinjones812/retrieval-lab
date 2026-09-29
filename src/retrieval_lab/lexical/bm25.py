"""BM25 scoring over an in-memory inverted index."""

from math import log

from retrieval_lab.lexical.index import InvertedIndex


class BM25:
    """Rank documents with Okapi BM25."""

    def __init__(self, index: InvertedIndex, *, k1: float = 1.2, b: float = 0.75) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")

        self.index = index
        self.k1 = k1
        self.b = b

    def inverse_document_frequency(self, term: str) -> float:
        """Return the smoothed inverse document frequency of a term."""
        document_frequency = self.index.document_frequency(term)
        # the + 0.5 derives from Robertson/Sparck Jones weighting
        numerator = self.index.num_documents - document_frequency + 0.5
        denominator = document_frequency + 0.5
        return log(1 + numerator / denominator)

    def search(self, query: str, *, k: int = 10) -> list[tuple[str, float]]:
        """Return the top-k matching documents as ``(doc_id, score)`` pairs."""
        if k < 0:
            raise ValueError("k must be non-negative")
        if k == 0 or self.index.num_documents == 0:
            return []

        query_terms = set(self.index.tokenizer.tokenize(query))
        scores: dict[int, float] = {}

        for term in query_terms:
            postings = self.index.get_postings(term)
            if not postings:
                continue

            inverse_document_frequency = self.inverse_document_frequency(term)

            for doc_num, term_frequency in postings:
                document_length = self.index.document_length(doc_num)
                length_normalization = (
                    1 - self.b
                    + self.b * document_length / self.index.avg_doc_length
                )
                denominator = term_frequency + self.k1 * length_normalization
                term_score = (
                    inverse_document_frequency
                    * term_frequency
                    * (self.k1 + 1)
                    / denominator
                )
                scores[doc_num] = scores.get(doc_num, 0.0) + term_score

        ranked = sorted(
            scores.items(),
            key=lambda item: (item[1], self.index.external_id(item[0])),
            reverse=True,
        )
        return [(self.index.external_id(doc_num), score) for doc_num, score in ranked[:k]]
