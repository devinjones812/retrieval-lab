"""Tests for retrieval_lab.lexical.tokenizer."""

from retrieval_lab.lexical.tokenizer import Tokenizer


def test_default_pipeline_lowercases_removes_stopwords_and_stems():
    tokenizer = Tokenizer()
    assert tokenizer.tokenize("The investors are RETRIEVING bonds.") == [
        "investor",
        "retriev",
        "bond",
    ]


def test_punctuation_separates_tokens():
    tokenizer = Tokenizer()
    assert tokenizer.tokenize("BM25: ranking-documents!") == ["bm25", "rank", "document"]


def test_empty_text_returns_empty_list():
    assert Tokenizer().tokenize("") == []


def test_lowercasing_can_be_disabled():
    tokenizer = Tokenizer(lowercase=False, remove_stopwords=False, stem=False)
    assert tokenizer.tokenize("Bond BOND") == ["Bond", "BOND"]


def test_stopword_removal_can_be_disabled():
    tokenizer = Tokenizer(remove_stopwords=False, stem=False)
    assert tokenizer.tokenize("the bond is safe") == ["the", "bond", "is", "safe"]


def test_stemming_can_be_disabled():
    tokenizer = Tokenizer(remove_stopwords=False, stem=False)
    assert tokenizer.tokenize("investors retrieving bonds") == [
        "investors",
        "retrieving",
        "bonds",
    ]


def test_numbers_and_underscores_are_retained():
    tokenizer = Tokenizer(remove_stopwords=False, stem=False)
    assert tokenizer.tokenize("BM25 version_2 costs $100") == [
        "bm25",
        "version_2",
        "costs",
        "100",
    ]


def test_repeated_tokens_are_stemmed_once():
    class CountingStemmer:
        def __init__(self) -> None:
            self.calls = 0

        def stemWord(self, token: str) -> str:
            self.calls += 1
            return f"{token}-stem"

    tokenizer = Tokenizer(remove_stopwords=False)
    stemmer = CountingStemmer()
    tokenizer._stemmer = stemmer

    assert tokenizer.tokenize("repeat repeat") == ["repeat-stem", "repeat-stem"]
    assert tokenizer.tokenize("repeat") == ["repeat-stem"]
    assert stemmer.calls == 1
