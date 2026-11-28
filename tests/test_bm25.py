import math

import pytest

from rag.bm25 import BM25, tokenize

# Tiny corpus small enough to score by hand.
#   d0: 2 tokens, d1: 3 tokens, d2: 4 tokens  -> avgdl = 3, N = 3
TEXTS = ["apple banana", "apple apple cherry", "banana cherry cherry date"]


def test_tokenize_keeps_digits_and_splits_punctuation():
    assert tokenize("ISO 10360-2, G-code!") == ["iso", "10360", "2", "g", "code"]


def test_scores_match_hand_computation():
    bm25 = BM25(TEXTS, k1=1.5, b=0.75)
    # "apple" is in 2 of 3 chunks: idf = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln(1.6)
    idf = math.log(1.6)
    # d0: tf=1, |d|=2 -> k1*(1-b+b*2/3) = 1.125 -> 1*2.5/(1+1.125)
    # d1: tf=2, |d|=3 -> k1*(1-b+b*3/3) = 1.5   -> 2*2.5/(2+1.5)
    expected = [idf * 2.5 / 2.125, idf * 5.0 / 3.5, 0.0]
    assert bm25.scores("apple") == pytest.approx(expected)


def test_rare_term_outweighs_common_term():
    bm25 = BM25(TEXTS)
    assert bm25.idf("date") > bm25.idf("cherry")  # df 1 vs df 2
    assert bm25.scores("date").argmax() == 2


def test_length_normalisation_prefers_shorter_chunk_for_equal_tf():
    bm25 = BM25(["gnss receiver", "gnss receiver antenna cable mount bracket"])
    s = bm25.scores("gnss")
    assert s[0] > s[1]


def test_unknown_and_repeated_query_terms():
    bm25 = BM25(TEXTS)
    assert not bm25.scores("zebra").any()
    # Query terms are de-duplicated, so repeating a word does not inflate scores.
    assert bm25.scores("apple apple") == pytest.approx(bm25.scores("apple"))
