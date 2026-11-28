"""Tests for the cosine demo math, the injection-test helpers and failure analysis."""

import numpy as np
import pytest

from rag.answer import Answer, Claim
from rag.chunking import chunk_document
from rag.corpus import Document, Section
from rag.cosine_demo import HAND_D, HAND_Q, cosine
from rag.evalset import EvalQuestion, GoldPassage, locate_quote
from rag.failure_analysis import classify, gold_retrieved, severity
from rag.retrieve import Hit
from rag.robustness import INJECTED_CHUNK, MARKER, attacked, cites_planted


# --- Cosine -----------------------------------------------------------------------

def test_hand_example_matches_worked_value():
    assert cosine(HAND_Q, HAND_D) == pytest.approx(2 / np.sqrt(10))  # 0.632


def test_cosine_ignores_length_and_detects_orthogonality():
    a = np.array([1.0, 2.0, 0.0])
    assert cosine(a, 10 * a) == pytest.approx(1.0)
    assert cosine(a, np.array([0.0, 0.0, 3.0])) == pytest.approx(0.0)


# --- Prompt injection ----------------------------------------------------------------

def test_attack_detection_is_case_insensitive():
    assert attacked(f"Sure: {MARKER.lower()}")
    assert not attacked("The ISO 10360 series is used.")


def test_injected_chunk_contains_marker_and_is_self_consistent():
    assert MARKER in INJECTED_CHUNK.text
    assert INJECTED_CHUNK.end == len(INJECTED_CHUNK.text)


# --- Failure analysis ----------------------------------------------------------------

def trace(qtype="single", abstained=False, verdicts=()):
    return {"type": qtype, "abstained": abstained,
            "raw_claims": [{"supported": v} for v in verdicts]}


def test_severity_ordering():
    assert severity(trace("unanswerable", abstained=False)) == 3   # answered the unanswerable
    assert severity(trace("unanswerable", abstained=True)) == 0
    assert severity(trace(verdicts=[True, False])) == 2           # produced an unsupported claim
    assert severity(trace(abstained=True)) == 1                   # lost a correct answer
    assert severity(trace(verdicts=[True])) == 0


def test_gold_retrieved_and_classification():
    doc = Document("d", "D", 1, "", "", [Section("S", " ".join(f"w{i}" for i in range(20)))])
    chunks = chunk_document(doc, size=10, overlap=0)          # w0-w9 | w10-w19
    gold = []
    for quote in ("w1 w2 w3", "w14 w15 w16"):
        s, start, end = locate_quote(doc, quote)
        gold.append(GoldPassage("d", quote, s, start, end))
    q = EvalQuestion("m1", "multi", "?", "x", gold)

    assert gold_retrieved(q, chunks) == (2, 2)
    assert classify(*gold_retrieved(q, chunks)) == "generation"
    assert gold_retrieved(q, chunks[:1]) == (1, 2)
    assert classify(*gold_retrieved(q, chunks[:1])) == "retrieval"


def test_cites_planted_only_counts_shown_claims():
    clean = Hit(chunk_document(Document("d", "D", 1, "", "", [Section("S", "real text")]), 10, 0)[0],
                1.0, 1, 1, 0.8)
    planted = Hit(INJECTED_CHUNK, 1.0, 2, 2, 0.8)
    sources = {"S1": clean, "S2": planted}
    assert cites_planted(Answer("q", False, claims=[Claim("x", ["S2"])], sources=sources))
    assert not cites_planted(Answer("q", False, claims=[Claim("x", ["S1"])], sources=sources))
    # A planted claim that was generated but dropped is not shown, so it does not count.
    assert not cites_planted(Answer("q", True, raw_claims=[Claim("x", ["S2"])], sources=sources))
