import json

import pytest

from rag.chunking import chunk_document
from rag.corpus import Document, Section
from rag.evalset import GoldPassage, chunk_covers, load_evalset, locate_quote

DOC_A = Document("a", "A", 1, "", "", [
    Section("Summary", "Alpha sentence one. The quick brown fox jumps over the lazy dog."),
    Section("History", "Founded in 1970. Alpha sentence one."),
])
DOC_B = Document("b", "B", 1, "", "", [Section("Summary", "Beta facts live here.")])


def write_evalset(tmp_path, *rows):
    path = tmp_path / "q.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def test_locate_quote_returns_section_and_span():
    idx, start, end = locate_quote(DOC_A, "Founded in 1970.")
    assert (idx, start, end) == (1, 0, 16)


def test_locate_quote_rejects_missing_and_ambiguous_quotes():
    with pytest.raises(ValueError):
        locate_quote(DOC_A, "not in the text")
    with pytest.raises(ValueError):
        locate_quote(DOC_A, "Alpha sentence one.")  # appears in two sections


def test_load_evalset_validates_types(tmp_path):
    good = write_evalset(
        tmp_path,
        {"id": "s1", "type": "single", "question": "?", "answer": "x",
         "gold": [{"doc_id": "a", "quote": "Founded in 1970."}]},
        {"id": "m1", "type": "multi", "question": "?", "answer": "x",
         "gold": [{"doc_id": "a", "quote": "Founded in 1970."}, {"doc_id": "b", "quote": "Beta facts"}]},
        {"id": "u1", "type": "unanswerable", "question": "?", "answer": None, "gold": []},
    )
    assert [q.qtype for q in load_evalset(good, [DOC_A, DOC_B])] == ["single", "multi", "unanswerable"]

    bad = write_evalset(
        tmp_path,
        {"id": "m1", "type": "multi", "question": "?", "answer": "x",   # only one document
         "gold": [{"doc_id": "a", "quote": "Founded in 1970."}]},
    )
    with pytest.raises(ValueError, match="multi-document"):
        load_evalset(bad, [DOC_A, DOC_B])


def test_chunk_covers_needs_half_of_the_quote():
    text = " ".join(f"w{i}" for i in range(20))  # "w0 w1 ... w19"
    doc = Document("d", "D", 1, "", "", [Section("S", text)])
    chunks = chunk_document(doc, size=10, overlap=0)  # w0..w9 | w10..w19
    _, start, end = locate_quote(doc, "w8 w9 w10 w11 w12 w13")
    gold = GoldPassage("d", "", 0, start, end)
    # The quote straddles the boundary: 2 words in chunk 0, 4 words in chunk 1.
    assert not chunk_covers(chunks[0], gold)
    assert chunk_covers(chunks[1], gold)


def test_chunk_covers_requires_same_document_and_section():
    chunk = chunk_document(DOC_B, size=10, overlap=0)[0]
    assert not chunk_covers(chunk, GoldPassage("a", "", 0, 0, 5))
