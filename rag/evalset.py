"""Load and validate the hand-built evaluation set.

Each line of `data/eval/questions.jsonl` is one question:

    {"id": "s01", "type": "single" | "multi" | "unanswerable",
     "question": "...", "answer": "short reference answer" (null if unanswerable),
     "gold": [{"doc_id": "...", "quote": "exact sentence or phrase from the article"}],
     "note": "optional comment"}

Gold evidence is labelled as a *quote* (an exact substring of the pinned
article text), not as a chunk id. The quote is located once, giving a
character span, and any chunk overlapping that span is relevant. This keeps
the labels valid when chunk size or overlap changes.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from rag.chunking import Chunk
from rag.corpus import Document

QTYPES = ("single", "multi", "unanswerable")


@dataclass
class GoldPassage:
    doc_id: str
    quote: str
    section_idx: int  # where the quote was found in the pinned article
    start: int
    end: int


@dataclass
class EvalQuestion:
    qid: str
    qtype: str
    question: str
    answer: str | None
    gold: list[GoldPassage]
    note: str = ""


def locate_quote(doc: Document, quote: str) -> tuple[int, int, int]:
    """Return (section_idx, start, end) of the single occurrence of `quote`."""
    hits = [(i, s.text.find(quote)) for i, s in enumerate(doc.sections) if quote in s.text]
    if len(hits) != 1 or doc.sections[hits[0][0]].text.count(quote) != 1:
        raise ValueError(f"quote must occur exactly once in {doc.doc_id}, "
                         f"found {sum(doc.sections[i].text.count(quote) for i, _ in hits)}: {quote[:60]!r}")
    idx, start = hits[0]
    return idx, start, start + len(quote)


def parse_question(raw: dict, docs_by_id: dict[str, Document]) -> EvalQuestion:
    qtype = raw["type"]
    if qtype not in QTYPES:
        raise ValueError(f"unknown type {qtype!r}")

    gold = []
    for g in raw.get("gold", []):
        if g["doc_id"] not in docs_by_id:
            raise ValueError(f"unknown doc_id {g['doc_id']!r}")
        s_idx, start, end = locate_quote(docs_by_id[g["doc_id"]], g["quote"])
        gold.append(GoldPassage(g["doc_id"], g["quote"], s_idx, start, end))

    # The type determines what the gold list must look like.
    n_docs = len({g.doc_id for g in gold})
    if qtype == "unanswerable" and gold:
        raise ValueError("unanswerable questions must have no gold passages")
    if qtype == "single" and not gold:
        raise ValueError("single-document questions need at least one gold passage")
    if qtype == "multi" and n_docs < 2:
        raise ValueError("multi-document questions need gold passages from >= 2 documents")

    return EvalQuestion(raw["id"], qtype, raw["question"], raw.get("answer"), gold, raw.get("note", ""))


def load_evalset(path: Path, docs: list[Document]) -> list[EvalQuestion]:
    """Parse every question; collect all problems and report them together."""
    docs_by_id = {d.doc_id: d for d in docs}
    questions, errors, seen = [], [], set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        raw = json.loads(line)
        try:
            if raw["id"] in seen:
                raise ValueError("duplicate id")
            seen.add(raw["id"])
            questions.append(parse_question(raw, docs_by_id))
        except (KeyError, ValueError) as e:
            errors.append(f"line {line_no} ({raw.get('id', '?')}): {e}")
    if errors:
        raise ValueError("invalid eval set:\n  " + "\n  ".join(errors))
    return questions


def chunk_covers(chunk: Chunk, gold: GoldPassage, min_fraction: float = 0.5) -> bool:
    """A chunk counts as retrieving a gold passage if it contains at least
    `min_fraction` of the quote's characters. The threshold stops a chunk that
    merely clips the last word of a quote from counting as a hit."""
    if chunk.doc_id != gold.doc_id or chunk.section_idx != gold.section_idx:
        return False
    overlap = min(chunk.end, gold.end) - max(chunk.start, gold.start)
    return overlap >= min_fraction * (gold.end - gold.start)
