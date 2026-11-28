"""Split documents into overlapping, section-bounded chunks.

Design choices:
- Windows never cross a section boundary, so a chunk is always about one topic.
- Size is counted in words (simple, tokenizer-independent). `python -m rag stats`
  checks the result against the embedding model's real token limit.
- Each chunk keeps character offsets into its section text, so hand-labelled
  gold passages can later be matched to chunks of any size.
"""

import re
from dataclasses import dataclass

from rag.corpus import Document

WORD_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str      # "<doc_id>#<n>", stable for a given chunking config
    doc_id: str
    title: str
    section: str
    text: str
    section_idx: int   # which section of the document this came from
    start: int         # character offsets of `text` inside that section
    end: int

    @property
    def indexed_text(self) -> str:
        """Text given to both retrievers.

        Prefixing "Title > Section" lets a passage that never repeats its own
        subject (e.g. "It was invented in 1959...") still match a query that
        names the subject.
        """
        return f"{self.title} > {self.section}\n{self.text}"


def chunk_document(doc: Document, size: int, overlap: int) -> list[Chunk]:
    """Slide a window of `size` words, stepping `size - overlap` words, over each section."""
    if not 0 <= overlap < size:
        raise ValueError(f"need 0 <= overlap < size, got overlap={overlap}, size={size}")
    step = size - overlap
    chunks: list[Chunk] = []
    for s_idx, section in enumerate(doc.sections):
        words = list(WORD_RE.finditer(section.text))
        for i in range(0, len(words), step):
            window = words[i:i + size]
            start, end = window[0].start(), window[-1].end()
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}#{len(chunks)}",
                doc_id=doc.doc_id,
                title=doc.title,
                section=section.heading,
                text=section.text[start:end],
                section_idx=s_idx,
                start=start,
                end=end,
            ))
            if i + size >= len(words):  # this window reached the section end
                break
    return chunks


def chunk_corpus(docs: list[Document], size: int, overlap: int) -> list[Chunk]:
    return [c for doc in docs for c in chunk_document(doc, size, overlap)]
