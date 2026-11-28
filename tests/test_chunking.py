import pytest

from rag.chunking import chunk_document
from rag.corpus import Document, Section


def make_doc(*section_word_counts: int) -> Document:
    """Document whose sections contain words 'w0 w1 ...' of the given lengths."""
    sections = [Section(f"S{i}", " ".join(f"w{j}" for j in range(n)))
                for i, n in enumerate(section_word_counts)]
    return Document("doc", "Doc", 1, "", "", sections)


def test_window_size_and_overlap():
    chunks = chunk_document(make_doc(25), size=10, overlap=3)
    words = [c.text.split() for c in chunks]
    # step = 7 -> windows start at words 0, 7, 14, 21
    assert [w[0] for w in words] == ["w0", "w7", "w14", "w21"]
    assert all(len(w) == 10 for w in words[:3])
    assert words[0][-3:] == words[1][:3]  # 3 words shared by neighbours
    assert words[-1][-1] == "w24"         # the end of the section is covered


def test_exact_fit_does_not_create_extra_chunk():
    assert len(chunk_document(make_doc(10), size=10, overlap=3)) == 1


def test_chunks_never_cross_sections():
    chunks = chunk_document(make_doc(5, 5), size=10, overlap=2)
    assert [c.section for c in chunks] == ["S0", "S1"]
    assert all(len(c.text.split()) == 5 for c in chunks)


def test_offsets_point_back_into_section_text():
    doc = make_doc(30)
    for c in chunk_document(doc, size=8, overlap=2):
        assert doc.sections[c.section_idx].text[c.start:c.end] == c.text


def test_ids_and_header():
    chunks = chunk_document(make_doc(15), size=10, overlap=0)
    assert [c.chunk_id for c in chunks] == ["doc#0", "doc#1"]
    assert chunks[0].indexed_text.startswith("Doc > S0\n")


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_document(make_doc(5), size=10, overlap=10)
