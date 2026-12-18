from pathlib import Path

import pytest

from pipeline.chunking import chunk_pages, chunk_text
from pipeline.extract import paper_id


def test_chunk_text_overlaps_and_covers_whole_text():
    text = "a" * 2500
    chunks = chunk_text(text, size=1000, overlap=200)
    assert [len(c) for c in chunks] == [1000, 1000, 900]


def test_chunk_text_short_text_is_one_chunk():
    assert chunk_text("hello world", size=1000, overlap=200) == ["hello world"]


def test_chunk_text_empty_or_whitespace_gives_no_chunks():
    assert chunk_text("", 1000, 200) == []
    assert chunk_text("  \n\t ", 1000, 200) == []


def test_chunk_text_collapses_whitespace():
    assert chunk_text("a  b\n\nc", 1000, 200) == ["a b c"]


def test_chunk_text_rejects_overlap_not_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("abc", size=100, overlap=100)


def test_chunk_pages_keeps_paper_and_page_and_never_crosses_pages():
    pages = [(1, "a" * 1500), (2, "b" * 300)]
    chunks = chunk_pages("2601.00183", pages, size=1000, overlap=200)
    assert [(c["paper"], c["page"]) for c in chunks] == [
        ("2601.00183", 1),
        ("2601.00183", 1),
        ("2601.00183", 2),
    ]
    assert set(chunks[2]["text"]) == {"b"}


def test_paper_id_drops_version_and_title():
    path = Path("papers/2601.00183v2_cms-exotic-higgs-to-AA-diphoton.pdf")
    assert paper_id(path) == "2601.00183"
