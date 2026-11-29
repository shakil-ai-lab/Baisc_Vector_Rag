import pytest

from basic_rag.chunking import chunk_pages, make_chunk_id, split_text
from basic_rag.models import PageText

LONG_TEXT = " ".join(f"Sentence number {i} talks about machine learning." for i in range(60))


def test_empty_text_gives_no_chunks():
    assert split_text("") == []
    assert split_text("   \n ") == []


def test_short_text_is_a_single_chunk():
    assert split_text("Short text.", chunk_size=100, chunk_overlap=10) == ["Short text."]


def test_chunks_never_exceed_chunk_size():
    chunks = split_text(LONG_TEXT, chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 1
    assert all(0 < len(c) <= 200 for c in chunks)


def test_consecutive_chunks_overlap():
    chunks = split_text(LONG_TEXT, chunk_size=200, chunk_overlap=50)
    for previous, current in zip(chunks, chunks[1:]):
        assert current[:20] in previous


def test_zero_overlap_still_covers_all_text():
    chunks = split_text(LONG_TEXT, chunk_size=200, chunk_overlap=0)
    assert "".join(c.replace(" ", "") for c in chunks) == LONG_TEXT.replace(" ", "")


def test_every_word_of_the_text_is_kept():
    chunks = split_text(LONG_TEXT, chunk_size=150, chunk_overlap=30)
    joined = " ".join(chunks)
    for i in range(60):
        assert f"number {i} " in joined


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=10, chunk_overlap=10)
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=10, chunk_overlap=-1)


def test_metadata_is_preserved():
    pages = [
        PageText(source="a.pdf", page_number=2, text=LONG_TEXT),
        PageText(source="b.pdf", page_number=7, text="Tiny page."),
    ]
    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=40)
    a_chunks = [c for c in chunks if c.source == "a.pdf"]
    b_chunks = [c for c in chunks if c.source == "b.pdf"]
    assert len(a_chunks) > 1 and len(b_chunks) == 1
    assert all(c.page_number == 2 for c in a_chunks)
    assert b_chunks[0].page_number == 7
    assert [c.chunk_index for c in a_chunks] == list(range(len(a_chunks)))


def test_chunk_ids_are_unique_and_stable():
    pages = [
        PageText("a.pdf", 1, LONG_TEXT),
        PageText("b.pdf", 1, LONG_TEXT),
    ]
    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=40)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert make_chunk_id("a.pdf", 1, 0) == make_chunk_id("a.pdf", 1, 0)
    assert make_chunk_id("a.pdf", 1, 0) != make_chunk_id("b.pdf", 1, 0)
