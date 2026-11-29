import pytest

from basic_rag.document_loader import (
    DocumentLoadError,
    EmptyDocumentError,
    extract_pages,
    load_pdf_bytes,
    load_pdf_path,
)
from tests.helpers import make_pdf_bytes


class FakePage:
    def __init__(self, text: str) -> None:
        self._text = text

    def get_text(self, mode: str) -> str:
        assert mode == "text"
        return self._text


def test_extract_pages_keeps_real_page_numbers_and_skips_blank_pages():
    pages = [FakePage("First page"), FakePage("   \n "), FakePage("Third page")]
    result = extract_pages(pages, "notes.pdf")
    assert [(p.page_number, p.text) for p in result] == [(1, "First page"), (3, "Third page")]
    assert all(p.source == "notes.pdf" for p in result)


def test_extract_pages_cleans_text():
    result = extract_pages([FakePage("machine   learn-\ning")], "x.pdf")
    assert result[0].text == "machine learning"


def test_empty_bytes_raise_clear_error():
    with pytest.raises(DocumentLoadError, match="empty"):
        load_pdf_bytes(b"", "empty.pdf")


def test_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(DocumentLoadError, match="Cannot read"):
        load_pdf_path(tmp_path / "missing.pdf")


def test_invalid_pdf_raises_clear_error():
    pytest.importorskip("fitz")
    with pytest.raises(DocumentLoadError):
        load_pdf_bytes(b"this is definitely not a pdf", "fake.pdf")


def test_real_pdf_extraction_counts_pages_and_characters():
    pytest.importorskip("fitz")
    data = make_pdf_bytes(["Gradient descent minimises a loss function.", "Second page text."])
    document = load_pdf_bytes(data, "ml.pdf")
    assert document.source == "ml.pdf"
    assert document.num_pages == 2
    assert [p.page_number for p in document.pages] == [1, 2]
    assert "Gradient descent" in document.pages[0].text
    assert document.total_characters == sum(len(p.text) for p in document.pages) > 0


def test_pdf_without_text_raises_empty_document_error():
    pytest.importorskip("fitz")
    data = make_pdf_bytes(["", ""])
    with pytest.raises(EmptyDocumentError):
        load_pdf_bytes(data, "blank.pdf")


def test_load_pdf_path_reads_file(tmp_path):
    pytest.importorskip("fitz")
    path = tmp_path / "lecture.pdf"
    path.write_bytes(make_pdf_bytes(["Neural networks learn representations."]))
    document = load_pdf_path(path)
    assert document.source == "lecture.pdf"
    assert document.num_pages == 1
