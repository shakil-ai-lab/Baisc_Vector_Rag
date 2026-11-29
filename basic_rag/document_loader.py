"""PDF loading: extract text page by page with PyMuPDF."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from basic_rag.models import LoadedDocument, PageText
from basic_rag.text_cleaning import clean_text


class DocumentLoadError(Exception):
    """The file could not be read as a PDF."""


class EmptyDocumentError(DocumentLoadError):
    """The PDF is valid but contains no extractable text (e.g. a scanned PDF)."""


def _import_pymupdf() -> Any:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise DocumentLoadError(
            "PyMuPDF is not installed. Run: pip install -r requirements.txt"
        ) from exc
    return fitz


def extract_pages(pages: Iterable[Any], source: str) -> list[PageText]:
    """Turn PyMuPDF page objects into cleaned :class:`PageText` items.

    Page numbers start at 1 and always match the real page in the PDF, even
    when blank pages are skipped.
    """
    result: list[PageText] = []
    for index, page in enumerate(pages, start=1):
        cleaned = clean_text(page.get_text("text"))
        if cleaned:
            result.append(PageText(source=source, page_number=index, text=cleaned))
    return result


def load_pdf_bytes(data: bytes, source: str) -> LoadedDocument:
    """Extract text from PDF bytes.

    Raises:
        DocumentLoadError: the data is empty, encrypted or not a valid PDF.
        EmptyDocumentError: the PDF has no extractable text.
    """
    if not data:
        raise DocumentLoadError(f"'{source}' is empty (0 bytes).")

    fitz = _import_pymupdf()
    try:
        document = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises different error types per version
        raise DocumentLoadError(f"'{source}' is not a valid PDF file: {exc}") from exc

    try:
        if document.needs_pass:
            raise DocumentLoadError(f"'{source}' is password protected and cannot be read.")
        num_pages = len(document)
        if num_pages == 0:
            raise DocumentLoadError(f"'{source}' has no pages.")
        pages = extract_pages(document, source)
    finally:
        document.close()

    if not pages:
        raise EmptyDocumentError(
            f"'{source}' contains no extractable text. It may be a scanned PDF "
            "(OCR is not supported in this project)."
        )
    return LoadedDocument(source=source, num_pages=num_pages, pages=tuple(pages))


def load_pdf_path(path: str | Path) -> LoadedDocument:
    """Load a PDF from disk."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise DocumentLoadError(f"Cannot read '{path}': {exc}") from exc
    return load_pdf_bytes(data, source=path.name)
