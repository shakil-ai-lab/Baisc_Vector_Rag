"""Small data containers shared by all modules."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PageText:
    """Cleaned text of one PDF page (page numbers start at 1)."""

    source: str
    page_number: int
    text: str


@dataclass(frozen=True)
class LoadedDocument:
    """A PDF after text extraction."""

    source: str
    num_pages: int
    pages: tuple[PageText, ...]

    @property
    def total_characters(self) -> int:
        """Number of characters extracted from all pages."""
        return sum(len(page.text) for page in self.pages)


@dataclass(frozen=True)
class Chunk:
    """A piece of a page that is embedded and stored in the vector index."""

    chunk_id: str
    text: str
    source: str
    page_number: int
    chunk_index: int


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by similarity search, with its score and rank."""

    chunk_id: str
    text: str
    source: str
    page_number: int
    chunk_index: int
    score: float  # cosine similarity, higher is better (max 1.0)
    rank: int  # 1 = best
