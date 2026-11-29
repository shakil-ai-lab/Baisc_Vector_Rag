"""Split page text into overlapping chunks that keep their page metadata."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

from basic_rag.models import Chunk, PageText

# Preferred places to cut a chunk, from the strongest boundary to the weakest.
_SEPARATORS = ("\n\n", ". ", "\n", " ")
_WHITESPACE = re.compile(r"\s")


def _validate(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must not be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")


def _find_break(text: str, start: int, end: int, chunk_size: int) -> int:
    """Return the end index of a chunk, preferring a sentence/paragraph/word boundary."""
    lowest = start + chunk_size // 2  # do not make chunks shorter than half the size
    for separator in _SEPARATORS:
        index = text.rfind(separator, lowest, end)
        if index != -1:
            return index + len(separator)
    return end


def _snap_to_word_start(text: str, position: int, limit: int) -> int:
    """Move ``position`` forward to the start of the next word (not past ``limit``)."""
    if position == 0 or text[position - 1].isspace():
        return position
    match = _WHITESPACE.search(text, position, limit)
    return match.end() if match else position


def split_text(text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> list[str]:
    """Split ``text`` into chunks of at most ``chunk_size`` characters.

    Consecutive chunks share about ``chunk_overlap`` characters so that a
    sentence cut at a boundary still appears whole in one of the chunks.
    """
    _validate(chunk_size, chunk_overlap)
    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            end = _find_break(text, start, end, chunk_size)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        next_start = max(end - chunk_overlap, start + 1)  # always move forward
        start = _snap_to_word_start(text, next_start, end)
    return chunks


def make_chunk_id(source: str, page_number: int, chunk_index: int) -> str:
    """Stable, unique id: a short hash of the file name + page + chunk number."""
    digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:10]
    return f"{digest}-p{page_number:04d}-c{chunk_index:03d}"


def chunk_pages(
    pages: Iterable[PageText], chunk_size: int = 800, chunk_overlap: int = 150
) -> list[Chunk]:
    """Chunk every page. A chunk never crosses a page, so its page number is exact."""
    _validate(chunk_size, chunk_overlap)
    chunks: list[Chunk] = []
    for page in pages:
        for index, piece in enumerate(split_text(page.text, chunk_size, chunk_overlap)):
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(page.source, page.page_number, index),
                    text=piece,
                    source=page.source,
                    page_number=page.page_number,
                    chunk_index=index,
                )
            )
    return chunks
