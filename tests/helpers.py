"""Shared helpers for the tests (no network, no paid APIs, no model downloads)."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Sequence

from basic_rag.models import RetrievedChunk


class FakeEmbedder:
    """Deterministic bag-of-words embedder. Texts that share words get similar vectors."""

    DIM = 128

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.DIM
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            slot = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM
            vector[slot] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeLLM:
    """Records the messages it receives and returns a fixed answer."""

    def __init__(self, answer: str = "Fake answer [1].") -> None:
        self.answer = answer
        self.calls: list[list[dict[str, str]]] = []

    def generate(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        return self.answer


class FakeStore:
    """Stands in for the vector store: returns canned search results."""

    def __init__(self, results: list[RetrievedChunk] | None = None) -> None:
        self.results = results or []
        self.added = []
        self.removed: list[str] = []

    def query(self, question: str, top_k: int) -> list[RetrievedChunk]:
        return self.results[:top_k]

    def add_chunks(self, chunks, batch_size=64, progress=None) -> int:
        self.added.extend(chunks)
        return len(chunks)

    def remove_source(self, source: str) -> None:
        self.removed.append(source)


def make_retrieved(text: str, score: float, source: str = "a.pdf", page: int = 1, rank: int = 1):
    return RetrievedChunk(
        chunk_id=f"{source}-{page}-{rank}",
        text=text,
        source=source,
        page_number=page,
        chunk_index=0,
        score=score,
        rank=rank,
    )


def make_pdf_bytes(pages: list[str]) -> bytes:
    """Create a real PDF in memory with PyMuPDF (one string per page; '' = blank page)."""
    import fitz  # imported here so tests that do not need it still run

    document = fitz.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_textbox(fitz.Rect(50, 50, 550, 780), text, fontsize=11)
    data = document.tobytes()
    document.close()
    return data
