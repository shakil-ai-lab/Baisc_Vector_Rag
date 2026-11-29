"""Retrieval step: similarity search plus a relevance threshold."""

from __future__ import annotations

from typing import Protocol

from basic_rag.models import RetrievedChunk


class SearchableStore(Protocol):
    """Anything with a ``query`` method (the real VectorStore, or a stand-in in tests)."""

    def query(self, question: str, top_k: int) -> list[RetrievedChunk]: ...


def retrieve(
    store: SearchableStore,
    question: str,
    top_k: int = 4,
    min_similarity: float = 0.0,
) -> list[RetrievedChunk]:
    """Find the top-K chunks for a question and drop weak matches.

    Chunks with a similarity below ``min_similarity`` are removed, so an
    unrelated question returns an empty list instead of misleading context.
    Ranks are renumbered after filtering (1 = best).
    """
    question = question.strip()
    if not question:
        raise ValueError("The question is empty.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")

    candidates = store.query(question, top_k)
    kept = [chunk for chunk in candidates if chunk.score >= min_similarity]
    kept.sort(key=lambda chunk: chunk.score, reverse=True)
    return [
        RetrievedChunk(
            chunk_id=c.chunk_id,
            text=c.text,
            source=c.source,
            page_number=c.page_number,
            chunk_index=c.chunk_index,
            score=c.score,
            rank=rank,
        )
        for rank, c in enumerate(kept, start=1)
    ]
