"""Context construction and prompt building."""

from __future__ import annotations

from typing import Sequence

from basic_rag.models import RetrievedChunk

NOT_FOUND_ANSWER = "I could not find the answer in the provided documents."

SYSTEM_PROMPT = (
    "You are a careful assistant that answers questions using ONLY the numbered "
    "context excerpts taken from PDF documents.\n"
    "Rules:\n"
    "1. Use only information that appears in the context. Do not use outside knowledge.\n"
    f'2. If the context does not contain the answer, reply exactly: "{NOT_FOUND_ANSWER}"\n'
    "3. Cite the excerpts you used inline, like [1] or [2].\n"
    "4. Keep the answer clear and concise."
)


def build_context(chunks: Sequence[RetrievedChunk], max_chars: int = 6000) -> str:
    """Join retrieved chunks into one numbered context block.

    Each excerpt is labelled with its number, PDF name and page, so the LLM
    can cite it. Excerpts are added in rank order until ``max_chars`` is
    reached; the last excerpt is cut if needed so the limit is respected.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than 0")

    parts: list[str] = []
    used = 0
    for number, chunk in enumerate(chunks, start=1):
        header = f"[{number}] Source: {chunk.source}, page {chunk.page_number}\n"
        block = header + chunk.text
        separator = 2 if parts else 0  # the "\n\n" between blocks
        remaining = max_chars - used - separator
        if remaining <= len(header):
            break
        if len(block) > remaining:
            block = block[:remaining].rstrip()
        parts.append(block)
        used += separator + len(block)
    return "\n\n".join(parts)


def build_messages(question: str, context: str) -> list[dict[str, str]]:
    """Create the chat messages sent to the LLM."""
    user_message = f"Context:\n{context}\n\nQuestion: {question.strip()}\n\nAnswer:"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
