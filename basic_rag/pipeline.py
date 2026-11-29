"""The complete RAG pipeline: index documents, retrieve, build context, generate."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

from basic_rag.chunking import chunk_pages
from basic_rag.context import build_context, build_messages
from basic_rag.llm import LLMProvider
from basic_rag.models import Chunk, LoadedDocument, RetrievedChunk
from basic_rag.retriever import retrieve

NO_CONTEXT_MESSAGE = (
    "No relevant context was found in the indexed documents for this question. "
    "Try rephrasing it, lower the minimum similarity in the sidebar, or index more documents."
)


class IndexStore(Protocol):
    """The parts of the vector store that the pipeline needs."""

    def query(self, question: str, top_k: int) -> list[RetrievedChunk]: ...

    def add_chunks(
        self, chunks: Sequence[Chunk], batch_size: int = ..., progress: Callable[[int, int], None] | None = ...
    ) -> int: ...

    def remove_source(self, source: str) -> None: ...


@dataclass
class RAGResponse:
    """Everything the UI needs to show after a question."""

    question: str
    answer: str | None
    chunks: list[RetrievedChunk] = field(default_factory=list)
    context: str = ""
    message: str | None = None  # explanation when there is no answer

    @property
    def sources(self) -> list[tuple[str, int]]:
        """Unique ``(pdf_name, page)`` pairs of the retrieved chunks."""
        return sorted({(c.source, c.page_number) for c in self.chunks})


class RAGPipeline:
    """Connects the vector store and the LLM."""

    def __init__(self, store: IndexStore, llm: LLMProvider) -> None:
        self.store = store
        self.llm = llm

    def index_document(
        self,
        document: LoadedDocument,
        chunk_size: int,
        chunk_overlap: int,
        progress: Callable[[int, int], None] | None = None,
    ) -> int:
        """Chunk and index one document. Old chunks of the same file are replaced."""
        chunks = chunk_pages(document.pages, chunk_size, chunk_overlap)
        self.store.remove_source(document.source)
        return self.store.add_chunks(chunks, progress=progress)

    def answer(
        self,
        question: str,
        top_k: int = 4,
        min_similarity: float = 0.25,
        max_context_chars: int = 6000,
    ) -> RAGResponse:
        """Retrieve context and ask the LLM. The LLM is not called when nothing relevant is found."""
        chunks = retrieve(self.store, question, top_k=top_k, min_similarity=min_similarity)
        if not chunks:
            return RAGResponse(question=question, answer=None, message=NO_CONTEXT_MESSAGE)

        context = build_context(chunks, max_chars=max_context_chars)
        answer = self.llm.generate(build_messages(question, context))
        return RAGResponse(question=question, answer=answer, chunks=chunks, context=context)
