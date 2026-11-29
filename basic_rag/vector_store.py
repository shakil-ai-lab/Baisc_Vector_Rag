"""ChromaDB vector index (persistent, cosine similarity)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Callable, Sequence

from basic_rag.embeddings import Embedder
from basic_rag.models import Chunk, RetrievedChunk


class VectorStoreError(Exception):
    """A problem while reading from or writing to the vector index."""


class VectorStore:
    """Stores chunk embeddings and metadata in a persistent ChromaDB collection."""

    def __init__(self, persist_dir: str | Path, collection_name: str, embedder: Embedder) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise VectorStoreError(
                "chromadb is not installed. Run: pip install -r requirements.txt"
            ) from exc

        self._collection_name = collection_name
        self._embedder = embedder
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        try:
            self._client = chromadb.PersistentClient(path=str(persist_dir))
            self._collection = self._open_collection()
        except Exception as exc:
            raise VectorStoreError(f"Could not open ChromaDB at '{persist_dir}': {exc}") from exc

    def _open_collection(self):
        # "cosine" space: Chroma returns distance = 1 - cosine similarity.
        return self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,  # we always pass our own embeddings
        )

    def count(self) -> int:
        """Number of chunks in the index."""
        return self._collection.count()

    def list_sources(self) -> dict[str, int]:
        """Return ``{pdf_name: number_of_chunks}`` for everything in the index."""
        data = self._collection.get(include=["metadatas"])
        counter = Counter(meta["source"] for meta in data["metadatas"])
        return dict(sorted(counter.items()))

    def remove_source(self, source: str) -> None:
        """Delete all chunks of one PDF (used before re-indexing a file)."""
        try:
            self._collection.delete(where={"source": source})
        except Exception as exc:
            raise VectorStoreError(f"Could not remove '{source}' from the index: {exc}") from exc

    def add_chunks(
        self,
        chunks: Sequence[Chunk],
        batch_size: int = 64,
        progress: Callable[[int, int], None] | None = None,
    ) -> int:
        """Embed ``chunks`` and store them. Returns the number of chunks stored."""
        total = len(chunks)
        for offset in range(0, total, batch_size):
            batch = chunks[offset : offset + batch_size]
            embeddings = self._embedder.embed_documents([c.text for c in batch])
            try:
                self._collection.upsert(
                    ids=[c.chunk_id for c in batch],
                    embeddings=embeddings,
                    documents=[c.text for c in batch],
                    metadatas=[
                        {
                            "source": c.source,
                            "page_number": c.page_number,
                            "chunk_index": c.chunk_index,
                        }
                        for c in batch
                    ],
                )
            except Exception as exc:
                raise VectorStoreError(f"Could not write to the index: {exc}") from exc
            if progress is not None:
                progress(min(offset + batch_size, total), total)
        return total

    def query(self, question: str, top_k: int) -> list[RetrievedChunk]:
        """Return the ``top_k`` chunks most similar to ``question`` (best first)."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        available = self.count()
        if available == 0:
            return []

        query_embedding = self._embedder.embed_query(question)
        try:
            result = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, available),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Similarity search failed: {exc}") from exc

        retrieved: list[RetrievedChunk] = []
        rows = zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        )
        for rank, (chunk_id, text, meta, distance) in enumerate(rows, start=1):
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=text,
                    source=meta["source"],
                    page_number=int(meta["page_number"]),
                    chunk_index=int(meta["chunk_index"]),
                    score=1.0 - float(distance),
                    rank=rank,
                )
            )
        return retrieved

    def clear(self) -> None:
        """Delete the whole collection and start with an empty one."""
        try:
            self._client.delete_collection(self._collection_name)
            self._collection = self._open_collection()
        except Exception as exc:
            raise VectorStoreError(f"Could not clear the index: {exc}") from exc
