"""Embedding generation with Sentence Transformers (runs locally, free)."""

from __future__ import annotations

from typing import Protocol, Sequence


class EmbeddingError(Exception):
    """The embedding model could not be loaded or used."""


class Embedder(Protocol):
    """Anything that can turn text into vectors."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Wraps a Sentence Transformers model. The model loads on first use."""

    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def warm_up(self) -> None:
        """Load the model now (the first run downloads it from Hugging Face)."""
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed. Run: pip install -r requirements.txt"
            ) from exc
        try:
            self._model = SentenceTransformer(self.model_name)
        except Exception as exc:
            raise EmbeddingError(
                f"Could not load embedding model '{self.model_name}'. The first run needs an "
                f"internet connection to download it. Details: {exc}"
            ) from exc

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed many texts. Vectors are normalised, so cosine similarity = dot product."""
        if not texts:
            return []
        self.warm_up()
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Embed a single question."""
        return self.embed_documents([text])[0]
