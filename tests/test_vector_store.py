"""Tests with a real ChromaDB index and a fake embedder (skipped if chromadb is missing)."""

import pytest

from basic_rag.chunking import chunk_pages
from basic_rag.models import PageText
from tests.helpers import FakeEmbedder

chromadb = pytest.importorskip("chromadb")

from basic_rag.vector_store import VectorStore  # noqa: E402


def _make_store(tmp_path):
    return VectorStore(tmp_path / "chroma", "test_collection", FakeEmbedder())


def _sample_chunks():
    pages = [
        PageText("ml.pdf", 1, "Gradient descent updates model weights to minimise the loss function."),
        PageText("ml.pdf", 2, "Overfitting happens when a model memorises the training data."),
        PageText("rag.pdf", 5, "Retrieval augmented generation grounds answers in retrieved documents."),
    ]
    return chunk_pages(pages, chunk_size=300, chunk_overlap=30)


def test_add_and_search_returns_most_relevant_chunk_with_metadata(tmp_path):
    store = _make_store(tmp_path)
    assert store.add_chunks(_sample_chunks()) == 3
    result = store.query("how does gradient descent update weights", top_k=2)
    assert result[0].source == "ml.pdf"
    assert result[0].page_number == 1
    assert result[0].rank == 1
    assert result[0].score >= result[1].score


def test_search_on_empty_index_returns_nothing(tmp_path):
    assert _make_store(tmp_path).query("anything", top_k=3) == []


def test_top_k_larger_than_index_is_handled(tmp_path):
    store = _make_store(tmp_path)
    store.add_chunks(_sample_chunks())
    assert len(store.query("model", top_k=50)) == 3


def test_list_sources_and_remove_source(tmp_path):
    store = _make_store(tmp_path)
    store.add_chunks(_sample_chunks())
    assert store.list_sources() == {"ml.pdf": 2, "rag.pdf": 1}
    store.remove_source("ml.pdf")
    assert store.list_sources() == {"rag.pdf": 1}


def test_reindexing_same_chunks_does_not_duplicate(tmp_path):
    store = _make_store(tmp_path)
    store.add_chunks(_sample_chunks())
    store.add_chunks(_sample_chunks())
    assert store.count() == 3


def test_clear_empties_the_collection(tmp_path):
    store = _make_store(tmp_path)
    store.add_chunks(_sample_chunks())
    store.clear()
    assert store.count() == 0
    assert store.add_chunks(_sample_chunks()) == 3


def test_index_is_persistent(tmp_path):
    _make_store(tmp_path).add_chunks(_sample_chunks())
    assert _make_store(tmp_path).count() == 3


def test_progress_callback_is_called(tmp_path):
    store = _make_store(tmp_path)
    calls = []
    store.add_chunks(_sample_chunks(), batch_size=2, progress=lambda done, total: calls.append((done, total)))
    assert calls == [(2, 3), (3, 3)]
