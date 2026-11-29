import pytest

from basic_rag.models import LoadedDocument, PageText
from basic_rag.pipeline import NO_CONTEXT_MESSAGE, RAGPipeline
from tests.helpers import FakeEmbedder, FakeLLM, FakeStore, make_pdf_bytes, make_retrieved


def test_no_relevant_context_returns_message_and_does_not_call_llm():
    llm = FakeLLM()
    pipeline = RAGPipeline(FakeStore([make_retrieved("weak", 0.01)]), llm)
    response = pipeline.answer("Unrelated question?", min_similarity=0.5)
    assert response.answer is None
    assert response.message == NO_CONTEXT_MESSAGE
    assert response.chunks == []
    assert llm.calls == []


def test_answer_uses_retrieved_context_and_reports_sources():
    llm = FakeLLM("Overfitting is memorising the data [1].")
    store = FakeStore(
        [
            make_retrieved("Overfitting means memorising.", 0.9, source="ml.pdf", page=4, rank=1),
            make_retrieved("Regularisation helps.", 0.7, source="ml.pdf", page=5, rank=2),
            make_retrieved("Dropout is regularisation.", 0.6, source="dl.pdf", page=2, rank=3),
        ]
    )
    response = RAGPipeline(store, llm).answer("What is overfitting?", top_k=3, min_similarity=0.3)
    assert response.answer == "Overfitting is memorising the data [1]."
    assert response.sources == [("dl.pdf", 2), ("ml.pdf", 4), ("ml.pdf", 5)]
    assert len(llm.calls) == 1
    prompt = llm.calls[0][1]["content"]
    assert "Overfitting means memorising." in prompt
    assert "Source: ml.pdf, page 4" in prompt
    assert "What is overfitting?" in prompt


def test_index_document_replaces_old_chunks_and_chunks_every_page():
    pages = (
        PageText("lec.pdf", 1, "Word " * 200),
        PageText("lec.pdf", 3, "Short page."),
    )
    document = LoadedDocument(source="lec.pdf", num_pages=3, pages=pages)
    store = FakeStore()
    stored = RAGPipeline(store, FakeLLM()).index_document(document, chunk_size=300, chunk_overlap=30)
    assert store.removed == ["lec.pdf"]
    assert stored == len(store.added) > 2
    assert {c.page_number for c in store.added} == {1, 3}


def test_end_to_end_with_real_pdf_and_chromadb(tmp_path):
    pytest.importorskip("fitz")
    pytest.importorskip("chromadb")
    from basic_rag.document_loader import load_pdf_bytes
    from basic_rag.vector_store import VectorStore

    pdf = make_pdf_bytes(
        [
            "Gradient descent is an optimisation algorithm that updates weights to reduce loss.",
            "Bananas are a yellow fruit that grow in tropical climates and contain potassium.",
        ]
    )
    document = load_pdf_bytes(pdf, "mix.pdf")
    store = VectorStore(tmp_path / "chroma", "e2e", FakeEmbedder())
    llm = FakeLLM("Gradient descent reduces loss [1].")
    pipeline = RAGPipeline(store, llm)
    assert pipeline.index_document(document, 500, 50) >= 2

    response = pipeline.answer("What does gradient descent do to weights?", top_k=1, min_similarity=0.1)
    assert response.answer == "Gradient descent reduces loss [1]."
    assert response.sources == [("mix.pdf", 1)]
