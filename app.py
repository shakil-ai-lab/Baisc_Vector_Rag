"""Streamlit app for Basic Vector RAG.

Run with:  streamlit run app.py
"""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from basic_rag.config import load_settings
from basic_rag.document_loader import DocumentLoadError, load_pdf_bytes
from basic_rag.embeddings import EmbeddingError, SentenceTransformerEmbedder
from basic_rag.llm import LLMError, OllamaProvider, create_provider
from basic_rag.pipeline import RAGPipeline
from basic_rag.vector_store import VectorStore, VectorStoreError

st.set_page_config(page_title="Basic Vector RAG", page_icon="📚", layout="wide")


# ---------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading the embedding model (first run downloads it)...")
def get_embedder(model_name: str) -> SentenceTransformerEmbedder:
    embedder = SentenceTransformerEmbedder(model_name)
    embedder.warm_up()
    return embedder


@st.cache_resource(show_spinner="Opening the ChromaDB index...")
def get_store(chroma_dir: str, collection: str, model_name: str) -> VectorStore:
    return VectorStore(chroma_dir, collection, get_embedder(model_name))


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


# ---------------------------------------------------------------- sidebar settings
base = load_settings()
st.session_state.setdefault("doc_stats", [])
st.session_state.setdefault("response", None)

with st.sidebar:
    st.header("Settings")
    chunk_size = st.slider("Chunk size (characters)", 200, 2000, int(clamp(base.chunk_size, 200, 2000)), 50)
    chunk_overlap = st.slider("Chunk overlap (characters)", 0, 500, int(clamp(base.chunk_overlap, 0, 500)), 10)
    top_k = st.slider("Top-K chunks", 1, 10, int(clamp(base.top_k, 1, 10)))
    min_similarity = st.slider("Minimum similarity", 0.0, 1.0, float(clamp(base.min_similarity, 0, 1)), 0.05)

    st.subheader("LLM")
    providers = ["ollama", "openai_compatible"]
    provider = st.selectbox(
        "Provider", providers, index=providers.index(base.llm_provider) if base.llm_provider in providers else 0
    )
    if provider == "ollama":
        ollama_model = st.text_input("Ollama model", base.ollama_model)
        llm_model = base.llm_model
    else:
        ollama_model = base.ollama_model
        llm_model = st.text_input("Model name", base.llm_model)
        st.caption("Base URL and API key come from the `.env` file (LLM_BASE_URL, LLM_API_KEY).")

    st.caption(f"Embedding model: `{base.embedding_model}`")

if chunk_overlap >= chunk_size:
    st.sidebar.error("Chunk overlap must be smaller than chunk size.")
    st.stop()

settings = replace(
    base,
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
    top_k=top_k,
    min_similarity=min_similarity,
    llm_provider=provider,
    ollama_model=ollama_model,
    llm_model=llm_model,
)

try:
    store = get_store(str(settings.chroma_dir), settings.collection_name, settings.embedding_model)
except (EmbeddingError, VectorStoreError) as exc:
    st.error(f"Setup problem: {exc}")
    st.stop()

with st.sidebar:
    if provider == "ollama":
        ready, status_message = OllamaProvider(settings.ollama_url, settings.ollama_model).check_status()
        (st.success if ready else st.warning)(status_message)

# ---------------------------------------------------------------- header
st.title("📚 Basic Vector RAG")
st.caption(
    "PDF → text extraction → cleaning → chunking → embeddings → ChromaDB → "
    "similarity search → context → LLM → answer with sources"
)


# ---------------------------------------------------------------- processing
def process_files(files: list[tuple[str, bytes]], reindex_existing: bool) -> None:
    """Run extraction, chunking and indexing for each file and show every stage."""
    pipeline = RAGPipeline(store, llm=None)  # indexing does not need the LLM
    already_indexed = store.list_sources()
    for name, data in files:
        stats = {"File": name, "Pages": 0, "Characters": 0, "Chunks": 0, "Status": ""}
        if name in already_indexed and not reindex_existing:
            stats["Status"] = "Skipped (already indexed)"
            st.session_state["doc_stats"].append(stats)
            continue
        with st.status(f"Processing {name}", expanded=True) as status:
            try:
                st.write("1/3 Extracting and cleaning text...")
                document = load_pdf_bytes(data, name)
                stats["Pages"], stats["Characters"] = document.num_pages, document.total_characters
                st.write(f"   {document.num_pages} pages, {document.total_characters:,} characters extracted")

                st.write("2/3 Splitting into chunks and creating embeddings...")
                bar = st.progress(0.0)
                stats["Chunks"] = pipeline.index_document(
                    document,
                    chunk_size,
                    chunk_overlap,
                    progress=lambda done, total: bar.progress(done / total),
                )
                st.write(f"3/3 Stored {stats['Chunks']} chunks in ChromaDB")
                stats["Status"] = "Indexed"
                status.update(label=f"{name}: indexed", state="complete", expanded=False)
            except (DocumentLoadError, EmbeddingError, VectorStoreError) as exc:
                stats["Status"] = f"Failed: {exc}"
                status.update(label=f"{name}: failed", state="error")
                st.error(str(exc))
        st.session_state["doc_stats"].append(stats)


# ---------------------------------------------------------------- 1. upload
st.header("1. Document Upload")
uploaded = st.file_uploader("Upload one or more PDF files", type=["pdf"], accept_multiple_files=True)
reindex = st.checkbox("Re-index files that are already in the collection", value=False)
folder_pdfs = sorted(settings.documents_dir.glob("*.pdf"))

col_upload, col_folder = st.columns(2)
if col_upload.button("Process and index uploaded PDFs", disabled=not uploaded, type="primary"):
    st.session_state["doc_stats"] = []
    process_files([(f.name, f.getvalue()) for f in uploaded], reindex)
if col_folder.button(f"Index PDFs from documents/ folder ({len(folder_pdfs)} found)", disabled=not folder_pdfs):
    st.session_state["doc_stats"] = []
    process_files([(p.name, p.read_bytes()) for p in folder_pdfs], reindex)
if not folder_pdfs:
    st.caption("No PDFs in documents/. Run `python scripts/download_documents.py` or upload files above.")

# ---------------------------------------------------------------- 2. processing
st.header("2. Document Processing")
if st.session_state["doc_stats"]:
    st.dataframe(st.session_state["doc_stats"], hide_index=True)
else:
    st.info("Nothing processed in this session yet. Upload PDFs and click the button above.")

# ---------------------------------------------------------------- 3. indexing status
st.header("3. Indexing Status")
sources = store.list_sources()
metric_chunks, metric_docs = st.columns(2)
metric_chunks.metric("Chunks in index", store.count())
metric_docs.metric("Documents in index", len(sources))
if sources:
    st.dataframe(
        [{"Document": name, "Chunks": count} for name, count in sources.items()],
        hide_index=True,
    )
if st.button("🗑️ Clear indexed collection", disabled=not sources):
    try:
        store.clear()
        st.session_state["doc_stats"] = []
        st.session_state["response"] = None
        st.success("The collection was cleared.")
        st.rerun()
    except VectorStoreError as exc:
        st.error(str(exc))

# ---------------------------------------------------------------- 4. ask questions
st.header("4. Ask Questions")
with st.form("question_form"):
    question = st.text_area("Your question", placeholder="What is the difference between RAG and fine-tuning?")
    submitted = st.form_submit_button("Ask", type="primary")

if submitted:
    st.session_state["response"] = None
    if not question.strip():
        st.warning("Please type a question.")
    elif store.count() == 0:
        st.warning("The index is empty. Upload and index at least one PDF first.")
    else:
        try:
            pipeline = RAGPipeline(store, create_provider(settings))
            with st.spinner("Searching the documents and generating the answer..."):
                st.session_state["response"] = pipeline.answer(
                    question,
                    top_k=top_k,
                    min_similarity=min_similarity,
                    max_context_chars=settings.max_context_chars,
                )
        except LLMError as exc:  # includes "Ollama not running" with setup steps
            st.error("The language model could not answer.")
            st.code(str(exc), language="text")
        except (EmbeddingError, VectorStoreError, ValueError) as exc:
            st.error(str(exc))

response = st.session_state["response"]
if response is not None:
    # ------------------------------------------------------------ 5. answer
    st.header("5. Generated Answer")
    if response.answer:
        st.markdown(response.answer)
    else:
        st.warning(response.message)

    if response.chunks:
        # -------------------------------------------------------- 6. retrieved context
        st.header("6. Retrieved Context")
        for chunk in response.chunks:
            with st.expander(
                f"[{chunk.rank}] {chunk.source} - page {chunk.page_number} "
                f"(similarity {chunk.score:.3f})",
                expanded=chunk.rank == 1,
            ):
                st.text(chunk.text)

        # -------------------------------------------------------- 7. sources
        st.header("7. Source Documents")
        pages_by_source: dict[str, list[int]] = {}
        for source, page in response.sources:
            pages_by_source.setdefault(source, []).append(page)
        st.dataframe(
            [
                {"Document": source, "Pages used": ", ".join(str(p) for p in pages)}
                for source, pages in pages_by_source.items()
            ],
            hide_index=True,
        )
