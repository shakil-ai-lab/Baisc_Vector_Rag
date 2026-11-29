# Basic Vector RAG: Question Answering over PDF Documents

A small, local, free **Retrieval-Augmented Generation (RAG)** application. You upload PDF
documents, ask a question, and the app answers using only the text found in those PDFs,
showing the source file and page number for every piece of evidence.

This is **Project 1** of the assignment *"Task 2: Practical Implementation – RAG Systems"*.
It uses plain **dense vector retrieval**. Project 2 (`rag-hybrid-search-reranking`) extends the idea
with BM25, Reciprocal Rank Fusion and a cross-encoder reranker.

---

## 1. Project overview

| Item | Value |
|------|-------|
| RAG type | Basic (naive) vector RAG |
| Retrieval | Dense embeddings + cosine similarity in ChromaDB |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` (local, free) |
| LLM | Local model through Ollama (default `llama3.2`), or any OpenAI-compatible server |
| Interface | Streamlit web app |
| Paid API keys needed | **No** (default workflow is fully local) |

## 2. Problem statement

Large language models do not know the content of your private PDFs (lecture notes, papers),
and they can invent answers (hallucinate). We want a system that:

1. reads many PDFs,
2. finds the passages that are relevant to a question,
3. makes the LLM answer **only from those passages**, and
4. shows exactly where the answer came from (PDF name and page).

## 3. RAG approach (in simple English)

RAG means: *first look up facts, then write the answer from those facts.*

1. **Extract text** from every PDF page (PyMuPDF) and **clean** it.
2. **Chunk** the text into small overlapping pieces (default 800 characters, 150 overlap). A chunk never
   crosses a page, so the page number is always correct.
3. **Embed** every chunk: a neural network turns each chunk into a list of numbers (a vector). Chunks with
   a similar meaning get similar vectors.
4. **Store** the vectors and metadata (PDF name, page, chunk number) in **ChromaDB**. The index is saved on
   disk, so you do not need to re-index when you restart the app.
5. **Ask**: your question is embedded with the same model.
6. **Search**: ChromaDB finds the top-K chunks whose vectors are closest to the question vector (cosine
   similarity). Chunks below a minimum similarity are dropped.
7. **Build context**: the chunks are numbered `[1]`, `[2]`, ... and labelled with PDF name and page.
8. **Generate**: the LLM gets the context and the question, with the rule *"use only this context"*.
9. **Show**: the answer, the retrieved chunks with scores, and the source documents.

If nothing relevant is found, the app shows a clear message and does **not** call the LLM, so it cannot make
up an answer from nothing.

## 4. Architecture

```mermaid
flowchart TD
    A[PDF documents] --> B[Text extraction<br/>PyMuPDF]
    B --> C[Text cleaning]
    C --> D[Chunking<br/>size + overlap]
    D --> E[Embedding generation<br/>Sentence Transformers]
    E --> F[(ChromaDB<br/>vector index on disk)]

    Q[User question] --> QE[Question embedding]
    QE --> S[Similarity search<br/>top-K, cosine]
    F --> S
    S --> T[Minimum-similarity filter]
    T --> X[Context construction<br/>numbered, with source + page]
    X --> L[LLM generation<br/>Ollama or other provider]
    L --> R[Answer with sources]
    T -->|no relevant chunk| N[Clear 'no context found' message]
```

Left side = **indexing** (done once per PDF). Right side = **querying** (done for every question).

## 5. Technologies used

| Purpose | Tool |
|---------|------|
| Web interface | Streamlit |
| PDF text extraction | PyMuPDF (`import fitz`) |
| Embeddings | Sentence Transformers |
| Vector database | ChromaDB (persistent, cosine space) |
| Local LLM | Ollama (REST API through `requests`) |
| Settings | Environment variables / `.env` (python-dotenv) |
| Tests | pytest |

## 6. Project folder structure

```text
01_Basic_Vector_RAG/
├── app.py                      # Streamlit user interface
├── basic_rag/                  # The application code (this project's own package)
│   ├── config.py               # Settings (defaults + environment variables)
│   ├── models.py               # Small data classes (PageText, Chunk, RetrievedChunk, ...)
│   ├── document_loader.py      # PDF -> text per page (PyMuPDF), error handling
│   ├── text_cleaning.py        # Cleans extracted text
│   ├── chunking.py             # Overlapping chunks with page metadata
│   ├── embeddings.py           # Sentence Transformers embedder
│   ├── vector_store.py         # ChromaDB: add, search, list, remove, clear
│   ├── retriever.py            # Top-K search + minimum-similarity filter
│   ├── context.py              # Context construction + prompt
│   ├── llm.py                  # Ollama and OpenAI-compatible providers
│   └── pipeline.py             # Connects everything: index_document(), answer()
├── tests/                      # pytest tests (no paid API, LLM is mocked)
├── scripts/download_documents.py   # Downloads the default PDF collection
├── documents/                  # Put your PDFs here (see documents/README.md)
├── data/chroma/                # ChromaDB index, created automatically (not in Git)
├── screenshots/                # Your screenshots (see screenshots/README.md)
├── requirements.txt
├── pytest.ini
├── .env.example                # Copy to .env to change settings
├── .gitignore
└── README.md
```

This project does not import anything from Project 2. It can be copied to its own repository and run alone.

## 7. Document collection

The app works with any **text-based PDF**. The default collection is four open-access arXiv papers:

- Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al., 2020)
- Retrieval-Augmented Generation for Large Language Models: A Survey (Gao et al., 2023)
- Attention Is All You Need (Vaswani et al., 2017)
- BERT: Pre-training of Deep Bidirectional Transformers (Devlin et al., 2018)

You can also use your own machine learning / deep learning lecture notes. PDFs are not stored in Git.
Details are in [`documents/README.md`](documents/README.md). Use the **same PDFs** in Project 2 so the comparison is fair.

## 8. Installation instructions

**Requirements:** Python 3.10 or newer (3.11 recommended), about 2 GB of free disk space (PyTorch and models), and an
internet connection for the first run (downloads the embedding model).

```bash
git clone https://github.com/<your-username>/rag-basic-vector-search.git
cd rag-basic-vector-search
```

## 9. Virtual environment setup

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 10. Dependency installation

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 11. LLM setup instructions

### Option A: Ollama (default, free, local)

1. Install Ollama from <https://ollama.com/download>.
2. Make sure it is running (`ollama serve`; the desktop app starts it automatically).
3. Download a model:

   ```bash
   ollama pull llama3.2
   ```

Use another model with `OLLAMA_MODEL=<name>` in `.env` or in the sidebar. If Ollama is not running or the model is
missing, the app shows these setup steps instead of crashing, and the sidebar shows an Ollama status message.

### Option B: another OpenAI-compatible provider (optional)

Copy `.env.example` to `.env` and set:

```text
RAG_LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=your-model-name
LLM_API_KEY=your-key
```

The key is read from the environment and is never written in the source code. `.env` is in `.gitignore`.

### All settings (environment variables)

| Variable | Default | Meaning |
|----------|---------|---------|
| `RAG_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `800` / `150` | Chunk size and overlap (characters) |
| `RAG_TOP_K` | `4` | Number of chunks to retrieve |
| `RAG_MIN_SIMILARITY` | `0.25` | Chunks below this cosine similarity are dropped |
| `RAG_MAX_CONTEXT_CHARS` | `6000` | Maximum size of the context sent to the LLM |
| `RAG_LLM_PROVIDER` | `ollama` | `ollama` or `openai_compatible` |
| `OLLAMA_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `llama3.2` | Ollama server and model |
| `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` | OpenAI URL / empty / empty | OpenAI-compatible provider |
| `RAG_TEMPERATURE` / `RAG_LLM_TIMEOUT` | `0.1` / `180` | Generation settings |
| `RAG_CHROMA_DIR` / `RAG_COLLECTION` | `data/chroma` / `basic_vector_rag` | Where the index is stored |

Chunk size, overlap, top-K, minimum similarity and the LLM can also be changed live in the app sidebar.

## 12. Execution instructions

1. (Optional) download the default PDFs: `python scripts/download_documents.py`
2. Start the app:

   ```bash
   streamlit run app.py
   ```

3. Open the address Streamlit prints (usually <http://localhost:8501>).

On the first start the embedding model (about 90 MB) is downloaded once.

## 13. Example questions

With the default collection:

- What is Retrieval-Augmented Generation and why was it proposed?
- What are the two components of the RAG model in Lewis et al.?
- What is self-attention in the Transformer?
- Why does the Transformer use multi-head attention?
- How does BERT's masked language model objective work?
- What are the main problems of naive RAG according to the survey?

An unrelated question (for example *"What is the capital of France?"*) should return the message that no relevant context was found.

## 14. Expected application workflow

1. **Document Upload**: upload PDFs, or click *Index PDFs from documents/ folder*.
2. **Document Processing**: for each PDF the app shows the stages (extract, chunk + embed, store) and the number of
   pages, extracted characters and chunks. Invalid, empty, password-protected or scanned PDFs give a clear error message.
3. **Indexing Status**: shows how many chunks and documents are in ChromaDB. Files already indexed are skipped unless
   you tick *Re-index*. **Clear indexed collection** deletes the index.
4. **Ask Questions**: type a question. You can ask many questions without re-indexing.
5. **Generated Answer**: the LLM answer, grounded in the retrieved chunks.
6. **Retrieved Context**: every retrieved chunk with rank, PDF name, page number and similarity score.
7. **Source Documents**: the PDFs and pages used.

## 15. Screenshots

Add your screenshots to the `screenshots/` folder (see [`screenshots/README.md`](screenshots/README.md) for the file names),
then they appear here:

| Upload and processing | Indexing status |
|---|---|
| ![Upload and processing](screenshots/01_upload_and_processing.png) | ![Indexing status](screenshots/02_indexing_status.png) |

| Answer and sources | Retrieved context |
|---|---|
| ![Answer and sources](screenshots/03_answer_and_sources.png) | ![Retrieved context](screenshots/04_retrieved_context.png) |

## 16. Testing instructions

```bash
python -m pytest -v
```

What is tested:

- PDF text extraction (real PDFs created with PyMuPDF), invalid PDFs, empty files, PDFs without text
- Text cleaning and chunking (size limit, overlap, page / source metadata, unique ids)
- Vector store with a real ChromaDB (add, search, persistence, remove, clear) using a small fake embedder
- Retrieval filtering, context construction, prompt grounding rules
- LLM providers with a fake HTTP session (Ollama not running, missing model, bad responses)
- The full pipeline with a mocked LLM

No test needs internet, Ollama or a paid API.

## 17. Limitations

- Scanned PDFs (images) are not supported because there is no OCR.
- Tables, formulas and figures are extracted as plain text, so they can look messy.
- Chunking uses characters, not tokens, and never crosses a page, so an idea that spans two pages is split.
- Dense retrieval can miss exact keywords, names or numbers. Project 2 addresses this with BM25.
- There is no reranking, so the top-K order depends only on embedding similarity.
- The answer quality depends on the local LLM. Small models can still make mistakes, so check the sources.
- The minimum-similarity default (0.25) is tuned for `all-MiniLM-L6-v2`. Another embedding model may need another value.
- No user accounts or multi-user separation: all users of one running app share the same index.
- `requirements.txt` uses minimum versions, not exact pinned versions.

## 18. GitHub repository preparation instructions

This folder is meant to be its own repository. From inside `01_Basic_Vector_RAG/`:

```bash
git init
git add .
git status          # check: no .env, no .venv, no PDFs and no data/chroma should be listed
git commit -m "Basic vector RAG with ChromaDB and Streamlit"
git branch -M main
git remote add origin https://github.com/<your-username>/rag-basic-vector-search.git
git push -u origin main
```

Create the empty repository `rag-basic-vector-search` on GitHub first (no README, no .gitignore).
Before pushing, add your screenshots to `screenshots/`.

## 19. How to explain this project to your instructor

- **Goal:** answer questions about PDFs without letting the LLM guess.
- **Indexing:** PDF → clean text → overlapping chunks → vectors → ChromaDB.
- **Querying:** question → vector → nearest chunks → numbered context → LLM → answer with sources.
- **Key idea:** the LLM is told to use only the retrieved context, and the app shows the evidence so the answer can be checked.
- **Weak point:** retrieval depends on one signal (meaning similarity) only. That is why Project 2 adds keyword search and reranking.
