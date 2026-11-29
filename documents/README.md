# Document collection

Put the PDF files you want to search in this folder (or upload them in the app).

PDFs are **not** stored in Git (see `.gitignore`), so each person downloads their own copy.

## Option 1: download the default collection

```bash
python scripts/download_documents.py
```

This downloads open-access AI / machine-learning papers from arXiv:

| File | Paper |
|------|-------|
| `rag_lewis_2020.pdf` | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks |
| `rag_survey_gao_2023.pdf` | Retrieval-Augmented Generation for Large Language Models: A Survey |
| `attention_is_all_you_need.pdf` | Attention Is All You Need |
| `bert_devlin_2018.pdf` | BERT: Pre-training of Deep Bidirectional Transformers |

It needs an internet connection. If a download fails, the script says which file failed.

## Option 2: use your own PDFs

Copy any text-based PDF (lecture notes, papers, books) into this folder, then click
**Index PDFs from documents/ folder** in the app. Scanned PDFs (images only) are not
supported because there is no OCR.

## Important for the comparison with Project 2

`02_Hybrid_RAG_Reranking` uses the same download list. Use the same PDFs in both
projects so the two retrieval methods are compared fairly.
