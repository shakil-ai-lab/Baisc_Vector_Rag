"""Download the default PDF collection (open-access arXiv papers) into documents/.

Usage:  python scripts/download_documents.py
Uses only the Python standard library. Needs an internet connection.
"""

from __future__ import annotations

import sys
import urllib.error
import urllib.request
from pathlib import Path

DOCUMENTS_DIR = Path(__file__).resolve().parent.parent / "documents"

PAPERS = {
    "rag_lewis_2020.pdf": "https://arxiv.org/pdf/2005.11401",
    "rag_survey_gao_2023.pdf": "https://arxiv.org/pdf/2312.10997",
    "attention_is_all_you_need.pdf": "https://arxiv.org/pdf/1706.03762",
    "bert_devlin_2018.pdf": "https://arxiv.org/pdf/1810.04805",
}


def download(url: str, target: Path) -> None:
    """Download one PDF and check that the result really is a PDF."""
    request = urllib.request.Request(url, headers={"User-Agent": "rag-assignment-downloader/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()
    if not data.startswith(b"%PDF"):
        raise ValueError("the downloaded file is not a PDF")
    target.write_bytes(data)


def main() -> int:
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    for filename, url in PAPERS.items():
        target = DOCUMENTS_DIR / filename
        if target.exists():
            print(f"skip      {filename} (already exists)")
            continue
        try:
            download(url, target)
            print(f"downloaded {filename}")
        except (urllib.error.URLError, OSError, ValueError) as exc:
            failures.append(filename)
            print(f"FAILED    {filename}: {exc}", file=sys.stderr)
    if failures:
        print(
            f"\n{len(failures)} download(s) failed. Check your internet connection or add the "
            "PDFs to the documents/ folder manually.",
            file=sys.stderr,
        )
        return 1
    print("\nAll documents are ready in", DOCUMENTS_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
