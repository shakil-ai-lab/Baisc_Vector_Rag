"""Text cleaning for text extracted from PDFs."""

from __future__ import annotations

import re
import unicodedata

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: str) -> str:
    """Clean raw PDF text so it is easier to chunk and embed.

    Steps: Unicode normalisation (turns ligatures into plain letters),
    removal of control characters, joining of words that were split with a
    hyphen at the end of a line, collapsing of repeated spaces, and turning
    single line breaks inside a paragraph into spaces. Blank lines are kept
    as paragraph separators.

    Limitation: a real compound word split at a line end (for example
    "state-\\nof-the-art") is also joined.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
