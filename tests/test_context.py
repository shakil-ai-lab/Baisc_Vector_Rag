import pytest

from basic_rag.context import NOT_FOUND_ANSWER, build_context, build_messages
from tests.helpers import make_retrieved


def test_context_is_numbered_and_labelled_with_source_and_page():
    chunks = [
        make_retrieved("Alpha text.", 0.9, source="ml.pdf", page=3, rank=1),
        make_retrieved("Beta text.", 0.8, source="dl.pdf", page=10, rank=2),
    ]
    context = build_context(chunks)
    assert "[1] Source: ml.pdf, page 3\nAlpha text." in context
    assert "[2] Source: dl.pdf, page 10\nBeta text." in context
    assert context.index("[1]") < context.index("[2]")


def test_context_respects_max_chars():
    chunks = [make_retrieved("x" * 500, 0.9, rank=i + 1) for i in range(5)]
    context = build_context(chunks, max_chars=800)
    assert 0 < len(context) <= 800
    assert "[1]" in context


def test_empty_chunk_list_gives_empty_context():
    assert build_context([]) == ""


def test_invalid_max_chars_raises():
    with pytest.raises(ValueError):
        build_context([], max_chars=0)


def test_messages_contain_question_context_and_grounding_rule():
    messages = build_messages("  What is overfitting? ", "[1] Source: a.pdf, page 1\nText")
    assert messages[0]["role"] == "system"
    assert NOT_FOUND_ANSWER in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert "Question: What is overfitting?" in messages[1]["content"]
    assert "[1] Source: a.pdf, page 1" in messages[1]["content"]
