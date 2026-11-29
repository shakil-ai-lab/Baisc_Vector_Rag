import pytest

from basic_rag.retriever import retrieve
from tests.helpers import FakeStore, make_retrieved


def test_filters_weak_matches_and_renumbers_ranks():
    store = FakeStore(
        [
            make_retrieved("strong", 0.80, rank=1),
            make_retrieved("medium", 0.40, rank=2),
            make_retrieved("weak", 0.05, rank=3),
        ]
    )
    result = retrieve(store, "question?", top_k=3, min_similarity=0.3)
    assert [c.text for c in result] == ["strong", "medium"]
    assert [c.rank for c in result] == [1, 2]


def test_returns_empty_list_when_nothing_is_relevant():
    store = FakeStore([make_retrieved("weak", 0.01)])
    assert retrieve(store, "question?", min_similarity=0.5) == []


def test_empty_index_returns_empty_list():
    assert retrieve(FakeStore([]), "question?") == []


def test_respects_top_k():
    store = FakeStore([make_retrieved(f"c{i}", 0.9 - i * 0.1, rank=i + 1) for i in range(5)])
    assert len(retrieve(store, "question?", top_k=2)) == 2


def test_empty_question_and_invalid_top_k_raise():
    with pytest.raises(ValueError):
        retrieve(FakeStore(), "   ")
    with pytest.raises(ValueError):
        retrieve(FakeStore(), "question?", top_k=0)
