import pytest

from rag.metrics import mean, recall_at_k, reciprocal_rank


def test_recall_single_gold():
    assert recall_at_k([3], k=1) == 0.0
    assert recall_at_k([3], k=3) == 1.0
    assert recall_at_k([None], k=10) == 0.0


def test_recall_two_document_question_gives_partial_credit():
    assert recall_at_k([1, None], k=5) == 0.5
    assert recall_at_k([1, 7], k=5) == 0.5
    assert recall_at_k([1, 7], k=10) == 1.0


def test_recall_requires_gold():
    with pytest.raises(ValueError):
        recall_at_k([], k=5)


def test_reciprocal_rank_uses_first_relevant_hit():
    assert reciprocal_rank([4, 2]) == 0.5
    assert reciprocal_rank([None, 3]) == pytest.approx(1 / 3)
    assert reciprocal_rank([None]) == 0.0


def test_mean():
    assert mean([1.0, 0.5, 0.0]) == 0.5
