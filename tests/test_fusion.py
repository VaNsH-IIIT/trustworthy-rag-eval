import pytest

from rag.fusion import reciprocal_rank_fusion


def test_rrf_matches_hand_computation():
    fused = dict(reciprocal_rank_fusion([[10, 20, 30], [20, 40]], k=60))
    assert fused[20] == pytest.approx(1 / 62 + 1 / 61)  # rank 2 and rank 1
    assert fused[10] == pytest.approx(1 / 61)
    assert fused[30] == pytest.approx(1 / 63)
    assert fused[40] == pytest.approx(1 / 62)


def test_agreement_beats_a_single_first_place():
    ranked = [item for item, _ in reciprocal_rank_fusion([[1, 2], [3, 2]], k=60)]
    assert ranked[0] == 2  # second in both lists beats first in only one


def test_ties_are_broken_deterministically_by_id():
    ranked = [item for item, _ in reciprocal_rank_fusion([[7], [3]], k=60)]
    assert ranked == [3, 7]


def test_empty_input():
    assert reciprocal_rank_fusion([]) == []
