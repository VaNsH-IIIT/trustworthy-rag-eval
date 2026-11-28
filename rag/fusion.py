"""Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, 2009).

    RRF(d) = sum over rankings r containing d of  1 / (k + rank_r(d))     (rank starts at 1)

Why RRF instead of adding raw scores: BM25 scores are unbounded and
query-dependent while cosine sits in [-1, 1], so the two are not on a common
scale. RRF uses only ranks, needs no score normalisation or tuning beyond k,
and rewards chunks that both retrievers agree on.
"""


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Fuse several best-first rankings of item ids.

    Returns (item, fused score) pairs, best first. Ties are broken by item id so
    the output is deterministic.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))
