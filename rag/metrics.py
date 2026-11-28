"""Retrieval metrics, computed per question and then averaged.

For one question, `gold_ranks` holds, for each gold passage, the 1-based rank
of the first retrieved chunk that covers it (None = not retrieved).

    Recall@k = (# gold passages with rank <= k) / (# gold passages)
    RR       = 1 / (rank of the first relevant chunk), 0 if none was retrieved
    MRR      = mean of RR over questions

For a two-document question Recall@k is 0.5 when only one of the two needed
passages is found, so the metric shows partial retrieval instead of hiding it.
"""


def recall_at_k(gold_ranks: list[int | None], k: int) -> float:
    if not gold_ranks:
        raise ValueError("recall is undefined for a question without gold passages")
    return sum(r is not None and r <= k for r in gold_ranks) / len(gold_ranks)


def reciprocal_rank(gold_ranks: list[int | None]) -> float:
    found = [r for r in gold_ranks if r is not None]
    return 1.0 / min(found) if found else 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")
