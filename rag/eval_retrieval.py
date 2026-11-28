"""Retrieval evaluation: mode ablation (bm25 / dense / hybrid) and chunk-size sweep.

Only answerable questions are scored here; unanswerable ones have no gold
passages, so recall is undefined for them (they are evaluated as abstention
in a later stage).
"""

import csv
from dataclasses import replace
from pathlib import Path

from rag.config import Config
from rag.corpus import load_corpus
from rag.dense import load_encoder
from rag.evalset import EvalQuestion, chunk_covers, load_evalset
from rag.metrics import mean, recall_at_k, reciprocal_rank
from rag.retrieve import MODES, Hit, HybridRetriever, build_retriever


def gold_ranks(hits: list[Hit], question: EvalQuestion) -> list[int | None]:
    """For each gold passage: 1-based rank of the first hit covering it, or None."""
    ranks = []
    for gold in question.gold:
        rank = next((r for r, h in enumerate(hits, start=1) if chunk_covers(h.chunk, gold)), None)
        ranks.append(rank)
    return ranks


def score_questions(retriever: HybridRetriever, questions: list[EvalQuestion],
                    mode: str, ks: list[int]) -> list[dict]:
    """One row per answerable question: gold ranks, Recall@k for each k, and RR."""
    rows = []
    for q in questions:
        if q.qtype == "unanswerable":
            continue
        hits = retriever.search(q.question, k=max(ks), mode=mode)
        ranks = gold_ranks(hits, q)
        row = {"id": q.qid, "type": q.qtype, "mode": mode,
               "gold_ranks": " ".join("-" if r is None else str(r) for r in ranks),
               "rr": reciprocal_rank(ranks),
               "context_words": sum(len(h.chunk.text.split()) for h in hits[:5])}
        for k in ks:
            row[f"recall@{k}"] = recall_at_k(ranks, k)
        rows.append(row)
    return rows


def summarize(rows: list[dict], ks: list[int], qtype: str | None = None) -> dict:
    """Average the per-question rows (optionally only one question type)."""
    rows = [r for r in rows if qtype is None or r["type"] == qtype]
    summary = {"n": len(rows), "MRR": mean([r["rr"] for r in rows])}
    for k in ks:
        summary[f"R@{k}"] = mean([r[f"recall@{k}"] for r in rows])
    return summary


def markdown_table(headers: list[str], rows: list[list]) -> str:
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_ablation(cfg: Config, out_dir: Path) -> str:
    """Compare bm25, dense and hybrid on the same questions and chunks."""
    questions = load_evalset(cfg.evalset_path, load_corpus(cfg.articles_path))
    retriever = build_retriever(cfg)
    ks = cfg.eval_ks

    all_rows, table = [], []
    for mode in MODES:
        rows = score_questions(retriever, questions, mode, ks)
        all_rows += rows
        for qtype in (None, "single", "multi"):
            s = summarize(rows, ks, qtype)
            table.append([mode, qtype or "all", s["n"], *[s[f"R@{k}"] for k in ks], s["MRR"]])

    write_csv(out_dir / "retrieval_per_question.csv", all_rows)
    report = (f"Retrieval ablation (chunk {cfg.chunk_words} words, overlap "
              f"{cfg.chunk_overlap_words}, MRR over top {max(ks)})\n\n"
              + markdown_table(["mode", "questions", "n", *[f"R@{k}" for k in ks], "MRR"], table))
    (out_dir / "retrieval_ablation.md").write_text(report + "\n", encoding="utf-8")
    return report


def run_chunk_sweep(cfg: Config, out_dir: Path) -> str:
    """Re-chunk and re-index for each (size, overlap) setting; score hybrid retrieval.

    Bigger chunks make recall easier (each slot holds more text) but cost more
    prompt tokens, so the average words in the top-5 context is reported next
    to recall to show that trade-off.
    """
    questions = load_evalset(cfg.evalset_path, load_corpus(cfg.articles_path))
    encoder = load_encoder(cfg.embed_model, cfg.embed_device, cfg.embed_batch_size)  # load once
    ks = cfg.eval_ks

    table = []
    for size, overlap in cfg.sweep_settings:
        run_cfg = replace(cfg, chunk_words=size, chunk_overlap_words=overlap)
        retriever = build_retriever(run_cfg, encoder=encoder)
        rows = score_questions(retriever, questions, "hybrid", ks)
        s = summarize(rows, ks)
        ctx = mean([r["context_words"] for r in rows])
        table.append([size, overlap, len(retriever.chunks), *[s[f"R@{k}"] for k in ks], s["MRR"], round(ctx)])
        print(f"  size={size:<4} overlap={overlap:<3} R@5={s['R@5']:.3f} MRR={s['MRR']:.3f}")

    report = ("Chunk-size sweep (hybrid retrieval, answerable questions)\n\n"
              + markdown_table(["words", "overlap", "chunks", *[f"R@{k}" for k in ks],
                                "MRR", "top-5 context words"], table))
    (out_dir / "chunk_sweep.md").write_text(report + "\n", encoding="utf-8")
    return report
