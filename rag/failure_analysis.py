"""Rank the worst answers and label each as a retrieval or a generation failure.

Input: the answer traces from `eval-answers` (claim check on), which record
the retrieved chunk ids and the judge's verdict on every generated claim.

Severity (higher = worse), from the user's point of view:
  3  unanswerable question that was answered        (confident wrong answer)
  2  answerable question where the model produced at least one
     unsupported claim (wrong without the claim check)
  1  answerable question the system abstained on     (lost a correct answer)
  0  fine
Ties are broken by the number of unsupported claims.

Classification rule, kept deliberately simple:
  retrieval failure   some gold passage is not in the retrieved top-k, so the
                      model never had everything it needed
  generation failure  every gold passage was retrieved, so the model had what
                      it needed and the error happened while answering
"""

import json
from pathlib import Path

from rag.chunking import chunk_corpus
from rag.config import Config
from rag.corpus import load_corpus
from rag.eval_answers import markdown_table
from rag.evalset import EvalQuestion, chunk_covers, load_evalset


def severity(trace: dict) -> int:
    if trace["type"] == "unanswerable":
        return 3 if not trace["abstained"] else 0
    if any(c["supported"] is False for c in trace["raw_claims"]):
        return 2
    return 1 if trace["abstained"] else 0


def gold_retrieved(question: EvalQuestion, retrieved_chunks: list) -> tuple[int, int]:
    """(# gold passages covered by the retrieved chunks, # gold passages)."""
    found = sum(any(chunk_covers(c, g) for c in retrieved_chunks) for g in question.gold)
    return found, len(question.gold)


def classify(found: int, total: int) -> str:
    return "retrieval" if found < total else "generation"


def run_failure_analysis(cfg: Config, traces_path: Path, out_dir: Path, n_worst: int = 5) -> str:
    docs = load_corpus(cfg.articles_path)
    questions = {q.qid: q for q in load_evalset(cfg.evalset_path, docs)}
    chunks = {c.chunk_id: c for c in chunk_corpus(docs, cfg.chunk_words, cfg.chunk_overlap_words)}
    traces = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines() if line]

    cases = []
    for t in traces:
        sev = severity(t)
        if sev == 0:
            continue
        q = questions[t["id"]]
        retrieved = [chunks[s["chunk_id"]] for s in t["sources"].values()]
        found, total = gold_retrieved(q, retrieved)
        bad = [c for c in t["raw_claims"] if c["supported"] is False]
        cases.append({"id": t["id"], "severity": sev, "outcome": t["abstain_reason"] or "answered",
                      "gold": f"{found}/{total}",
                      "class": classify(found, total) if total else "n/a",
                      "unsupported": bad})
    cases.sort(key=lambda c: (-c["severity"], -len(c["unsupported"]), c["id"]))

    rows = []
    for c in cases[:n_worst]:
        claim = c["unsupported"][0]["text"] if c["unsupported"] else "-"
        rows.append([c["id"], c["severity"], c["outcome"], c["gold"], c["class"], claim[:90]])
    report = (f"Worst {n_worst} cases (from {traces_path.name}; gold = gold passages in the "
              f"retrieved top-{cfg.top_k})\n\n"
              + markdown_table(["id", "severity", "outcome", "gold", "class",
                                "first unsupported claim"], rows))
    if cases[n_worst:]:
        report += "\n\nOther flagged cases: " + ", ".join(
            f"{c['id']} (severity {c['severity']}, {c['class']})" for c in cases[n_worst:])

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "failure_analysis.md").write_text(report + "\n", encoding="utf-8")
    return report
