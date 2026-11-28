"""LLM-as-judge for claim support, plus a check of the judge against human labels.

The judge decides one thing: is this claim supported by this source text?
It is used twice:
  - at answer time, to drop unsupported claims (a guardrail), and
  - at evaluation time, to measure faithfulness.
Because a metric is only as good as its judge, `validate_judge` compares the
judge's verdicts with hand-labelled examples before we trust its numbers.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from rag.llm import LLMClient
from rag.prompts import JUDGE_SYSTEM, judge_user_message


def judge_claim(judge: LLMClient, claim: str, source_text: str) -> tuple[bool, str]:
    """Return (supported, reason). Malformed judge output counts as unsupported
    (fail closed: if we cannot verify a claim, we do not show it)."""
    data = judge.chat_json(JUDGE_SYSTEM, judge_user_message(claim, source_text))
    if data is None or not isinstance(data.get("supported"), bool):
        return False, "malformed judge output"
    return data["supported"], str(data.get("reason", ""))


@dataclass
class JudgeLabel:
    lid: str
    claim: str
    source: str
    supported: bool   # the human label
    why: str


def load_judge_labels(path: Path) -> list[JudgeLabel]:
    labels = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            labels.append(JudgeLabel(r["id"], r["claim"], r["source"], r["supported"], r.get("why", "")))
    return labels


def validate_judge(judge: LLMClient, labels: list[JudgeLabel]) -> dict:
    """Agreement between judge and human labels.

    Confusion counts use "supported" as the positive class. The costly error
    for a trustworthiness guardrail is a false positive: the judge passing a
    claim a human marked unsupported.
    """
    counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    disagreements = []
    for lab in labels:
        verdict, reason = judge_claim(judge, lab.claim, lab.source)
        key = ("t" if verdict == lab.supported else "f") + ("p" if verdict else "n")
        counts[key] += 1
        if verdict != lab.supported:
            disagreements.append({"id": lab.lid, "claim": lab.claim, "human": lab.supported,
                                  "judge": verdict, "judge_reason": reason})
    return {"n": len(labels), "accuracy": (counts["tp"] + counts["tn"]) / len(labels),
            **counts, "disagreements": disagreements}
