"""End-to-end evaluation of answers: faithfulness, citations and abstention.

Metrics (each reported separately, as the assignment asks):

  Abstention accuracy   unanswerable questions where the system abstained / all unanswerable
  False abstention rate answerable questions where it abstained / all answerable
  Citation validity     generated claims citing only provided sources / all generated claims
  Faithfulness (raw)    generated claims the judge finds supported by their cited text
                        / all generated claims  -- quality of the generator on its own
  Faithfulness (filtered)  same, for the claims actually shown to the user (after guardrails)

With `verify_claims` on, "filtered" is 1.0 by construction (the same judge filtered
the claims), so "raw" is the informative number for the generator, and the
judge itself is checked separately against human labels (`validate-judge`).
"""

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from rag.answer import Answer, QAPipeline, cited_text
from rag.config import Config
from rag.corpus import load_corpus
from rag.eval_retrieval import markdown_table
from rag.evalset import load_evalset
from rag.judge import judge_claim
from rag.llm import LLMClient, client_from_config
from rag.retrieve import build_retriever


def build_pipeline(cfg: Config) -> QAPipeline:
    llm = client_from_config(cfg, "LLM")
    judge = client_from_config(cfg, "JUDGE")
    return QAPipeline(build_retriever(cfg), llm, judge, cfg)


def judge_raw_claims(answer: Answer, judge: LLMClient) -> None:
    """Make sure every generated claim has a verdict, even if the guardrail was
    off or the claim was dropped earlier. Claims with invalid citations have no
    text to check against and count as unsupported. Cached, so claims already
    judged by the pipeline cost nothing here."""
    for c in answer.raw_claims:
        if c.supported is None:
            if c.citations_valid:
                c.supported, c.judge_reason = judge_claim(judge, c.text, cited_text(c, answer.sources))
            else:
                c.supported, c.judge_reason = False, "invalid citation"


def run_tag(cfg: Config) -> str:
    return "verify" if cfg.verify_claims else "noverify"


def answers_path(cfg: Config) -> Path:
    """One trace file per setting, so runs with and without the claim check can
    be compared side by side (e.g. outputs/answers_verify.jsonl)."""
    return cfg.outputs_dir / f"answers_{run_tag(cfg)}.jsonl"


def ratio(num: int, den: int) -> str:
    return f"{num}/{den} = {num / den:.3f}" if den else "n/a"


def run_answer_eval(cfg: Config, out_dir: Path) -> str:
    questions = load_evalset(cfg.evalset_path, load_corpus(cfg.articles_path))
    pipeline = build_pipeline(cfg)

    traces, answers = [], []
    for q in questions:
        ans = pipeline.answer(q.question)
        if not ans.abstained or ans.raw_claims:
            judge_raw_claims(ans, pipeline.judge)
        answers.append((q, ans))
        outcome = f"ABSTAIN ({ans.abstain_reason})" if ans.abstained else "answer"
        stages = "  ".join(f"{k} {v:5.2f}s" for k, v in ans.timings.items())
        print(f"  {q.qid:<4} {outcome:<34} {stages}")
        traces.append({
            "id": q.qid, "type": q.qtype, "question": q.question, "reference": q.answer,
            "abstained": ans.abstained, "abstain_reason": ans.abstain_reason, "answer": ans.text,
            "timings": {k: round(v, 3) for k, v in ans.timings.items()},
            "raw_claims": [asdict(c) for c in ans.raw_claims],
            "sources": {sid: {"chunk_id": h.chunk.chunk_id, "dense_score": round(h.dense_score, 4)}
                        for sid, h in ans.sources.items()},
        })

    unans = [a for q, a in answers if q.qtype == "unanswerable"]
    ans_q = [a for q, a in answers if q.qtype != "unanswerable"]
    raw = [c for _, a in answers for c in a.raw_claims]
    shown = [c for _, a in answers for c in a.claims]
    reasons = Counter(a.abstain_reason for _, a in answers if a.abstained)

    # Where the time went (judge time excludes the extra eval-only judging of
    # dropped claims, which is usually served from the cache).
    total = Counter()
    for _, a in answers:
        total.update(a.timings)
    print("\nTime per stage: " + ", ".join(f"{k} {v:.1f}s" for k, v in total.items()))
    for name, client in (("generator", pipeline.llm), ("judge", pipeline.judge)):
        print(f"{name} calls: {client.api_calls} to the API, {client.cache_hits} from cache")

    rows = [
        ["Abstention accuracy (unanswerable)", ratio(sum(a.abstained for a in unans), len(unans))],
        ["False abstention rate (answerable)", ratio(sum(a.abstained for a in ans_q), len(ans_q))],
        ["Citation validity (generated claims)", ratio(sum(c.citations_valid for c in raw), len(raw))],
        ["Faithfulness, raw (generated claims)", ratio(sum(bool(c.supported) for c in raw), len(raw))],
        ["Faithfulness, filtered (shown claims)", ratio(sum(bool(c.supported) for c in shown), len(shown))],
    ]
    report = (f"Answer evaluation (generator {pipeline.llm.settings.model}, "
              f"judge {pipeline.judge.settings.model}, top_k {cfg.top_k}, "
              f"gate {cfg.min_dense_score}, verify_claims {cfg.verify_claims})\n\n"
              + markdown_table(["metric", "value"], rows)
              + "\n\nAbstention reasons: " + ", ".join(f"{r}: {n}" for r, n in reasons.items()))

    out_dir.mkdir(parents=True, exist_ok=True)
    with answers_path(cfg).open("w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    (out_dir / f"answer_metrics_{run_tag(cfg)}.md").write_text(report + "\n", encoding="utf-8")
    return report


def calibrate_gate(cfg: Config) -> str:
    """Show how well the best chunk's cosine score separates answerable from
    unanswerable questions, for a range of gate thresholds. Retrieval only."""
    questions = load_evalset(cfg.evalset_path, load_corpus(cfg.articles_path))
    retriever = build_retriever(cfg)
    scores = [(max(h.dense_score for h in retriever.search(q.question, k=cfg.top_k)),
               q.qtype == "unanswerable") for q in questions]
    n_unans = sum(u for _, u in scores)
    n_ans = len(scores) - n_unans

    rows = []
    for t in [0.50, 0.55, 0.60, 0.65, 0.68, 0.70, 0.75]:
        blocked_unans = sum(s < t and u for s, u in scores)
        blocked_ans = sum(s < t and not u for s, u in scores)
        rows.append([t, f"{blocked_unans}/{n_unans}", f"{blocked_ans}/{n_ans}"])
    return ("Retrieval gate: questions blocked at each threshold (best-chunk cosine)\n\n"
            + markdown_table(["threshold", "unanswerable blocked (good)",
                              "answerable blocked (bad)"], rows))
