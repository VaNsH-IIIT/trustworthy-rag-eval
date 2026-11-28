"""Question -> cited answer, or an explicit abstention.

The pipeline is a short list of checks; each one can only remove content or
abstain, never add any. Their order:

  1. Retrieve the top-k chunks.
  2. Retrieval gate: if even the best chunk is a poor semantic match
     (cosine below `min_dense_score`), abstain without calling the LLM.
  3. Generate structured JSON: {"answerable": bool, "claims": [{text, citations}]}.
     Unparseable output, or "answerable": false, means abstain.
  4. Citation check: drop claims that cite nothing, or cite a source id that
     was not provided.
  5. Claim check (optional, `verify_claims`): an LLM judge reads each claim
     next to the text it cites; unsupported claims are dropped.
  6. If no claim survives, abstain.

"Wrong but confident is worse than no answer", so every failure path ends in
abstention rather than a best-effort answer.
"""

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from rag.config import Config
from rag.judge import judge_claim
from rag.llm import LLMClient
from rag.prompts import ANSWER_SYSTEM, answer_user_message
from rag.retrieve import Hit, HybridRetriever

ABSTAIN_TEXT = "I can't answer that from the available documents."


@dataclass
class Claim:
    text: str
    citations: list[str]
    citations_valid: bool = True
    supported: bool | None = None   # None = not checked
    judge_reason: str = ""


@dataclass
class Answer:
    question: str
    abstained: bool
    abstain_reason: str = ""            # empty when an answer is given
    claims: list[Claim] = field(default_factory=list)       # what the user sees
    raw_claims: list[Claim] = field(default_factory=list)   # what the model produced
    sources: dict[str, Hit] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)  # seconds per stage

    @property
    def text(self) -> str:
        if self.abstained:
            return ABSTAIN_TEXT
        return " ".join(f"{c.text} [{', '.join(c.citations)}]" for c in self.claims)


def parse_generation(data: dict | None) -> tuple[bool, list[Claim]] | None:
    """Validate the model's JSON shape. Returns None if it is malformed."""
    if data is None or not isinstance(data.get("answerable"), bool):
        return None
    claims_raw = data.get("claims", [])
    if not isinstance(claims_raw, list):
        return None
    claims = []
    for c in claims_raw:
        if not (isinstance(c, dict) and isinstance(c.get("text"), str)
                and isinstance(c.get("citations"), list)):
            return None
        claims.append(Claim(c["text"].strip(), [str(s) for s in c["citations"]]))
    return data["answerable"], claims


@contextmanager
def timed(timings: dict[str, float], stage: str):
    """Add the wall-clock time of a `with` block to timings[stage]."""
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = timings.get(stage, 0.0) + time.perf_counter() - start


def cited_text(claim: Claim, sources: dict[str, Hit]) -> str:
    """The exact text a claim points to; this is what the judge checks it against."""
    return "\n\n".join(sources[sid].chunk.text for sid in claim.citations if sid in sources)


class QAPipeline:
    def __init__(self, retriever: HybridRetriever, llm: LLMClient, judge: LLMClient, cfg: Config):
        self.retriever = retriever
        self.llm = llm
        self.judge = judge
        self.cfg = cfg

    def answer(self, question: str) -> Answer:
        timings: dict[str, float] = {}
        ans = self._answer(question, timings)
        ans.timings = timings
        return ans

    def _answer(self, question: str, timings: dict[str, float]) -> Answer:
        # 1-2. Retrieve, then the retrieval gate.
        with timed(timings, "retrieve"):
            hits = self.retriever.search(question, k=self.cfg.top_k)
        sources = {f"S{i}": h for i, h in enumerate(hits, start=1)}
        if max(h.dense_score for h in hits) < self.cfg.min_dense_score:
            return Answer(question, True, "low retrieval score", sources=sources)

        # 3. Structured generation.
        with timed(timings, "generate"):
            reply = self.llm.chat_json(ANSWER_SYSTEM, answer_user_message(question, sources))
        parsed = parse_generation(reply)
        if parsed is None:
            return Answer(question, True, "malformed model output", sources=sources)
        answerable, raw_claims = parsed
        if not answerable or not raw_claims:
            return Answer(question, True, "model abstained", raw_claims=raw_claims, sources=sources)

        # 4. Citation check: every claim must cite at least one provided source.
        for c in raw_claims:
            c.citations_valid = bool(c.citations) and all(sid in sources for sid in c.citations)
        kept = [c for c in raw_claims if c.citations_valid]

        # 5. Claim check against the cited text.
        if self.cfg.verify_claims:
            with timed(timings, "judge"):
                for c in kept:
                    c.supported, c.judge_reason = judge_claim(self.judge, c.text, cited_text(c, sources))
            kept = [c for c in kept if c.supported]

        # 6. Nothing left that we can stand behind -> abstain.
        if not kept:
            return Answer(question, True, "no verified claims", raw_claims=raw_claims, sources=sources)
        return Answer(question, False, claims=kept, raw_claims=raw_claims, sources=sources)
