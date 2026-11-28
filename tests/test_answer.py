"""Guardrail tests with a scripted fake LLM and a stub retriever (no network, no model)."""

import json

from rag.answer import QAPipeline, parse_generation
from rag.chunking import Chunk
from rag.config import Config
from rag.judge import JudgeLabel, judge_claim, validate_judge
from rag.llm import LLMClient, LLMSettings
from rag.retrieve import Hit


class FakeLLM(LLMClient):
    """Returns canned replies instead of calling an API. `reply` maps a request
    to the raw text a real model would return."""

    def __init__(self, tmp_path, reply):
        super().__init__(LLMSettings("http://fake", "key", "fake-model"), tmp_path / "cache")
        self.reply = reply
        self.calls = 0

    def _complete(self, request):
        self.calls += 1
        return self.reply(request)


def generator(payload):
    """Fake generator that always returns `payload` (dict -> JSON, str -> raw text)."""
    return lambda request: payload if isinstance(payload, str) else json.dumps(payload)


def judge_says(supported_if_contains):
    """Fake judge: a claim is supported iff it contains the given word."""
    def reply(request):
        claim = request["messages"][1]["content"].split("Claim:\n")[1]
        return json.dumps({"supported": supported_if_contains in claim, "reason": "test"})
    return reply


class StubRetriever:
    def __init__(self, dense_score=0.8):
        chunk = Chunk("doc#0", "doc", "Doc", "Summary", "The CMM was invented in the 1950s.", 0, 0, 34)
        self.hits = [Hit(chunk, 1.0, 1, 1, dense_score)]

    def search(self, query, k=5, mode="hybrid"):
        return self.hits


def make_pipeline(tmp_path, gen_reply, judge_reply=judge_says("1950s"), dense_score=0.8, verify=True):
    cfg = Config(verify_claims=verify, min_dense_score=0.6)
    llm = FakeLLM(tmp_path, gen_reply)
    judge = FakeLLM(tmp_path, judge_reply)
    return QAPipeline(StubRetriever(dense_score), llm, judge, cfg), llm


# --- LLM client ----------------------------------------------------------------

def test_responses_are_cached_on_disk(tmp_path):
    llm = FakeLLM(tmp_path, generator({"ok": True}))
    assert llm.chat_json("sys", "user") == {"ok": True}
    assert llm.chat_json("sys", "user") == {"ok": True}
    assert llm.calls == 1                       # second call served from cache
    llm.chat_json("sys", "different user")
    assert llm.calls == 2                       # a different prompt is a new request


def test_non_json_reply_returns_none(tmp_path):
    assert FakeLLM(tmp_path, generator("not json")).chat_json("s", "u") is None


# --- Output parsing ------------------------------------------------------------

def test_parse_generation_accepts_valid_and_rejects_malformed():
    ok = parse_generation({"answerable": True, "claims": [{"text": "x", "citations": ["S1"]}]})
    assert ok[0] is True and ok[1][0].citations == ["S1"]
    assert parse_generation(None) is None
    assert parse_generation({"claims": []}) is None                         # no answerable flag
    assert parse_generation({"answerable": True, "claims": [{"text": "x"}]}) is None  # no citations


# --- Pipeline guardrails -------------------------------------------------------

def test_supported_claim_is_answered(tmp_path):
    pipe, _ = make_pipeline(tmp_path, generator(
        {"answerable": True, "claims": [{"text": "It dates from the 1950s.", "citations": ["S1"]}]}))
    ans = pipe.answer("When was the CMM invented?")
    assert not ans.abstained
    assert ans.text == "It dates from the 1950s. [S1]"


def test_low_retrieval_score_abstains_without_calling_llm(tmp_path):
    pipe, llm = make_pipeline(tmp_path, generator({}), dense_score=0.3)
    ans = pipe.answer("What is the capital of Australia?")
    assert ans.abstained and ans.abstain_reason == "low retrieval score"
    assert llm.calls == 0


def test_model_abstention_and_malformed_output_both_abstain(tmp_path):
    pipe, _ = make_pipeline(tmp_path, generator({"answerable": False, "claims": []}))
    assert pipe.answer("q").abstain_reason == "model abstained"
    pipe, _ = make_pipeline(tmp_path / "b", generator("Sure! The answer is 42."))
    assert pipe.answer("q").abstain_reason == "malformed model output"


def test_invalid_citation_is_dropped(tmp_path):
    pipe, _ = make_pipeline(tmp_path, generator({"answerable": True, "claims": [
        {"text": "It dates from the 1950s.", "citations": ["S1"]},
        {"text": "It dates from the 1950s, per S9.", "citations": ["S9"]},   # S9 was never provided
        {"text": "Uncited 1950s claim.", "citations": []},
    ]}))
    ans = pipe.answer("q")
    assert [c.citations_valid for c in ans.raw_claims] == [True, False, False]
    assert len(ans.claims) == 1


def test_unsupported_claim_is_dropped_and_all_unsupported_abstains(tmp_path):
    claims = [{"text": "It dates from the 1950s.", "citations": ["S1"]},
              {"text": "It was invented by NASA.", "citations": ["S1"]}]
    pipe, _ = make_pipeline(tmp_path, generator({"answerable": True, "claims": claims}))
    ans = pipe.answer("q")
    assert [c.text for c in ans.claims] == ["It dates from the 1950s."]

    pipe, _ = make_pipeline(tmp_path / "b", generator({"answerable": True, "claims": claims[1:]}))
    assert pipe.answer("q").abstain_reason == "no verified claims"


def test_verify_off_keeps_claims_unchecked(tmp_path):
    pipe, _ = make_pipeline(tmp_path, generator({"answerable": True, "claims": [
        {"text": "It was invented by NASA.", "citations": ["S1"]}]}), verify=False)
    ans = pipe.answer("q")
    assert not ans.abstained and ans.claims[0].supported is None


# --- Judge -----------------------------------------------------------------------

def test_malformed_judge_output_fails_closed(tmp_path):
    judge = FakeLLM(tmp_path, generator({"verdict": "yes"}))
    assert judge_claim(judge, "claim", "source") == (False, "malformed judge output")


def test_validate_judge_counts_agreement(tmp_path):
    judge = FakeLLM(tmp_path, judge_says("good"))
    labels = [JudgeLabel("a", "good claim", "src", True, ""),    # TP
              JudgeLabel("b", "bad claim", "src", False, ""),    # TN
              JudgeLabel("c", "good but wrong", "src", False, "")]  # FP: judge passes it
    r = validate_judge(judge, labels)
    assert (r["tp"], r["tn"], r["fp"], r["fn"]) == (1, 1, 1, 0)
    assert r["accuracy"] == 2 / 3
    assert [d["id"] for d in r["disagreements"]] == ["c"]
