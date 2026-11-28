"""OpenAI-compatible chat client with an on-disk response cache.

Any provider that speaks the OpenAI chat-completions protocol works. The
default is Groq's free tier (see `.env.example`); OpenAI, Gemini's OpenAI
endpoint or a local Ollama server only need a different `.env`.

Caching: every response is stored under a hash of the exact request (model,
messages, settings). Re-running an evaluation therefore costs nothing, gives
identical results, and works without an API key once the cache is filled.
An interrupted run (e.g. a daily quota hit) resumes where it stopped. Change
a prompt or the model and the hash changes, so stale answers are never reused.
"""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from rag.config import ROOT, Config

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
# Different models for the two roles: a judge should not grade its own answers.
DEFAULT_MODELS = {"LLM": "openai/gpt-oss-20b", "JUDGE": "openai/gpt-oss-120b"}


@dataclass
class LLMSettings:
    base_url: str
    api_key: str
    model: str


def settings_from_env(role: str = "LLM") -> LLMSettings:
    """Read endpoint settings from the environment (and `.env`, if present).

    role="LLM" is the answer generator; role="JUDGE" is the claim checker.
    JUDGE_BASE_URL / JUDGE_API_KEY fall back to the LLM_* values, so the judge
    normally shares the generator's provider and key but uses its own model.
    """
    load_dotenv(ROOT / ".env")  # real environment variables take precedence

    def endpoint(name: str, default: str = "") -> str:
        return os.getenv(f"{role}_{name}") or os.getenv(f"LLM_{name}") or default

    return LLMSettings(
        base_url=endpoint("BASE_URL", DEFAULT_BASE_URL),
        api_key=endpoint("API_KEY"),
        model=os.getenv(f"{role}_MODEL") or DEFAULT_MODELS[role],
    )


class LLMClient:
    def __init__(self, settings: LLMSettings, cache_dir: Path, temperature: float | None = 0.0,
                 reasoning_effort: str | None = None, max_retries: int = 3):
        self.settings = settings
        self.cache_dir = cache_dir
        # None = omit the parameter from the request (not every model accepts it).
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.max_retries = max_retries
        self._client = None  # created on first cache miss
        self.cache_hits = 0  # counters for the evaluation summary
        self.api_calls = 0

    def chat_text(self, system: str, user: str) -> str:
        """Plain-text reply (used only by the undefended baseline in the
        prompt-injection test; the real pipeline always uses chat_json)."""
        return self._cached_completion(self._request(system, user, json_mode=False))

    def chat_json(self, system: str, user: str) -> dict | None:
        """Send one system+user exchange and return the reply parsed as JSON.

        Returns None if the reply is not a JSON object; callers treat that as
        a failure and fail closed (abstain / mark unsupported).
        """
        text = self._cached_completion(self._request(system, user, json_mode=True))
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return None
        return data if isinstance(data, dict) else None

    def _request(self, system: str, user: str, json_mode: bool) -> dict:
        request = {
            "model": self.settings.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        if json_mode:
            request["response_format"] = {"type": "json_object"}
        if self.temperature is not None:
            request["temperature"] = self.temperature
        if self.reasoning_effort is not None:
            request["reasoning_effort"] = self.reasoning_effort
        return request

    def _cached_completion(self, request: dict) -> str:
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{key[:24]}.json"
        if path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["response"]

        self.api_calls += 1
        text = self._complete(request)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        record = {"request": request, "response": text}
        path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        return text

    def _complete(self, request: dict) -> str:
        """The only method that talks to the network (overridden in tests)."""
        if not self.settings.api_key:
            raise RuntimeError("LLM response not cached and no API key set. "
                               "Copy .env.example to .env and fill in LLM_API_KEY.")
        from openai import BadRequestError, OpenAI

        if self._client is None:
            # The SDK retries HTTP 429 (rate limit) and 5xx itself, waiting as
            # long as the server's retry-after header asks. Free tiers have low
            # tokens-per-minute limits, so allow several retries.
            self._client = OpenAI(base_url=self.settings.base_url,
                                  api_key=self.settings.api_key, max_retries=self.max_retries)
        try:
            response = self._client.chat.completions.create(**request)
        except BadRequestError as e:
            # In JSON mode Groq rejects a reply that is not valid JSON with a 400
            # ("json_validate_failed") instead of returning it. That is a model
            # failure, not a transport error: return "" so callers fail closed.
            if "json_validate_failed" in str(e):
                return ""
            raise
        return response.choices[0].message.content or ""


def client_from_config(cfg: Config, role: str) -> LLMClient:
    """Build the generator (role="LLM") or judge (role="JUDGE") client."""
    return LLMClient(settings_from_env(role), cfg.llm_cache_dir, cfg.llm_temperature,
                     cfg.llm_reasoning_effort, cfg.llm_max_retries)
