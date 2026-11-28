"""All tunable knobs in one place.

Every stage reads its settings from a `Config` instance, so an experiment is
"change one field here (or pass a CLI flag) and re-run". Nothing else in the
package hard-codes a number that affects results.
"""

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    # --- Corpus -------------------------------------------------------------
    # titles.txt is the human-edited list; articles.jsonl is the pinned snapshot
    # (text + Wikipedia revision id) that every later stage reads.
    corpus_dir: Path = field(default=ROOT / "data" / "corpus")
    # Rebuildable artifacts (embedding cache); git-ignored.
    index_dir: Path = field(default=ROOT / "data" / "index")

    # --- Chunking -----------------------------------------------------------
    # ~180 words is about 230-260 model tokens: one or two paragraphs, enough
    # to hold a fact plus its context, while staying well under the embedding
    # model's 512-token limit (longer input would be silently truncated).
    chunk_words: int = 180
    # ~20% overlap so a sentence cut at a window edge still appears whole in
    # the neighbouring chunk.
    chunk_overlap_words: int = 40

    # --- BM25 (keyword retriever) --------------------------------------------
    # Standard Okapi defaults: k1 controls term-frequency saturation, b controls
    # how strongly long chunks are penalised.
    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    # --- Dense (embedding retriever) -----------------------------------------
    # Small, open, strong on retrieval benchmarks, runs on CPU.
    embed_model: str = "BAAI/bge-small-en-v1.5"
    # bge v1.5 is trained with this instruction on the *query* side only.
    embed_query_prefix: str = "Represent this sentence for searching relevant passages: "
    embed_device: str = "cpu"
    embed_batch_size: int = 32

    # --- Fusion -------------------------------------------------------------
    # RRF constant from Cormack et al. (2009); damps the gap between rank 1 and 2.
    rrf_k: int = 60
    # How deep into each retriever's ranking we look before fusing.
    candidates: int = 50
    # Chunks returned to the caller.
    top_k: int = 5

    # --- Generation and guardrails -------------------------------------------
    # Endpoint, API key and model names come from `.env` (see .env.example).
    llm_cache_dir: Path = field(default=ROOT / "data" / "llm_cache")
    # 0 = as deterministic as the provider allows. None omits the parameter
    # (needed for some reasoning models that reject it).
    llm_temperature: float | None = 0.0
    # The default gpt-oss models think before answering. "low" is plenty for
    # reading five passages, and keeps token use (and free-tier quota) down.
    # Set to None for models without this parameter.
    llm_reasoning_effort: str | None = "low"
    # Retries on HTTP 429 / 5xx, each honouring the server's retry-after.
    llm_max_retries: int = 8
    # Retrieval gate: abstain before calling the LLM if the best chunk's cosine
    # similarity is below this. Deliberately conservative: it only catches
    # clearly off-topic questions; on-topic unanswerable questions score like
    # answerable ones (see `python -m rag calibrate-gate`), so the LLM's own
    # "answerable" flag and the claim check do the main work.
    min_dense_score: float = 0.60
    # Check every claim against its cited text with the judge model and drop
    # unsupported claims. Costs one judge call per claim.
    verify_claims: bool = True

    # --- Evaluation ---------------------------------------------------------
    eval_dir: Path = field(default=ROOT / "data" / "eval")
    outputs_dir: Path = field(default=ROOT / "outputs")
    # Recall is reported at these cut-offs; MRR is computed over the top max(eval_ks).
    eval_ks: list[int] = field(default_factory=lambda: [1, 3, 5, 10])
    # (chunk words, overlap words) pairs tried by `sweep-chunks`, ~20% overlap
    # each, plus one no-overlap control at the default size.
    sweep_settings: list[tuple[int, int]] = field(
        default_factory=lambda: [(100, 20), (180, 40), (300, 60), (180, 0)])

    @property
    def evalset_path(self) -> Path:
        return self.eval_dir / "questions.jsonl"

    @property
    def judge_labels_path(self) -> Path:
        return self.eval_dir / "judge_labels.jsonl"

    @property
    def titles_path(self) -> Path:
        return self.corpus_dir / "titles.txt"

    @property
    def articles_path(self) -> Path:
        return self.corpus_dir / "articles.jsonl"
