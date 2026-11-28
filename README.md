# Trustworthy RAG with Measured Quality

Question answering over a fixed document corpus that cites its sources and
abstains when the corpus does not support an answer.

> Status: Milestone 3 — cited answers with guardrails and an LLM judge validated against human labels.

## Corpus

50 English Wikipedia articles on measurement, reality capture, geospatial and
industrial software (list in `data/corpus/titles.txt`). The plain text of each
article is pinned in `data/corpus/articles.jsonl` together with its revision id,
so results do not change when the live articles are edited. Text is from
Wikipedia under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/);
each record carries its source URL.

## Setup

Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python -m rag stats                                # corpus / chunk statistics, token-limit check
python -m rag search "How does RTK reach centimetre accuracy?"
python -m rag search "ISO 10360" --mode bm25 --k 3 # modes: hybrid (default), bm25, dense
python -m rag fetch --refresh                      # re-download and re-pin the corpus (optional)
```

The first `search` embeds all chunks (about 1-2 minutes on CPU) and caches the
matrix in `data/index/`; later runs reuse it.

## Evaluate retrieval

```bash
python -m rag check-evalset    # validate every gold quote against the corpus, list questions
python -m rag eval-retrieval   # Recall@{1,3,5,10} and MRR for bm25 / dense / hybrid
python -m rag sweep-chunks     # hybrid Recall@k / MRR for several chunk sizes (~3 min)
```

Results are printed and written to `outputs/` (`retrieval_ablation.md`,
`retrieval_per_question.csv`, `chunk_sweep.md`).

The evaluation set (`data/eval/questions.jsonl`) has 57 hand-written questions:
38 single-document, 8 that need two documents, and 11 that the corpus cannot
answer. Gold evidence is an exact quote from the pinned article, located as a
character span; a retrieved chunk counts as relevant if it contains at least
half of that span. Labels therefore stay valid for any chunk size.

## Answer questions (needs an LLM endpoint)

1. Copy `.env.example` to `.env` and set `LLM_API_KEY`. The default is Groq's
   free tier (key from https://console.groq.com/keys): `openai/gpt-oss-20b`
   generates answers and `openai/gpt-oss-120b` judges claims. Any other
   OpenAI-compatible endpoint works by changing `.env`.
2. Run:

```bash
python -m rag ask "When was the first coordinate measuring machine built?"
python -m rag validate-judge   # LLM judge vs 20 hand-labelled claims
python -m rag eval-answers     # abstention, citation validity, faithfulness on the eval set
python -m rag calibrate-gate   # retrieval-score gate trade-off (no LLM needed)
python -m rag ask "..." --no-verify   # skip the per-claim judge check
```

Every LLM response is cached in `data/llm_cache/` under a hash of the exact
request, so re-runs are free, deterministic and work without a key once
cached. Changing a prompt or model invalidates only the affected entries.

How an answer is produced (`rag/answer.py`): retrieve top-k chunks -> abstain
if the best chunk is a poor semantic match -> generate JSON claims with source
ids -> drop claims citing nothing or an unknown source -> drop claims the judge
finds unsupported by the cited text -> abstain if nothing is left. All prompt
text is in `rag/prompts.py`.

## Test

```bash
python -m pytest -q
```

Unit tests run offline and do not download the embedding model.

## Configuration

Every tunable value (chunk size/overlap, BM25 `k1`/`b`, embedding model, RRF
`k`, candidate depth, `top_k`, evaluation cut-offs, sweep settings, gate
threshold, claim verification) lives in `rag/config.py`. Endpoint, key and
model names live in `.env`. Common knobs can be overridden per run:
`--chunk-words`, `--overlap`, `--k`, `--device`, `--no-verify`.

## Layout

```
rag/
  config.py     all knobs
  corpus.py     fetch, pin and load Wikipedia articles (section-aware)
  chunking.py   overlapping, section-bounded word windows
  bm25.py       Okapi BM25, implemented from the formula
  dense.py      embedding retriever (cosine via normalised dot product) + cache
  fusion.py     reciprocal rank fusion
  retrieve.py   hybrid retriever (modes: hybrid / bm25 / dense)
  evalset.py    load + validate eval questions, quote -> span, chunk relevance rule
  metrics.py    Recall@k, reciprocal rank
  eval_retrieval.py  mode ablation and chunk-size sweep
  llm.py        OpenAI-compatible client with on-disk response cache
  prompts.py    answer and judge prompts
  answer.py     QA pipeline and guardrails (gate, citation check, claim check)
  judge.py      LLM-as-judge for claim support + validation against human labels
  eval_answers.py  abstention / citation / faithfulness metrics, gate calibration
  __main__.py   CLI
tests/          unit tests
data/corpus/    titles.txt + pinned articles.jsonl
data/eval/      questions.jsonl (evaluation set), judge_labels.jsonl (judge check)
data/llm_cache/ cached LLM responses (reproducible re-runs)
data/index/     embedding cache (git-ignored)
outputs/        run traces and metric tables (git-ignored)
report/         report and walkthrough
```
