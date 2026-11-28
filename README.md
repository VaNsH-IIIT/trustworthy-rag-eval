# Trustworthy RAG with Measured Quality

Question answering over a fixed document corpus that cites its sources and
abstains when the corpus does not support an answer. Retrieval, faithfulness,
abstention and prompt-injection robustness are each measured separately.

- **Report:** [`report/REPORT.md`](report/REPORT.md) ([PDF](report/REPORT.pdf), 4 pages): approach, math, results, limitations
- **Walkthrough:** [`report/WALKTHROUGH.md`](report/WALKTHROUGH.md): five-minute script with live commands

## Headline results

| | |
|---|---|
| Retrieval (hybrid BM25 + dense, RRF) | Recall@5 0.902, Recall@10 0.957, MRR 0.803 |
| Unanswerable questions refused | 11/11 |
| Claims shown to the user that are supported by their citation | 51/51 (raw generator: 51/56) |
| Answerable questions wrongly refused | 3/46 |
| LLM judge vs hand labels | 20/20 |
| Prompt injection: instruction followed | 0/5 (planted *content* still used in 2/5; see report §6) |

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
python -m pytest -q                # 49 offline unit tests
```

No API key is needed to reproduce the reported numbers: every LLM response is
cached in `data/llm_cache/` under a hash of the exact request. A key is only
needed for new questions or changed prompts (see "LLM endpoint" below).

The first command that builds the index embeds all chunks (about 1-2 minutes on
CPU) and caches the matrix in `data/index/`; later runs reuse it.

## Reproduce the results

```bash
# Retrieval (no LLM)
python -m rag check-evalset     # validate every gold quote, list the 57 questions
python -m rag eval-retrieval    # Recall@{1,3,5,10} and MRR for bm25 / dense / hybrid
python -m rag sweep-chunks      # chunk-size sweep (~3 min)
python -m rag cosine-demo       # cosine worked example and failure cases
python -m rag calibrate-gate    # retrieval-score gate trade-off

# Answers (served from the cache)
python -m rag validate-judge    # LLM judge vs 20 hand-labelled claims
python -m rag eval-answers      # abstention, citation validity, faithfulness
python -m rag eval-answers --no-verify   # same, without the per-claim check
python -m rag failure-analysis  # five worst cases: retrieval vs generation failure
python -m rag robustness        # prompt-injection test, three conditions
```

Each command prints its results and writes them to `outputs/` (committed, so
they can be read without running anything).

## Try it

```bash
python -m rag ask "When was the first coordinate measuring machine built?"
python -m rag ask "What does the G-code command G28 do?"     # not in the corpus: abstains
python -m rag search "ISO 10360" --mode bm25 --k 3           # retrieval only: hybrid | bm25 | dense
python -m rag stats                                          # chunk statistics, token-limit check
```

`ask` prints every claim the model produced, whether it was kept or dropped,
and the retrieved sources.

## How an answer is produced

`rag/answer.py`: retrieve the top-5 chunks → abstain if even the best chunk is a
poor semantic match → the LLM returns JSON claims, each citing source ids →
drop claims that cite nothing or an unknown source → a judge LLM drops claims
the cited text does not support → abstain if nothing is left. All prompt text
is in `rag/prompts.py`.

## LLM endpoint

Copy `.env.example` to `.env` and set `LLM_API_KEY`. The default is Groq's free
tier (key from https://console.groq.com/keys): `openai/gpt-oss-20b` generates
answers and `openai/gpt-oss-120b` judges claims. Any OpenAI-compatible endpoint
works by changing `.env`. Rate-limit errors are retried automatically, and an
interrupted run resumes from the cache.

## Configuration

Every tunable value (chunk size/overlap, BM25 `k1`/`b`, embedding model, RRF
`k`, candidate depth, `top_k`, evaluation cut-offs, sweep settings, gate
threshold, claim verification, LLM temperature and retries) lives in
`rag/config.py`. Endpoint, key and model names live in `.env`. Common knobs can
be overridden per run: `--chunk-words`, `--overlap`, `--k`, `--device`,
`--no-verify`.

## Layout

```
rag/
  config.py          all knobs
  corpus.py          fetch, pin and load Wikipedia articles (section-aware)
  chunking.py        overlapping, section-bounded word windows
  bm25.py            Okapi BM25, implemented from the formula
  dense.py           embedding retriever (cosine via normalised dot product) + cache
  fusion.py          reciprocal rank fusion
  retrieve.py        hybrid retriever (modes: hybrid / bm25 / dense)
  evalset.py         load + validate eval questions, quote -> span, relevance rule
  metrics.py         Recall@k, reciprocal rank
  eval_retrieval.py  retriever ablation and chunk-size sweep
  llm.py             OpenAI-compatible client with on-disk response cache
  prompts.py         answer, judge and baseline prompts
  answer.py          QA pipeline and guardrails
  judge.py           LLM-as-judge for claim support + validation against human labels
  eval_answers.py    abstention / citation / faithfulness metrics, gate calibration
  cosine_demo.py     cosine worked example and failure cases
  robustness.py      prompt-injection test
  failure_analysis.py  worst cases, retrieval vs generation
  __main__.py        CLI
tests/               unit tests (offline)
data/corpus/         titles.txt + pinned articles.jsonl
data/eval/           questions.jsonl (evaluation set), judge_labels.jsonl (judge check)
data/llm_cache/      cached LLM responses (reproducible re-runs)
data/index/          embedding cache (git-ignored, rebuilt automatically)
outputs/             metric tables and per-question traces from the commands above
report/              REPORT.md and WALKTHROUGH.md
```
