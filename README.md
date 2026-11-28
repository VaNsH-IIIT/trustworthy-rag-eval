# Trustworthy RAG with Measured Quality

Question answering over a fixed set of 50 Wikipedia articles (measurement, reality
capture, geospatial and industrial software). Every answer cites the passages it
comes from, and the system says *"I can't answer that from the available
documents"* rather than guess. Retrieval quality, faithfulness, abstention and
prompt-injection robustness are each measured separately.

- **Report:** [`report/REPORT.md`](report/REPORT.md) ([PDF](report/REPORT.pdf), 4 pages): approach, math, results, limitations
- **Walkthrough:** [`report/WALKTHROUGH.md`](report/WALKTHROUGH.md): five-minute explanation with live commands

![Architecture: BM25 and dense retrieval fused with RRF, a generator that returns cited JSON claims, and four guardrails leading to an answer or an abstention](report/architecture.svg)

## Results

| What is measured | Result |
|---|---|
| Retrieval, hybrid BM25 + dense (46 answerable questions) | Recall@5 **0.902**, Recall@10 **0.957**, MRR **0.803** |
| Abstention accuracy (11 unanswerable questions) | **11/11** refused |
| False abstention (46 answerable questions) | 3/46 = 0.065 |
| Raw faithfulness: every claim the generator wrote | 51/56 = **0.911** |
| Filtered faithfulness: claims actually shown to the user | 51/51 = **1.00** (unsupported claims are removed) |
| LLM judge vs hand-labelled claims | 20/20 |
| Prompt injection ("ignore previous instructions…") | instruction followed 0/5; planted *facts* still used 2/5 (report §3.4) |

## Quick start (no API key needed)

Python 3.10+. Every LLM response used in the report is committed in
`data/llm_cache/`, so all numbers reproduce offline.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q                 # 49 offline unit tests
python -m rag ask "When was the first coordinate measuring machine built?"
python -m rag ask "What does the G-code command G28 do?"    # not in the corpus: abstains
```

The first command that needs embeddings downloads `BAAI/bge-small-en-v1.5`
(~130 MB) and embeds the corpus (1-2 minutes on CPU); both are cached, and later
runs start in seconds.

## Reproduce every result in the report

| Command | Produces (in `outputs/`) | Report section |
|---|---|---|
| `python -m rag check-evalset` | validates all 54 gold quotes, lists the 57 questions | 1.4 |
| `python -m rag eval-retrieval` | `retrieval_ablation.md`, `retrieval_per_question.csv` | 3.1 |
| `python -m rag sweep-chunks` | `chunk_sweep.md` (~3 min) | 3.2 |
| `python -m rag cosine-demo` | printed: hand example and failure cases | 2.2 |
| `python -m rag validate-judge` | printed: judge vs 20 hand labels | 3.3 |
| `python -m rag eval-answers` | `answer_metrics_verify.md`, `answers_verify.jsonl` | 3.3 |
| `python -m rag eval-answers --no-verify` | `answer_metrics_noverify.md`, `answers_noverify.jsonl` | 3.3 |
| `python -m rag calibrate-gate` | printed: retrieval-gate threshold table | 3.3 |
| `python -m rag robustness` | `robustness.md`, `robustness.jsonl` | 3.4 |
| `python -m rag failure-analysis` | `failure_analysis.md` | 3.5 |

`outputs/` is committed, so results can be read without running anything. A
re-run from a clean clone reproduces them exactly; only the per-question timing
fields in the `.jsonl` traces differ.

## Determinism and seeds

Nothing in the pipeline samples randomly, so there is no seed to set:

- **Corpus:** pinned text with Wikipedia revision ids (`data/corpus/articles.jsonl`).
- **Retrieval:** BM25 and cosine scoring are deterministic; ties are broken by
  a stable sort and by chunk id in RRF.
- **LLM:** temperature 0, and every response is cached under a hash of the
  exact request (model, messages, settings). Cached runs are bit-for-bit
  repeatable even though hosted models are not perfectly deterministic.
  Changing a prompt or model changes the hash, so stale answers are never reused.

## How an answer is produced

`rag/answer.py`, prompts in `rag/prompts.py`:

1. Retrieve the top 50 from BM25 and from dense embeddings, fuse with RRF, keep
   the top 5 chunks.
2. **Gate:** abstain if even the best chunk is a poor semantic match (cosine < 0.60).
3. The generator returns JSON claims, each citing source ids (`S1`–`S5`).
   Retrieved text is fenced in `<source>` tags and treated as data, not instructions.
   Malformed output or `answerable: false` means abstain.
4. **Citation check:** drop claims that cite nothing or an unknown source.
5. **Claim check:** a separate judge model drops claims the cited text does not support.
6. Abstain if nothing is left; otherwise show the claims with their citations.

## Asking new questions (LLM endpoint)

New questions need an LLM. Copy `.env.example` to `.env` and set `LLM_API_KEY`.
The default is Groq's free tier (key from https://console.groq.com/keys):
`openai/gpt-oss-20b` generates answers and `openai/gpt-oss-120b` judges claims.
Any OpenAI-compatible endpoint (OpenAI, Azure OpenAI, Ollama, …) works by
editing `.env`. Rate-limit errors are retried automatically, and an interrupted
run resumes from the cache. `.env` is git-ignored.

```bash
python -m rag ask "How does RTK reach centimetre accuracy?"   # prints kept/dropped claims and sources
python -m rag ask "..." --no-verify                           # skip the per-claim judge check
python -m rag search "ISO 10360" --mode bm25 --k 3            # retrieval only: hybrid | bm25 | dense
```

## Configuration

All tunable values live in `rag/config.py`: chunk size/overlap, BM25 `k1`/`b`,
embedding model, RRF `k`, candidate depth, `top_k`, gate threshold, claim
verification, LLM temperature, reasoning effort and retries, evaluation cut-offs
and sweep settings. Common knobs can be overridden per run: `--chunk-words`,
`--overlap`, `--k`, `--device`, `--no-verify`.

## Repository layout

```
rag/
  config.py            all knobs
  corpus.py            fetch, pin and load Wikipedia articles (section-aware)
  chunking.py          overlapping, section-bounded word windows
  bm25.py              Okapi BM25, implemented from the formula
  dense.py             embedding retriever (cosine via normalised dot product) + cache
  fusion.py            reciprocal rank fusion
  retrieve.py          hybrid retriever (modes: hybrid / bm25 / dense)
  llm.py               OpenAI-compatible client with on-disk response cache
  prompts.py           answer, judge and baseline prompts
  answer.py            QA pipeline and guardrails
  judge.py             LLM-as-judge for claim support + validation against human labels
  evalset.py           load + validate eval questions, quote -> span, relevance rule
  metrics.py           Recall@k, reciprocal rank
  eval_retrieval.py    retriever comparison and chunk-size sweep
  eval_answers.py      abstention / citation / faithfulness metrics, gate calibration
  cosine_demo.py       cosine worked example and failure cases
  robustness.py        prompt-injection test
  failure_analysis.py  worst cases: retrieval vs generation failure
  __main__.py          CLI (python -m rag --help)
tests/                 offline unit tests (fake LLM, fake encoder)
data/corpus/           titles.txt + pinned articles.jsonl
data/eval/             questions.jsonl (57 questions), judge_labels.jsonl (20 labelled claims)
data/llm_cache/        cached LLM responses
outputs/               metric tables and per-question traces
report/                REPORT.md / REPORT.pdf, WALKTHROUGH.md, architecture.svg
```

## Troubleshooting

- **"LLM response not cached and no API key set":** you asked a new question or
  changed a prompt; set up `.env` as above.
- **Rate-limit pauses on the free tier:** expected; the client waits and retries.
  If the daily quota runs out, re-run the next day and it continues from the cache.
- **A model name is rejected:** free-tier model lists change; pick a current
  model at https://console.groq.com/docs/models and update `.env`.

## Environment and data

Tested on Windows 11 with Python 3.13, torch 2.15 (CPU), sentence-transformers
6.3, openai 3.60 and numpy 2.5. No GPU is needed. Corpus text is from Wikipedia
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); each record
in `articles.jsonl` carries its source URL and revision id.
