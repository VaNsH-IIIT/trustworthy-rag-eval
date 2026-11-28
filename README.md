# Trustworthy RAG with Measured Quality

Question answering over a fixed document corpus that cites its sources and
abstains when the corpus does not support an answer.

> Status: Milestone 1 — corpus, chunking and hybrid retrieval (BM25 + dense + RRF).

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

## Test

```bash
python -m pytest -q
```

Unit tests run offline and do not download the embedding model.

## Configuration

Every tunable value (chunk size/overlap, BM25 `k1`/`b`, embedding model, RRF
`k`, candidate depth, `top_k`) lives in `rag/config.py`. Common ones can be
overridden per run: `--chunk-words`, `--overlap`, `--k`, `--device`.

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
  __main__.py   CLI
tests/          unit tests
data/corpus/    titles.txt + pinned articles.jsonl
data/eval/      evaluation set (later milestone)
data/index/     embedding cache (git-ignored)
outputs/        run traces and metric tables (git-ignored)
report/         report and walkthrough
```
