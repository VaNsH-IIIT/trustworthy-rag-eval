"""Command-line entry point: `python -m rag <command> [options]`.

Commands
  fetch    download the articles in titles.txt and pin them to articles.jsonl
  stats    corpus / chunk statistics, incl. a check against the model's token limit
  search   run one query through bm25, dense or hybrid retrieval

Flags such as --chunk-words override the defaults in rag/config.py for one run,
e.g. `python -m rag search "what is RTK?" --mode bm25 --k 3`.
"""

import argparse
import statistics

from rag.config import Config


def cmd_fetch(cfg: Config, args: argparse.Namespace) -> None:
    from rag.corpus import fetch_corpus

    if cfg.articles_path.exists() and not args.refresh:
        print(f"{cfg.articles_path} already exists (pinned). Use --refresh to re-download.")
        return
    docs = fetch_corpus(cfg.titles_path, cfg.articles_path)
    print(f"Wrote {len(docs)} articles to {cfg.articles_path}")


def cmd_stats(cfg: Config, args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    from rag.chunking import chunk_corpus
    from rag.corpus import load_corpus

    docs = load_corpus(cfg.articles_path)
    chunks = chunk_corpus(docs, cfg.chunk_words, cfg.chunk_overlap_words)
    words = [len(c.text.split()) for c in chunks]

    # Count real model tokens of what is actually embedded (header + text).
    tokenizer = AutoTokenizer.from_pretrained(cfg.embed_model)
    tokens = [len(tokenizer(c.indexed_text)["input_ids"]) for c in chunks]
    limit = tokenizer.model_max_length

    print(f"documents          : {len(docs)}")
    print(f"sections           : {sum(len(d.sections) for d in docs)}")
    print(f"chunks             : {len(chunks)}  "
          f"(size={cfg.chunk_words} words, overlap={cfg.chunk_overlap_words})")
    print(f"words per chunk    : min {min(words)}, median {statistics.median(words):.0f}, max {max(words)}")
    print(f"tokens per chunk   : min {min(tokens)}, median {statistics.median(tokens):.0f}, max {max(tokens)}")
    print(f"over {limit}-token limit: {sum(t > limit for t in tokens)} chunks (would be truncated)")


def cmd_search(cfg: Config, args: argparse.Namespace) -> None:
    from rag.retrieve import build_retriever

    retriever = build_retriever(cfg)
    hits = retriever.search(args.query, k=cfg.top_k, mode=args.mode)
    print(f"\nQuery: {args.query}   [mode={args.mode}, k={cfg.top_k}]\n")
    for rank, h in enumerate(hits, start=1):
        preview = " ".join(h.chunk.text.split())[:160]
        print(f"{rank}. {h.chunk.chunk_id}  score={h.score:.4f}  "
              f"bm25_rank={h.bm25_rank}  dense_rank={h.dense_rank}")
        print(f"   [{h.chunk.title} > {h.chunk.section}]")
        print(f"   {preview}...\n")


def main() -> None:
    # Overrides for the knobs in rag/config.py, accepted by every command.
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--chunk-words", type=int, help="chunk size in words")
    shared.add_argument("--overlap", type=int, help="chunk overlap in words")
    shared.add_argument("--k", type=int, help="number of chunks to return")
    shared.add_argument("--device", help="embedding device: cpu or cuda")

    parser = argparse.ArgumentParser(prog="python -m rag", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", parents=[shared], help="download and pin the corpus")
    p.add_argument("--refresh", action="store_true", help="re-download even if pinned")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("stats", parents=[shared], help="corpus and chunk statistics")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("search", parents=[shared], help="retrieve chunks for one query")
    p.add_argument("query")
    p.add_argument("--mode", choices=["hybrid", "bm25", "dense"], default="hybrid")
    p.set_defaults(func=cmd_search)

    args = parser.parse_args()
    cfg = Config()
    if args.chunk_words is not None:
        cfg.chunk_words = args.chunk_words
    if args.overlap is not None:
        cfg.chunk_overlap_words = args.overlap
    if args.k is not None:
        cfg.top_k = args.k
    if args.device is not None:
        cfg.embed_device = args.device
    args.func(cfg, args)


if __name__ == "__main__":
    main()
