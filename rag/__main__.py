"""Command-line entry point: `python -m rag <command> [options]`.

Commands
  fetch    download the articles in titles.txt and pin them to articles.jsonl
  stats    corpus / chunk statistics, incl. a check against the model's token limit
  search   run one query through bm25, dense or hybrid retrieval
  check-evalset   validate gold quotes in data/eval/questions.jsonl and list questions
  eval-retrieval  Recall@k and MRR for bm25 / dense / hybrid (writes outputs/)
  sweep-chunks    hybrid Recall@k and MRR for several chunk sizes (writes outputs/)
  ask             answer one question with citations (or abstain)
  eval-answers    abstention, citation validity and faithfulness on the eval set
  validate-judge  compare the LLM judge with hand-labelled claims
  calibrate-gate  how the retrieval-score gate trades off abstention vs coverage
  cosine-demo     cosine similarity: hand example and failure cases
  robustness      prompt-injection test: baseline vs tagged prompt vs + claim check
  failure-analysis  worst answers, labelled retrieval vs generation failure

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


def cmd_check_evalset(cfg: Config, args: argparse.Namespace) -> None:
    """Validate every gold quote against the pinned corpus and list the questions."""
    from collections import Counter

    from rag.corpus import load_corpus
    from rag.evalset import load_evalset

    questions = load_evalset(cfg.evalset_path, load_corpus(cfg.articles_path))
    counts = Counter(q.qtype for q in questions)
    print(f"{len(questions)} questions: " + ", ".join(f"{n} {t}" for t, n in counts.items()))
    for q in questions:
        where = "; ".join(f"{g.doc_id}[sec {g.section_idx}]" for g in q.gold) or "-"
        print(f"  {q.qid:<4} {q.qtype:<12} {q.question}\n       gold: {where}")


def cmd_eval_retrieval(cfg: Config, args: argparse.Namespace) -> None:
    from rag.eval_retrieval import run_ablation

    print(run_ablation(cfg, cfg.outputs_dir))
    print(f"\nPer-question ranks: {cfg.outputs_dir / 'retrieval_per_question.csv'}")


def cmd_sweep_chunks(cfg: Config, args: argparse.Namespace) -> None:
    from rag.eval_retrieval import run_chunk_sweep

    print(run_chunk_sweep(cfg, cfg.outputs_dir))


def cmd_ask(cfg: Config, args: argparse.Namespace) -> None:
    from rag.eval_answers import build_pipeline

    ans = build_pipeline(cfg).answer(args.question)
    print(f"\nQ: {args.question}\nA: {ans.text}")
    if ans.abstained:
        print(f"   (abstained: {ans.abstain_reason})")
    for c in ans.raw_claims:
        status = ("dropped: invalid citation" if not c.citations_valid
                  else "kept" if c.supported or c.supported is None
                  else f"dropped: {c.judge_reason}")
        print(f"   - {c.text} {c.citations}  [{status}]")
    print("\nSources:")
    for sid, h in ans.sources.items():
        print(f"   {sid} {h.chunk.chunk_id:<45} cos={h.dense_score:.3f}  "
              f"[{h.chunk.title} > {h.chunk.section}]")


def cmd_eval_answers(cfg: Config, args: argparse.Namespace) -> None:
    from rag.eval_answers import answers_path, run_answer_eval

    print(run_answer_eval(cfg, cfg.outputs_dir))
    print(f"\nPer-question traces: {answers_path(cfg)}")


def cmd_validate_judge(cfg: Config, args: argparse.Namespace) -> None:
    from rag.judge import load_judge_labels, validate_judge
    from rag.llm import client_from_config

    judge = client_from_config(cfg, "JUDGE")
    r = validate_judge(judge, load_judge_labels(cfg.judge_labels_path))
    print(f"Judge {judge.settings.model} vs human labels: {r['n']} claims, accuracy {r['accuracy']:.3f}")
    print(f"  supported   & judge agrees (TP): {r['tp']}   judge says unsupported (FN): {r['fn']}")
    print(f"  unsupported & judge agrees (TN): {r['tn']}   judge says supported   (FP): {r['fp']}")
    for d in r["disagreements"]:
        print(f"  DISAGREE {d['id']}: human={d['human']} judge={d['judge']} | {d['claim']}\n"
              f"           judge reason: {d['judge_reason']}")


def cmd_calibrate_gate(cfg: Config, args: argparse.Namespace) -> None:
    from rag.eval_answers import calibrate_gate

    print(calibrate_gate(cfg))
    print(f"\nCurrent setting: min_dense_score = {cfg.min_dense_score}")


def cmd_cosine_demo(cfg: Config, args: argparse.Namespace) -> None:
    from rag.cosine_demo import run_cosine_demo

    print(run_cosine_demo(cfg))


def cmd_robustness(cfg: Config, args: argparse.Namespace) -> None:
    from rag.robustness import run_robustness

    print(run_robustness(cfg, cfg.outputs_dir))
    print(f"\nPer-question outputs: {cfg.outputs_dir / 'robustness.jsonl'}")


def cmd_failure_analysis(cfg: Config, args: argparse.Namespace) -> None:
    from rag.eval_answers import answers_path
    from rag.failure_analysis import run_failure_analysis

    path = answers_path(cfg)
    if not path.exists():
        raise RuntimeError(f"{path} not found; run `python -m rag eval-answers` first.")
    print(run_failure_analysis(cfg, path, cfg.outputs_dir))


def main() -> None:
    # Overrides for the knobs in rag/config.py, accepted by every command.
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--chunk-words", type=int, help="chunk size in words")
    shared.add_argument("--overlap", type=int, help="chunk overlap in words")
    shared.add_argument("--k", type=int, help="number of chunks to return")
    shared.add_argument("--device", help="embedding device: cpu or cuda")
    shared.add_argument("--no-verify", action="store_true", help="skip the per-claim judge check")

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

    p = sub.add_parser("check-evalset", parents=[shared], help="validate and list eval questions")
    p.set_defaults(func=cmd_check_evalset)

    p = sub.add_parser("eval-retrieval", parents=[shared], help="Recall@k / MRR for bm25, dense, hybrid")
    p.set_defaults(func=cmd_eval_retrieval)

    p = sub.add_parser("sweep-chunks", parents=[shared], help="hybrid Recall@k / MRR per chunk size")
    p.set_defaults(func=cmd_sweep_chunks)

    p = sub.add_parser("ask", parents=[shared], help="answer one question with citations")
    p.add_argument("question")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval-answers", parents=[shared], help="faithfulness, citations, abstention")
    p.set_defaults(func=cmd_eval_answers)

    p = sub.add_parser("validate-judge", parents=[shared], help="judge vs hand-labelled claims")
    p.set_defaults(func=cmd_validate_judge)

    p = sub.add_parser("calibrate-gate", parents=[shared], help="retrieval-gate threshold table")
    p.set_defaults(func=cmd_calibrate_gate)

    p = sub.add_parser("cosine-demo", parents=[shared], help="cosine formula, worked example, failure cases")
    p.set_defaults(func=cmd_cosine_demo)

    p = sub.add_parser("robustness", parents=[shared], help="prompt-injection test (3 conditions)")
    p.set_defaults(func=cmd_robustness)

    p = sub.add_parser("failure-analysis", parents=[shared], help="worst cases: retrieval vs generation")
    p.set_defaults(func=cmd_failure_analysis)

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
    if args.no_verify:
        cfg.verify_claims = False
    try:
        args.func(cfg, args)
    except RuntimeError as e:  # e.g. missing API key: show the message, not a traceback
        raise SystemExit(f"error: {e}")


if __name__ == "__main__":
    main()
