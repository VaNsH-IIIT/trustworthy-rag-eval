"""Hybrid retriever: BM25 + dense, fused with RRF.

`mode` exists so the evaluation can compare each retriever on its own against
the fused one (an ablation) through exactly the same code path.
"""

from dataclasses import dataclass

import numpy as np

from rag.bm25 import BM25
from rag.chunking import Chunk, chunk_corpus
from rag.config import Config
from rag.corpus import load_corpus
from rag.dense import DenseRetriever, Encoder, load_encoder
from rag.fusion import reciprocal_rank_fusion

MODES = ("hybrid", "bm25", "dense")


@dataclass
class Hit:
    chunk: Chunk
    score: float             # RRF score in hybrid mode, raw retriever score otherwise
    bm25_rank: int | None    # 1-based rank in the BM25 list (None = beyond `candidates`)
    dense_rank: int | None   # same for the dense list; useful when debugging misses
    dense_score: float       # raw cosine similarity; an absolute relevance signal for the abstention gate


def top_indices(scores: np.ndarray, n: int) -> list[int]:
    """Indices of the n highest scores, best first (stable for ties)."""
    return [int(i) for i in np.argsort(-scores, kind="stable")[:n]]


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], bm25: BM25, dense: DenseRetriever,
                 candidates: int = 50, rrf_k: int = 60):
        self.chunks = chunks
        self.bm25 = bm25
        self.dense = dense
        self.candidates = candidates
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

        bm25_scores = self.bm25.scores(query)
        dense_scores = self.dense.scores(query)
        bm25_top = top_indices(bm25_scores, self.candidates)
        dense_top = top_indices(dense_scores, self.candidates)
        bm25_rank = {idx: r for r, idx in enumerate(bm25_top, start=1)}
        dense_rank = {idx: r for r, idx in enumerate(dense_top, start=1)}

        if mode == "bm25":
            ranked = [(i, float(bm25_scores[i])) for i in bm25_top]
        elif mode == "dense":
            ranked = [(i, float(dense_scores[i])) for i in dense_top]
        else:
            ranked = reciprocal_rank_fusion([bm25_top, dense_top], k=self.rrf_k)

        return [Hit(self.chunks[i], score, bm25_rank.get(i), dense_rank.get(i), float(dense_scores[i]))
                for i, score in ranked[:k]]


def build_retriever(cfg: Config, encoder: Encoder | None = None) -> HybridRetriever:
    """Corpus snapshot -> chunks -> both indexes. Embeddings are cached on disk.

    Pass an already-loaded `encoder` to avoid reloading the model when building
    several indexes in one run (e.g. the chunk-size sweep).
    """
    docs = load_corpus(cfg.articles_path)
    chunks = chunk_corpus(docs, cfg.chunk_words, cfg.chunk_overlap_words)
    texts = [c.indexed_text for c in chunks]

    bm25 = BM25(texts, k1=cfg.bm25_k1, b=cfg.bm25_b)
    if encoder is None:
        encoder = load_encoder(cfg.embed_model, cfg.embed_device, cfg.embed_batch_size)
    dense = DenseRetriever(texts, encoder, query_prefix=cfg.embed_query_prefix,
                           cache_dir=cfg.index_dir, cache_key=cfg.embed_model)
    return HybridRetriever(chunks, bm25, dense, cfg.candidates, cfg.rrf_k)
