"""Embedding-based retriever.

Every chunk is mapped to a vector once; a query is scored by cosine similarity

    cos(q, d) = (q . d) / (||q|| * ||d||)

Vectors are L2-normalised up front, so cosine reduces to a single matrix-vector
product. With a few thousand chunks a brute-force NumPy scan takes milliseconds,
so no vector database is needed at this scale.
"""

import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np

# Any function mapping a list of strings to a (n, dim) array. Injected so unit
# tests can use a tiny fake encoder instead of downloading a model.
Encoder = Callable[[list[str]], np.ndarray]


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def load_encoder(model_name: str, device: str = "cpu", batch_size: int = 32) -> Encoder:
    """Wrap a sentence-transformers model as a plain `Encoder` function."""
    from sentence_transformers import SentenceTransformer  # heavy import, only when needed

    try:
        # Use the local copy if it is already downloaded: skips the Hugging Face
        # Hub update check (network round-trips plus an auth warning) on every run.
        model = SentenceTransformer(model_name, device=device, local_files_only=True)
    except (OSError, ValueError):  # first run: not cached yet, so download it
        model = SentenceTransformer(model_name, device=device)

    def encode(texts: list[str]) -> np.ndarray:
        return model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                            show_progress_bar=len(texts) > batch_size)
    return encode


class DenseRetriever:
    def __init__(self, texts: list[str], encoder: Encoder, query_prefix: str = "",
                 cache_dir: Path | None = None, cache_key: str = ""):
        self.encoder = encoder
        self.query_prefix = query_prefix
        self.embeddings = self._embed_corpus(texts, cache_dir, cache_key)

    def _embed_corpus(self, texts: list[str], cache_dir: Path | None, cache_key: str) -> np.ndarray:
        """Embed all chunks, reusing a cached matrix when the exact same texts
        were embedded before with the same model (the key covers both)."""
        if cache_dir is None:
            return normalize(self.encoder(texts))
        digest = hashlib.sha1("\x00".join([cache_key, *texts]).encode("utf-8")).hexdigest()[:16]
        path = cache_dir / f"embeddings-{digest}.npy"
        if path.exists():
            return np.load(path)
        emb = normalize(self.encoder(texts))
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
        return emb

    def scores(self, query: str) -> np.ndarray:
        """Cosine similarity of `query` against every chunk."""
        q = normalize(self.encoder([self.query_prefix + query]))[0]
        return self.embeddings @ q
