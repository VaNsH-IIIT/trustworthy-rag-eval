import numpy as np
import pytest

from rag.dense import DenseRetriever, normalize

# Fake encoder: each text maps to a fixed 3-d vector, so cosine values are
# easy to verify by hand and no model download is needed.
VECTORS = {
    "lidar": [1.0, 0.0, 0.0],
    "laser scanning": [3.0, 1.0, 0.0],  # mostly the same direction as "lidar"
    "tolerancing": [0.0, 0.0, 2.0],     # orthogonal to "lidar"
}


def fake_encoder(texts):
    return np.array([VECTORS[t] for t in texts])


def test_normalize_gives_unit_vectors():
    v = normalize(np.array([[3.0, 4.0], [0.0, 2.0]]))
    assert np.linalg.norm(v, axis=1) == pytest.approx([1.0, 1.0])


def test_scores_are_cosine_similarities():
    retriever = DenseRetriever(["laser scanning", "tolerancing"], fake_encoder)
    scores = retriever.scores("lidar")
    # cos([1,0,0], [3,1,0]) = 3 / (1 * sqrt(10));  orthogonal -> 0
    assert scores == pytest.approx([3 / np.sqrt(10), 0.0])


def test_embedding_cache_is_reused(tmp_path):
    calls = []

    def counting_encoder(texts):
        calls.append(len(texts))
        return fake_encoder(texts)

    texts = ["laser scanning", "tolerancing"]
    first = DenseRetriever(texts, counting_encoder, cache_dir=tmp_path, cache_key="m")
    second = DenseRetriever(texts, counting_encoder, cache_dir=tmp_path, cache_key="m")
    assert calls == [2]  # the corpus was embedded only once
    assert np.array_equal(first.embeddings, second.embeddings)
