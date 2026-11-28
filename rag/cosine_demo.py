"""Cosine similarity: formula, a hand-checkable example, and where it fails.

    cos(a, b) = (a . b) / (||a|| * ||b||) = sum_i a_i b_i / (sqrt(sum_i a_i^2) * sqrt(sum_i b_i^2))

It measures the angle between two vectors and ignores their length, so it
says how similar two texts are in *direction of meaning*. Retrieval needs
something different: whether a passage *answers* the question. The pairs
below show cases where the two come apart.
"""

import numpy as np

from rag.config import Config
from rag.dense import load_encoder


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# Hand example: term-count vectors over the vocabulary [laser, tracker, scanner].
#   query    "laser tracker"        -> q = [1, 1, 0]
#   passage  "laser scanner laser"  -> d = [2, 0, 1]
#   q . d = 1*2 + 1*0 + 0*1 = 2
#   ||q|| = sqrt(1 + 1 + 0) = sqrt(2),   ||d|| = sqrt(4 + 0 + 1) = sqrt(5)
#   cos   = 2 / (sqrt(2) * sqrt(5)) = 2 / sqrt(10) = 0.632
HAND_VOCAB = ["laser", "tracker", "scanner"]
HAND_Q = np.array([1.0, 1.0, 0.0])
HAND_D = np.array([2.0, 0.0, 1.0])

# (label, text A, text B, what a good relevance measure would say)
PAIRS = [
    ("paraphrase (works)",
     "How does a coordinate measuring machine take a measurement?",
     "A coordinate-measuring machine (CMM) is a device that measures the geometry of physical "
     "objects by sensing discrete points on the surface of the object with a probe.",
     "relevant"),
    ("negation",
     "A total station measures both horizontal and vertical angles.",
     "A total station does not measure horizontal or vertical angles.",
     "opposite meaning"),
    ("identifier swap",
     "ISO 10360 defines acceptance tests for coordinate measuring machines.",
     "ISO 14253 defines acceptance tests for coordinate measuring machines.",
     "different standard"),
    ("on-topic, not an answer (eval question u01)",
     "What is the list price of a Leica RTC360 laser scanner?",
     "Terrestrial laser scan devices (pulse or phase devices) + processing software generally "
     "start at a price of €150,000.",
     "does not answer"),
]


def run_cosine_demo(cfg: Config) -> str:
    lines = ["Hand example (term counts over " + str(HAND_VOCAB) + ")",
             f"  q = {HAND_Q.tolist()}, d = {HAND_D.tolist()}",
             f"  q.d = {HAND_Q @ HAND_D:.0f}, |q| = {np.linalg.norm(HAND_Q):.3f}, "
             f"|d| = {np.linalg.norm(HAND_D):.3f}",
             f"  cos = {cosine(HAND_Q, HAND_D):.3f}   (2 / sqrt(10) = {2 / np.sqrt(10):.3f})",
             "",
             f"Real embeddings ({cfg.embed_model}), symmetric sentence pairs, no query prefix:"]
    encode = load_encoder(cfg.embed_model, cfg.embed_device, cfg.embed_batch_size)
    for label, a, b, truth in PAIRS:
        va, vb = encode([a, b])
        lines.append(f"  {cosine(va, vb):.3f}  {label:<44} truth: {truth}")
        lines.append(f"         A: {a}\n         B: {b}")
    return "\n".join(lines)
