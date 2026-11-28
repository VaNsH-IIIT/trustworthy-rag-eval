"""Okapi BM25 keyword retriever, implemented directly from the formula.

For a query q and a chunk d:

    score(q, d) = sum over unique terms t in q of
                  idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))

    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

tf(t,d)  : count of t in d          |d|   : length of d in tokens
df(t)    : chunks containing t      avgdl : mean chunk length
N        : number of chunks

The "1 +" inside the log (the Lucene variant) keeps idf positive even for
terms that appear in more than half the chunks, so very common words add a
little instead of subtracting.
"""

import math
import re
from collections import Counter

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens. Keeps digits, so identifiers like
    'ISO 10360' or 'G-code' stay searchable (the dense model blurs these)."""
    return TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        token_lists = [tokenize(t) for t in texts]
        self.n_docs = len(token_lists)
        self.doc_len = np.array([len(toks) for toks in token_lists], dtype=float)
        self.avg_len = float(self.doc_len.mean())

        # Inverted index: term -> (chunk indices, term counts in those chunks).
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for i, toks in enumerate(token_lists):
            for term, tf in Counter(toks).items():
                ids, tfs = postings.setdefault(term, ([], []))
                ids.append(i)
                tfs.append(tf)
        self.postings = {t: (np.array(ids), np.array(tfs, dtype=float))
                         for t, (ids, tfs) in postings.items()}

    def idf(self, term: str) -> float:
        df = len(self.postings[term][0]) if term in self.postings else 0
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of `query` against every chunk (0 where no term matches)."""
        scores = np.zeros(self.n_docs)
        for term in set(tokenize(query)):
            if term not in self.postings:
                continue
            ids, tf = self.postings[term]
            length_norm = self.k1 * (1 - self.b + self.b * self.doc_len[ids] / self.avg_len)
            scores[ids] += self.idf(term) * tf * (self.k1 + 1) / (tf + length_norm)
        return scores
