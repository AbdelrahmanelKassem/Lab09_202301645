"""Exact vector search: cosine similarity and brute-force k-nearest-neighbours with NumPy.

Exact search compares the query with EVERY stored vector, so it is always correct. It is the
reference ("ground truth") used to measure the recall of the approximate HNSW index.
"""

from __future__ import annotations

import numpy as np


def normalize(x: np.ndarray) -> np.ndarray:
    """Scale vectors to length 1 (rows of a matrix, or one vector). Zero vectors stay zero."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """cos(a, b) = a.b / (|a| |b|); defined as 0 when either vector is zero."""
    return float(normalize(a) @ normalize(b))


def cosine_scores(vectors: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Cosine similarity between the query and every row of `vectors` (one matrix product)."""
    return normalize(vectors) @ normalize(query)


def exact_knn(vectors: np.ndarray, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The k most similar rows, best first. Returns (ids, scores).

    Every id appears at most once, so the k results are distinct. Ties keep the lower id first
    (stable sort), so the ranking is deterministic.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    scores = cosine_scores(vectors, query)
    order = np.argsort(-scores, kind="stable")[:k]
    return order, scores[order]


def recall_at_k(found, truth) -> float:
    """Fraction of the true k nearest neighbours that an approximate search returned."""
    truth = set(map(int, truth))
    return len(truth & set(map(int, found))) / len(truth) if truth else 1.0
