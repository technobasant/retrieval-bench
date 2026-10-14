"""Retrieval metrics and rank fusion. Pure functions, tested against hand-computed cases."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def recall_at_k(retrieved: Sequence[str], truth: Sequence[str], k: int) -> float:
    """Share of the true top-k found in the retrieved top-k (ANN recall vs exact kNN)."""
    if k <= 0:
        raise ValueError("k must be positive")
    want = set(truth[:k])
    if not want:
        return 1.0
    return len(want & set(retrieved[:k])) / len(want)


def recall_vs_qrels(retrieved: Sequence[str], rels: Mapping[str, int], k: int) -> float:
    """Share of relevant documents (grade > 0) found in the top-k."""
    relevant = {d for d, g in rels.items() if g > 0}
    if not relevant:
        return 0.0
    return len(relevant & set(retrieved[:k])) / len(relevant)


def ndcg_at_k(retrieved: Sequence[str], rels: Mapping[str, int], k: int) -> float:
    """nDCG@k with linear gain, as in BEIR's trec_eval setting (gain = grade)."""

    def dcg(grades: Sequence[int]) -> float:
        return sum(g / math.log2(i + 2) for i, g in enumerate(grades))

    gains = [rels.get(d, 0) for d in retrieved[:k]]
    ideal = sorted((g for g in rels.values() if g > 0), reverse=True)[:k]
    best = dcg(ideal)
    return dcg(gains) / best if best > 0 else 0.0


def rrf(rankings: Sequence[Sequence[str]], k: int = 60, limit: int | None = None) -> list[str]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank), rank from 1.

    Ties break on first appearance so the result is deterministic.
    """
    scores: dict[str, float] = {}
    order: dict[str, int] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
            order.setdefault(doc, len(order))
    fused = sorted(scores, key=lambda d: (-scores[d], order[d]))
    return fused[:limit] if limit is not None else fused


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile (p in 0..100) on a non-empty sample."""
    if not values:
        raise ValueError("empty sample")
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


def median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        raise ValueError("empty sample")
    mid = n // 2
    return ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2
