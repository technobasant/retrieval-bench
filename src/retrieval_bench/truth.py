"""Exact k-nearest neighbours by brute force: the ground truth for ANN recall."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def exact_topk(
    corpus: NDArray[np.float32],
    queries: NDArray[np.float32],
    k: int,
    mask: NDArray[np.bool_] | None = None,
    chunk: int = 20_000,
) -> NDArray[np.int64]:
    """Top-k corpus rows by inner product for every query, best first.

    `mask` restricts the candidates (filtered search ground truth). Works in corpus
    chunks so a 400k x 384 corpus never needs a full query x corpus score matrix.
    """
    nq = queries.shape[0]
    best_idx = np.full((nq, 0), -1, dtype=np.int64)
    best_score = np.full((nq, 0), -np.inf, dtype=np.float32)
    for start in range(0, corpus.shape[0], chunk):
        block = corpus[start : start + chunk]
        scores = queries @ block.T
        if mask is not None:
            scores[:, ~mask[start : start + chunk]] = -np.inf
        idx = np.broadcast_to(np.arange(start, start + block.shape[0]), scores.shape)
        all_scores = np.concatenate([best_score, scores], axis=1)
        all_idx = np.concatenate([best_idx, idx], axis=1)
        take = min(k, all_scores.shape[1])
        part = np.argpartition(-all_scores, take - 1, axis=1)[:, :take]
        best_score = np.take_along_axis(all_scores, part, axis=1)
        best_idx = np.take_along_axis(all_idx, part, axis=1)
    order = np.argsort(-best_score, axis=1, kind="stable")
    result = np.take_along_axis(best_idx, order, axis=1)
    if mask is not None:
        # fewer than k rows can pass a filter; mark the gaps
        result[np.take_along_axis(best_score, order, axis=1) == -np.inf] = -1
    return result
